use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const COLLISION_MESH_MAGIC: u32 = 0x4D4C4349; // "ICLM"

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct LandscapeManifest {
    pub grid_width: usize,
    pub grid_height: usize,
    pub origin_x: f32,
    pub origin_y: f32,
    pub origin_z: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub scale_z: f32,
    pub ocean_height: f32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct SceneManifest {
    pub world_min: [f32; 3],
    pub world_max: [f32; 3],
    pub land_min: [f32; 3],
    pub land_max: [f32; 3],
    pub landscape: LandscapeManifest,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CollisionInstanceBin {
    pub mesh_id: u32,
    pub flags: u16,         // bit 0 = negative_det, bit 1 = is_water, bit 2 = is_blocking_volume
    pub slope_behavior: u8, // 0=Default, 1=Increase, 2=Decrease, 3=Unwalkable
    pub water_kind: u8,     // 0=Solid, 1=Ocean, 2=Lake, 3=Swamp, 4=River, 5=Mud
    pub slope_angle_deg: f32,
    pub reserved: u32,
    pub r00: f32,
    pub r01: f32,
    pub r02: f32,
    pub r03: f32,
    pub r10: f32,
    pub r11: f32,
    pub r12: f32,
    pub r13: f32,
    pub r20: f32,
    pub r21: f32,
    pub r22: f32,
    pub r23: f32,
}

impl CollisionInstanceBin {
    #[inline]
    pub fn is_water(&self) -> bool {
        (self.flags & 2) != 0
    }

    #[inline]
    pub fn is_negative_det(&self) -> bool {
        (self.flags & 1) != 0
    }

    #[inline]
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        [
            self.r00 * p[0] + self.r01 * p[1] + self.r02 * p[2] + self.r03,
            self.r10 * p[0] + self.r11 * p[1] + self.r12 * p[2] + self.r13,
            self.r20 * p[0] + self.r21 * p[1] + self.r22 * p[2] + self.r23,
        ]
    }
}

pub struct CollisionMesh {
    pub flags: u32,
    pub slope_behavior: u8,
    pub water_kind: u8,
    pub slope_angle_deg: f32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub verts: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
}

pub struct CollisionScene {
    pub manifest: SceneManifest,
    heightmap_mmap: Mmap,
    holes_mmap: Mmap,
    pub meshes: Vec<CollisionMesh>,
    instances_mmap: Mmap,
}

impl CollisionScene {
    pub fn load(scene_dir: &Path, collision_dir: &Path) -> Result<Self> {
        let manifest_text = std::fs::read_to_string(scene_dir.join("manifest.json"))
            .with_context(|| format!("Reading {}", scene_dir.join("manifest.json").display()))?;
        let manifest: SceneManifest = serde_json::from_str(&manifest_text)?;

        let ls_dir = scene_dir.join("landscape");
        let mmap_file = |p: std::path::PathBuf| -> Result<Mmap> {
            let f = File::open(&p).with_context(|| format!("Opening {}", p.display()))?;
            Ok(unsafe { Mmap::map(&f)? })
        };

        let heightmap_mmap = mmap_file(ls_dir.join("heightmap.u16"))?;
        let holes_mmap = mmap_file(ls_dir.join("holes.u8"))?;
        let instances_mmap = mmap_file(collision_dir.join("instances.bin"))?;

        // Load collision meshes
        let meshes_path = collision_dir.join("meshes.bin");
        let f = File::open(&meshes_path)
            .with_context(|| format!("Opening {}", meshes_path.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, f);

        let mut hdr = [0u32; 3];
        r.read_exact(bytemuck::cast_slice_mut(&mut hdr))?;
        if hdr[0] != COLLISION_MESH_MAGIC {
            bail!(
                "Invalid collision mesh magic: expected {:#x}, got {:#x}",
                COLLISION_MESH_MAGIC,
                hdr[0]
            );
        }
        let mesh_count = hdr[2] as usize;
        let mut meshes = Vec::with_capacity(mesh_count);
        for _ in 0..mesh_count {
            let mut mhdr = [0u8; 44];
            r.read_exact(&mut mhdr)?;
            let flags = u32::from_le_bytes(mhdr[0..4].try_into().unwrap());
            let slope_behavior = mhdr[4];
            let water_kind = mhdr[5];
            let slope_angle_deg = f32::from_le_bytes(mhdr[8..12].try_into().unwrap());
            let aabb_min = [
                f32::from_le_bytes(mhdr[12..16].try_into().unwrap()),
                f32::from_le_bytes(mhdr[16..20].try_into().unwrap()),
                f32::from_le_bytes(mhdr[20..24].try_into().unwrap()),
            ];
            let aabb_max = [
                f32::from_le_bytes(mhdr[24..28].try_into().unwrap()),
                f32::from_le_bytes(mhdr[28..32].try_into().unwrap()),
                f32::from_le_bytes(mhdr[32..36].try_into().unwrap()),
            ];
            let vert_count = u32::from_le_bytes(mhdr[36..40].try_into().unwrap()) as usize;
            let tri_count = u32::from_le_bytes(mhdr[40..44].try_into().unwrap()) as usize;

            let mut verts = vec![[0f32; 3]; vert_count];
            r.read_exact(bytemuck::cast_slice_mut(&mut verts))?;
            let mut indices = vec![[0u32; 3]; tri_count];
            r.read_exact(bytemuck::cast_slice_mut(&mut indices))?;

            meshes.push(CollisionMesh {
                flags,
                slope_behavior,
                water_kind,
                slope_angle_deg,
                aabb_min,
                aabb_max,
                verts,
                indices,
            });
        }

        Ok(Self {
            manifest,
            heightmap_mmap,
            holes_mmap,
            meshes,
            instances_mmap,
        })
    }

    #[inline]
    pub fn heightmap(&self) -> &[u16] {
        bytemuck::cast_slice(&self.heightmap_mmap)
    }

    #[inline]
    pub fn holes(&self) -> &[u8] {
        &self.holes_mmap
    }

    #[inline]
    pub fn instances(&self) -> &[CollisionInstanceBin] {
        bytemuck::cast_slice(&self.instances_mmap)
    }

    #[inline]
    pub fn landscape_height_at(&self, gx: usize, gy: usize) -> f32 {
        let ls = &self.manifest.landscape;
        let h16 = self.heightmap()[gy * ls.grid_width + gx] as f64;
        (ls.origin_z as f64 + ((h16 - 32768.0) / 128.0) * ls.scale_z as f64) as f32
    }

    #[inline]
    pub fn is_landscape_hole(&self, gx: usize, gy: usize) -> bool {
        let ls = &self.manifest.landscape;
        self.holes()[gy * ls.grid_width + gx] >= 128
    }

    pub fn instance_world_aabb(&self, inst: &CollisionInstanceBin) -> ([f32; 3], [f32; 3]) {
        let m = &self.meshes[inst.mesh_id as usize];
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for i in 0..8 {
            let lx = if (i & 1) == 0 { m.aabb_min[0] } else { m.aabb_max[0] };
            let ly = if (i & 2) == 0 { m.aabb_min[1] } else { m.aabb_max[1] };
            let lz = if (i & 4) == 0 { m.aabb_min[2] } else { m.aabb_max[2] };
            let wp = inst.transform_point([lx, ly, lz]);
            for k in 0..3 {
                if wp[k] < mn[k] { mn[k] = wp[k]; }
                if wp[k] > mx[k] { mx[k] = wp[k]; }
            }
        }
        (mn, mx)
    }
}
