use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const MESH_MAGIC: u32 = 0x4853_4D49; // "IMSH"
pub const TEX_MAGIC: u32 = 0x5845_5449; // "ITEX"
pub const INVALID_ID: u32 = u32::MAX;
pub const SPLINE_MESH_BIT: u32 = 0x8000_0000;

pub const FLAG_CAST_SHADOW: u16 = 1 << 0;
pub const FLAG_IS_WATER: u16 = 1 << 1;
pub const FLAG_IS_FOLIAGE: u16 = 1 << 2;
pub const FLAG_NEGATIVE_DET: u16 = 1 << 3;
pub const FLAG_IS_GRASS: u16 = 1 << 4;

pub const SPATIAL_GRID_RES: usize = 128;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertexBin {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
    pub color: [u8; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshSectionBin {
    pub material_slot: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct InstanceRecordBin {
    pub mesh_id: u32,
    pub override_offset: u32,
    pub override_count: u16,
    pub flags: u16,
    pub row0: [f32; 4],
    pub row1: [f32; 4],
    pub row2: [f32; 4],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct MaterialEntry {
    pub id: u32,
    pub path: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub alpha_cutoff: f32,
    pub blend_mode: u8,
    pub double_sided: bool,
    pub is_foliage: bool,
    pub water_kind: u8,
    pub orm_layout: u8,
    pub uv_scale: f32,
    pub base_color_tex: u32,
    pub normal_tex: u32,
    pub orm_tex: u32,
    pub opacity_tex: u32,
    pub emissive_tex: u32,
    pub base_color_has_alpha: bool,
    pub use_opacity: bool,
    #[serde(default)]
    pub is_glass: bool,
    #[serde(default)]
    pub has_moss_top: bool,
    #[serde(default)]
    pub skip_render: bool,
    #[serde(default)]
    pub subsurface_amount: f32,
    #[serde(default = "default_moss_color")]
    pub moss_color: [f32; 3],
    #[serde(default)]
    pub desaturation: f32,
    #[serde(default)]
    pub is_rock: bool,
    #[serde(default)]
    pub unscaled_normal: bool,
    #[serde(default)]
    pub world_aligned_cm: f32,
    #[serde(default)]
    pub uv_scale_y: f32,
    #[serde(default)]
    pub multi_layer_kind: u8,
    #[serde(default = "default_invalid_id")]
    pub layer_b_tex: u32,
    #[serde(default = "default_invalid_id")]
    pub layer_c_tex: u32,
    #[serde(default = "default_invalid_id")]
    pub mask_tex: u32,
    #[serde(default)]
    pub variation_color: [f32; 4],
    #[serde(default = "default_layer_color")]
    pub layer_b_color: [f32; 4],
    #[serde(default = "default_layer_color")]
    pub layer_c_color: [f32; 4],
}

fn default_moss_color() -> [f32; 3] {
    [0.18, 0.25, 0.10]
}

fn default_invalid_id() -> u32 {
    INVALID_ID
}

fn default_layer_color() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct LandscapeLayerMeta {
    pub index: usize,
    pub name: String,
    pub albedo_tex: u32,
    pub normal_tex: u32,
    pub tint_color: [f32; 3],
    pub brightness: f32,
    pub desaturation: f32,
    pub roughness: f32,
    pub tiling_cm: f32,
}

#[derive(Debug, Clone, Deserialize)]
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
    pub ocean_wetness_blend: f32,
    pub macro_variation_tex: u32,
    pub detail_albedo_tex: u32,
    pub detail_normal_tex: u32,
    pub cliff_albedo_tex: u32,
    pub cliff_normal_tex: u32,
    pub cliff_tint: [f32; 3],
    pub cliff_tiling_cm: f32,
    pub cliff_roughness: f32,
    pub layers: Vec<LandscapeLayerMeta>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct SceneManifest {
    pub format_version: u32,
    pub map_path: String,
    pub world_min: [f32; 3],
    pub world_max: [f32; 3],
    pub land_min: [f32; 3],
    pub land_max: [f32; 3],
    pub static_mesh_count: u32,
    pub spline_mesh_count: u32,
    pub material_count: u32,
    pub texture_count: u32,
    pub instance_count: u64,
    pub material_override_count: u64,
    pub landscape: LandscapeManifest,
}

#[derive(Clone, Debug)]
pub struct MeshHeader {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub default_mat0: u32,
    pub valid: bool,
}

pub struct LoadedMeshData {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub default_materials: Vec<u32>,
    pub sections: Vec<MeshSectionBin>,
    pub vertices: Vec<MeshVertexBin>,
    pub indices: Vec<u32>,
}

pub struct LoadedTextureData {
    pub width: u32,
    pub height: u32,
    pub is_srgb: bool,
    pub rgba: Vec<u8>,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LandscapeVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub weight_uv: [f32; 2],
}

pub struct LandscapePatch {
    pub vertices: Vec<LandscapeVertex>,
    pub indices: Vec<u32>,
    pub patch_w: u32,
    pub patch_h: u32,
    pub weights0: Vec<u8>,
    pub weights1: Vec<u8>,
    pub weights2: Vec<u8>, // expanded to R8 (or RGBA8)
}

pub struct Scene {
    pub dir: PathBuf,
    pub manifest: SceneManifest,
    pub materials: Vec<MaterialEntry>,

    // Memory-mapped landscape arrays
    heightmap_mmap: Mmap,
    normals_mmap: Mmap,
    holes_mmap: Mmap,
    weights0_mmap: Mmap,
    weights1_mmap: Mmap,
    weights2_mmap: Mmap,

    // Memory-mapped instances & material overrides
    instances_mmap: Mmap,
    overrides_mmap: Mmap,

    // Mesh local AABB headers
    pub static_headers: Vec<MeshHeader>,
    pub spline_headers: Vec<MeshHeader>,

    // Per-material road/decal classification & 1:1 spline -> instance index lookup
    ground_road_mats: Vec<bool>,
    no_shadow_decal_mats: Vec<bool>,
    spline_instance_idx: Vec<u32>,

    // 2D spatial grid indexing (opaque/masked vs water)
    grid_min_x: f32,
    grid_min_y: f32,
    grid_inv_cell_x: f32,
    grid_inv_cell_y: f32,
    opaque_cells: Vec<Vec<u32>>,
    water_cells: Vec<Vec<u32>>,
    pub water_instance_count: usize,
    pub opaque_instance_count: usize,

    /// Optional lossless UE5 FLandscapeComponentGrassData weightmaps for streaming 100% real grass density!
    pub grass_field: Option<crate::grass_field::GrassField>,
}

impl Scene {
    pub fn load(dir: impl AsRef<Path>, include_grass: bool) -> Result<Self> {
        Self::load_with_progress(dir.as_ref(), include_grass, |_| {})
    }

    pub fn load_with_progress(dir: &Path, include_grass: bool, report: impl Fn(&str) + Sync) -> Result<Self> {
        let dir = dir.to_path_buf();
        let manifest_text = std::fs::read_to_string(dir.join("manifest.json"))
            .context("Failed to read manifest.json")?;
        let manifest: SceneManifest =
            serde_json::from_str(&manifest_text).context("Failed to parse manifest.json")?;

        let mats_text = std::fs::read_to_string(dir.join("materials.json"))
            .context("Failed to read materials.json")?;
        let materials: Vec<MaterialEntry> =
            serde_json::from_str(&mats_text).context("Failed to parse materials.json")?;

        let ls_dir = dir.join("landscape");
        let mmap_file = |p: PathBuf| -> Result<Mmap> {
            let f = File::open(&p).with_context(|| format!("Failed to open {}", p.display()))?;
            Ok(unsafe { Mmap::map(&f)? })
        };

        let heightmap_mmap = mmap_file(ls_dir.join("heightmap.u16"))?;
        let normals_mmap = mmap_file(ls_dir.join("normals.rg8"))?;
        let holes_mmap = mmap_file(ls_dir.join("holes.u8"))?;
        let weights0_mmap = mmap_file(ls_dir.join("weights_0.rgba8"))?;
        let weights1_mmap = mmap_file(ls_dir.join("weights_1.rgba8"))?;
        let weights2_mmap = mmap_file(ls_dir.join("weights_2.r8"))?;

        let instances_mmap = mmap_file(dir.join("instances.bin"))?;
        let overrides_mmap = mmap_file(dir.join("material_overrides.u32"))?;

        // Load lossless UE5 GrassField if present (supersedes sparse legacy baked FLAG_IS_GRASS instances!)
        let grass_field_path = dir.join("grass_field.bin");
        let grass_field = if include_grass && grass_field_path.exists() {
            report("Reading vegetation");
            Some(crate::grass_field::GrassField::load(&grass_field_path)?)
        } else {
            None
        };
        let skip_baked_grass = !include_grass || grass_field.is_some();

        println!(
            "[Scene] Reading bounds for {} static meshes & {} spline meshes...",
            manifest.static_mesh_count, manifest.spline_mesh_count
        );
        let total = manifest.static_mesh_count + manifest.spline_mesh_count;
        let done = std::sync::atomic::AtomicU32::new(0);
        let headers = |folder: &str, prefix: &str, count: u32| {
            let folder = dir.join(folder);
            (0..count).into_par_iter().map(|id| {
                let header = read_mesh_header(&folder.join(format!("{prefix}_{id:06}.bin")));
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % (total / 100).max(1) == 0 || n == total {
                    report(&format!("Reading meshes  {n} / {total}"));
                }
                header
            }).collect::<Vec<_>>()
        };
        report("Reading mesh bounds");
        let static_headers = headers("meshes", "m", manifest.static_mesh_count);
        let spline_headers = headers("splines", "s", manifest.spline_mesh_count);

        report("Indexing objects");
        // Build 128x128 spatial index over all instances
        let grid_min_x = manifest.world_min[0] - 50_000.0;
        let grid_min_y = manifest.world_min[1] - 50_000.0;
        let grid_w = (manifest.world_max[0] - manifest.world_min[0] + 100_000.0).max(1.0);
        let grid_h = (manifest.world_max[1] - manifest.world_min[1] + 100_000.0).max(1.0);
        let grid_inv_cell_x = SPATIAL_GRID_RES as f32 / grid_w;
        let grid_inv_cell_y = SPATIAL_GRID_RES as f32 / grid_h;

        let instances: &[InstanceRecordBin] = bytemuck::cast_slice(&instances_mmap);
        println!(
            "[Scene] Indexing {} instances into {}x{} spatial grid...",
            instances.len(),
            SPATIAL_GRID_RES,
            SPATIAL_GRID_RES
        );

        let num_cells = SPATIAL_GRID_RES * SPATIAL_GRID_RES;
        let mut opaque_cells = vec![Vec::<u32>::new(); num_cells];
        let mut water_cells = vec![Vec::<u32>::new(); num_cells];
        let mut water_instance_count = 0usize;
        let mut opaque_instance_count = 0usize;
        let mut spline_instance_idx = vec![INVALID_ID; manifest.spline_mesh_count as usize];

        let ground_road_mats: Vec<bool> = materials
            .iter()
            .map(|m| {
                let p = m.path.to_ascii_lowercase();
                p.contains("dirtroad") || p.contains("road_gravel")
            })
            .collect();
        let no_shadow_decal_mats: Vec<bool> = materials
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if ground_road_mats[i] {
                    return true;
                }
                let p = m.path.to_ascii_lowercase();
                p.contains("mi_dy_road_decals")
                    || p.contains("mi_dy_roadtrim")
                    || p.contains("mi_decals_ranger")
                    || p.contains("mi_damage_pack")
            })
            .collect();

        for (idx, inst) in instances.iter().enumerate() {
            if skip_baked_grass && (inst.flags & FLAG_IS_GRASS) != 0 {
                continue;
            }
            let hdr = if (inst.mesh_id & SPLINE_MESH_BIT) != 0 {
                let sid = (inst.mesh_id & !SPLINE_MESH_BIT) as usize;
                if sid < spline_instance_idx.len() && spline_instance_idx[sid] == INVALID_ID {
                    spline_instance_idx[sid] = idx as u32;
                }
                spline_headers.get(sid)
            } else {
                static_headers.get(inst.mesh_id as usize)
            };
            let Some(hdr) = hdr else { continue };
            if !hdr.valid {
                continue;
            }

            let (min_x, min_y, max_x, max_y) = transform_aabb_xy(inst, hdr.bounds_min, hdr.bounds_max);
            if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
                continue;
            }

            let cx0 = (((min_x - grid_min_x) * grid_inv_cell_x).floor() as isize)
                .clamp(0, (SPATIAL_GRID_RES - 1) as isize) as usize;
            let cx1 = (((max_x - grid_min_x) * grid_inv_cell_x).floor() as isize)
                .clamp(0, (SPATIAL_GRID_RES - 1) as isize) as usize;
            let cy0 = (((min_y - grid_min_y) * grid_inv_cell_y).floor() as isize)
                .clamp(0, (SPATIAL_GRID_RES - 1) as isize) as usize;
            let cy1 = (((max_y - grid_min_y) * grid_inv_cell_y).floor() as isize)
                .clamp(0, (SPATIAL_GRID_RES - 1) as isize) as usize;

            let is_water = (inst.flags & FLAG_IS_WATER) != 0;
            let target = if is_water {
                water_instance_count += 1;
                &mut water_cells
            } else {
                opaque_instance_count += 1;
                &mut opaque_cells
            };

            for cy in cy0..=cy1 {
                let row = cy * SPATIAL_GRID_RES;
                for cx in cx0..=cx1 {
                    target[row + cx].push(idx as u32);
                }
            }
        }

        println!(
            "[Scene] Spatial index ready: {} opaque/foliage instances, {} water instances.",
            opaque_instance_count, water_instance_count
        );

        Ok(Self {
            dir,
            manifest,
            materials,
            heightmap_mmap,
            normals_mmap,
            holes_mmap,
            weights0_mmap,
            weights1_mmap,
            weights2_mmap,
            instances_mmap,
            overrides_mmap,
            static_headers,
            spline_headers,
            ground_road_mats,
            no_shadow_decal_mats,
            spline_instance_idx,
            grid_min_x,
            grid_min_y,
            grid_inv_cell_x,
            grid_inv_cell_y,
            opaque_cells,
            water_cells,
            water_instance_count,
            opaque_instance_count,
            grass_field,
        })
    }

    /// Bilinear terrain height (cm) + normal lookup at arbitrary world (wx, wy).
    #[inline]
    pub fn sample_height_and_normal_bilinear(&self, wx: f32, wy: f32) -> (f32, [f32; 3]) {
        let ls = &self.manifest.landscape;
        let gw = ls.grid_width;
        let gh = ls.grid_height;
        let fx = ((wx - ls.origin_x) / ls.scale_x).clamp(0.0, (gw - 1) as f32);
        let fy = ((wy - ls.origin_y) / ls.scale_y).clamp(0.0, (gh - 1) as f32);
        let x0 = (fx.floor() as usize).min(gw - 1);
        let y0 = (fy.floor() as usize).min(gh - 1);
        let x1 = (x0 + 1).min(gw - 1);
        let y1 = (y0 + 1).min(gh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let hm = self.heightmap();
        let h_at = |x: usize, y: usize| -> f32 {
            let h16 = hm[y * gw + x] as f64;
            (ls.origin_z as f64 + ((h16 - 32768.0) / 128.0) * ls.scale_z as f64) as f32
        };
        let z00 = h_at(x0, y0);
        let z10 = h_at(x1, y0);
        let z01 = h_at(x0, y1);
        let z11 = h_at(x1, y1);
        let z0 = z00 + (z10 - z00) * tx;
        let z1 = z01 + (z11 - z01) * tx;
        let wz = z0 + (z1 - z0) * ty;

        let norms = &self.normals_mmap[..];
        let idx = y0 * gw + x0;
        let nx = norms[idx * 2] as f32 * (2.0 / 255.0) - 1.0;
        let ny = norms[idx * 2 + 1] as f32 * (2.0 / 255.0) - 1.0;
        let nz = (1.0 - nx * nx - ny * ny).max(0.001).sqrt();
        (wz, [nx, ny, nz])
    }

    /// Exact piecewise-linear terrain height (cm) matching `build_landscape_patch`'s diagonal
    /// split `[i00, i01, i10, i10, i01, i11]` to 0.000 cm + smooth bilinear landscape normal!
    #[inline]
    pub fn sample_height_and_normal_tri(&self, wx: f32, wy: f32) -> (f32, [f32; 3]) {
        let ls = &self.manifest.landscape;
        let gw = ls.grid_width;
        let gh = ls.grid_height;
        let fx = ((wx - ls.origin_x) / ls.scale_x).clamp(0.0, (gw - 1) as f32);
        let fy = ((wy - ls.origin_y) / ls.scale_y).clamp(0.0, (gh - 1) as f32);
        let x0 = (fx.floor() as usize).min(gw - 1);
        let y0 = (fy.floor() as usize).min(gh - 1);
        let x1 = (x0 + 1).min(gw - 1);
        let y1 = (y0 + 1).min(gh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let hm = self.heightmap();
        let h_at = |x: usize, y: usize| -> f32 {
            let h16 = hm[y * gw + x] as f64;
            (ls.origin_z as f64 + ((h16 - 32768.0) / 128.0) * ls.scale_z as f64) as f32
        };
        let z00 = h_at(x0, y0);
        let z10 = h_at(x1, y0);
        let z01 = h_at(x0, y1);
        let z11 = h_at(x1, y1);
        // Diagonal runs between (x1, y0) and (x0, y1) (tx + ty == 1.0)
        let wz = if tx + ty <= 1.0 {
            z00 + (z10 - z00) * tx + (z01 - z00) * ty
        } else {
            z11 + (z01 - z11) * (1.0 - tx) + (z10 - z11) * (1.0 - ty)
        };

        let norms = &self.normals_mmap[..];
        let n_at = |x: usize, y: usize| -> [f32; 3] {
            let idx = y * gw + x;
            let nx = norms[idx * 2] as f32 * (2.0 / 255.0) - 1.0;
            let ny = norms[idx * 2 + 1] as f32 * (2.0 / 255.0) - 1.0;
            let nz = (1.0 - nx * nx - ny * ny).max(0.001).sqrt();
            [nx, ny, nz]
        };
        let n00 = n_at(x0, y0);
        let n10 = n_at(x1, y0);
        let n01 = n_at(x0, y1);
        let n11 = n_at(x1, y1);
        let mut nx = (n00[0] * (1.0 - tx) + n10[0] * tx) * (1.0 - ty)
            + (n01[0] * (1.0 - tx) + n11[0] * tx) * ty;
        let mut ny = (n00[1] * (1.0 - tx) + n10[1] * tx) * (1.0 - ty)
            + (n01[1] * (1.0 - tx) + n11[1] * tx) * ty;
        let mut nz = (n00[2] * (1.0 - tx) + n10[2] * tx) * (1.0 - ty)
            + (n01[2] * (1.0 - tx) + n11[2] * tx) * ty;
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        nx /= len;
        ny /= len;
        nz /= len;
        (wz, [nx, ny, nz])
    }

    #[inline]
    pub fn is_ground_road_material(&self, mat_id: u32) -> bool {
        self.ground_road_mats
            .get(mat_id as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn is_no_shadow_decal_material(&self, mat_id: u32) -> bool {
        self.no_shadow_decal_mats
            .get(mat_id as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn instance_primary_mat(&self, rec: &InstanceRecordBin) -> u32 {
        if rec.override_offset != INVALID_ID && rec.override_count > 0 {
            let ov = self.material_overrides();
            let idx = rec.override_offset as usize;
            if idx < ov.len() && ov[idx] != INVALID_ID {
                return ov[idx];
            }
        }
        self.mesh_header(rec.mesh_id)
            .map(|h| h.default_mat0)
            .unwrap_or(INVALID_ID)
    }

    /// True if an instance should enter the hardware RT TLAS / shadow map.
    /// Respects UE5's `CastShadow = False` (`FLAG_CAST_SHADOW == 0`) AND excludes
    /// flat ground road splines & paint decals so they never cast floating edge shadows!
    #[inline]
    pub fn instance_casts_rt_shadow(&self, rec: &InstanceRecordBin) -> bool {
        if (rec.flags & FLAG_CAST_SHADOW) == 0 {
            return false;
        }
        !self.is_no_shadow_decal_material(self.instance_primary_mat(rec))
    }

    #[inline]
    pub fn is_hole_at(&self, wx: f32, wy: f32) -> bool {
        let ls = &self.manifest.landscape;
        let gx = (((wx - ls.origin_x) / ls.scale_x).round() as isize)
            .clamp(0, ls.grid_width as isize - 1) as usize;
        let gy = (((wy - ls.origin_y) / ls.scale_y).round() as isize)
            .clamp(0, ls.grid_height as isize - 1) as usize;
        self.holes_mmap[gy * ls.grid_width + gx] > 127
    }

    /// Fast heightmap Z min/max check over a world rectangle (used to detect pure deep-ocean tiles & tighten Z!).
    pub fn landscape_z_range(&self, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> (f32, f32) {
        let ls = &self.manifest.landscape;
        let gw = ls.grid_width;
        let gh = ls.grid_height;
        let gx0 = (((min_x - ls.origin_x) / ls.scale_x).floor() as isize - 1)
            .clamp(0, gw as isize - 1) as usize;
        let gx1 = (((max_x - ls.origin_x) / ls.scale_x).ceil() as isize + 1)
            .clamp(0, gw as isize - 1) as usize;
        let gy0 = (((min_y - ls.origin_y) / ls.scale_y).floor() as isize - 1)
            .clamp(0, gh as isize - 1) as usize;
        let gy1 = (((max_y - ls.origin_y) / ls.scale_y).ceil() as isize + 1)
            .clamp(0, gh as isize - 1) as usize;
        let hm = self.heightmap();
        let mut h_min = u16::MAX;
        let mut h_max = 0u16;
        let step = ((gx1 - gx0).max(gy1 - gy0) / 128).max(1);
        let mut gy = gy0;
        while gy <= gy1 {
            let row = gy * gw;
            let mut gx = gx0;
            while gx <= gx1 {
                let h = hm[row + gx];
                if h < h_min {
                    h_min = h;
                }
                if h > h_max {
                    h_max = h;
                }
                gx += step;
            }
            gy += step;
        }
        let zmin = (ls.origin_z as f64 + ((h_min as f64 - 32768.0) / 128.0) * ls.scale_z as f64) as f32;
        let zmax = (ls.origin_z as f64 + ((h_max as f64 - 32768.0) / 128.0) * ls.scale_z as f64) as f32;
        (zmin, zmax)
    }

    /// Builds a compact position-only triangle mesh (Vec<[f32; 3]>, Vec<u32>) for hardware RT Landscape BLAS.
    pub fn build_landscape_rt_geometry(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        step: usize,
    ) -> Option<(Vec<[f32; 3]>, Vec<u32>)> {
        let ls = &self.manifest.landscape;
        let step = step.max(1);
        let gx0 = (((min_x - ls.origin_x) / ls.scale_x).floor() as isize - step as isize)
            .clamp(0, (ls.grid_width - 1) as isize) as usize;
        let gx1 = (((max_x - ls.origin_x) / ls.scale_x).ceil() as isize + step as isize)
            .clamp(0, (ls.grid_width - 1) as isize) as usize;
        let gy0 = (((min_y - ls.origin_y) / ls.scale_y).floor() as isize - step as isize)
            .clamp(0, (ls.grid_height - 1) as isize) as usize;
        let gy1 = (((max_y - ls.origin_y) / ls.scale_y).ceil() as isize + step as isize)
            .clamp(0, (ls.grid_height - 1) as isize) as usize;
        if gx1 <= gx0 || gy1 <= gy0 {
            return None;
        }

        // Use the same world grid for overlapping raster and ray patches.
        let gx0 = gx0 / step * step;
        let gy0 = gy0 / step * step;
        let mut xs: Vec<usize> = (gx0..=gx1).step_by(step).collect();
        if *xs.last().unwrap() != gx1 {
            xs.push(gx1);
        }
        let mut ys: Vec<usize> = (gy0..=gy1).step_by(step).collect();
        if *ys.last().unwrap() != gy1 {
            ys.push(gy1);
        }
        let pw = xs.len();
        let ph = ys.len();
        let gw = ls.grid_width;
        let hm = self.heightmap();
        let holes = &self.holes_mmap[..];

        let mut positions = Vec::with_capacity(pw * ph);
        let mut hole_flags = vec![false; pw * ph];
        for (py, &gy) in ys.iter().enumerate() {
            let wy = ls.origin_y + gy as f32 * ls.scale_y;
            let row = gy * gw;
            for (px, &gx) in xs.iter().enumerate() {
                let idx = row + gx;
                let wx = ls.origin_x + gx as f32 * ls.scale_x;
                let h16 = hm[idx] as f64;
                let wz = (ls.origin_z as f64 + ((h16 - 32768.0) / 128.0) * ls.scale_z as f64) as f32;
                positions.push([wx, wy, wz]);
                hole_flags[py * pw + px] = holes[idx] > 127;
            }
        }
        let mut indices = Vec::with_capacity((pw - 1) * (ph - 1) * 6);
        for py in 0..(ph - 1) {
            for px in 0..(pw - 1) {
                let i00 = (py * pw + px) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + pw as u32;
                let i11 = i01 + 1;
                if hole_flags[i00 as usize]
                    && hole_flags[i10 as usize]
                    && hole_flags[i01 as usize]
                    && hole_flags[i11 as usize]
                {
                    continue;
                }
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }
        if indices.is_empty() {
            return None;
        }
        Some((positions, indices))
    }

    pub fn instances(&self) -> &[InstanceRecordBin] {
        bytemuck::cast_slice(&self.instances_mmap)
    }

    pub fn material_overrides(&self) -> &[u32] {
        bytemuck::cast_slice(&self.overrides_mmap)
    }

    pub fn heightmap(&self) -> &[u16] {
        bytemuck::cast_slice(&self.heightmap_mmap)
    }

    pub fn mesh_header(&self, mesh_id: u32) -> Option<&MeshHeader> {
        if (mesh_id & SPLINE_MESH_BIT) != 0 {
            self.spline_headers.get((mesh_id & !SPLINE_MESH_BIT) as usize)
        } else {
            self.static_headers.get(mesh_id as usize)
        }
    }

    /// Queries all unique instances whose world AABB overlaps [min_x..max_x] x [min_y..max_y].
    fn cell_bounds(&self, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> [usize; 4] {
        let x = |v: f32| (((v - self.grid_min_x) * self.grid_inv_cell_x) as usize).min(SPATIAL_GRID_RES - 1);
        let y = |v: f32| (((v - self.grid_min_y) * self.grid_inv_cell_y) as usize).min(SPATIAL_GRID_RES - 1);
        [x(min_x), y(min_y), x(max_x), y(max_y)]
    }

    // A cheap density proxy. Overlapping meshes count once per intersected cell.
    pub fn instance_density(&self, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> f32 {
        let [x0, y0, x1, y1] = self.cell_bounds(min_x, min_y, max_x, max_y);
        let mut count = 0;
        for y in y0..=y1 {
            let row = y * SPATIAL_GRID_RES;
            count += self.opaque_cells[row + x0..=row + x1].iter().map(Vec::len).sum::<usize>();
        }
        count as f32 / ((x1 - x0 + 1) * (y1 - y0 + 1)) as f32
    }

    fn candidate_ids<'a>(
        rows: impl Iterator<Item = &'a Vec<u32>> + Clone, instances: usize,
    ) -> Vec<u32> {
        let count: usize = rows.clone().map(Vec::len).sum();
        let mut raw = Vec::with_capacity(count.min(instances));
        // Large forest and overview queries used to sort millions of duplicate IDs.
        // A bit set keeps the same deterministic order in one pass over the cells.
        let words = instances.div_ceil(64);
        if count >= 16_384 && words <= count * 4 {
            let mut hits = vec![0u64; words];
            for &id in rows.flatten() {
                hits[id as usize / 64] |= 1 << (id % 64);
            }
            for (i, mut word) in hits.into_iter().enumerate() {
                while word != 0 {
                    raw.push(i as u32 * 64 + word.trailing_zeros());
                    word &= word - 1;
                }
            }
        } else {
            for cell in rows {
                raw.extend_from_slice(cell);
            }
            raw.sort_unstable();
            raw.dedup();
        }
        raw
    }

    pub fn query_instances(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        water: bool,
    ) -> Vec<u32> {
        let [cx0, cy0, cx1, cy1] = self.cell_bounds(min_x, min_y, max_x, max_y);
        let cells = if water {
            &self.water_cells
        } else {
            &self.opaque_cells
        };
        let rows = (cy0..=cy1).flat_map(|cy| {
            let row = cy * SPATIAL_GRID_RES;
            &cells[row + cx0..=row + cx1]
        });
        let mut raw = Self::candidate_ids(rows, self.instances().len());
        // Exact AABB refinement
        let insts = self.instances();
        raw.retain(|&idx| {
            let inst = &insts[idx as usize];
            if let Some(hdr) = self.mesh_header(inst.mesh_id) {
                let (ax0, ay0, ax1, ay1) = transform_aabb_xy(inst, hdr.bounds_min, hdr.bounds_max);
                ax1 >= min_x && ax0 <= max_x && ay1 >= min_y && ay0 <= max_y
            } else {
                false
            }
        });
        raw
    }

    pub fn load_mesh_data(&self, mesh_id: u32) -> Result<LoadedMeshData> {
        let path = if (mesh_id & SPLINE_MESH_BIT) != 0 {
            self.dir
                .join("splines")
                .join(format!("s_{:06}.bin", mesh_id & !SPLINE_MESH_BIT))
        } else {
            self.dir.join("meshes").join(format!("m_{mesh_id:06}.bin"))
        };
        let mut data = read_mesh_file(&path)?;
        if (mesh_id & SPLINE_MESH_BIT) != 0 {
            let sid = (mesh_id & !SPLINE_MESH_BIT) as usize;
            if let Some(&inst_idx) = self.spline_instance_idx.get(sid) {
                if inst_idx != INVALID_ID {
                    let inst = &self.instances()[inst_idx as usize];
                    let mat_id = self.instance_primary_mat(inst);
                    if self.is_ground_road_material(mat_id) {
                        self.conform_road_spline_mesh(sid as u32, inst, &mut data);
                    }
                }
            }
        }
        Ok(data)
    }

    /// Subdivides and drapes ground road spline meshes (`MI_DirtRoad1`, `MI_Road_Gravel`,
    /// `MI_DirtRoad_NoFade`) smoothly onto the exact piecewise-linear landscape triangle surface.
    /// Eliminates terrain poke-through, hillside slicing, floating segments, and road-vs-road
    /// intersection z-fighting while preserving abandoned deep-underground splines (<-3.5m)
    /// and elevated gorge bridge approaches (>+2.6m..+3.6m / landscape holes).
    fn conform_road_spline_mesh(
        &self,
        sid: u32,
        inst: &InstanceRecordBin,
        mesh: &mut LoadedMeshData,
    ) {
        if mesh.vertices.is_empty() || mesh.indices.len() < 3 {
            return;
        }
        let m00 = inst.row0[0] as f64;
        let m01 = inst.row0[1] as f64;
        let m02 = inst.row0[2] as f64;
        let tx = inst.row0[3] as f64;
        let m10 = inst.row1[0] as f64;
        let m11 = inst.row1[1] as f64;
        let m12 = inst.row1[2] as f64;
        let ty = inst.row1[3] as f64;
        let m20 = inst.row2[0] as f64;
        let m21 = inst.row2[1] as f64;
        let m22 = inst.row2[2] as f64;
        let tz = inst.row2[3] as f64;

        let det = m00 * (m11 * m22 - m12 * m21)
            - m01 * (m10 * m22 - m12 * m20)
            + m02 * (m10 * m21 - m11 * m20);
        if !det.is_finite() || det.abs() < 1e-10 {
            return;
        }
        let inv_det = 1.0 / det;
        let im00 = (m11 * m22 - m12 * m21) * inv_det;
        let im01 = (m02 * m21 - m01 * m22) * inv_det;
        let im02 = (m01 * m12 - m02 * m11) * inv_det;
        let im10 = (m12 * m20 - m10 * m22) * inv_det;
        let im11 = (m00 * m22 - m02 * m20) * inv_det;
        let im12 = (m02 * m10 - m00 * m12) * inv_det;
        let im20 = (m10 * m21 - m11 * m20) * inv_det;
        let im21 = (m01 * m20 - m00 * m21) * inv_det;
        let im22 = (m00 * m11 - m01 * m10) * inv_det;

        let to_world = |p: [f32; 3]| -> [f64; 3] {
            let x = p[0] as f64;
            let y = p[1] as f64;
            let z = p[2] as f64;
            [
                m00 * x + m01 * y + m02 * z + tx,
                m10 * x + m11 * y + m12 * z + ty,
                m20 * x + m21 * y + m22 * z + tz,
            ]
        };
        let to_local = |w: [f64; 3]| -> [f32; 3] {
            let dx = w[0] - tx;
            let dy = w[1] - ty;
            let dz = w[2] - tz;
            [
                (im00 * dx + im01 * dy + im02 * dz) as f32,
                (im10 * dx + im11 * dy + im12 * dz) as f32,
                (im20 * dx + im21 * dy + im22 * dz) as f32,
            ]
        };

        // 1. Check spline median height offset: never pull deep-buried abandoned splines (<-3.5m) up!
        let mut dzs: Vec<f32> = Vec::with_capacity(mesh.vertices.len());
        for v in &mesh.vertices {
            let w = to_world(v.pos);
            let (ls_z, _) = self.sample_height_and_normal_tri(w[0] as f32, w[1] as f32);
            dzs.push(w[2] as f32 - ls_z);
        }
        dzs.sort_by(|a, b| a.total_cmp(b));
        let median_dz = dzs[dzs.len() / 2];
        if median_dz < -350.0 {
            return;
        }

        // 2. Measure max world-XY triangle edge & apply watertight 1-to-4 midpoint subdivision
        // so road triangles (~55cm edges) conform cleanly across 150cm curved landscape quads!
        let mut max_xy_edge = 0.0f32;
        for tri in mesh.indices.chunks_exact(3) {
            let w0 = to_world(mesh.vertices[tri[0] as usize].pos);
            let w1 = to_world(mesh.vertices[tri[1] as usize].pos);
            let w2 = to_world(mesh.vertices[tri[2] as usize].pos);
            let d01 = ((w1[0] - w0[0]).hypot(w1[1] - w0[1])) as f32;
            let d12 = ((w2[0] - w1[0]).hypot(w2[1] - w1[1])) as f32;
            let d20 = ((w0[0] - w2[0]).hypot(w0[1] - w2[1])) as f32;
            max_xy_edge = max_xy_edge.max(d01).max(d12).max(d20);
        }
        let passes = if max_xy_edge > 520.0 {
            3
        } else if max_xy_edge > 160.0 {
            2
        } else if max_xy_edge > 80.0 {
            1
        } else {
            0
        };
        for _ in 0..passes {
            subdivide_mesh_uniform_4x(mesh);
        }

        // 3. Deterministic per-spline micro-lift (0..1.5 cm) separates overlapping T-junctions
        // and all 207 coplanar duplicate road splines with zero visual parallax in top-down ortho!
        let h = sid
            .wrapping_mul(2_654_435_761)
            .rotate_left(13)
            ^ sid.wrapping_mul(2_246_822_519);
        let micro_cm = ((h & 0xFF) as f32 / 255.0) * 1.5;

        let mut bmin = [f32::MAX; 3];
        let mut bmax = [f32::MIN; 3];

        for v in &mut mesh.vertices {
            let w = to_world(v.pos);
            let wx = w[0] as f32;
            let wy = w[1] as f32;
            let orig_wz = w[2] as f32;
            let (ls_z, ls_n) = self.sample_height_and_normal_tri(wx, wy);
            let is_hole = self.is_hole_at(wx, wy);
            let orig_dz = orig_wz - ls_z;

            // Gorge / bridge approach protection: conform 100% up to +260cm (covers all floating
            // terrain roads up to +242cm), smoothly release between +260..+360cm, and leave
            // gorge bridge approaches (+490..+1900cm) and landscape holes completely intact!
            let blend = if is_hole || orig_dz >= 360.0 {
                0.0f32
            } else if orig_dz <= 260.0 {
                1.0f32
            } else {
                let t = (orig_dz - 260.0) / 100.0;
                1.0 - t * t * (3.0 - 2.0 * t)
            };

            if blend > 0.0001 {
                let slope_lift = (1.0 - ls_n[2].clamp(0.25, 1.0)) * 22.0;
                let target_wz = ls_z + 2.5 + slope_lift + micro_cm;
                let new_wz = orig_wz + (target_wz - orig_wz) * blend;
                v.pos = to_local([w[0], w[1], new_wz as f64]);

                // Smoothly align vertex normal to terrain slope so hillside roads shade seamlessly!
                let wn = normalize3([
                    (m00 * v.normal[0] as f64 + m01 * v.normal[1] as f64 + m02 * v.normal[2] as f64)
                        as f32,
                    (m10 * v.normal[0] as f64 + m11 * v.normal[1] as f64 + m12 * v.normal[2] as f64)
                        as f32,
                    (m20 * v.normal[0] as f64 + m21 * v.normal[1] as f64 + m22 * v.normal[2] as f64)
                        as f32,
                ]);
                let new_wn = normalize3([
                    wn[0] + (ls_n[0] - wn[0]) * blend,
                    wn[1] + (ls_n[1] - wn[1]) * blend,
                    wn[2] + (ls_n[2] - wn[2]) * blend,
                ]);
                // Re-orthogonalize world tangent against conformed hillside normal
                let wt = normalize3([
                    (m00 * v.tangent[0] as f64
                        + m01 * v.tangent[1] as f64
                        + m02 * v.tangent[2] as f64) as f32,
                    (m10 * v.tangent[0] as f64
                        + m11 * v.tangent[1] as f64
                        + m12 * v.tangent[2] as f64) as f32,
                    (m20 * v.tangent[0] as f64
                        + m21 * v.tangent[1] as f64
                        + m22 * v.tangent[2] as f64) as f32,
                ]);
                let td = wt[0] * new_wn[0] + wt[1] * new_wn[1] + wt[2] * new_wn[2];
                let new_wt = normalize3([
                    wt[0] - new_wn[0] * td,
                    wt[1] - new_wn[1] * td,
                    wt[2] - new_wn[2] * td,
                ]);

                // Transform normal & tangent back into local mesh space
                v.normal = normalize3([
                    (im00 * new_wn[0] as f64 + im01 * new_wn[1] as f64 + im02 * new_wn[2] as f64)
                        as f32,
                    (im10 * new_wn[0] as f64 + im11 * new_wn[1] as f64 + im12 * new_wn[2] as f64)
                        as f32,
                    (im20 * new_wn[0] as f64 + im21 * new_wn[1] as f64 + im22 * new_wn[2] as f64)
                        as f32,
                ]);
                let lt = normalize3([
                    (im00 * new_wt[0] as f64 + im01 * new_wt[1] as f64 + im02 * new_wt[2] as f64)
                        as f32,
                    (im10 * new_wt[0] as f64 + im11 * new_wt[1] as f64 + im12 * new_wt[2] as f64)
                        as f32,
                    (im20 * new_wt[0] as f64 + im21 * new_wt[1] as f64 + im22 * new_wt[2] as f64)
                        as f32,
                ]);
                v.tangent = [lt[0], lt[1], lt[2], v.tangent[3]];
            }

            for k in 0..3 {
                bmin[k] = bmin[k].min(v.pos[k]);
                bmax[k] = bmax[k].max(v.pos[k]);
            }
        }
        mesh.bounds_min = bmin;
        mesh.bounds_max = bmax;
    }

    pub fn load_texture_data(&self, tex_id: u32) -> Result<LoadedTextureData> {
        let path = self.dir.join("textures").join(format!("t_{tex_id:06}.tex"));
        read_texture_file(&path)
    }

    /// Builds a global 2048x2048 world-Z heightmap texture (in cm) for instant water depth lookups in WGSL!
    pub fn build_global_height_tex(&self, target_dim: usize) -> Vec<f32> {
        let ls = &self.manifest.landscape;
        let hm = self.heightmap();
        let mut out = vec![0.0f32; target_dim * target_dim];
        let gw = ls.grid_width;
        let gh = ls.grid_height;
        for y in 0..target_dim {
            let gy = ((y as f64 / (target_dim - 1) as f64) * (gh - 1) as f64).round() as usize;
            let row = gy.min(gh - 1) * gw;
            for x in 0..target_dim {
                let gx = ((x as f64 / (target_dim - 1) as f64) * (gw - 1) as f64).round() as usize;
                let h16 = hm[row + gx.min(gw - 1)] as f64;
                let wz = ls.origin_z as f64 + ((h16 - 32768.0) / 128.0) * ls.scale_z as f64;
                out[y * target_dim + x] = wz as f32;
            }
        }
        out
    }

    /// Reconstructs a watertight terrain triangle patch + local weightmap textures covering [x0..x1] x [y0..y1].
    /// Uses `step` (>= 1) to decimate vertices for low-res previews while using step=1 (full 1.5m res!) for 8K tiles.
    pub fn build_landscape_patch(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        step: usize,
    ) -> Option<LandscapePatch> {
        let ls = &self.manifest.landscape;
        let step = step.max(1);

        let gx0 = (((min_x - ls.origin_x) / ls.scale_x).floor() as isize - step as isize)
            .clamp(0, (ls.grid_width - 1) as isize) as usize;
        let gx1 = (((max_x - ls.origin_x) / ls.scale_x).ceil() as isize + step as isize)
            .clamp(0, (ls.grid_width - 1) as isize) as usize;
        let gy0 = (((min_y - ls.origin_y) / ls.scale_y).floor() as isize - step as isize)
            .clamp(0, (ls.grid_height - 1) as isize) as usize;
        let gy1 = (((max_y - ls.origin_y) / ls.scale_y).ceil() as isize + step as isize)
            .clamp(0, (ls.grid_height - 1) as isize) as usize;

        if gx1 <= gx0 || gy1 <= gy0 {
            return None;
        }

        // Use the same world grid for overlapping raster and ray patches.
        let gx0 = gx0 / step * step;
        let gy0 = gy0 / step * step;
        let mut xs: Vec<usize> = (gx0..=gx1).step_by(step).collect();
        if *xs.last().unwrap() != gx1 {
            xs.push(gx1);
        }
        let mut ys: Vec<usize> = (gy0..=gy1).step_by(step).collect();
        if *ys.last().unwrap() != gy1 {
            ys.push(gy1);
        }

        let pw = xs.len();
        let ph = ys.len();
        let hm = self.heightmap();
        let norms = &self.normals_mmap[..];
        let holes = &self.holes_mmap[..];
        let w0 = &self.weights0_mmap[..];
        let w1 = &self.weights1_mmap[..];
        let w2 = &self.weights2_mmap[..];

        let mut vertices = Vec::with_capacity(pw * ph);
        let mut patch_w0 = vec![0u8; pw * ph * 4];
        let mut patch_w1 = vec![0u8; pw * ph * 4];
        let mut patch_w2 = vec![0u8; pw * ph * 4];
        let mut hole_flags = vec![false; pw * ph];

        let gw = ls.grid_width;
        let inv_pw = 1.0 / pw as f32;
        let inv_ph = 1.0 / ph as f32;

        for (py, &gy) in ys.iter().enumerate() {
            let world_y = ls.origin_y + gy as f32 * ls.scale_y;
            let row = gy * gw;
            for (px, &gx) in xs.iter().enumerate() {
                let idx = row + gx;
                let world_x = ls.origin_x + gx as f32 * ls.scale_x;
                let h16 = hm[idx] as f64;
                let world_z =
                    (ls.origin_z as f64 + ((h16 - 32768.0) / 128.0) * ls.scale_z as f64) as f32;

                let nx = norms[idx * 2] as f32 * (2.0 / 255.0) - 1.0;
                let ny = norms[idx * 2 + 1] as f32 * (2.0 / 255.0) - 1.0;
                let nz = (1.0 - nx * nx - ny * ny).max(0.001).sqrt();

                let dst = py * pw + px;
                vertices.push(LandscapeVertex {
                    pos: [world_x, world_y, world_z],
                    normal: [nx, ny, nz],
                    weight_uv: [(px as f32 + 0.5) * inv_pw, (py as f32 + 0.5) * inv_ph],
                });

                hole_flags[dst] = holes[idx] > 127;
                patch_w0[dst * 4..dst * 4 + 4].copy_from_slice(&w0[idx * 4..idx * 4 + 4]);
                patch_w1[dst * 4..dst * 4 + 4].copy_from_slice(&w1[idx * 4..idx * 4 + 4]);
                patch_w2[dst * 4] = w2[idx];
                patch_w2[dst * 4 + 3] = 255;
            }
        }

        let mut indices = Vec::with_capacity((pw - 1) * (ph - 1) * 6);
        for py in 0..(ph - 1) {
            for px in 0..(pw - 1) {
                let i00 = (py * pw + px) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + pw as u32;
                let i11 = i01 + 1;
                if hole_flags[i00 as usize]
                    && hole_flags[i10 as usize]
                    && hole_flags[i01 as usize]
                    && hole_flags[i11 as usize]
                {
                    continue;
                }
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }

        Some(LandscapePatch {
            vertices,
            indices,
            patch_w: pw as u32,
            patch_h: ph as u32,
            weights0: patch_w0,
            weights1: patch_w1,
            weights2: patch_w2,
        })
    }

    pub fn resolve_material_for_slot(
        &self,
        default_mats: &[u32],
        override_offset: u32,
        override_count: u16,
        slot: usize,
    ) -> u32 {
        if override_offset != INVALID_ID && slot < override_count as usize {
            let ov = self.material_overrides();
            let idx = override_offset as usize + slot;
            if idx < ov.len() && ov[idx] != INVALID_ID {
                return ov[idx];
            }
        }
        default_mats.get(slot).copied().unwrap_or(INVALID_ID)
    }

    pub fn group_instances_for_draw(
        &self,
        inst_indices: &[u32],
    ) -> HashMap<(u32, u32, u16), Vec<u32>> {
        let insts = self.instances();
        let mut groups: HashMap<(u32, u32, u16), Vec<u32>> = HashMap::new();
        for &idx in inst_indices {
            let inst = &insts[idx as usize];
            groups
                .entry((inst.mesh_id, inst.override_offset, inst.override_count))
                .or_default()
                .push(idx);
        }
        groups
    }
}

pub fn transform_aabb_xy(inst: &InstanceRecordBin, bmin: [f32; 3], bmax: [f32; 3]) -> (f32, f32, f32, f32) {
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    let xs = [bmin[0], bmax[0]];
    let ys = [bmin[1], bmax[1]];
    let zs = [bmin[2], bmax[2]];
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let wx = inst.row0[0] * x + inst.row0[1] * y + inst.row0[2] * z + inst.row0[3];
                let wy = inst.row1[0] * x + inst.row1[1] * y + inst.row1[2] * z + inst.row1[3];
                min_x = min_x.min(wx);
                min_y = min_y.min(wy);
                max_x = max_x.max(wx);
                max_y = max_y.max(wy);
            }
        }
    }
    (min_x, min_y, max_x, max_y)
}

fn read_mesh_header(path: &Path) -> MeshHeader {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => {
            return MeshHeader {
                bounds_min: [0.0; 3],
                bounds_max: [0.0; 3],
                default_mat0: INVALID_ID,
                valid: false,
            };
        }
    };
    let mut buf = [0u8; 52];
    if f.read_exact(&mut buf[0..48]).is_err() {
        return MeshHeader {
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            default_mat0: INVALID_ID,
            valid: false,
        };
    }
    let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    if magic != MESH_MAGIC {
        return MeshHeader {
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            default_mat0: INVALID_ID,
            valid: false,
        };
    }
    let bounds_min = [
        f32::from_le_bytes(buf[8..12].try_into().unwrap()),
        f32::from_le_bytes(buf[12..16].try_into().unwrap()),
        f32::from_le_bytes(buf[16..20].try_into().unwrap()),
    ];
    let bounds_max = [
        f32::from_le_bytes(buf[20..24].try_into().unwrap()),
        f32::from_le_bytes(buf[24..28].try_into().unwrap()),
        f32::from_le_bytes(buf[28..32].try_into().unwrap()),
    ];
    let default_mat_count = u32::from_le_bytes(buf[44..48].try_into().unwrap());
    let default_mat0 = if default_mat_count > 0 && f.read_exact(&mut buf[48..52]).is_ok() {
        u32::from_le_bytes(buf[48..52].try_into().unwrap())
    } else {
        INVALID_ID
    };
    MeshHeader {
        bounds_min,
        bounds_max,
        default_mat0,
        valid: bounds_min[0] <= bounds_max[0],
    }
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Watertight uniform 1-to-4 midpoint subdivision of all mesh sections, interpolating all vertex
/// attributes and preserving shared edges via an edge-midpoint cache (zero T-junctions!).
fn subdivide_mesh_uniform_4x(mesh: &mut LoadedMeshData) {
    let mut edge_cache: HashMap<(u32, u32), u32> = HashMap::with_capacity(mesh.indices.len());
    let mut new_indices: Vec<u32> = Vec::with_capacity(mesh.indices.len() * 4);

    let mut midpoint = |verts: &mut Vec<MeshVertexBin>, a: u32, b: u32| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&idx) = edge_cache.get(&key) {
            return idx;
        }
        let va = verts[a as usize];
        let vb = verts[b as usize];
        let n = normalize3([
            va.normal[0] + vb.normal[0],
            va.normal[1] + vb.normal[1],
            va.normal[2] + vb.normal[2],
        ]);
        let t = normalize3([
            va.tangent[0] + vb.tangent[0],
            va.tangent[1] + vb.tangent[1],
            va.tangent[2] + vb.tangent[2],
        ]);
        let m = MeshVertexBin {
            pos: [
                0.5 * (va.pos[0] + vb.pos[0]),
                0.5 * (va.pos[1] + vb.pos[1]),
                0.5 * (va.pos[2] + vb.pos[2]),
            ],
            normal: n,
            tangent: [t[0], t[1], t[2], va.tangent[3]],
            uv: [0.5 * (va.uv[0] + vb.uv[0]), 0.5 * (va.uv[1] + vb.uv[1])],
            color: [
                ((va.color[0] as u16 + vb.color[0] as u16) / 2) as u8,
                ((va.color[1] as u16 + vb.color[1] as u16) / 2) as u8,
                ((va.color[2] as u16 + vb.color[2] as u16) / 2) as u8,
                ((va.color[3] as u16 + vb.color[3] as u16) / 2) as u8,
            ],
        };
        let idx = verts.len() as u32;
        verts.push(m);
        edge_cache.insert(key, idx);
        idx
    };

    for sec in &mut mesh.sections {
        let old_first = sec.first_index as usize;
        let old_end = (old_first + sec.index_count as usize).min(mesh.indices.len());
        let new_first = new_indices.len() as u32;
        for tri in mesh.indices[old_first..old_end].chunks_exact(3) {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            let m01 = midpoint(&mut mesh.vertices, i0, i1);
            let m12 = midpoint(&mut mesh.vertices, i1, i2);
            let m20 = midpoint(&mut mesh.vertices, i2, i0);
            new_indices.extend_from_slice(&[
                i0, m01, m20,
                m01, i1, m12,
                m20, m12, i2,
                m01, m12, m20,
            ]);
        }
        sec.first_index = new_first;
        sec.index_count = new_indices.len() as u32 - new_first;
    }
    mesh.indices = new_indices;
}

fn read_mesh_file(path: &Path) -> Result<LoadedMeshData> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    if bytes.len() < 48 {
        bail!("Mesh file too short: {}", path.display());
    }
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let f32_at = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());

    if u32_at(0) != MESH_MAGIC {
        bail!("Invalid mesh magic in {}", path.display());
    }
    let bounds_min = [f32_at(8), f32_at(12), f32_at(16)];
    let bounds_max = [f32_at(20), f32_at(24), f32_at(28)];
    let vertex_count = u32_at(32) as usize;
    let index_count = u32_at(36) as usize;
    let section_count = u32_at(40) as usize;
    let default_mat_count = u32_at(44) as usize;

    let mut off = 48usize;
    let mat_bytes = default_mat_count * 4;
    let default_materials: Vec<u32> = bytemuck::cast_slice(&bytes[off..off + mat_bytes]).to_vec();
    off += mat_bytes;

    let sec_bytes = section_count * std::mem::size_of::<MeshSectionBin>();
    let sections: Vec<MeshSectionBin> = bytemuck::cast_slice(&bytes[off..off + sec_bytes]).to_vec();
    off += sec_bytes;

    let vert_bytes = vertex_count * std::mem::size_of::<MeshVertexBin>();
    let vertices: Vec<MeshVertexBin> = bytemuck::cast_slice(&bytes[off..off + vert_bytes]).to_vec();
    off += vert_bytes;

    let idx_bytes = index_count * 4;
    let indices: Vec<u32> = bytemuck::cast_slice(&bytes[off..off + idx_bytes]).to_vec();

    Ok(LoadedMeshData {
        bounds_min,
        bounds_max,
        default_materials,
        sections,
        vertices,
        indices,
    })
}

fn read_texture_file(path: &Path) -> Result<LoadedTextureData> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    if bytes.len() < 24 {
        bail!("Texture file too short: {}", path.display());
    }
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    if u32_at(0) != TEX_MAGIC {
        bail!("Invalid texture magic in {}", path.display());
    }
    let width = u32_at(8);
    let height = u32_at(12);
    let is_srgb = u32_at(16) != 0;
    let expected = (width as usize) * (height as usize) * 4;
    if bytes.len() < 24 + expected {
        bail!("Truncated texture pixel data in {}", path.display());
    }
    Ok(LoadedTextureData {
        width,
        height,
        is_srgb,
        rgba: bytes[24..24 + expected].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_queries_match_sorted_unique_ids_across_cell_boundaries() {
        let dense = vec![vec![128, 0, 64, 63, 65, 64].repeat(3000), vec![64, 1, 127]];
        let reference = vec![0, 1, 63, 64, 65, 127, 128];
        assert_eq!(super::Scene::candidate_ids(dense.iter(), 129), reference);
        assert_eq!(super::Scene::candidate_ids(dense.iter(), 8_000_000), reference);
    }

    #[test]
    fn subdivide_mesh_uniform_4x_is_watertight_and_quadruples_tris() {
        let v = |x: f32, y: f32| MeshVertexBin {
            pos: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: [x * 0.01, y * 0.01],
            color: [255, 255, 255, 255],
        };
        let mut mesh = LoadedMeshData {
            bounds_min: [0.0, 0.0, 0.0],
            bounds_max: [100.0, 100.0, 0.0],
            default_materials: vec![248],
            sections: vec![MeshSectionBin {
                material_slot: 0,
                first_index: 0,
                index_count: 6,
                flags: 0,
            }],
            // Two triangles sharing diagonal edge (1, 2)
            vertices: vec![v(0.0, 0.0), v(100.0, 0.0), v(0.0, 100.0), v(100.0, 100.0)],
            indices: vec![0, 1, 2, 1, 3, 2],
        };
        subdivide_mesh_uniform_4x(&mut mesh);
        // 2 tris -> 8 tris (24 indices); 4 corner verts + 5 unique edges = 9 vertices (shared diagonal reused!)
        assert_eq!(mesh.indices.len(), 24);
        assert_eq!(mesh.sections[0].index_count, 24);
        assert_eq!(mesh.vertices.len(), 9);
        subdivide_mesh_uniform_4x(&mut mesh);
        assert_eq!(mesh.indices.len(), 96);
        assert_eq!(mesh.vertices.len(), 25); // 5x5 grid
    }
}
