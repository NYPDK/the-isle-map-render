use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const NAVMESH_MAGIC: u32 = 0x4D564E49; // "INVM"
pub const NAVMESH_VERSION: u32 = 1;
pub const INVALID_POLY: u32 = u32::MAX;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NavArea {
    Unwalkable = 0,
    Land = 1,
    WaterShallow = 2,
    WaterDeep = 3,
    Ocean = 4,
}

impl NavArea {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Land,
            2 => Self::WaterShallow,
            3 => Self::WaterDeep,
            4 => Self::Ocean,
            _ => Self::Unwalkable,
        }
    }

    #[inline]
    pub fn is_water(self) -> bool {
        matches!(self, Self::WaterShallow | Self::WaterDeep | Self::Ocean)
    }

    #[inline]
    pub fn is_walkable(self) -> bool {
        self != Self::Unwalkable
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WaterMode {
    AvoidWater,
    Normal,
    FollowWater,
}

impl WaterMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AvoidWater => "Avoid Water",
            Self::Normal => "Normal",
            Self::FollowWater => "Follow Water",
        }
    }

    /// Per-cm traversal cost multiplier. All weights are >= 1.0 so Euclidean distance * 1.0
    /// remains a strictly admissible A* heuristic in every mode.
    #[inline]
    pub fn area_cost(self, area: NavArea) -> f32 {
        match self {
            Self::AvoidWater => match area {
                NavArea::Land => 1.0,
                NavArea::WaterShallow => 14.0,
                NavArea::WaterDeep => 45.0,
                NavArea::Ocean => 80.0,
                NavArea::Unwalkable => f32::INFINITY,
            },
            Self::Normal => match area {
                NavArea::Land => 1.0,
                NavArea::WaterShallow => 1.15,
                NavArea::WaterDeep => 1.65,
                NavArea::Ocean => 2.6,
                NavArea::Unwalkable => f32::INFINITY,
            },
            Self::FollowWater => match area {
                NavArea::WaterDeep => 1.0,
                NavArea::WaterShallow => 1.08,
                NavArea::Ocean => 1.35,
                NavArea::Land => 25.0,
                NavArea::Unwalkable => f32::INFINITY,
            },
        }
    }
}

/// Worst-case playable dinosaur (no climbing) navigation parameters.
/// Derived directly from TheIsleClient-Win64-Shipping.exe + UE 5.6 Blueprint CDOs:
/// - Steepest walkable slope: 44.77 deg (WalkableFloorZ = 0.71000004 on Cerato/Dilo/Herrera/Omni/Ovi/Pachy)
/// - Widest capsule radius: 88.0 cm (adult Triceratops: 100 * 0.88)
/// - Tallest capsule height: 344.0 cm (adult Tyrannosaurus: 2 * 200 * 0.86)
/// - Lowest adult step height: 36.0 cm (adult Dryosaurus: 45 * 0.80)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NavMeshConfig {
    pub max_slope_deg: f32,
    pub walkable_floor_z: f32,
    pub agent_radius_cm: f32,
    pub agent_height_cm: f32,
    pub max_step_height_cm: f32,
    pub shallow_water_depth_cm: f32,
    pub cell_size_cm: f32,
    pub cell_height_cm: f32,
    pub tile_cells: u32,
    pub border_cells: u32,
    pub coastal_ocean_margin_cm: f32,
    pub overview_size: u32,
}

impl Default for NavMeshConfig {
    fn default() -> Self {
        let walkable_floor_z: f32 = 0.71000004;
        Self {
            max_slope_deg: walkable_floor_z.acos().to_degrees(),
            walkable_floor_z,
            agent_radius_cm: 88.0,
            agent_height_cm: 344.0,
            max_step_height_cm: 36.0,
            shallow_water_depth_cm: 40.0,
            cell_size_cm: 50.0,
            cell_height_cm: 12.0,
            tile_cells: 128,
            border_cells: 4,
            coastal_ocean_margin_cm: 51200.0,
            overview_size: 2048,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct NavMeshHeader {
    pub magic: u32,
    pub version: u32,
    pub origin_x: f32,
    pub origin_y: f32,
    pub world_size_x: f32,
    pub world_size_y: f32,
    pub ocean_height: f32,
    pub cell_size_cm: f32,
    pub cell_height_cm: f32,
    pub tile_world_size_cm: f32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub max_slope_deg: f32,
    pub walkable_floor_z: f32,
    pub agent_radius_cm: f32,
    pub agent_height_cm: f32,
    pub max_step_height_cm: f32,
    pub poly_count: u32,
    pub portal_count: u32,
    pub overview_w: u32,
    pub overview_h: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NavTileIndex {
    pub poly_start: u32,
    pub poly_count: u32,
}

/// Convex 3D quadrilateral navmesh polygon with exact world XY bounds and 4 corner heights.
/// Corner order: 0=(min_x, min_y), 1=(max_x, min_y), 2=(max_x, max_y), 3=(min_x, max_y).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NavPoly {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub z_corners: [f32; 4],
    pub z_min: f32,
    pub z_max: f32,
    pub portal_start: u32,
    pub portal_count: u16,
    pub area: u8,
    pub pad: u8,
}

impl NavPoly {
    #[inline]
    pub fn area_enum(&self) -> NavArea {
        NavArea::from_u8(self.area)
    }

    #[inline]
    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min_x + self.max_x),
            0.5 * (self.min_y + self.max_y),
            0.25 * (self.z_corners[0] + self.z_corners[1] + self.z_corners[2] + self.z_corners[3]),
        ]
    }

    #[inline]
    pub fn sample_z(&self, x: f32, y: f32) -> f32 {
        let tx = if self.max_x > self.min_x {
            ((x - self.min_x) / (self.max_x - self.min_x)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let ty = if self.max_y > self.min_y {
            ((y - self.min_y) / (self.max_y - self.min_y)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let z0 = self.z_corners[0] + (self.z_corners[1] - self.z_corners[0]) * tx;
        let z1 = self.z_corners[3] + (self.z_corners[2] - self.z_corners[3]) * tx;
        z0 + (z1 - z0) * ty
    }

    #[inline]
    pub fn area_cm2(&self) -> f64 {
        ((self.max_x - self.min_x).max(0.0) as f64) * ((self.max_y - self.min_y).max(0.0) as f64)
    }

    #[inline]
    pub fn contains_xy(&self, x: f32, y: f32) -> bool {
        x >= self.min_x && x <= self.max_x && y >= self.min_y && y <= self.max_y
    }

    #[inline]
    pub fn closest_point(&self, x: f32, y: f32) -> ([f32; 3], f32) {
        let cx = x.clamp(self.min_x, self.max_x);
        let cy = y.clamp(self.min_y, self.max_y);
        let dx = x - cx;
        let dy = y - cy;
        let cz = self.sample_z(cx, cy);
        ([cx, cy, cz], dx * dx + dy * dy)
    }
}

/// Directed portal edge from a source NavPoly into `target_poly`.
/// Looking from source into target in UE Z-up (+X East, +Y South/screen-down):
/// `(ax, ay, az)` is the left vertex and `(bx, by, bz)` is the right vertex.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NavPortal {
    pub target_poly: u32,
    pub ax: f32,
    pub ay: f32,
    pub az: f32,
    pub bx: f32,
    pub by: f32,
    pub bz: f32,
}

impl NavPortal {
    #[inline]
    pub fn midpoint(&self) -> [f32; 3] {
        [
            0.5 * (self.ax + self.bx),
            0.5 * (self.ay + self.by),
            0.5 * (self.az + self.bz),
        ]
    }

    /// Closest point on the 2D portal segment to `(px, py)` (interpolating Z linearly).
    #[inline]
    pub fn closest_point_xy(&self, px: f32, py: f32) -> [f32; 3] {
        let dx = self.bx - self.ax;
        let dy = self.by - self.ay;
        let len_sq = dx * dx + dy * dy;
        let t = if len_sq > 1e-6 {
            (((px - self.ax) * dx + (py - self.ay) * dy) / len_sq).clamp(0.0, 1.0)
        } else {
            0.5
        };
        [
            self.ax + dx * t,
            self.ay + dy * t,
            self.az + (self.bz - self.az) * t,
        ]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NavMeshStats {
    pub tiles_total: u32,
    pub tiles_non_empty: u32,
    pub poly_count: u32,
    pub portal_count: u32,
    pub land_area_km2: f64,
    pub shallow_water_area_km2: f64,
    pub deep_water_area_km2: f64,
    pub ocean_area_km2: f64,
    pub build_seconds: f64,
    pub config: NavMeshConfig,
}

pub struct NavMesh {
    pub header: NavMeshHeader,
    pub tiles: Vec<NavTileIndex>,
    pub polys: Vec<NavPoly>,
    pub portals: Vec<NavPortal>,
    pub overview_area: Vec<u8>,
}

impl NavMesh {
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let f = File::create(path).with_context(|| format!("Creating {}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        w.write_all(bytemuck::bytes_of(&self.header))?;
        w.write_all(bytemuck::cast_slice(&self.tiles))?;
        w.write_all(bytemuck::cast_slice(&self.polys))?;
        w.write_all(bytemuck::cast_slice(&self.portals))?;
        w.write_all(&self.overview_area)?;
        w.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, f);

        let mut header = NavMeshHeader::zeroed();
        r.read_exact(bytemuck::bytes_of_mut(&mut header))?;
        if header.magic != NAVMESH_MAGIC {
            bail!(
                "Invalid navmesh magic: expected {:#x}, got {:#x}",
                NAVMESH_MAGIC,
                header.magic
            );
        }
        if header.version != NAVMESH_VERSION {
            bail!(
                "Unsupported navmesh version {} (expected {})",
                header.version,
                NAVMESH_VERSION
            );
        }

        let tile_count = (header.tiles_x as usize) * (header.tiles_y as usize);
        let mut tiles = vec![NavTileIndex::zeroed(); tile_count];
        r.read_exact(bytemuck::cast_slice_mut(&mut tiles))?;

        let mut polys = vec![NavPoly::zeroed(); header.poly_count as usize];
        r.read_exact(bytemuck::cast_slice_mut(&mut polys))?;

        let mut portals = vec![NavPortal::zeroed(); header.portal_count as usize];
        r.read_exact(bytemuck::cast_slice_mut(&mut portals))?;

        let ov_len = (header.overview_w as usize) * (header.overview_h as usize);
        let mut overview_area = vec![0u8; ov_len];
        r.read_exact(&mut overview_area)?;

        Ok(Self {
            header,
            tiles,
            polys,
            portals,
            overview_area,
        })
    }

    #[inline]
    pub fn poly_portals(&self, poly_id: u32) -> &[NavPortal] {
        let p = &self.polys[poly_id as usize];
        let s = p.portal_start as usize;
        let e = s + p.portal_count as usize;
        &self.portals[s..e]
    }

    #[inline]
    pub fn tile_polys(&self, tx: u32, ty: u32) -> &[NavPoly] {
        if tx >= self.header.tiles_x || ty >= self.header.tiles_y {
            return &[];
        }
        let idx = (ty as usize) * (self.header.tiles_x as usize) + (tx as usize);
        let ti = self.tiles[idx];
        let s = ti.poly_start as usize;
        let e = s + ti.poly_count as usize;
        &self.polys[s..e]
    }

    #[inline]
    pub fn tile_poly_range(&self, tx: u32, ty: u32) -> std::ops::Range<u32> {
        if tx >= self.header.tiles_x || ty >= self.header.tiles_y {
            return 0..0;
        }
        let idx = (ty as usize) * (self.header.tiles_x as usize) + (tx as usize);
        let ti = self.tiles[idx];
        ti.poly_start..(ti.poly_start + ti.poly_count)
    }

    #[inline]
    pub fn world_to_tile(&self, x: f32, y: f32) -> (i32, i32) {
        let tx = ((x - self.header.origin_x) / self.header.tile_world_size_cm).floor() as i32;
        let ty = ((y - self.header.origin_y) / self.header.tile_world_size_cm).floor() as i32;
        (tx, ty)
    }

    /// Exports the 3D navmesh polygons as Wavefront OBJ (grouped by NavArea) for external tools.
    pub fn export_obj(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let f = File::create(path)?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        writeln!(w, "# The Isle Gateway NavMesh (worst-dino, no climbing)")?;
        writeln!(
            w,
            "# slope<={:.2} deg, radius={:.0} cm, height={:.0} cm, step<={:.0} cm",
            self.header.max_slope_deg,
            self.header.agent_radius_cm,
            self.header.agent_height_cm,
            self.header.max_step_height_cm
        )?;

        let mut v_idx: u64 = 1;
        for area_id in [1u8, 2, 3, 4] {
            let group = match area_id {
                1 => "land",
                2 => "water_shallow",
                3 => "water_deep",
                _ => "ocean",
            };
            writeln!(w, "g {}", group)?;
            for p in &self.polys {
                if p.area != area_id {
                    continue;
                }
                // Output in meters (cm * 0.01) for clean Blender/RecastDemo scale
                let s = 0.01f32;
                writeln!(w, "v {:.3} {:.3} {:.3}", p.min_x * s, p.min_y * s, p.z_corners[0] * s)?;
                writeln!(w, "v {:.3} {:.3} {:.3}", p.max_x * s, p.min_y * s, p.z_corners[1] * s)?;
                writeln!(w, "v {:.3} {:.3} {:.3}", p.max_x * s, p.max_y * s, p.z_corners[2] * s)?;
                writeln!(w, "v {:.3} {:.3} {:.3}", p.min_x * s, p.max_y * s, p.z_corners[3] * s)?;
                writeln!(w, "f {} {} {} {}", v_idx, v_idx + 1, v_idx + 2, v_idx + 3)?;
                v_idx += 4;
            }
        }
        w.flush()?;
        Ok(())
    }
}
