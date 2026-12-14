use crate::scene::{
    FLAG_CAST_SHADOW, FLAG_IS_FOLIAGE, FLAG_IS_GRASS, INVALID_ID, InstanceRecordBin, Scene,
};
use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use rayon::prelude::*;
use std::fs::File;
use std::path::Path;

const GRASS_MAGIC: &[u8; 4] = b"IGRF";

#[derive(Clone, Debug)]
pub struct GrassVarietyDef {
    pub mesh_id: u32,
    pub density: f32,
    pub cum_weight: f32,
    pub min_scale: f32,
    pub max_scale: f32,
    pub radius_cm: f32,
    pub flags: u32, // bit0=is_stone, bit1=cast_shadow_tall, bit2=is_foliage, bit3=align_to_surface
}

#[derive(Clone, Debug)]
pub struct GrassTypeDef {
    pub name: String,
    pub total_density: f32,
    pub is_stone_only: bool,
    pub is_leaf_floor: bool,
    pub varieties: Vec<GrassVarietyDef>,
}

#[derive(Clone, Debug)]
struct GrassCompLayerRef {
    type_id: usize,
    seed_hash: u32,
    data_offset: usize,
    data_len: usize,
}

#[derive(Clone, Debug)]
struct GrassComponentRef {
    base_gx: i32,
    base_gy: i32,
    origin_x: f32,
    origin_y: f32,
    world_w: f32,
    world_h: f32,
    side: usize,
    layers: Vec<GrassCompLayerRef>,
}

/// Memory-mapped UE5 FLandscapeComponentGrassData field for streaming 100% real UE5 grass density per tile!
pub struct GrassField {
    mmap: Mmap,
    pub types: Vec<GrassTypeDef>,
    components: Vec<GrassComponentRef>,
}

impl GrassField {
    pub fn load(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        let data = &mmap[..];
        let mut pos;

        let read_u8 = |p: &mut usize| -> Result<u8> {
            if *p + 1 > data.len() {
                bail!("Unexpected EOF in grass_field.bin");
            }
            let v = data[*p];
            *p += 1;
            Ok(v)
        };
        let read_u16 = |p: &mut usize| -> Result<u16> {
            if *p + 2 > data.len() {
                bail!("Unexpected EOF in grass_field.bin");
            }
            let v = u16::from_le_bytes(data[*p..*p + 2].try_into().unwrap());
            *p += 2;
            Ok(v)
        };
        let read_u32 = |p: &mut usize| -> Result<u32> {
            if *p + 4 > data.len() {
                bail!("Unexpected EOF in grass_field.bin");
            }
            let v = u32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_i32 = |p: &mut usize| -> Result<i32> {
            if *p + 4 > data.len() {
                bail!("Unexpected EOF in grass_field.bin");
            }
            let v = i32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_f32 = |p: &mut usize| -> Result<f32> {
            if *p + 4 > data.len() {
                bail!("Unexpected EOF in grass_field.bin");
            }
            let v = f32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };

        if data.len() < 16 || &data[0..4] != GRASS_MAGIC {
            bail!("Invalid magic in {}", path.display());
        }
        pos = 4;
        let version = read_u32(&mut pos)?;
        if version != 1 {
            bail!("Unsupported grass_field.bin version {version}");
        }
        let num_types = read_u32(&mut pos)? as usize;
        let num_comps = read_u32(&mut pos)? as usize;

        let mut types = Vec::with_capacity(num_types);
        for _ in 0..num_types {
            let name_len = read_u32(&mut pos)? as usize;
            if pos + name_len > data.len() {
                bail!("Unexpected EOF reading grass type name");
            }
            let name = String::from_utf8_lossy(&data[pos..pos + name_len]).into_owned();
            pos += name_len;
            let total_density = read_f32(&mut pos)?;
            let is_stone_only = read_u8(&mut pos)? != 0;
            let is_leaf_floor = read_u8(&mut pos)? != 0;
            let num_vars = read_u16(&mut pos)? as usize;
            let mut varieties = Vec::with_capacity(num_vars);
            for _ in 0..num_vars {
                let mesh_id = read_u32(&mut pos)?;
                let density = read_f32(&mut pos)?;
                let cum_weight = read_f32(&mut pos)?;
                let min_scale = read_f32(&mut pos)?;
                let max_scale = read_f32(&mut pos)?;
                let radius_cm = read_f32(&mut pos)?;
                let flags = read_u32(&mut pos)?;
                varieties.push(GrassVarietyDef {
                    mesh_id,
                    density,
                    cum_weight,
                    min_scale,
                    max_scale,
                    radius_cm,
                    flags,
                });
            }
            types.push(GrassTypeDef {
                name,
                total_density,
                is_stone_only,
                is_leaf_floor,
                varieties,
            });
        }

        let mut components = Vec::with_capacity(num_comps);
        for _ in 0..num_comps {
            let base_gx = read_i32(&mut pos)?;
            let base_gy = read_i32(&mut pos)?;
            let origin_x = read_f32(&mut pos)?;
            let origin_y = read_f32(&mut pos)?;
            let world_w = read_f32(&mut pos)?;
            let world_h = read_f32(&mut pos)?;
            let side = read_u32(&mut pos)? as usize;
            let num_layers = read_u32(&mut pos)? as usize;
            let num_el = side * side;
            let mut layers = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let type_id = read_u32(&mut pos)? as usize;
                let seed_hash = read_u32(&mut pos)?;
                if pos + num_el > data.len() {
                    bail!("Unexpected EOF reading grass weightmap layer");
                }
                layers.push(GrassCompLayerRef {
                    type_id,
                    seed_hash,
                    data_offset: pos,
                    data_len: num_el,
                });
                pos += num_el;
            }
            components.push(GrassComponentRef {
                base_gx,
                base_gy,
                origin_x,
                origin_y,
                world_w,
                world_h,
                side,
                layers,
            });
        }

        println!(
            "[GrassField] Mapped {}: {} UE5 grass types across {} landscape components.",
            path.display(),
            types.len(),
            components.len()
        );
        Ok(Self {
            mmap,
            types,
            components,
        })
    }

    /// Deterministically generates UE5 full-density grass/fern/clover/bush instances inside
    /// world rect `[min_x..max_x] x [min_y..max_y]` directly from raw UE5 GrassData weightmaps.
    ///
    /// - `density_scale`: 1.0 = exact 100% UE5 GrassDensity (automatically thinned for wide overviews via caller)
    /// - `px_cm`: current render pixel size in cm (used to slightly widen sub-pixel grass blades at 4 cm/px,
    ///   and to skip sub-10cm short grass on coarse >30 cm/px overview renders)
    /// - `max_instances`: hard safety cap for wide-island preview renders (0 = unlimited)
    pub fn generate_rect(
        &self,
        scene: &Scene,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        density_scale: f32,
        px_cm: f32,
        max_instances: usize,
    ) -> Vec<InstanceRecordBin> {
        if density_scale <= 0.0 {
            return Vec::new();
        }
        let ocean_z = scene.manifest.landscape.ocean_height;
        let data = &self.mmap[..];
        let mut out = Vec::with_capacity(if max_instances > 0 {
            max_instances.min(131_072)
        } else {
            32_768
        });

        // For coarse wide-map previews (px_cm > 25cm), step by 2 or 4 cells and scale down density proportionally
        let cell_step: usize = if px_cm > 100.0 {
            4
        } else if px_cm > 35.0 {
            2
        } else {
            1
        };
        let eff_density_scale = if px_cm > 100.0 {
            density_scale * 0.045
        } else if px_cm > 35.0 {
            density_scale * 0.18
        } else {
            density_scale
        };

        // Mild XY clump fullness boost on short wild grass (<100 cm radius) compensates for top-down thin blades!
        let small_xy_boost = if px_cm <= 12.0 { 1.18f32 } else { 1.08f32 };

        // Collect all overlapping (component, layer) work units and evaluate in parallel across CPU cores
        // while preserving exact deterministic output order!
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        for (ci, comp) in self.components.iter().enumerate() {
            let cx1 = comp.origin_x + comp.world_w;
            let cy1 = comp.origin_y + comp.world_h;
            if cx1 < min_x || comp.origin_x > max_x || cy1 < min_y || comp.origin_y > max_y {
                continue;
            }
            for li in 0..comp.layers.len() {
                jobs.push((ci, li));
            }
        }
        if jobs.is_empty() {
            return out;
        }

        let per_job: Vec<Vec<InstanceRecordBin>> = jobs
            .par_iter()
            .map(|&(ci, li)| {
                let comp = &self.components[ci];
                let layer = &comp.layers[li];
                let mut local = Vec::new();
                let Some(ty) = self.types.get(layer.type_id) else {
                    return local;
                };
                if ty.varieties.is_empty() {
                    return local;
                }
                let side = comp.side;
                let side_f = side as f32;
                let cell_w = comp.world_w / side_f;
                let cell_h = comp.world_h / side_f;
                let cell_area_100m2 =
                    (cell_w * cell_h * (cell_step * cell_step) as f32) / 1_000_000.0;
                let type_rate = ty.total_density * cell_area_100m2 * eff_density_scale;
                if type_rate <= 1e-5 {
                    return local;
                }

                let sx0 = (((min_x - comp.origin_x) / cell_w).floor() as isize
                    - cell_step as isize)
                    .clamp(0, side as isize - 1) as usize;
                let sx1 = (((max_x - comp.origin_x) / cell_w).ceil() as isize
                    + cell_step as isize)
                    .clamp(0, side as isize - 1) as usize;
                let sy0 = (((min_y - comp.origin_y) / cell_h).floor() as isize
                    - cell_step as isize)
                    .clamp(0, side as isize - 1) as usize;
                let sy1 = (((max_y - comp.origin_y) / cell_h).ceil() as isize
                    + cell_step as isize)
                    .clamp(0, side as isize - 1) as usize;

                let sx0_aligned = (sx0 / cell_step) * cell_step;
                let sy0_aligned = (sy0 / cell_step) * cell_step;

                let weights = &data[layer.data_offset..layer.data_offset + layer.data_len];
                let seed_base = layer
                    .seed_hash
                    .wrapping_xor((comp.base_gx as u32).wrapping_mul(73_856_093))
                    .wrapping_xor((comp.base_gy as u32).wrapping_mul(19_349_663));

                let mut sy = sy0_aligned;
                while sy <= sy1 {
                    let row_off = sy * side;
                    let mut sx = sx0_aligned;
                    while sx <= sx1 {
                        let w = weights[row_off + sx];
                        if w >= 14 {
                            let expected = (w as f32 / 255.0) * type_rate;
                            let h0 = hash32(
                                seed_base
                                    ^ ((sx as u32)
                                        .wrapping_mul(374_761_393)
                                        .wrapping_add((sy as u32).wrapping_mul(668_265_263))),
                            );
                            let mut count = expected.floor() as u32;
                            let frac = expected - count as f32;
                            if ((h0 & 0xFFFF) as f32 / 65535.0) < frac {
                                count += 1;
                            }

                            for k in 0..count {
                                if max_instances > 0 && local.len() >= max_instances {
                                    return local;
                                }
                                let h = hash32(h0 ^ (k + 1).wrapping_mul(0x9E37_79B9));
                                let h2 = hash32(h ^ 0x85EB_CA6B);

                                let pick = (h & 0xFFFF) as f32 / 65535.0;
                                let mut v = &ty.varieties[ty.varieties.len() - 1];
                                for cand in &ty.varieties {
                                    if pick <= cand.cum_weight {
                                        v = cand;
                                        break;
                                    }
                                }

                                let jx =
                                    ((h2 & 0xFF) as f32 / 255.0 - 0.5) * cell_step as f32 * 1.05;
                                let jy = (((h2 >> 8) & 0xFF) as f32 / 255.0 - 0.5)
                                    * cell_step as f32
                                    * 1.05;
                                let u = ((sx as f32 + 0.5 + jx) / side_f).clamp(0.0, 0.99999);
                                let vv = ((sy as f32 + 0.5 + jy) / side_f).clamp(0.0, 0.99999);

                                let wx = comp.origin_x + u * comp.world_w;
                                let wy = comp.origin_y + vv * comp.world_h;
                                if wx < min_x || wx > max_x || wy < min_y || wy > max_y {
                                    continue;
                                }

                                if scene.is_hole_at(wx, wy) {
                                    continue;
                                }
                                let (wz, tn) = scene.sample_height_and_normal_bilinear(wx, wy);
                                if wz < ocean_z + 24.0 {
                                    continue;
                                }
                                if tn[2] < 0.52 {
                                    continue;
                                }

                                let yaw = (((h2 >> 16) & 0xFF) as f32 / 255.0)
                                    * std::f32::consts::TAU;
                                let sc_base = v.min_scale
                                    + (((h2 >> 24) & 0xFF) as f32 / 255.0)
                                        * (v.max_scale - v.min_scale);
                                let is_stone = (v.flags & 1) != 0;
                                let is_small_grass = !is_stone && v.radius_cm < 105.0;
                                let sc_xy = if is_small_grass {
                                    sc_base * small_xy_boost
                                } else {
                                    sc_base
                                };
                                let sc_z = sc_base;

                                let up =
                                    normalize3([tn[0] * 0.70, tn[1] * 0.70, tn[2] * 0.70 + 0.30]);
                                let cy = yaw.cos();
                                let sy_ang = yaw.sin();
                                let ref_x = [cy, sy_ang, 0.0];
                                let d = ref_x[0] * up[0] + ref_x[1] * up[1] + ref_x[2] * up[2];
                                let rx = normalize3([
                                    ref_x[0] - up[0] * d,
                                    ref_x[1] - up[1] * d,
                                    ref_x[2] - up[2] * d,
                                ]);
                                let ry = cross3(up, rx);

                                let mut flags = FLAG_IS_GRASS;
                                if !is_stone {
                                    flags |= FLAG_IS_FOLIAGE | FLAG_CAST_SHADOW;
                                }

                                let wz_grounded = wz - 2.0;
                                local.push(InstanceRecordBin {
                                    mesh_id: v.mesh_id,
                                    override_offset: INVALID_ID,
                                    override_count: 0,
                                    flags,
                                    row0: [rx[0] * sc_xy, ry[0] * sc_xy, up[0] * sc_z, wx],
                                    row1: [rx[1] * sc_xy, ry[1] * sc_xy, up[1] * sc_z, wy],
                                    row2: [rx[2] * sc_xy, ry[2] * sc_xy, up[2] * sc_z, wz_grounded],
                                });
                            }
                        }
                        sx += cell_step;
                    }
                    sy += cell_step;
                }
                local
            })
            .collect();

        let total_len: usize = per_job.iter().map(|v| v.len()).sum();
        out.reserve(if max_instances > 0 {
            total_len.min(max_instances)
        } else {
            total_len
        });
        if max_instances > 0 && total_len > max_instances {
            // A preview budget must reach every landscape component. Taking
            // just the first records creates a hard line across large views.
            let mut start = 0;
            for chunk in per_job {
                let end = start + chunk.len();
                while out.len() < max_instances {
                    let index = out.len() * total_len / max_instances;
                    if index >= end {
                        break;
                    }
                    out.push(chunk[index - start]);
                }
                start = end;
            }
        } else {
            out.extend(per_job.into_iter().flatten());
        }
        out
    }
}

trait WrappingXor {
    fn wrapping_xor(self, rhs: Self) -> Self;
}
impl WrappingXor for u32 {
    #[inline]
    fn wrapping_xor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}

#[inline]
fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
