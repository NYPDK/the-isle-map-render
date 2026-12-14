use crate::encode::{
    EncodeOptions, OutputFormat, blit_downsample_2x2_quadrant, load_tile_rgb8,
    make_ocean_fill_tile, save_png_rgb8, save_rgb8_atomic, transcode_png_to_jxl,
};
use crate::map_source::{PyramidLevelMeta, PyramidManifest};
use anyhow::{Context, Result};
use crossbeam_channel::Sender;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct PyramidProgress {
    pub stage: String,
    pub current_zoom: u32,
    pub completed: u64,
    pub total: u64,
    pub done: bool,
    pub error: Option<String>,
    pub output_dir: PathBuf,
    pub overview_path: Option<PathBuf>,
    pub total_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct PyramidBuildConfig {
    pub out_dir: PathBuf,
    pub encode_opts: EncodeOptions,
    /// When true, converts any leaf PNG tiles to JXL when format == Jxl and cleans up source PNGs
    pub transcode_leaves: bool,
    /// Rebuild upper pyramid levels even if tiles already exist (ensures freshly updated regions propagate)
    pub overwrite_upper: bool,
    /// Skip generating parent tiles whose 4 children are all missing
    pub skip_empty_parents: bool,
    /// Fallback metadata if pyramid_manifest.json does not exist yet
    pub fallback_grid: u32,
    pub fallback_tile_size: u32,
    pub fallback_world_min: [f32; 2],
    pub fallback_world_max: [f32; 2],
    pub fallback_map_path: String,
}

pub fn max_zoom_for_grid(grid: u32) -> u32 {
    if grid <= 1 {
        0
    } else {
        (grid as f64).log2().ceil() as u32
    }
}

pub fn level_grid(grid: u32, max_zoom: u32, z: u32) -> u32 {
    let shift = max_zoom.saturating_sub(z);
    let scale = 1u32 << shift;
    (grid + scale - 1) / scale
}

pub fn pyramid_tile_path(out_dir: &Path, z: u32, tx: u32, ty: u32, ext: &str) -> PathBuf {
    out_dir
        .join("tiles")
        .join(format!("z{z}"))
        .join(format!("{ty:03}"))
        .join(format!("{tx:03}.{ext}"))
}

pub fn build_levels_meta(
    grid: u32,
    max_zoom: u32,
    cm_per_pixel: f32,
) -> Vec<PyramidLevelMeta> {
    (0..=max_zoom)
        .map(|z| {
            let scale = 1u32 << (max_zoom - z);
            PyramidLevelMeta {
                z,
                grid: level_grid(grid, max_zoom, z),
                scale,
                cm_per_pixel: cm_per_pixel * scale as f32,
            }
        })
        .collect()
}

pub fn build_manifest(
    map_path: String,
    grid: u32,
    tile_size: u32,
    format: &str,
    world_min: [f32; 2],
    world_max: [f32; 2],
) -> PyramidManifest {
    let max_zoom = max_zoom_for_grid(grid);
    let total_width = grid * tile_size;
    let total_height = grid * tile_size;
    let total_pixels = (total_width as u64) * (total_height as u64);
    let span_cm = (world_max[0] - world_min[0]).abs().max(1.0);
    let cm_per_pixel = span_cm / total_width.max(1) as f32;
    let levels = build_levels_meta(grid, max_zoom, cm_per_pixel);
    PyramidManifest {
        render_revision: 0,
        tile_settings: None,
        map_path,
        grid,
        tile_size,
        max_zoom,
        total_width,
        total_height,
        total_pixels,
        cm_per_pixel,
        format: format.to_string(),
        world_min,
        world_max,
        total_bytes: 0,
        levels,
    }
}

fn dir_total_bytes(root: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total += dir_total_bytes(&p);
        } else if let Ok(m) = entry.metadata() {
            total += m.len();
        }
    }
    total
}

/// Finds an existing tile at `(z, tx, ty)` checking the primary format first, then fallback png/jxl.
fn find_existing_tile(out_dir: &Path, z: u32, tx: u32, ty: u32, primary_ext: &str) -> Option<PathBuf> {
    let p1 = pyramid_tile_path(out_dir, z, tx, ty, primary_ext);
    if p1.is_file() {
        return Some(p1);
    }
    let alt = if primary_ext.eq_ignore_ascii_case("jxl") {
        "png"
    } else {
        "jxl"
    };
    let p2 = pyramid_tile_path(out_dir, z, tx, ty, alt);
    if p2.is_file() {
        return Some(p2);
    }
    None
}

/// Builds multi-resolution pyramid levels `z{max_zoom - 1}..z0`, whole-island `overview.png`,
/// and updates `pyramid_manifest.json` cleanly using parallel Rayon workers.
pub fn build_pyramid_and_overview(
    cfg: &PyramidBuildConfig,
    progress_tx: Option<&Sender<PyramidProgress>>,
) -> Result<PyramidManifest> {
    let t0 = Instant::now();
    let mf_path = cfg.out_dir.join("pyramid_manifest.json");
    let mut manifest = if mf_path.is_file() {
        let raw = std::fs::read_to_string(&mf_path)
            .with_context(|| format!("Failed to read {}", mf_path.display()))?;
        let mut mf: PyramidManifest = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", mf_path.display()))?;
        mf.format = cfg.encode_opts.format.ext().to_string();
        if mf.levels.is_empty() {
            mf.levels = build_levels_meta(mf.grid, mf.max_zoom, mf.cm_per_pixel);
        }
        mf
    } else {
        build_manifest(
            cfg.fallback_map_path.clone(),
            cfg.fallback_grid.max(1),
            cfg.fallback_tile_size.max(64),
            cfg.encode_opts.format.ext(),
            cfg.fallback_world_min,
            cfg.fallback_world_max,
        )
    };

    let ext = cfg.encode_opts.format.ext();
    let max_z = manifest.max_zoom;
    let dim = manifest.tile_size as usize;

    let emit = |stage: String, z: u32, completed: u64, total: u64| {
        if let Some(tx) = progress_tx {
            let _ = tx.send(PyramidProgress {
                stage,
                current_zoom: z,
                completed,
                total,
                done: false,
                error: None,
                output_dir: cfg.out_dir.clone(),
                overview_path: None,
                total_bytes: 0,
            });
        }
    };

    // Optional step 1: transcode any remaining PNG leaf tiles to JXL when JXL output is selected
    if cfg.encode_opts.format == OutputFormat::Jxl && cfg.transcode_leaves {
        let mut png_leaves: Vec<PathBuf> = Vec::new();
        for ty in 0..manifest.grid {
            for tx in 0..manifest.grid {
                let png_p = pyramid_tile_path(&cfg.out_dir, max_z, tx, ty, "png");
                let jxl_p = pyramid_tile_path(&cfg.out_dir, max_z, tx, ty, "jxl");
                if png_p.is_file() && !jxl_p.is_file() {
                    png_leaves.push(png_p);
                }
            }
        }
        if !png_leaves.is_empty() {
            let total = png_leaves.len() as u64;
            let done_ctr = AtomicU64::new(0);
            emit(format!("Transcoding {total} leaf tiles to JXL..."), max_z, 0, total);
            png_leaves.par_iter().try_for_each(|png_p| -> Result<()> {
                transcode_png_to_jxl(png_p, cfg.encode_opts, true)?;
                let c = done_ctr.fetch_add(1, Ordering::Relaxed) + 1;
                if c % 4 == 0 || c == total {
                    emit(format!("Transcoding leaves to JXL ({c}/{total})"), max_z, c, total);
                }
                Ok(())
            })?;
        }
    }

    // Step 2: Build upper mip levels z{max_zoom - 1} down to z0 in parallel
    for z in (0..max_z).rev() {
        let g = level_grid(manifest.grid, max_z, z);
        let child_z = z + 1;
        let child_g = level_grid(manifest.grid, max_z, child_z);

        let mut todo: Vec<(u32, u32)> = Vec::new();
        for ty in 0..g {
            for tx in 0..g {
                let dst = pyramid_tile_path(&cfg.out_dir, z, tx, ty, ext);
                if cfg.overwrite_upper || !dst.is_file() {
                    todo.push((tx, ty));
                }
            }
        }
        if todo.is_empty() {
            continue;
        }
        let total_level = todo.len() as u64;
        let built = AtomicU64::new(0);
        emit(format!("Building pyramid z{z} ({g}x{g})..."), z, 0, total_level);

        todo.par_iter().try_for_each(|&(tx, ty)| -> Result<()> {
            let mut any_child = false;
            let mut parent = make_ocean_fill_tile(dim);
            for qy in 0..2u32 {
                for qx in 0..2u32 {
                    let cx = tx * 2 + qx;
                    let cy = ty * 2 + qy;
                    if cx >= child_g || cy >= child_g {
                        continue;
                    }
                    let Some(cp) = find_existing_tile(&cfg.out_dir, child_z, cx, cy, ext) else {
                        continue;
                    };
                    any_child = true;
                    let (cw, ch, crgb) = load_tile_rgb8(&cp)?;
                    if cw as usize == dim && ch as usize == dim {
                        blit_downsample_2x2_quadrant(
                            &crgb,
                            &mut parent,
                            dim,
                            qx as usize,
                            qy as usize,
                        );
                    }
                }
            }
            if cfg.skip_empty_parents && !any_child {
                return Ok(());
            }
            let dst = pyramid_tile_path(&cfg.out_dir, z, tx, ty, ext);
            save_rgb8_atomic(&dst, &parent, manifest.tile_size, manifest.tile_size, cfg.encode_opts)?;
            let c = built.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 4 == 0 || c == total_level {
                emit(format!("Building z{z} ({c}/{total_level})"), z, c, total_level);
            }
            Ok(())
        })?;
    }

    // Step 3: Export crisp whole-island overview.png cropped cleanly to [0..grid] valid fraction
    emit("Generating overview.png...".into(), 0, 0, 1);
    let full_span = (1u32 << max_z) as f64;
    let ov_path = cfg.out_dir.join("overview.png");
    let mut wrote_overview = None;

    if max_z >= 1 && find_existing_tile(&cfg.out_dir, 1, 0, 0, ext).is_some() {
        let g1 = level_grid(manifest.grid, max_z, 1).min(2);
        let canvas_dim = dim * 2;
        let mut canvas = make_ocean_fill_tile(canvas_dim);
        for ty in 0..g1 {
            for tx in 0..g1 {
                if let Some(p) = find_existing_tile(&cfg.out_dir, 1, tx, ty, ext) {
                    if let Ok((w, h, rgb)) = load_tile_rgb8(&p) {
                        if w as usize == dim && h as usize == dim {
                            let ox = tx as usize * dim;
                            let oy = ty as usize * dim;
                            for r in 0..dim {
                                let dst_off = ((oy + r) * canvas_dim + ox) * 3;
                                canvas[dst_off..dst_off + dim * 3]
                                    .copy_from_slice(&rgb[r * dim * 3..(r + 1) * dim * 3]);
                            }
                        }
                    }
                }
            }
        }
        let valid_px = ((manifest.grid as f64 / full_span) * canvas_dim as f64)
            .round()
            .clamp(1.0, canvas_dim as f64) as usize;
        let mut cropped = vec![0u8; valid_px * valid_px * 3];
        for r in 0..valid_px {
            cropped[r * valid_px * 3..(r + 1) * valid_px * 3]
                .copy_from_slice(&canvas[r * canvas_dim * 3..r * canvas_dim * 3 + valid_px * 3]);
        }
        save_png_rgb8(&ov_path, &cropped, valid_px as u32, valid_px as u32)?;
        wrote_overview = Some(ov_path.clone());
    } else if let Some(z0_path) = find_existing_tile(&cfg.out_dir, 0, 0, 0, ext) {
        let (zw, zh, z0_rgb) = load_tile_rgb8(&z0_path)?;
        if zw as usize == dim && zh as usize == dim {
            let valid_px = ((manifest.grid as f64 / full_span) * dim as f64)
                .round()
                .clamp(1.0, dim as f64) as usize;
            let mut cropped = vec![0u8; valid_px * valid_px * 3];
            for r in 0..valid_px {
                cropped[r * valid_px * 3..(r + 1) * valid_px * 3]
                    .copy_from_slice(&z0_rgb[r * dim * 3..r * dim * 3 + valid_px * 3]);
            }
            save_png_rgb8(&ov_path, &cropped, valid_px as u32, valid_px as u32)?;
            wrote_overview = Some(ov_path.clone());
        }
    }

    manifest.total_bytes = dir_total_bytes(&cfg.out_dir.join("tiles"));
    manifest.format = ext.to_string();
    manifest.levels = build_levels_meta(manifest.grid, manifest.max_zoom, manifest.cm_per_pixel);
    std::fs::write(&mf_path, serde_json::to_string_pretty(&manifest)?)
        .with_context(|| format!("Failed to write {}", mf_path.display()))?;

    let elapsed = t0.elapsed().as_secs_f64();
    if let Some(tx) = progress_tx {
        let _ = tx.send(PyramidProgress {
            stage: format!("Pyramid ready in {elapsed:.1}s ({} levels)", max_z + 1),
            current_zoom: 0,
            completed: 1,
            total: 1,
            done: true,
            error: None,
            output_dir: cfg.out_dir.clone(),
            overview_path: wrote_overview,
            total_bytes: manifest.total_bytes,
        });
    }

    Ok(manifest)
}
