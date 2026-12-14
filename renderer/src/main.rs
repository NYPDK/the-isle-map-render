#![allow(dead_code)]

#[path = "../../shared/appearance.rs"]
mod appearance;
use appearance::{Appearance, LightingPreset, RenderStyle};

mod encode;
mod forecast;
mod gpu_cache;
mod grass_field;
mod lighting_preview;
mod renderer;
mod rt_pipeline;
mod rt_scene;
mod scene;
mod shaders;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use encode::{
    EncodeOptions, OutputFormat, blit_downsample_2x2_quadrant, downsample_rgb8_box, load_tile_rgb8,
    save_png_rgb8, save_rgb8,
};
use rayon::prelude::*;
use renderer::{
    InFlightTile, MapRenderer, PreparedTileCpu, RenderSettings, SUBTILE_DIM, prepare_tile_cpu,
    probe_gpu_devices,
};
use scene::Scene;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const EVENT_PREFIX: &str = "@@ISLE_EVENT@@ ";
static EVENT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn emit_event(enabled: bool, payload: serde_json::Value) {
    if !enabled {
        return;
    }
    let lock = EVENT_LOCK.get_or_init(|| Mutex::new(()));
    if let Ok(_g) = lock.lock() {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{EVENT_PREFIX}{payload}");
        let _ = out.flush();
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum BoundsMode {
    /// Full landscape square (Gateway: 12.192 x 12.192 km)
    Full,
    /// Tight island footprint + 400m coastal water margin (maximizes resolution on land!)
    Land,
}

#[derive(Parser, Debug)]
#[command(
    name = "isle-map-render",
    about = "Pure Rust GPU Map Reconstructor & Ultra-High-Res Top-Down Renderer for The Isle"
)]
struct Cli {
    /// Path to extracted scene directory (output of C# IsleMapExtractor)
    #[arg(long, default_value = "extracted/gateway")]
    scene: PathBuf,

    /// Output directory for rendered tiles & manifest
    #[arg(long, default_value = "output/gateway_11x11")]
    out: PathBuf,

    /// Number of tiles along each axis (11 => 11x11 = 121 8K tiles = 90,112 x 90,112 px; nearest square to 128!)
    #[arg(long, default_value_t = 11)]
    grid: u32,

    /// Resolution of each square tile in pixels (512, 1024, or multiple of 2048; default 2048 for pyramid)
    #[arg(long, default_value_t = 8192)]
    tile_size: u32,

    /// Output image format (jxl = best quality/size in pure Rust, avif, png)
    #[arg(long, value_enum, default_value_t = OutputFormat::Jxl)]
    format: OutputFormat,

    /// JXL perceptual distance (lower = higher quality; 1.0 = visually lossless, 1.4-1.8 = ultra compact < 3GB)
    #[arg(long, default_value_t = 1.0)]
    jxl_distance: f32,

    /// JXL encoder effort (1..=9; 5 is fast & strong compression)
    #[arg(long, default_value_t = 5)]
    jxl_effort: u8,

    /// AVIF quality (1..=100)
    #[arg(long, default_value_t = 82.0)]
    avif_quality: f32,

    /// AVIF speed (1..=10)
    #[arg(long, default_value_t = 8)]
    avif_speed: u8,

    /// World bounding region to cover
    #[arg(long, value_enum, default_value_t = BoundsMode::Full)]
    bounds: BoundsMode,

    /// Visual shading style
    #[arg(long, value_enum, default_value_t = RenderStyle::Realistic)]
    style: RenderStyle,

    /// Complete Studio style as JSON, including custom lighting and palette
    #[arg(long, value_parser = Appearance::parse)]
    look: Option<Appearance>,

    /// Lighting and atmosphere preset
    #[arg(long, value_enum, default_value_t = LightingPreset::Reference)]
    preset: LightingPreset,

    /// Sun azimuth angle in degrees (overrides preset; 0=East, 90=South, 180=West, 225=NW)
    #[arg(long)]
    sun_azimuth: Option<f32>,

    /// Sun elevation angle above horizon in degrees (overrides preset; default 47 deg)
    #[arg(long)]
    sun_elevation: Option<f32>,

    /// Global exposure multiplier (overrides preset; default 1.82)
    #[arg(long)]
    exposure: Option<f32>,

    /// Color saturation multiplier (overrides preset; default 1.06)
    #[arg(long)]
    saturation: Option<f32>,

    /// Disable hardware Vulkan ray-traced path tracing (fall back to legacy raster shadow maps)
    #[arg(long, default_value_t = false)]
    no_rt: bool,

    /// Hardware ray-traced area-sun shadow samples per pixel (4 = fast crisp, 8 = ultra smooth)
    #[arg(long, default_value_t = 8)]
    sun_samples: u32,

    /// Hardware path-traced hemisphere GI bounce samples per pixel (8 = fast, 12 = balanced, 16 = ultra)
    #[arg(long, default_value_t = 16)]
    gi_samples: u32,

    /// UE5 LandscapeGrassType density multiplier (1.0 = exact 100% in-game UE5 grass density!)
    #[arg(long, default_value_t = 1.0)]
    grass_density: f32,

    /// Solar disk angular half-radius in degrees (overrides preset; 0.55 = crisp daylight)
    #[arg(long)]
    sun_half_angle: Option<f32>,

    /// Preferred discrete GPU adapter ID or name substring ("auto" selects best discrete RT GPU)
    #[arg(long, default_value = "auto")]
    device: String,

    /// Probe available GPU adapters, emit JSONL device list, and exit
    #[arg(long, default_value_t = false)]
    list_devices: bool,

    /// Emit machine-readable @@ISLE_EVENT@@ JSON-lines progress events for live Studio UI streaming
    #[arg(long, default_value_t = false)]
    events_jsonl: bool,

    /// Skip automatic parent pyramid level build at the end of a --pyramid render
    #[arg(long, default_value_t = false)]
    skip_pyramid_build: bool,

    /// Stream small lighting samples for Studio over stdin and stdout
    #[arg(long, hide = true, conflicts_with_all = ["preview", "depth_map", "pyramid", "tiles", "build_pyramid", "list_devices"])]
    lighting_preview: bool,

    /// Render a single whole-map preview PNG at this dimension (e.g. 2048 or 4096) and exit
    #[arg(long)]
    preview: Option<u32>,

    /// Export a 16-bit visible surface depth PNG (2048, 4096, 8192, 16384 or 32768 pixels)
    #[arg(long, num_args = 0..=1, default_missing_value = "4096",
        value_parser = renderer::depth::parse_size,
        conflicts_with_all = ["preview", "pyramid", "build_pyramid", "tiles", "list_devices"])]
    depth_map: Option<u32>,

    /// Optional tile filter: "x,y" for one tile, or "x0,y0..x1,y1" inclusive subrange
    #[arg(long)]
    tiles: Option<String>,

    /// Skip procedural landscape grass instances (faster, slightly cleaner ground)
    #[arg(long, default_value_t = false)]
    no_grass: bool,

    /// Skip tiles that already exist on disk
    #[arg(long, default_value_t = false)]
    resume: bool,

    /// Render a multi-resolution slippy/quadtree pyramid (tiles/z{z}/{y:03}/{x:03}.ext) in 8x8 cache-optimal blocks
    #[arg(long, default_value_t = false)]
    pyramid: bool,

    /// Build or repair missing parent pyramid levels (z_{max-1}..z0) + overview.png from existing leaf tiles without GPU rendering
    #[arg(long, default_value_t = false)]
    build_pyramid: bool,

    /// Pace GPU submissions and limit CPU work to keep the desktop responsive.
    #[arg(long)]
    interactive: bool,

    /// Number of background CPU encoder threads (capped at two in interactive mode).
    #[arg(long, default_value_t = 10)]
    encode_threads: usize,
}

#[derive(Serialize, Deserialize)]
struct PyramidLevelJson {
    z: u32,
    grid: u32,
    scale: u32,
    cm_per_pixel: f32,
}

#[derive(Serialize, Deserialize)]
struct PyramidManifestJson {
    #[serde(default)]
    render_revision: u32,
    #[serde(default)]
    tile_settings: Option<appearance::TileSettings>,
    map_path: String,
    grid: u32,
    tile_size: u32,
    max_zoom: u32,
    total_width: u32,
    total_height: u32,
    total_pixels: u64,
    cm_per_pixel: f32,
    format: String,
    world_min: [f32; 2],
    world_max: [f32; 2],
    total_bytes: u64,
    levels: Vec<PyramidLevelJson>,
}

#[derive(Serialize)]
struct TileInfoJson {
    x: u32,
    y: u32,
    file: String,
    bytes: u64,
    world_min: [f32; 2],
    world_max: [f32; 2],
}

#[derive(Serialize)]
struct RenderManifestJson {
    map_path: String,
    grid: u32,
    tile_size: u32,
    total_pixels: u64,
    total_width: u32,
    total_height: u32,
    cm_per_pixel: f32,
    format: String,
    world_min: [f32; 2],
    world_max: [f32; 2],
    total_bytes: u64,
    tiles: Vec<TileInfoJson>,
}

// Major steps are preparation (1), rendering (2) and output (3).
fn emit_stage(enabled: bool, step: u8, name: &str, completed: u32, total: u32) {
    if enabled {
        emit_event(true, serde_json::json!({
            "event": "stage", "step": step, "name": name, "completed": completed, "total": total,
        }));
    }
}

fn render_settings(cli: &Cli) -> RenderSettings {
    let mut look = cli.look.unwrap_or_else(|| Appearance::new(cli.style, cli.preset));
    let light = &mut look.light;
    light.elevation = cli.sun_elevation.unwrap_or(light.elevation);
    light.azimuth = cli.sun_azimuth.unwrap_or(light.azimuth);
    light.exposure = cli.exposure.unwrap_or(light.exposure);
    light.saturation = cli.saturation.unwrap_or(light.saturation);
    light.softness = cli.sun_half_angle.unwrap_or(light.softness);
    let light = *light;
    RenderSettings {
        look,
        interactive: cli.interactive,
        tile_dim: if cli.lighting_preview { lighting_preview::SIDE } else { SUBTILE_DIM },
        sun_azimuth_deg: light.azimuth,
        sun_elevation_deg: light.elevation,
        exposure: light.exposure,
        saturation: light.saturation,
        style_mode: look.style.mode(),
        use_rt: !cli.no_rt && look.style.mode() == 0,
        sun_samples: cli.sun_samples,
        gi_samples: cli.gi_samples,
        grass_density: cli.grass_density,
        sun_half_angle_deg: light.softness,
        sun_color: light.radiance(),
        overcast_factor: light.clouds,
        device_filter: Some(cli.device.clone()),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t0 = Instant::now();

    // Fast GPU device probe mode for Isle Map Studio UI
    if cli.list_devices {
        let devices = probe_gpu_devices();
        let selected = devices
            .iter()
            .find(|d| d.recommended)
            .or_else(|| devices.iter().find(|d| d.is_discrete))
            .or_else(|| devices.first());
        let selected_id = selected.map(|d| d.id.as_str()).unwrap_or("auto");
        let device_name = selected
            .map(|d| format!("{} ({})", d.name, d.backend))
            .unwrap_or_else(|| "No discrete GPU".to_string());
        emit_event(
            true,
            serde_json::json!({
                "event": "devices",
                "selected": selected_id,
                "device_name": device_name,
                "devices": devices,
            }),
        );
        return Ok(());
    }

    if cli.lighting_preview {
        if let Err(e) = lighting_preview::run(cli) {
            println!("@@LIGHT_ERROR@@ {e:#}");
            return Err(e);
        }
        return Ok(());
    }
    std::fs::create_dir_all(&cli.out)?;

    let encode_opts = EncodeOptions {
        format: cli.format,
        jxl_distance: cli.jxl_distance,
        jxl_effort: cli.jxl_effort,
        avif_quality: cli.avif_quality,
        avif_speed: cli.avif_speed,
    };

    // Standalone pyramid builder/repair mode (no GPU / scene load required!)
    if cli.build_pyramid {
        let mf_path = cli.out.join("pyramid_manifest.json");
        let mut mf: PyramidManifestJson = serde_json::from_str(&std::fs::read_to_string(&mf_path)?)?;
        build_pyramid_levels_from_disk(&cli.out, &mf, encode_opts, false, false, cli.events_jsonl)?;
        mf.total_bytes = dir_total_bytes(&cli.out.join("tiles"));
        std::fs::write(&mf_path, serde_json::to_string_pretty(&mf)?)?;
        println!(
            "[Pyramid] Rebuilt missing parent levels & overview in {:.1}s | Total pyramid size: {:.3} GB",
            t0.elapsed().as_secs_f64(),
            mf.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        return Ok(());
    }

    emit_stage(cli.events_jsonl, 1, "Loading scene and textures", 0, 0);
    let scene = Scene::load(&cli.scene, !cli.no_grass)?;
    let (wx0, wy0, wx1, wy1) = compute_square_bounds(&scene, cli.bounds);
    println!(
        "[Bounds] ({:?}) X=[{:.0}..{:.0}], Y=[{:.0}..{:.0}] ({:.2} km square)",
        cli.bounds,
        wx0,
        wx1,
        wy0,
        wy1,
        (wx1 - wx0) / 100_000.0
    );

    let settings = render_settings(&cli);
    emit_stage(cli.events_jsonl, 1, "Preparing graphics", 0, 0);

    if let Some(dim) = cli.depth_map {
        let path = cli.out.join(format!("depth_{dim}.png"));
        renderer::depth::export(
            &scene, &settings, [wx0, wy0, wx1, wy1], dim, &path, cli.events_jsonl,
        )?;
        println!("[Depth] Wrote {} in {:.1}s", path.display(), t0.elapsed().as_secs_f64());
        return Ok(());
    }

    let mut renderer = MapRenderer::new(&scene, &settings)?;

    // Fast whole-map preview mode
    if let Some(prev_dim) = cli.preview {
        let dim = ((prev_dim + SUBTILE_DIM - 1) / SUBTILE_DIM) * SUBTILE_DIM;
        println!("[Preview] Rendering {dim}x{dim} whole-map preview...");
        let rgb = renderer.render_tile_rgb8(&scene, &settings, wx0, wy0, wx1, wy1, dim, cli.events_jsonl)?;
        let out_path = cli.out.join(format!("preview_{dim}.png"));
        emit_stage(cli.events_jsonl, 3, "Saving image", 0, 0);
        save_png_rgb8(&out_path, &rgb, dim, dim)?;
        let sz = std::fs::metadata(&out_path)?.len();
        println!(
            "[Preview] Wrote {} ({:.2} MB) in {:.1}s!",
            out_path.display(),
            sz as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    let (tx_min, ty_min, tx_max, ty_max) = parse_tile_range(cli.tiles.as_deref(), cli.grid)?;

    // Multi-resolution pyramid mode (8x8 cache-optimal blocks + parallel encoder pool + on-the-fly parent levels!)
    if cli.pyramid {
        return run_pyramid_render(
            &cli,
            &scene,
            &mut renderer,
            &settings,
            encode_opts,
            (wx0, wy0, wx1, wy1),
            (tx_min, ty_min, tx_max, ty_max),
            t0,
        );
    }

    let total_w = cli.grid * cli.tile_size;
    let total_h = cli.grid * cli.tile_size;
    let cm_per_px = (wx1 - wx0) / total_w as f32;
    let tile_world = (wx1 - wx0) / cli.grid as f32;
    let selected_count = (tx_max - tx_min + 1) * (ty_max - ty_min + 1);

    println!(
        "[Render] Grid {}x{} ({} tiles) @ {}x{} = {}x{} px ({:.2} gigapixels, {:.2} cm/px)",
        cli.grid,
        cli.grid,
        cli.grid * cli.grid,
        cli.tile_size,
        cli.tile_size,
        total_w,
        total_h,
        (total_w as f64 * total_h as f64) / 1e9,
        cm_per_px
    );
    println!(
        "[Render] Rendering {} tiles in format {:?} -> {}",
        selected_count,
        cli.format,
        cli.out.display()
    );

    let tiles_dir = cli.out.join("tiles");
    std::fs::create_dir_all(&tiles_dir)?;

    // Maintain a stitched overview image (e.g., 384 px per tile => 4224x4224 for 11x11!) when rendering full grid
    let build_overview = tx_min == 0 && ty_min == 0 && tx_max + 1 == cli.grid && ty_max + 1 == cli.grid;
    let ov_tile_px = (4096 / cli.grid).max(256) as usize;
    let ov_dim = ov_tile_px * cli.grid as usize;
    let mut overview_rgb = if build_overview {
        vec![0u8; ov_dim * ov_dim * 3]
    } else {
        Vec::new()
    };

    // Bounded background encoder pipeline (max 2 RGB8 tiles in flight => < 400 MB extra RAM)
    // overlaps CPU JXL/AVIF compression with GPU rendering of the next tile!
    struct EncodeJob {
        rendered_idx: u32,
        tx: u32,
        ty: u32,
        fname: String,
        fpath: PathBuf,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        render_secs: f64,
        rgb: Vec<u8>,
    }

    let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<EncodeJob>(2);
    let tile_size_copy = cli.tile_size;
    let grid_total = cli.grid * cli.grid;
    let enc_handle = std::thread::spawn(move || -> Result<(Vec<TileInfoJson>, u64)> {
        let mut records = Vec::new();
        let mut encoded_bytes = 0u64;
        let mut encoded_count = 0u32;
        while let Ok(job) = job_rx.recv() {
            let enc_t0 = Instant::now();
            let sz = save_rgb8(&job.fpath, &job.rgb, tile_size_copy, tile_size_copy, encode_opts)?;
            let enc_secs = enc_t0.elapsed().as_secs_f64();
            encoded_bytes += sz;
            encoded_count += 1;
            let avg_mb = (encoded_bytes as f64 / encoded_count as f64) / (1024.0 * 1024.0);
            let proj_gb = (avg_mb * grid_total as f64) / 1024.0;
            println!(
                "  [{:3}/{selected_count}] tile ({:02},{:02}) -> {:6.2} MB (gpu {:4.1}s, enc {:4.1}s) | encoded {:6.2} GB (proj {:4.2} GB)",
                job.rendered_idx,
                job.tx,
                job.ty,
                sz as f64 / (1024.0 * 1024.0),
                job.render_secs,
                enc_secs,
                encoded_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                proj_gb
            );
            records.push(TileInfoJson {
                x: job.tx,
                y: job.ty,
                file: format!("tiles/{}", job.fname),
                bytes: sz,
                world_min: [job.x0, job.y0],
                world_max: [job.x1, job.y1],
            });
        }
        Ok((records, encoded_bytes))
    });

    let mut skipped_records = Vec::new();
    let mut skipped_bytes = 0u64;
    let mut rendered_idx = 0u32;

    for ty in ty_min..=ty_max {
        let y0 = wy0 + ty as f32 * tile_world;
        let y1 = y0 + tile_world;
        for tx in tx_min..=tx_max {
            let x0 = wx0 + tx as f32 * tile_world;
            let x1 = x0 + tile_world;
            rendered_idx += 1;

            let fname = format!("tile_{tx:02}_{ty:02}.{}", cli.format.ext());
            let fpath = tiles_dir.join(&fname);

            if cli.resume && fpath.exists() {
                let sz = std::fs::metadata(&fpath)?.len();
                skipped_bytes += sz;
                skipped_records.push(TileInfoJson {
                    x: tx,
                    y: ty,
                    file: format!("tiles/{fname}"),
                    bytes: sz,
                    world_min: [x0, y0],
                    world_max: [x1, y1],
                });
                println!(
                    "  [{rendered_idx:3}/{selected_count}] tile ({tx:02},{ty:02}) skipped (--resume, {:.2} MB)",
                    sz as f64 / (1024.0 * 1024.0)
                );
                continue;
            }

            let tile_t0 = Instant::now();
            let rgb = renderer.render_tile_rgb8(&scene, &settings, x0, y0, x1, y1, cli.tile_size, false)?;
            let render_secs = tile_t0.elapsed().as_secs_f64();

            if build_overview {
                let thumb = downsample_rgb8_box(&rgb, cli.tile_size as usize, ov_tile_px);
                let ox0 = tx as usize * ov_tile_px;
                let oy0 = ty as usize * ov_tile_px;
                for r in 0..ov_tile_px {
                    let dst_off = ((oy0 + r) * ov_dim + ox0) * 3;
                    overview_rgb[dst_off..dst_off + ov_tile_px * 3]
                        .copy_from_slice(&thumb[r * ov_tile_px * 3..(r + 1) * ov_tile_px * 3]);
                }
            }

            job_tx
                .send(EncodeJob {
                    rendered_idx,
                    tx,
                    ty,
                    fname,
                    fpath,
                    x0,
                    y0,
                    x1,
                    y1,
                    render_secs,
                    rgb,
                })
                .map_err(|_| anyhow::anyhow!("Background encoder thread terminated unexpectedly"))?;
        }
    }

    drop(job_tx);
    let (mut encoded_records, encoded_bytes) = enc_handle
        .join()
        .map_err(|_| anyhow::anyhow!("Background encoder thread panicked"))??;
    let mut tile_records = skipped_records;
    tile_records.append(&mut encoded_records);
    tile_records.sort_by_key(|t| (t.y, t.x));
    let total_bytes = skipped_bytes + encoded_bytes;

    if build_overview && !overview_rgb.is_empty() {
        let ov_path = cli.out.join("overview.png");
        save_png_rgb8(&ov_path, &overview_rgb, ov_dim as u32, ov_dim as u32)?;
        println!("[Overview] Wrote {} ({ov_dim}x{ov_dim})", ov_path.display());
    }

    let manifest = RenderManifestJson {
        map_path: scene.manifest.map_path.clone(),
        grid: cli.grid,
        tile_size: cli.tile_size,
        total_pixels: total_w as u64 * total_h as u64,
        total_width: total_w,
        total_height: total_h,
        cm_per_pixel: cm_per_px,
        format: cli.format.ext().to_string(),
        world_min: [wx0, wy0],
        world_max: [wx1, wy1],
        total_bytes,
        tiles: tile_records,
    };
    let manifest_path = cli.out.join("render_manifest.json");
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;

    println!(
        "\n[Done] Rendered {rendered_idx} tiles in {:.1}s | Total size: {:.3} GB ({} bytes)",
        t0.elapsed().as_secs_f64(),
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_bytes
    );
    Ok(())
}

fn ceil_log2(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

fn level_grid(leaf_grid: u32, max_zoom: u32, z: u32) -> u32 {
    let scale = 1u32 << (max_zoom - z);
    (leaf_grid + scale - 1) / scale
}

fn pyramid_tile_path(out_dir: &Path, z: u32, tx: u32, ty: u32, ext: &str) -> PathBuf {
    out_dir
        .join("tiles")
        .join(format!("z{z}"))
        .join(format!("{ty:03}"))
        .join(format!("{tx:03}.{ext}"))
}

fn save_rgb8_atomic(path: &Path, rgb: &[u8], dim: u32, opts: EncodeOptions) -> Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tile");
    let tmp = path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));
    let sz = save_rgb8(&tmp, rgb, dim, dim, opts)?;
    std::fs::rename(&tmp, path)?;
    Ok(sz)
}

fn make_ocean_fill_tile(dim: usize) -> Vec<u8> {
    // Matches deep pelagic sapphire-navy so out-of-bounds right/bottom padding in z0..z6 blends cleanly
    let mut buf = vec![0u8; dim * dim * 3];
    for px in buf.chunks_exact_mut(3) {
        px[0] = 24;
        px[1] = 49;
        px[2] = 82;
    }
    buf
}

fn dir_total_bytes(dir: &Path) -> u64 {
    let mut sum = 0u64;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                sum += dir_total_bytes(&p);
            } else if let Ok(md) = e.metadata() {
                sum += md.len();
            }
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn run_pyramid_render(
    cli: &Cli,
    scene: &Scene,
    renderer: &mut MapRenderer,
    settings: &RenderSettings,
    encode_opts: EncodeOptions,
    bounds: (f32, f32, f32, f32),
    range: (u32, u32, u32, u32),
    t0: Instant,
) -> Result<()> {
    let (wx0, wy0, wx1, wy1) = bounds;
    let (tx_min, ty_min, tx_max, ty_max) = range;
    let grid = cli.grid;
    let tile_size = cli.tile_size;
    let dim = tile_size as usize;
    let max_zoom = ceil_log2(grid);
    let total_w = grid * tile_size;
    let total_h = grid * tile_size;
    let cm_per_px = (wx1 - wx0) / total_w as f32;
    let tile_world = (wx1 - wx0) / grid as f32;
    let selected_count = (tx_max - tx_min + 1) as u64 * (ty_max - ty_min + 1) as u64;
    let ext = cli.format.ext().to_string();

    let levels: Vec<PyramidLevelJson> = (0..=max_zoom)
        .map(|z| {
            let scale = 1u32 << (max_zoom - z);
            PyramidLevelJson {
                z,
                grid: level_grid(grid, max_zoom, z),
                scale,
                cm_per_pixel: cm_per_px * scale as f32,
            }
        })
        .collect();

    let mut manifest = PyramidManifestJson {
        render_revision: appearance::RENDER_REVISION,
        tile_settings: Some(appearance::TileSettings {
            look: settings.look,
            rays: renderer.rt.as_ref().map(|_| [settings.sun_samples, settings.gi_samples]),
            grass: (!cli.no_grass).then_some(settings.grass_density),
        }),
        map_path: scene.manifest.map_path.clone(),
        grid,
        tile_size,
        max_zoom,
        total_width: total_w,
        total_height: total_h,
        total_pixels: total_w as u64 * total_h as u64,
        cm_per_pixel: cm_per_px,
        format: ext.clone(),
        world_min: [wx0, wy0],
        world_max: [wx1, wy1],
        total_bytes: 0,
        levels,
    };

    let mf_path = cli.out.join("pyramid_manifest.json");
    let tiles_dir = cli.out.join("tiles");
    let partial_run = tx_min > 0 || ty_min > 0 || tx_max + 1 < grid || ty_max + 1 < grid;

    // Detect stale/incompatible pyramids when render settings change (grid, tile_size, format, or bounds)
    // so old zoom levels (e.g. a 75x75 z7 render) can NEVER poison a new 16x16 z4 render or --resume!
    let mut effective_resume = cli.resume;
    let existing_manifest: Option<PyramidManifestJson> = std::fs::read_to_string(&mf_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let layout_matches = existing_manifest.as_ref().is_some_and(|prev| {
        prev.grid == grid
            && prev.tile_size == tile_size
            && prev.max_zoom == max_zoom
            && prev.format.eq_ignore_ascii_case(&ext)
            && (prev.world_min[0] - wx0).abs() < 10.0
            && (prev.world_min[1] - wy0).abs() < 10.0
            && (prev.world_max[0] - wx1).abs() < 10.0
            && (prev.world_max[1] - wy1).abs() < 10.0
    });

    if tiles_dir.exists() && (partial_run || cli.resume) {
        let compatible = layout_matches && existing_manifest.as_ref().is_some_and(|prev| {
            prev.render_revision == manifest.render_revision
                && prev.map_path == manifest.map_path
                && prev.tile_settings == manifest.tile_settings
        });
        if !compatible {
            bail!("The existing tiles have different settings. Choose an empty output folder or render the full map with tile reuse off.");
        }
    }
    let must_wipe_stale = if tiles_dir.exists() {
        if let Some(prev) = &existing_manifest {
            if !layout_matches {
                println!(
                    "[Pyramid] Output layout changed (old {}x{}@{} z{} {} -> new {}x{}@{} z{} {}); clearing stale tiles/ and disabling --resume.",
                    prev.grid,
                    prev.grid,
                    prev.tile_size,
                    prev.max_zoom,
                    prev.format,
                    grid,
                    grid,
                    tile_size,
                    max_zoom,
                    ext
                );
                effective_resume = false;
                true
            } else {
                !partial_run && !cli.resume
            }
        } else {
            println!(
                "[Pyramid] Found existing tiles/ without valid pyramid_manifest.json; clearing stale tiles/."
            );
            effective_resume = false;
            true
        }
    } else {
        false
    };

    if must_wipe_stale {
        if tiles_dir.exists() {
            std::fs::remove_dir_all(&tiles_dir)
                .with_context(|| format!("Failed to clear stale {}", tiles_dir.display()))?;
        }
        let stale_ov = cli.out.join("overview.png");
        if stale_ov.exists() {
            let _ = std::fs::remove_file(&stale_ov);
        }
    }

    // A clean pyramid can keep the levels generated directly from rendered pixels.
    // Existing/partial maps still need to refresh potentially stale ancestors.
    let fresh = !tiles_dir.exists();
    // Write manifest upfront so the native Rust viewer can open live/partial pyramids immediately!
    std::fs::write(&mf_path, serde_json::to_string_pretty(&manifest)?)?;

    let events_on = cli.events_jsonl;
    emit_event(
        events_on,
        serde_json::json!({
            "event": "init",
            "grid": grid,
            "tile_size": tile_size,
            "max_zoom": max_zoom,
            "total_tiles": selected_count,
            "world_min": [wx0, wy0],
            "world_max": [wx1, wy1],
            "device_name": renderer.adapter_name,
            "format": ext,
            "block_size": 8,
            "use_rt": renderer.rt.is_some(),
        }),
    );

    println!(
        "[Pyramid] Grid {grid}x{grid} ({} leaf tiles) @ {tile_size}x{tile_size} = {total_w}x{total_h} px ({:.2} GP, {:.2} cm/px, z0..z{max_zoom})",
        grid as u64 * grid as u64,
        (total_w as f64 * total_h as f64) / 1e9,
        cm_per_px
    );
    let n_threads = if settings.interactive {
        cli.encode_threads.clamp(1, 2)
    } else {
        cli.encode_threads.max(1)
    };
    println!(
        "[Pyramid] Rendering {selected_count} leaf tiles in 8x8 cache-optimal blocks with {} encoder threads -> {}",
        n_threads,
        cli.out.display()
    );

    let mut forecast = forecast::Forecast::new();
    let mut work = HashMap::new();
    for ty in ty_min..=ty_max {
        for tx in tx_min..=tx_max {
            if effective_resume && pyramid_tile_path(&cli.out, max_zoom, tx, ty, &ext).exists() {
                continue;
            }
            let x = wx0 + tx as f32 * tile_world;
            let y = wy0 + ty as f32 * tile_world;
            let group = forecast::Forecast::group(scene.instance_density(x, y, x + tile_world, y + tile_world));
            work.insert((tx, ty), group);
            forecast.add(group);
        }
    }
    let forecast = Arc::new(Mutex::new(forecast));
    let work = Arc::new(work);

    // Parallel multi-threaded atomic encoder pool (bounded queue -> smooth zero-stall backpressure!)
    struct TileEventInfo {
        zoom: u32,
        tx: u32,
        ty: u32,
        rel_path: String,
        secs: f64,
    }
    struct PyrEncJob {
        path: PathBuf,
        rgb: Vec<u8>,
        event: Option<TileEventInfo>,
    }
    let capacity = if settings.interactive { n_threads } else { n_threads * 3 };
    let (tx_enc, rx_enc) = crossbeam_channel::bounded::<PyrEncJob>(capacity);
    let written_bytes = Arc::new(AtomicU64::new(0));
    let written_tiles = Arc::new(AtomicU64::new(0));

    let mut workers = Vec::with_capacity(n_threads);
    for _ in 0..n_threads {
        let rx = rx_enc.clone();
        let wb = Arc::clone(&written_bytes);
        let wt = Arc::clone(&written_tiles);
        let forecast = Arc::clone(&forecast);
        let work = Arc::clone(&work);
        workers.push(std::thread::spawn(move || -> Result<()> {
            while let Ok(job) = rx.recv() {
                let sz = save_rgb8_atomic(&job.path, &job.rgb, tile_size, encode_opts)?;
                wb.fetch_add(sz, Ordering::Relaxed);
                wt.fetch_add(1, Ordering::Relaxed);
                if let Some(ev) = job.event {
                    let mut forecast = forecast.lock().unwrap();
                    let eta = forecast.written(work[&(ev.tx, ev.ty)], ev.secs, Instant::now());
                    emit_event(
                        events_on,
                        serde_json::json!({
                            "event": "tile_done",
                            "zoom": ev.zoom,
                            "tx": ev.tx,
                            "ty": ev.ty,
                            "path": ev.rel_path,
                            "secs": (ev.secs * 1000.0).round() / 1000.0,
                            "bytes": sz,
                            "eta_s": eta,
                        }),
                    );
                }
            }
            Ok(())
        }));
    }
    drop(rx_enc);

    let bx_min = tx_min / 8;
    let bx_max = tx_max / 8;
    let by_min = ty_min / 8;
    let by_max = ty_max / 8;

    let mut done_leaf = 0u64;
    let mut rendered_leaf = 0u64;
    let mut skipped_leaf = 0u64;
    let mut last_log = Instant::now();
    let render_t0 = Instant::now();

    // High-throughput double-buffered async GPU + background CPU prep pipeline for 2048x2048 RT pyramids!
    if tile_size == SUBTILE_DIM && renderer.rt.is_some() && settings.style_mode == 0 {
        struct LeafTask {
            tx: u32,
            ty: u32,
            x0: f32,
            y0: f32,
            x1: f32,
            y1: f32,
            fpath: PathBuf,
        }

        // Build exact 8x8 -> 4x4 -> 2x2 Morton leaf schedule & pre-count expected valid children for z-1, z-2, z-3
        let mut tasks: Vec<LeafTask> = Vec::with_capacity(selected_count as usize);
        let mut need_m1: HashMap<(u32, u32), u8> = HashMap::new();
        let mut need_m2: HashMap<(u32, u32), u8> = HashMap::new();
        let mut need_m3: HashMap<(u32, u32), u8> = HashMap::new();

        for by in by_min..=by_max {
            for bx in bx_min..=bx_max {
                let in_m3 = max_zoom >= 3
                    && bx < level_grid(grid, max_zoom, max_zoom - 3)
                    && by < level_grid(grid, max_zoom, max_zoom - 3);
                let mut m3_ok = in_m3;
                let mut m3_cnt = 0u8;

                for q4y in 0..2u32 {
                    for q4x in 0..2u32 {
                        let g6x = bx * 2 + q4x;
                        let g6y = by * 2 + q4y;
                        let in_m2 = max_zoom >= 2
                            && g6x < level_grid(grid, max_zoom, max_zoom - 2)
                            && g6y < level_grid(grid, max_zoom, max_zoom - 2);
                        let mut m2_ok = in_m2;
                        let mut m2_cnt = 0u8;

                        for q2y in 0..2u32 {
                            for q2x in 0..2u32 {
                                let g7x = g6x * 2 + q2x;
                                let g7y = g6y * 2 + q2y;
                                let in_m1 = max_zoom >= 1
                                    && g7x < level_grid(grid, max_zoom, max_zoom - 1)
                                    && g7y < level_grid(grid, max_zoom, max_zoom - 1);
                                let mut m1_ok = in_m1;
                                let mut m1_cnt = 0u8;

                                for ly in 0..2u32 {
                                    for lx in 0..2u32 {
                                        let tx = g7x * 2 + lx;
                                        let ty = g7y * 2 + ly;
                                        if tx >= grid || ty >= grid {
                                            continue;
                                        }
                                        if tx < tx_min || tx > tx_max || ty < ty_min || ty > ty_max
                                        {
                                            m1_ok = false;
                                            continue;
                                        }
                                        let fpath =
                                            pyramid_tile_path(&cli.out, max_zoom, tx, ty, &ext);
                                        if !work.contains_key(&(tx, ty)) {
                                            skipped_leaf += 1;
                                            done_leaf += 1;
                                            m1_ok = false;
                                            emit_event(
                                                events_on,
                                                serde_json::json!({
                                                    "event": "tile_skipped",
                                                    "zoom": max_zoom,
                                                    "tx": tx,
                                                    "ty": ty,
                                                    "path": format!("tiles/z{max_zoom}/{ty:03}/{tx:03}.{ext}"),
                                                }),
                                            );
                                            continue;
                                        }
                                        let x0 = wx0 + tx as f32 * tile_world;
                                        let y0 = wy0 + ty as f32 * tile_world;
                                        tasks.push(LeafTask {
                                            tx,
                                            ty,
                                            x0,
                                            y0,
                                            x1: x0 + tile_world,
                                            y1: y0 + tile_world,
                                            fpath,
                                        });
                                        m1_cnt += 1;
                                    }
                                }
                                if m1_ok && m1_cnt > 0 {
                                    need_m1.insert((g7x, g7y), m1_cnt);
                                    m2_cnt += 1;
                                } else if in_m1 {
                                    m2_ok = false;
                                }
                            }
                        }
                        if m2_ok && m2_cnt > 0 {
                            need_m2.insert((g6x, g6y), m2_cnt);
                            m3_cnt += 1;
                        } else if in_m2 {
                            m3_ok = false;
                        }
                    }
                }
                if m3_ok && m3_cnt > 0 {
                    need_m3.insert((bx, by), m3_cnt);
                }
            }
        }

        let mut bufs_m1: HashMap<(u32, u32), (Vec<u8>, u8)> = HashMap::new();
        let mut bufs_m2: HashMap<(u32, u32), (Vec<u8>, u8)> = HashMap::new();
        let mut bufs_m3: HashMap<(u32, u32), (Vec<u8>, u8)> = HashMap::new();

        if settings.interactive {
            println!("[Pyramid] Desktop mode with paced ray tracing and limited CPU queues.");
        } else {
            println!("[Pyramid] Async double-buffered GPU pipeline enabled.");
        }

        let ls_step = renderer::landscape_step(cm_per_px);
        std::thread::scope(|scope| -> Result<()> {
            // Bound prepared geometry while sharing the machine with Studio.
            let capacity = if settings.interactive { 0 } else { 3 };
            let (tx_prep, rx_prep) =
                crossbeam_channel::bounded::<(LeafTask, PreparedTileCpu)>(capacity);
            scope.spawn(move || {
                for task in tasks {
                    let prep = prepare_tile_cpu(
                        scene, settings, task.x0, task.y0, task.x1, task.y1, ls_step,
                    );
                    if tx_prep.send((task, prep)).is_err() {
                        break;
                    }
                }
            });

            let mut emit_leaf =
                |task: LeafTask, rgb: Vec<u8>, secs: f64, renderer: &MapRenderer| -> Result<()> {
                    rendered_leaf += 1;
                    done_leaf += 1;

                    let p1_key = (task.tx / 2, task.ty / 2);
                    if let Some(&rem_init) = need_m1.get(&p1_key) {
                        let entry = bufs_m1
                            .entry(p1_key)
                            .or_insert_with(|| (make_ocean_fill_tile(dim), rem_init));
                        blit_downsample_2x2_quadrant(
                            &rgb,
                            &mut entry.0,
                            dim,
                            (task.tx & 1) as usize,
                            (task.ty & 1) as usize,
                        );
                        entry.1 -= 1;
                        if entry.1 == 0 {
                            let (p1_rgb, _) = bufs_m1.remove(&p1_key).unwrap();
                            let p2_key = (p1_key.0 / 2, p1_key.1 / 2);
                            if let Some(&r2_init) = need_m2.get(&p2_key) {
                                let e2 = bufs_m2
                                    .entry(p2_key)
                                    .or_insert_with(|| (make_ocean_fill_tile(dim), r2_init));
                                blit_downsample_2x2_quadrant(
                                    &p1_rgb,
                                    &mut e2.0,
                                    dim,
                                    (p1_key.0 & 1) as usize,
                                    (p1_key.1 & 1) as usize,
                                );
                                e2.1 -= 1;
                                if e2.1 == 0 {
                                    let (p2_rgb, _) = bufs_m2.remove(&p2_key).unwrap();
                                    let p3_key = (p2_key.0 / 2, p2_key.1 / 2);
                                    if let Some(&r3_init) = need_m3.get(&p3_key) {
                                        let e3 = bufs_m3.entry(p3_key).or_insert_with(|| {
                                            (make_ocean_fill_tile(dim), r3_init)
                                        });
                                        blit_downsample_2x2_quadrant(
                                            &p2_rgb,
                                            &mut e3.0,
                                            dim,
                                            (p2_key.0 & 1) as usize,
                                            (p2_key.1 & 1) as usize,
                                        );
                                        e3.1 -= 1;
                                        if e3.1 == 0 {
                                            let (p3_rgb, _) = bufs_m3.remove(&p3_key).unwrap();
                                            let p3_path = pyramid_tile_path(
                                                &cli.out,
                                                max_zoom - 3,
                                                p3_key.0,
                                                p3_key.1,
                                                &ext,
                                            );
                                            if !(effective_resume && p3_path.exists()) {
                                                tx_enc
                                                    .send(PyrEncJob {
                                                        path: p3_path,
                                                        rgb: p3_rgb,
                                                        event: None,
                                                    })
                                                    .map_err(|_| {
                                                        anyhow::anyhow!("Encoder pool terminated")
                                                    })?;
                                            }
                                        }
                                    }
                                    let p2_path = pyramid_tile_path(
                                        &cli.out,
                                        max_zoom - 2,
                                        p2_key.0,
                                        p2_key.1,
                                        &ext,
                                    );
                                    if !(effective_resume && p2_path.exists()) {
                                        tx_enc
                                            .send(PyrEncJob {
                                                path: p2_path,
                                                rgb: p2_rgb,
                                                event: None,
                                            })
                                            .map_err(|_| {
                                                anyhow::anyhow!("Encoder pool terminated")
                                            })?;
                                    }
                                }
                            }
                            let p1_path = pyramid_tile_path(
                                &cli.out,
                                max_zoom - 1,
                                p1_key.0,
                                p1_key.1,
                                &ext,
                            );
                            if !(effective_resume && p1_path.exists()) {
                                tx_enc
                                    .send(PyrEncJob {
                                        path: p1_path,
                                        rgb: p1_rgb,
                                        event: None,
                                    })
                                    .map_err(|_| anyhow::anyhow!("Encoder pool terminated"))?;
                            }
                        }
                    }

                    let rel_path =
                        format!("tiles/z{max_zoom}/{:03}/{:03}.{ext}", task.ty, task.tx);
                    tx_enc
                        .send(PyrEncJob {
                            path: task.fpath,
                            rgb,
                            event: Some(TileEventInfo {
                                zoom: max_zoom,
                                tx: task.tx,
                                ty: task.ty,
                                rel_path,
                                secs,
                            }),
                        })
                        .map_err(|_| anyhow::anyhow!("Encoder pool terminated"))?;

                    if done_leaf % 25 == 0
                        || done_leaf == selected_count
                        || last_log.elapsed().as_secs_f64() >= 5.0
                    {
                        last_log = Instant::now();
                        let elapsed = render_t0.elapsed().as_secs_f64().max(0.01);
                        let rate = rendered_leaf as f64 / elapsed;
                        let gb = written_bytes.load(Ordering::Relaxed) as f64
                            / (1024.0 * 1024.0 * 1024.0);
                        let wt = written_tiles.load(Ordering::Relaxed).max(1);
                        let proj_gb = (gb / wt as f64) * (selected_count as f64 * 1.33);
                        let (m_mb, t_mb) = renderer.cache.stats_mb();
                        println!(
                            "  [{done_leaf:5}/{selected_count}] {:5.1}% | {rate:5.2} tiles/s | written {gb:5.2} GB (proj ~{proj_gb:4.1} GB) | cache {m_mb}M/{t_mb}M",
                            (done_leaf as f64 / selected_count as f64) * 100.0
                        );
                    }
                    Ok(())
                };

            let mut in_flight: Option<(LeafTask, InFlightTile, Instant)> = None;
            let mut slot = 0usize;
            let mut active_block: Option<(u32, u32)> = None;

            while let Ok((task, prep)) = rx_prep.recv() {
                let blk = (task.tx / 8, task.ty / 8);
                if active_block != Some(blk) {
                    active_block = Some(blk);
                    let b_tx0 = (blk.0 * 8).max(tx_min);
                    let b_ty0 = (blk.1 * 8).max(ty_min);
                    let b_tx1 = ((blk.0 + 1) * 8 - 1).min(tx_max);
                    let b_ty1 = ((blk.1 + 1) * 8 - 1).min(ty_max);
                    emit_event(
                        events_on,
                        serde_json::json!({
                            "event": "block_loading",
                            "bx": blk.0,
                            "by": blk.1,
                            "tx0": b_tx0,
                            "ty0": b_ty0,
                            "tx1": b_tx1,
                            "ty1": b_ty1,
                        }),
                    );
                }

                // Overlap the previous readback with the next submission on the
                // same block. Drain before replacing acceleration structures.
                if in_flight.is_some()
                    && renderer.needs_block_flush(scene, settings, &prep)
                {
                    let (ptask, pif, pt0) = in_flight.take().unwrap();
                    let rgb = renderer.harvest_in_flight_rgb8(pif)?;
                    emit_leaf(ptask, rgb, pt0.elapsed().as_secs_f64(), renderer)?;
                }

                emit_event(
                    events_on,
                    serde_json::json!({
                        "event": "tile_start",
                        "zoom": max_zoom,
                        "tx": task.tx,
                        "ty": task.ty,
                    }),
                );

                // Keep at most two readback slots active on one paced GPU queue.
                let cur_t0 = Instant::now();
                let cur_if = renderer.submit_prepared_tile_rt(scene, settings, prep, slot)?;
                slot ^= 1;

                // While tile N executes on GPU, harvest PREVIOUS tile N-1 (waits ONLY for N-1's submission!)
                if let Some((ptask, pif, pt0)) = in_flight.take() {
                    let rgb = renderer.harvest_in_flight_rgb8(pif)?;
                    emit_leaf(ptask, rgb, cur_t0.duration_since(pt0).as_secs_f64(), renderer)?;
                }

                in_flight = Some((task, cur_if, cur_t0));
            }

            if let Some((ptask, pif, pt0)) = in_flight.take() {
                let rgb = renderer.harvest_in_flight_rgb8(pif)?;
                emit_leaf(ptask, rgb, pt0.elapsed().as_secs_f64(), renderer)?;
            }

            Ok(())
        })?;
    } else {
        // Fallback synchronous path for legacy raster mode or non-2048 tile sizes
        for by in by_min..=by_max {
            for bx in bx_min..=bx_max {
                emit_event(
                    events_on,
                    serde_json::json!({
                        "event": "block_loading",
                        "bx": bx,
                        "by": by,
                        "tx0": (bx * 8).max(tx_min),
                        "ty0": (by * 8).max(ty_min),
                        "tx1": ((bx + 1) * 8 - 1).min(tx_max),
                        "ty1": ((by + 1) * 8 - 1).min(ty_max),
                    }),
                );
                let mut z_m3_buf = if max_zoom >= 3 {
                    Some(make_ocean_fill_tile(dim))
                } else {
                    None
                };
                let mut z_m3_complete = max_zoom >= 3;

                for q4y in 0..2u32 {
                    for q4x in 0..2u32 {
                        let g6x = bx * 2 + q4x;
                        let g6y = by * 2 + q4y;
                        let in_z6 = max_zoom >= 2
                            && g6x < level_grid(grid, max_zoom, max_zoom - 2)
                            && g6y < level_grid(grid, max_zoom, max_zoom - 2);

                        let mut z_m2_buf = if in_z6 {
                            Some(make_ocean_fill_tile(dim))
                        } else {
                            None
                        };
                        let mut z_m2_complete = in_z6;

                        for q2y in 0..2u32 {
                            for q2x in 0..2u32 {
                                let g7x = g6x * 2 + q2x;
                                let g7y = g6y * 2 + q2y;
                                let in_z7 = max_zoom >= 1
                                    && g7x < level_grid(grid, max_zoom, max_zoom - 1)
                                    && g7y < level_grid(grid, max_zoom, max_zoom - 1);

                                let mut z_m1_buf = if in_z7 {
                                    Some(make_ocean_fill_tile(dim))
                                } else {
                                    None
                                };
                                let mut z_m1_complete = in_z7;

                                for ly in 0..2u32 {
                                    for lx in 0..2u32 {
                                        let tx = g7x * 2 + lx;
                                        let ty = g7y * 2 + ly;
                                        if tx >= grid || ty >= grid {
                                            continue;
                                        }
                                        if tx < tx_min || tx > tx_max || ty < ty_min || ty > ty_max
                                        {
                                            z_m1_complete = false;
                                            continue;
                                        }

                                        let fpath =
                                            pyramid_tile_path(&cli.out, max_zoom, tx, ty, &ext);
                                        if !work.contains_key(&(tx, ty)) {
                                            skipped_leaf += 1;
                                            done_leaf += 1;
                                            z_m1_complete = false;
                                            emit_event(
                                                events_on,
                                                serde_json::json!({
                                                    "event": "tile_skipped",
                                                    "zoom": max_zoom,
                                                    "tx": tx,
                                                    "ty": ty,
                                                    "path": format!("tiles/z{max_zoom}/{ty:03}/{tx:03}.{ext}"),
                                                }),
                                            );
                                            continue;
                                        }

                                        let x0 = wx0 + tx as f32 * tile_world;
                                        let x1 = x0 + tile_world;
                                        let y0 = wy0 + ty as f32 * tile_world;
                                        let y1 = y0 + tile_world;

                                        emit_event(
                                            events_on,
                                            serde_json::json!({
                                                "event": "tile_start",
                                                "zoom": max_zoom,
                                                "tx": tx,
                                                "ty": ty,
                                            }),
                                        );
                                        let tile_t0 = Instant::now();
                                        let rgb = renderer.render_tile_rgb8(
                                            scene, settings, x0, y0, x1, y1, tile_size, false,
                                        )?;
                                        let tile_secs = tile_t0.elapsed().as_secs_f64();
                                        rendered_leaf += 1;
                                        done_leaf += 1;

                                        if let Some(p1) = z_m1_buf.as_mut() {
                                            blit_downsample_2x2_quadrant(
                                                &rgb,
                                                p1,
                                                dim,
                                                lx as usize,
                                                ly as usize,
                                            );
                                        }

                                        tx_enc
                                            .send(PyrEncJob {
                                                path: fpath,
                                                rgb,
                                                event: Some(TileEventInfo {
                                                    zoom: max_zoom,
                                                    tx,
                                                    ty,
                                                    rel_path: format!(
                                                        "tiles/z{max_zoom}/{ty:03}/{tx:03}.{ext}"
                                                    ),
                                                    secs: tile_secs,
                                                }),
                                            })
                                            .map_err(|_| {
                                                anyhow::anyhow!("Encoder pool terminated")
                                            })?;

                                        if done_leaf % 25 == 0
                                            || done_leaf == selected_count
                                            || last_log.elapsed().as_secs_f64() >= 5.0
                                        {
                                            last_log = Instant::now();
                                            let elapsed =
                                                render_t0.elapsed().as_secs_f64().max(0.01);
                                            let rate = rendered_leaf as f64 / elapsed;
                                            let gb = written_bytes.load(Ordering::Relaxed) as f64
                                                / (1024.0 * 1024.0 * 1024.0);
                                            let wt = written_tiles.load(Ordering::Relaxed).max(1);
                                            let proj_gb = (gb / wt as f64)
                                                * (selected_count as f64 * 1.33);
                                            let (m_mb, t_mb) = renderer.cache.stats_mb();
                                            println!(
                                                "  [{done_leaf:5}/{selected_count}] {:5.1}% | {rate:5.2} tiles/s | written {gb:5.2} GB (proj ~{proj_gb:4.1} GB) | cache {m_mb}M/{t_mb}M",
                                                (done_leaf as f64 / selected_count as f64) * 100.0
                                            );
                                        }
                                    }
                                }

                                if z_m1_complete {
                                    if let Some(p1) = z_m1_buf {
                                        if let Some(p2) = z_m2_buf.as_mut() {
                                            blit_downsample_2x2_quadrant(
                                                &p1,
                                                p2,
                                                dim,
                                                q2x as usize,
                                                q2y as usize,
                                            );
                                        }
                                        let p1_path = pyramid_tile_path(
                                            &cli.out,
                                            max_zoom - 1,
                                            g7x,
                                            g7y,
                                            &ext,
                                        );
                                        if !(effective_resume && p1_path.exists()) {
                                            tx_enc
                                                .send(PyrEncJob {
                                                    path: p1_path,
                                                    rgb: p1,
                                                    event: None,
                                                })
                                                .map_err(|_| {
                                                    anyhow::anyhow!("Encoder pool terminated")
                                                })?;
                                        }
                                    }
                                } else {
                                    z_m2_complete = false;
                                }
                            }
                        }

                        if z_m2_complete {
                            if let Some(p2) = z_m2_buf {
                                if let Some(p3) = z_m3_buf.as_mut() {
                                    blit_downsample_2x2_quadrant(
                                        &p2,
                                        p3,
                                        dim,
                                        q4x as usize,
                                        q4y as usize,
                                    );
                                }
                                let p2_path =
                                    pyramid_tile_path(&cli.out, max_zoom - 2, g6x, g6y, &ext);
                                if !(effective_resume && p2_path.exists()) {
                                    tx_enc
                                        .send(PyrEncJob {
                                            path: p2_path,
                                            rgb: p2,
                                            event: None,
                                        })
                                        .map_err(|_| {
                                            anyhow::anyhow!("Encoder pool terminated")
                                        })?;
                                }
                            }
                        } else {
                            z_m3_complete = false;
                        }
                    }
                }

                if z_m3_complete
                    && max_zoom >= 3
                    && bx < level_grid(grid, max_zoom, max_zoom - 3)
                    && by < level_grid(grid, max_zoom, max_zoom - 3)
                {
                    if let Some(p3) = z_m3_buf {
                        let p3_path = pyramid_tile_path(&cli.out, max_zoom - 3, bx, by, &ext);
                        if !(effective_resume && p3_path.exists()) {
                            tx_enc
                                .send(PyrEncJob {
                                    path: p3_path,
                                    rgb: p3,
                                    event: None,
                                })
                                .map_err(|_| anyhow::anyhow!("Encoder pool terminated"))?;
                        }
                    }
                }
            }
        }
    }

    emit_stage(events_on, 3, "Finishing tile saves", 0, 0);
    drop(tx_enc);
    for w in workers {
        w.join()
            .map_err(|_| anyhow::anyhow!("Encoder worker thread panicked"))??;
    }

    if cli.skip_pyramid_build {
        println!(
            "[Pyramid] Leaf pass done ({rendered_leaf} rendered, {skipped_leaf} resumed) in {:.1}s (upper pyramid build skipped).",
            render_t0.elapsed().as_secs_f64()
        );
    } else {
        println!(
            "[Pyramid] Leaf pass done ({rendered_leaf} rendered, {skipped_leaf} resumed) in {:.1}s. Building remaining upper pyramid levels z0..z{}...",
            render_t0.elapsed().as_secs_f64(),
            max_zoom.saturating_sub(1)
        );
    }

    // Fresh jobs already encoded the first three levels in memory. Only fill gaps.
    // A resumed job can have stale parents left by interrupted saves.
    if !cli.skip_pyramid_build {
        let overwrite_upper = !fresh && rendered_leaf > 0;
        build_pyramid_levels_from_disk(&cli.out, &manifest, encode_opts, partial_run, overwrite_upper, events_on)?;
    }

    emit_stage(events_on, 3, "Saving map index", 0, 0);
    manifest.total_bytes = dir_total_bytes(&cli.out.join("tiles"));
    std::fs::write(&mf_path, serde_json::to_string_pretty(&manifest)?)?;

    emit_event(
        events_on,
        serde_json::json!({
            "event": "finished",
            "rendered": rendered_leaf,
            "completed": done_leaf, "total": selected_count,
            "skipped": skipped_leaf,
            "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            "total_bytes": manifest.total_bytes,
        }),
    );

    println!(
        "\n[Done] Pyramid render finished in {:.1}m | Total size: {:.3} GB ({} bytes) -> {}",
        t0.elapsed().as_secs_f64() / 60.0,
        manifest.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        manifest.total_bytes,
        cli.out.display()
    );
    Ok(())
}

fn build_pyramid_levels_from_disk(
    out_dir: &Path,
    manifest: &PyramidManifestJson,
    encode_opts: EncodeOptions,
    skip_empty_parents: bool,
    overwrite_upper: bool,
    events: bool,
) -> Result<()> {
    let dim = manifest.tile_size as usize;
    let ext = &manifest.format;
    let max_z = manifest.max_zoom;

    let total: u32 = (0..max_z).map(|z| level_grid(manifest.grid, max_z, z).pow(2)).sum();
    let mut checked = 0;
    emit_stage(events, 3, "Building zoom levels", 0, total);
    for z in (0..max_z).rev() {
        let g = level_grid(manifest.grid, max_z, z);
        let child_z = z + 1;
        let child_g = level_grid(manifest.grid, max_z, child_z);
        let mut todo: Vec<(u32, u32)> = Vec::new();
        for ty in 0..g {
            for tx in 0..g {
                let p = pyramid_tile_path(out_dir, z, tx, ty, ext);
                if overwrite_upper || !p.exists() {
                    todo.push((tx, ty));
                }
            }
        }
        checked += g * g - todo.len() as u32;
        if todo.is_empty() {
            continue;
        }
        let completed = std::sync::atomic::AtomicU32::new(checked);
        let built = AtomicU64::new(0);
        let level_t0 = Instant::now();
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
                    let cp = pyramid_tile_path(out_dir, child_z, cx, cy, ext);
                    if !cp.exists() {
                        continue;
                    }
                    any_child = true;
                    let (cw, ch, crgb) = load_tile_rgb8(&cp)?;
                    if cw as usize == dim && ch as usize == dim {
                        blit_downsample_2x2_quadrant(&crgb, &mut parent, dim, qx as usize, qy as usize);
                    }
                }
            }
            if !skip_empty_parents || any_child {
                let dst = pyramid_tile_path(out_dir, z, tx, ty, ext);
                save_rgb8_atomic(&dst, &parent, manifest.tile_size, encode_opts)?;
                built.fetch_add(1, Ordering::Relaxed);
            }
            let n = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if n % (total / 200).max(1) == 0 || n == total {
                emit_stage(events, 3, "Building zoom levels", n, total);
            }
            Ok(())
        })?;
        checked = completed.load(Ordering::Relaxed);
        let n_built = built.load(Ordering::Relaxed);
        if n_built > 0 {
            println!(
                "  [Pyramid] Built z{z} ({n_built} tiles, {g}x{g}) in {:.1}s",
                level_t0.elapsed().as_secs_f64()
            );
        }
    }

    emit_stage(events, 3, "Creating map overview", 0, 0);
    // Export crisp whole-island overview.png cropped cleanly to [0..grid] valid fraction from z1 (2400px!) or z0 fallback
    let full_span = (1u32 << max_z) as f64;
    let z1_00 = pyramid_tile_path(out_dir, 1, 0, 0, ext);
    if max_z >= 1 && z1_00.exists() {
        let g1 = level_grid(manifest.grid, max_z, 1).min(2);
        let canvas_dim = dim * 2;
        let mut canvas = make_ocean_fill_tile(canvas_dim);
        for ty in 0..g1 {
            for tx in 0..g1 {
                let p = pyramid_tile_path(out_dir, 1, tx, ty, ext);
                if p.exists() {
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
        let ov_path = out_dir.join("overview.png");
        if valid_px > 2400 {
            let ds = downsample_rgb8_box(&cropped, valid_px, 2048);
            save_png_rgb8(&ov_path, &ds, 2048, 2048)?;
            println!("[Pyramid] Wrote {} (2048x2048)", ov_path.display());
        } else {
            save_png_rgb8(&ov_path, &cropped, valid_px as u32, valid_px as u32)?;
            println!("[Pyramid] Wrote {} ({valid_px}x{valid_px})", ov_path.display());
        }
    } else {
        let z0_path = pyramid_tile_path(out_dir, 0, 0, 0, ext);
        if z0_path.exists() {
            let (_, _, z0_rgb) = load_tile_rgb8(&z0_path)?;
            let valid_px = ((manifest.grid as f64 / full_span) * dim as f64)
                .round()
                .clamp(1.0, dim as f64) as usize;
            let mut cropped = vec![0u8; valid_px * valid_px * 3];
            for r in 0..valid_px {
                cropped[r * valid_px * 3..(r + 1) * valid_px * 3]
                    .copy_from_slice(&z0_rgb[r * dim * 3..r * dim * 3 + valid_px * 3]);
            }
            let ov_path = out_dir.join("overview.png");
            save_png_rgb8(&ov_path, &cropped, valid_px as u32, valid_px as u32)?;
            println!("[Pyramid] Wrote {} ({valid_px}x{valid_px})", ov_path.display());
        }
    }

    Ok(())
}

fn compute_square_bounds(scene: &Scene, mode: BoundsMode) -> (f32, f32, f32, f32) {
    match mode {
        BoundsMode::Full => {
            let x0 = scene.manifest.world_min[0];
            let y0 = scene.manifest.world_min[1];
            let span = (scene.manifest.world_max[0] - x0).max(scene.manifest.world_max[1] - y0);
            (x0, y0, x0 + span, y0 + span)
        }
        BoundsMode::Land => {
            let pad = 40_000.0; // 400m coastal ocean buffer around island
            let lx0 = scene.manifest.land_min[0] - pad;
            let ly0 = scene.manifest.land_min[1] - pad;
            let lx1 = scene.manifest.land_max[0] + pad;
            let ly1 = scene.manifest.land_max[1] + pad;
            let cx = 0.5 * (lx0 + lx1);
            let cy = 0.5 * (ly0 + ly1);
            let half = 0.5 * (lx1 - lx0).max(ly1 - ly0);
            (cx - half, cy - half, cx + half, cy + half)
        }
    }
}

fn parse_tile_range(spec: Option<&str>, grid: u32) -> Result<(u32, u32, u32, u32)> {
    let Some(s) = spec else {
        return Ok((0, 0, grid - 1, grid - 1));
    };
    let parse_pair = |p: &str| -> Result<(u32, u32)> {
        let mut parts = p.split(',');
        let x: u32 = parts.next().unwrap_or("").trim().parse()?;
        let y: u32 = parts.next().unwrap_or("").trim().parse()?;
        if x >= grid || y >= grid {
            bail!("Tile ({x},{y}) out of range for grid {grid}x{grid}");
        }
        Ok((x, y))
    };
    if let Some((a, b)) = s.split_once("..") {
        let (x0, y0) = parse_pair(a)?;
        let (x1, y1) = parse_pair(b)?;
        Ok((x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)))
    } else {
        let (x, y) = parse_pair(s)?;
        Ok((x, y, x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_style_and_preset_reach_export_settings() {
        let mut look = Appearance::new(RenderStyle::Poster, LightingPreset::Moonlight);
        look.light.mist = 0.36;
        look.light.power = 0.44;
        let json = serde_json::to_string(&look).unwrap();
        let cli = Cli::try_parse_from(["render", "--look", &json]).unwrap();
        let export = render_settings(&cli);
        assert_eq!(export.look, look);
        assert_eq!(export.sun_color, look.light.radiance());
        assert!(export.use_rt);
        let cli = Cli::try_parse_from(["render", "--style", "cyanotype", "--preset", "blue_hour"]).unwrap();
        assert_eq!(render_settings(&cli).look, Appearance::new(RenderStyle::Cyanotype, LightingPreset::BlueHour));
        assert!(Cli::try_parse_from(["render", "--look", "{}"]).is_err());
    }

    #[test]
    fn wgsl_shader_parses_and_validates() {
        let shaders = [
            ("map.wgsl", shaders::MAP),
            ("rt_pathtrace.wgsl", shaders::RT_PATHTRACE),
            ("rt_denoise.wgsl", shaders::RT_DENOISE),
            ("rt_composite.wgsl", shaders::RT_COMPOSITE),
            ("rt_water.wgsl", shaders::RT_WATER),
        ];
        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed in {name}:\n{}", e.emit_to_string(src)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed in {name}:\n{e:#}"));
        }
    }

    #[test]
    fn pure_rust_encoders_work() {
        let w = 64u32;
        let h = 64u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 3) as usize;
                rgb[o] = (x * 4) as u8;
                rgb[o + 1] = (y * 4) as u8;
                rgb[o + 2] = 128;
            }
        }
        let jxl = jxl_encoder::LossyConfig::new(1.5)
            .with_effort(5)
            .encode(&rgb, w, h, jxl_encoder::PixelLayout::Rgb8)
            .expect("JXL encode failed");
        assert!(jxl.len() > 20);

        // Verify pure-Rust jxl-oxide round-trip decode & 2x2 pyramid downsampler
        let tmp_jxl = std::env::temp_dir().join("isle_test_roundtrip.jxl");
        std::fs::write(&tmp_jxl, &jxl).unwrap();
        let (dw, dh, dec) = load_tile_rgb8(&tmp_jxl).expect("jxl-oxide decode failed");
        let _ = std::fs::remove_file(&tmp_jxl);
        assert_eq!((dw, dh), (w, h));
        assert_eq!(dec.len(), (w * h * 3) as usize);

        let mut parent = vec![0u8; (w * h * 3) as usize];
        blit_downsample_2x2_quadrant(&dec, &mut parent, w as usize, 1, 1);
        assert!(parent[((h as usize - 1) * w as usize + (w as usize - 1)) * 3 + 2] > 100);

        let pixels: &[rgb::RGB8] = bytemuck::cast_slice(&rgb);
        let avif = ravif::Encoder::new()
            .with_quality(80.0)
            .with_speed(8)
            .encode_rgb(ravif::Img::new(pixels, w as usize, h as usize))
            .expect("AVIF encode failed");
        assert!(avif.avif_file.len() > 20);
    }

    #[test]
    fn scene_loads_and_queries_extracted_gateway() {
        let scene_dir = std::path::Path::new("../extracted/gateway");
        if !scene_dir.join("manifest.json").exists() {
            return;
        }
        let scene = Scene::load(scene_dir, true).expect("Scene::load failed");
        assert!(scene.manifest.instance_count > 1_000_000);
        let center_opaque = scene.query_instances(-50_000.0, -50_000.0, 50_000.0, 50_000.0, false);
        assert!(!center_opaque.is_empty(), "Expected opaque/foliage instances near island center");
        let patch = scene
            .build_landscape_patch(-50_000.0, -50_000.0, 50_000.0, 50_000.0, 1)
            .expect("Expected landscape patch");
        assert!(patch.vertices.len() > 10_000);
        assert!(patch.indices.len() > 30_000);
    }
}

