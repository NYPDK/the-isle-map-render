#![allow(dead_code)]

#[path = "../../shared/appearance.rs"]
pub mod appearance;
pub mod discovery;
pub mod encode;
pub mod file_browser;
mod lighting_preview;
pub mod live_spectacle;
pub mod map_source;
pub mod nav_overlay;
mod portable;
mod progress;
pub mod pyramid_builder;
pub mod render_runner;
pub mod studio_ui;
mod styles;
pub mod tile_cache;
pub mod tools_runner;

mod app;
mod canvas;
mod smoke;
#[cfg(test)]
mod tests;

pub use canvas::Camera;
pub use smoke::render_smoke_screenshots;

use anyhow::{Context, Result};
use app::StudioApp;
use clap::Parser;
use discovery::{DiscoveredTools, scan_map_sources, scan_navmesh_files};
use map_source::MapSource;
use nav_overlay::NavOverlayState;
use std::path::PathBuf;
use studio_ui::StudioTab;
use winit::event_loop::{ControlFlow, EventLoop};

#[derive(Parser, Debug)]
#[command(
    name = "isle-map-studio",
    version,
    about = "The Isle Map Studio: Native GPU Tile Viewer, Live Vulkan RT Renderer, Extractor, and NavMesh Studio"
)]
pub struct Cli {
    /// Check the bundled executables and runtime without launching a render
    #[arg(long)]
    pub check_package: bool,
    /// Path to pyramid directory, flat tile directory, or PNG/JXL map image (auto-detects if omitted)
    pub path: Option<PathBuf>,

    /// GPU tile cache budget in megabytes (default: 2048 MB)
    #[arg(long, default_value_t = 2048)]
    pub cache_mb: u64,

    /// Background JXL/PNG decode worker threads
    #[arg(long, default_value_t = 2)]
    pub decode_threads: usize,

    /// Optional path to navmesh.bin (auto-detected if omitted)
    #[arg(long)]
    pub navmesh: Option<PathBuf>,

    /// Start with a specific Studio workspace tab (map, render, extract, navmesh)
    #[arg(long)]
    pub tab: Option<String>,

    /// Render deterministic offscreen GPU smoke screenshots of Studio UI + Live Tile Spectacle into this directory and exit
    #[arg(long)]
    pub smoke_screenshot: Option<PathBuf>,
}

pub fn parse_tile_range_str(spec: &str, grid: u32) -> Option<(u32, u32, u32, u32)> {
    let s = spec.trim();
    if s.is_empty() || grid == 0 {
        return None;
    }
    let parse_pair = |p: &str| -> Option<(u32, u32)> {
        let mut parts = p.split(',');
        let x: u32 = parts.next()?.trim().parse().ok()?;
        let y: u32 = parts.next()?.trim().parse().ok()?;
        if x >= grid || y >= grid || parts.next().is_some() {
            return None;
        }
        Some((x, y))
    };
    if let Some((a, b)) = s.split_once("..") {
        let (x0, y0) = parse_pair(a)?;
        let (x1, y1) = parse_pair(b)?;
        Some((x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)))
    } else {
        let (x, y) = parse_pair(s)?;
        Some((x, y, x, y))
    }
}

pub fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    if cli.check_package {
        return portable::check();
    }
    portable::prepare()?;
    let tools = DiscoveredTools::discover();

    let source = if let Some(ref p) = cli.path {
        MapSource::open(p)
            .with_context(|| format!("Failed to open map source at {}", p.display()))?
    } else {
        let mut default_candidates = vec![tools.repo_root.join("output/gateway_z7")];
        if portable::data_root().is_none() {
            default_candidates.push(PathBuf::from("output/gateway_z7"));
        }
        default_candidates
            .into_iter()
            .find_map(|p| MapSource::open(&p).ok())
            .or_else(|| {
                scan_map_sources(&tools.repo_root)
                    .into_iter()
                    .find_map(|p| MapSource::open(&p).ok())
            })
            .unwrap_or_else(|| {
                MapSource::empty_gateway(tools.repo_root.join("output").join("gateway_z7"))
            })
    };

    let initial_tab = match cli.tab.as_deref() {
        Some("map") => StudioTab::MapNav,
        Some("render") | Some("rt") => StudioTab::RtRender,
        Some("extract") => StudioTab::ExtractExport,
        Some("navmesh") => StudioTab::NavMeshStudio,
        _ => StudioTab::MapNav,
    };

    if let Some(ref shot_dir) = cli.smoke_screenshot {
        let nav_path = NavOverlayState::auto_detect_navmesh(&source.root, cli.navmesh)
            .or_else(|| scan_navmesh_files(&tools.repo_root).into_iter().next());
        let files = render_smoke_screenshots(shot_dir, &source, nav_path, &tools)?;
        for f in files {
            println!("[Smoke] Wrote {}", f.display());
        }
        return Ok(());
    }

    println!(
        "[Studio] Loaded {:?} '{}' | {}x{} px ({:.2} cm/px, grid {}x{}, z0..z{})",
        source.layout,
        source.map_name,
        source.total_width,
        source.total_height,
        source.cm_per_pixel,
        source.grid,
        source.grid,
        source.max_zoom
    );

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = StudioApp::new(
        source,
        cli.cache_mb,
        cli.decode_threads,
        cli.navmesh,
        initial_tab,
        tools,
    );
    event_loop.run_app(&mut app)?;
    Ok(())
}
