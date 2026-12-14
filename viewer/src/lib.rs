#![allow(dead_code)]

#[path = "../../shared/appearance.rs"]
pub mod appearance;
mod styles;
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
pub mod tile_cache;
pub mod tools_runner;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use clap::Parser;
use crossbeam_channel::{Receiver, unbounded};
use discovery::{DiscoveredTools, scan_map_sources, scan_navmesh_files, scan_scene_dirs};
use encode::save_png_rgb8;
use file_browser::{BrowseTarget, FileBrowserModal};
use live_spectacle::{LiveSpectacleAction, LiveSpectacleState};
use map_source::{
    GATEWAY_LANDMARKS, Landmark, MapLayout, MapSource, decode_rgba8, read_scene_world_bounds,
};
use nav_overlay::{NavOverlayState, RoutePickSlot, area_label};
use pyramid_builder::{
    PyramidBuildConfig, PyramidProgress, build_pyramid_and_overview, max_zoom_for_grid,
};
use render_runner::{GpuDeviceInfo, RenderConfig, RenderMsg, RenderProduct, RenderRunner};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use studio_ui::{
    INSPECTOR_WIDTH, StudioTab, StudioUiActions, TOP_BAR_HEIGHT, apply_studio_theme,
    draw_left_inspector, draw_top_bar, glass_panel_frame,
};
use tile_cache::{TileCache, TileKey};
use tools_runner::{ExtractorRunner, ExtractorUiConfig, NavStudioConfig, NavStudioRunner};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

const MAX_DRAW_SLOTS: usize = 512;

#[derive(Parser, Debug)]
#[command(
    name = "isle-map-studio",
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

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct TileUniforms {
    ndc_rect: [f32; 4],
    uv_rect: [f32; 4],
    params: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct Camera {
    /// Center of viewport in leaf-level map pixels [0..total_width] x [0..total_height]
    pub cx: f64,
    pub cy: f64,
    /// Screen physical pixels per leaf map pixel (1.0 == native 1:1)
    pub zoom: f64,
    /// Smooth kinetic pan velocity (map px/sec)
    pub vel_x: f64,
    pub vel_y: f64,
    /// Optional smooth fly-to target (cx, cy, zoom)
    pub fly_target: Option<(f64, f64, f64)>,
}

impl Camera {
    pub fn fit_full(total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> Self {
        let zw = (win_w.max(1) as f64 * 0.92) / total_w.max(1) as f64;
        let zh = (win_h.max(1) as f64 * 0.90) / total_h.max(1) as f64;
        Self {
            cx: total_w as f64 * 0.5,
            cy: total_h as f64 * 0.5,
            zoom: zw.min(zh).max(1e-5),
            vel_x: 0.0,
            vel_y: 0.0,
            fly_target: None,
        }
    }

    fn fit_workspace(source: &MapSource, width: u32, height: u32, left: f32, top: f32, scale: f64) -> Self {
        let left = (left as f64 * scale).min(width as f64 * 0.5);
        let top = top as f64 * scale;
        let mut cam = Self::fit_full(
            source.total_width, source.total_height,
            width.saturating_sub(left as u32), height.saturating_sub(top as u32),
        );
        cam.cx -= left * 0.5 / cam.zoom;
        cam.cy -= top * 0.5 / cam.zoom;
        cam
    }

    pub fn min_zoom(&self, total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> f64 {
        let zw = (win_w.max(1) as f64 * 0.60) / total_w.max(1) as f64;
        let zh = (win_h.max(1) as f64 * 0.60) / total_h.max(1) as f64;
        zw.min(zh).max(1e-5)
    }

    pub fn screen_to_map(&self, sx: f64, sy: f64, win_w: f64, win_h: f64) -> (f64, f64) {
        let mx = self.cx + (sx - win_w * 0.5) / self.zoom;
        let my = self.cy + (sy - win_h * 0.5) / self.zoom;
        (mx, my)
    }

    pub fn map_to_screen(&self, mx: f64, my: f64, win_w: f64, win_h: f64) -> (f64, f64) {
        let sx = (mx - self.cx) * self.zoom + win_w * 0.5;
        let sy = (my - self.cy) * self.zoom + win_h * 0.5;
        (sx, sy)
    }

    pub fn clamp(&mut self, total_w: u32, total_h: u32, win_w: u32, win_h: u32) {
        let min_z = self.min_zoom(total_w, total_h, win_w, win_h);
        self.zoom = self.zoom.clamp(min_z, 4.0);
        let pad_x = total_w as f64 * 0.18;
        let pad_y = total_h as f64 * 0.18;
        self.cx = self.cx.clamp(-pad_x, total_w as f64 + pad_x);
        self.cy = self.cy.clamp(-pad_y, total_h as f64 + pad_y);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn zoom_at_cursor(
        &mut self,
        factor: f64,
        sx: f64,
        sy: f64,
        total_w: u32,
        total_h: u32,
        win_w: u32,
        win_h: u32,
    ) {
        self.fly_target = None;
        let (mx_before, my_before) = self.screen_to_map(sx, sy, win_w as f64, win_h as f64);
        let min_z = self.min_zoom(total_w, total_h, win_w, win_h);
        self.zoom = (self.zoom * factor).clamp(min_z, 4.0);
        self.cx = mx_before - (sx - win_w as f64 * 0.5) / self.zoom;
        self.cy = my_before - (sy - win_h as f64 * 0.5) / self.zoom;
        self.clamp(total_w, total_h, win_w, win_h);
    }

    pub fn fly_to_landmark(&mut self, lm: &Landmark, source: &MapSource, win_w: u32, win_h: u32) {
        let target_cx = lm.u * source.total_width as f64;
        let target_cy = lm.v * source.total_height as f64;
        let map_px_span = (lm.view_meters * 100.0) / source.cm_per_pixel.max(0.01) as f64;
        let win_min = (win_w.min(win_h).max(1)) as f64 * 0.90;
        let target_zoom = (win_min / map_px_span.max(1.0)).clamp(
            self.min_zoom(source.total_width, source.total_height, win_w, win_h),
            3.0,
        );
        self.vel_x = 0.0;
        self.vel_y = 0.0;
        self.fly_target = Some((target_cx, target_cy, target_zoom));
    }

    pub fn fly_to_tile_region(
        &mut self,
        tx0: u32,
        ty0: u32,
        tx1: u32,
        ty1: u32,
        grid: u32,
        source: &MapSource,
        win_w: u32,
        win_h: u32,
    ) {
        let g = grid.max(1) as f64;
        let u_mid = ((tx0 as f64 + tx1 as f64 + 1.0) * 0.5) / g;
        let v_mid = ((ty0 as f64 + ty1 as f64 + 1.0) * 0.5) / g;
        let span_u = ((tx1.saturating_sub(tx0) + 1) as f64 / g).max(1.0 / g);
        let span_v = ((ty1.saturating_sub(ty0) + 1) as f64 / g).max(1.0 / g);
        let map_w = (span_u * source.total_width as f64 * 2.1).max(source.tile_size as f64);
        let map_h = (span_v * source.total_height as f64 * 2.1).max(source.tile_size as f64);
        let zw = (win_w as f64 * 0.72) / map_w;
        let zh = (win_h as f64 * 0.72) / map_h;
        let target_zoom = zw
            .min(zh)
            .clamp(self.min_zoom(source.total_width, source.total_height, win_w, win_h), 2.5);
        self.vel_x = 0.0;
        self.vel_y = 0.0;
        self.fly_target = Some((
            u_mid * source.total_width as f64,
            v_mid * source.total_height as f64,
            target_zoom,
        ));
    }

    /// Advances smooth fly-to and kinetic inertia. Returns true if camera moved.
    pub fn update(&mut self, dt: f64, total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> bool {
        let dt = dt.clamp(0.0, 0.05);
        if let Some((tx, ty, tz)) = self.fly_target {
            let alpha = 1.0 - (-10.5 * dt).exp();
            self.cx += (tx - self.cx) * alpha;
            self.cy += (ty - self.cy) * alpha;
            let lz = self.zoom.ln() + (tz.ln() - self.zoom.ln()) * alpha;
            self.zoom = lz.exp();
            let done = (self.cx - tx).abs() * self.zoom < 0.5
                && (self.cy - ty).abs() * self.zoom < 0.5
                && (self.zoom / tz - 1.0).abs() < 0.002;
            if done {
                self.cx = tx;
                self.cy = ty;
                self.zoom = tz;
                self.fly_target = None;
            }
            self.clamp(total_w, total_h, win_w, win_h);
            return true;
        }
        if self.vel_x.abs() > 0.2 || self.vel_y.abs() > 0.2 {
            self.cx += self.vel_x * dt;
            self.cy += self.vel_y * dt;
            let damp = (-8.5 * dt).exp();
            self.vel_x *= damp;
            self.vel_y *= damp;
            if self.vel_x.abs() * self.zoom < 1.5 {
                self.vel_x = 0.0;
            }
            if self.vel_y.abs() * self.zoom < 1.5 {
                self.vel_y = 0.0;
            }
            self.clamp(total_w, total_h, win_w, win_h);
            return true;
        }
        false
    }
}

struct DrawCmd {
    key: TileKey,
    uni: TileUniforms,
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    adapter_name: String,

    tile_pipe: wgpu::RenderPipeline,
    tile_uni_buf: wgpu::Buffer,
    tile_uni_bg: wgpu::BindGroup,
    uni_stride: u32,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    minimap_tex: Option<egui::TextureHandle>,
    backdrop_gpu: Option<tile_cache::GpuTile>,
    overview_rx: Option<Receiver<Vec<u8>>>,

    cache: TileCache,
}

struct StudioApp {
    source: MapSource,
    map_path_input: String,
    cache_mb: u64,
    decode_threads: usize,

    tools: DiscoveredTools,
    discovered_maps: Vec<PathBuf>,
    discovered_scenes: Vec<PathBuf>,
    discovered_navmeshes: Vec<PathBuf>,

    gpu: Option<GpuState>,
    cam: Camera,

    cursor_px: (f64, f64),
    dragging: bool,
    last_drag_px: (f64, f64),
    last_drag_time: Instant,
    last_click_time: Instant,
    keys_held: HashSet<KeyCode>,

    // Studio UI state
    show_hud: bool,
    inspector_open: bool,
    inspector_width: f32,
    active_tab: StudioTab,
    show_grid: bool,
    ruler_mode: bool,
    ruler_a: Option<(f64, f64)>,
    ruler_b: Option<(f64, f64)>,
    nav: NavOverlayState,
    file_browser: FileBrowserModal,

    // Native Vulkan RT Render + Live Tile Spectacle + Pyramid Builder
    render_cfg: RenderConfig,
    lighting: lighting_preview::LightingPreview,
    render_runner: RenderRunner,
    gpu_devices: Vec<GpuDeviceInfo>,
    gpu_probe_error: Option<String>,
    spectacle: LiveSpectacleState,
    pyramid_rx: Option<Receiver<PyramidProgress>>,

    // Extract & NavMesh Studio tools
    extractor_cfg: ExtractorUiConfig,
    extractor_runner: ExtractorRunner,
    nav_studio_cfg: NavStudioConfig,
    nav_studio_runner: NavStudioRunner,

    pending_snapshot: bool,
    status_toast: Option<(String, Instant)>,

    last_frame: Instant,
    animate_frame: bool,
    ui_repaint: Option<Instant>,
    fps_smooth: f32,
    last_target_z: u32,
}

impl StudioApp {
    fn new(
        source: MapSource,
        cache_mb: u64,
        decode_threads: usize,
        navmesh_path: Option<PathBuf>,
        initial_tab: StudioTab,
        tools: DiscoveredTools,
    ) -> Self {
        let cam = Camera::fit_full(source.total_width, source.total_height, 1600, 960);
        let now = Instant::now();
        let resolved_nav = NavOverlayState::auto_detect_navmesh(&source.root, navmesh_path)
            .or_else(|| scan_navmesh_files(&tools.repo_root).into_iter().next());
        if let Some(ref p) = resolved_nav {
            println!("[Studio] Loading NavMesh in background: {}", p.display());
        }

        let discovered_maps = scan_map_sources(&tools.repo_root);
        let discovered_scenes = scan_scene_dirs(&tools.repo_root);
        let discovered_navmeshes = scan_navmesh_files(&tools.repo_root);

        let render_cfg = RenderConfig::new(&tools.repo_root, tools.renderer_bin.clone());
        let extractor_cfg = ExtractorUiConfig::new(&tools);
        let nav_studio_cfg = NavStudioConfig::new(&tools.repo_root);
        let map_path_input = source.single_file.as_ref().unwrap_or(&source.root).to_string_lossy().to_string();
        let file_browser = FileBrowserModal::new(tools.repo_root.clone());

        Self {
            source,
            map_path_input,
            cache_mb,
            decode_threads,
            tools,
            discovered_maps,
            discovered_scenes,
            discovered_navmeshes,
            gpu: None,
            cam,
            cursor_px: (800.0, 480.0),
            dragging: false,
            last_drag_px: (0.0, 0.0),
            last_drag_time: now,
            last_click_time: now - std::time::Duration::from_secs(10),
            keys_held: HashSet::new(),
            show_hud: true,
            inspector_open: true,
            inspector_width: INSPECTOR_WIDTH,
            active_tab: initial_tab,
            show_grid: false,
            ruler_mode: false,
            ruler_a: None,
            ruler_b: None,
            nav: NavOverlayState::new(resolved_nav),
            file_browser,
            render_cfg,
            lighting: Default::default(),
            render_runner: RenderRunner::new(),
            gpu_devices: Vec::new(),
            gpu_probe_error: None,
            spectacle: LiveSpectacleState::new(),
            pyramid_rx: None,
            extractor_cfg,
            extractor_runner: ExtractorRunner::new(),
            nav_studio_cfg,
            nav_studio_runner: NavStudioRunner::new(),
            pending_snapshot: false,
            status_toast: None,
            last_frame: now,
            animate_frame: false,
            ui_repaint: None,
            fps_smooth: 60.0,
            last_target_z: 0,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), Instant::now()));
    }

    fn init_gpu(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let title = format!(
            "The Isle Map Studio - {} ({:.2} cm/px, {}x{})",
            self.source.map_name,
            self.source.cm_per_pixel,
            self.source.total_width,
            self.source.total_height
        );
        let attrs = Window::default_attributes()
            .with_title(title)
            .with_inner_size(PhysicalSize::new(1600u32, 960u32));
        let window = Arc::new(event_loop.create_window(attrs)?);
        let size = window.inner_size();

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance.create_surface(Arc::clone(&window))?;

        let adapter = pick_best_adapter(&instance, Some(&surface))?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        println!("[Studio] GPU: {adapter_name}");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("studio_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let cache = TileCache::new(
            &device,
            self.source.clone(),
            self.cache_mb,
            self.decode_threads,
        );

        let (tile_pipe, tile_uni_buf, tile_uni_bg, uni_stride) =
            create_tile_pipeline(&device, format, cache.tile_bind_group_layout());

        let egui_ctx = egui::Context::default();
        apply_studio_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        self.cam = Camera::fit_workspace(
            &self.source, config.width, config.height, self.inspector_width,
            TOP_BAR_HEIGHT, window.scale_factor(),
        );

        // Kick off non-blocking GPU device probe if isle-map-render binary is available
        if self.render_cfg.renderer_bin.is_file() {
            self.render_runner.probe_devices(&self.render_cfg);
        }

        self.gpu = Some(GpuState {
            window,
            surface,
            device,
            queue,
            config,
            adapter_name,
            tile_pipe,
            tile_uni_buf,
            tile_uni_bg,
            uni_stride,
            egui_ctx,
            egui_state,
            egui_renderer,
            minimap_tex: None,
            backdrop_gpu: None,
            overview_rx: load_map_overview(&self.source),
            cache,
        });
        Ok(())
    }

    fn switch_map_source(&mut self, new_source: MapSource, refit_camera: bool) {
        self.source = new_source;
        self.map_path_input = self.source.single_file.as_ref().unwrap_or(&self.source.root).to_string_lossy().to_string();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.cache.set_source(self.source.clone());
            // When entering a live blueprint session, keep the clean pre-existing minimap and
            // dimmed full-island backdrop instead of reading possibly stale/mismatched files from out_dir!
            if !self.source.is_live_blueprint {
                gpu.minimap_tex = None;
                gpu.backdrop_gpu = None;
                gpu.overview_rx = load_map_overview(&self.source);
            }
            gpu.window.set_title(&format!(
                "The Isle Map Studio - {} ({:.2} cm/px, {}x{})",
                self.source.map_name,
                self.source.cm_per_pixel,
                self.source.total_width,
                self.source.total_height
            ));
            if refit_camera {
                self.cam = Camera::fit_workspace(
                    &self.source, gpu.config.width, gpu.config.height,
                    if self.show_hud && self.inspector_open { self.inspector_width } else { 0. },
                    if self.show_hud { TOP_BAR_HEIGHT } else { 0. },
                    gpu.window.scale_factor(),
                );
            }
        }
    }

    fn start_rt_render(&mut self) {
        self.render_cfg.live_preview = false;
        self.lighting.reset();
        let (wmin, wmax, map_name) = read_scene_world_bounds(&self.render_cfg.scene_dir)
            .unwrap_or(([-609_600.0, -609_600.0], [609_600.0, 609_600.0], "Gateway".to_string()));
        let clean_name = map_name
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("Gateway")
            .trim_end_matches(".umap")
            .to_string();
        let grid = self.render_cfg.grid.max(1);
        let tile_size = self.render_cfg.tile_size.max(512);
        let max_zoom = max_zoom_for_grid(grid);
        let subrange = parse_tile_range_str(&self.render_cfg.tile_range, grid);
        let total_tiles = if let Some((x0, y0, x1, y1)) = subrange {
            (x1 - x0 + 1) * (y1 - y0 + 1)
        } else {
            grid * grid
        };
        let gpu_label = if self.render_cfg.device_id == "auto" {
            self.gpu_devices
                .iter()
                .find(|d| d.recommended)
                .map(|d| format!("{} ({})", d.name, d.backend))
                .unwrap_or_else(|| "Auto Discrete RT GPU".to_string())
        } else {
            self.gpu_devices
                .iter()
                .find(|d| d.id == self.render_cfg.device_id)
                .map(|d| format!("{} ({})", d.name, d.backend))
                .unwrap_or_else(|| self.render_cfg.device_id.clone())
        };

        if let Err(e) = self.render_runner.start_render(&self.render_cfg) {
            self.spectacle.begin_image("Could not start render");
            self.spectacle.active = false;
            self.spectacle.finished_at = Some(Instant::now());
            self.set_toast(format!("Render failed to start: {e}"));
            self.spectacle.push_log(format!("[ERROR] {e:#}"));
            self.spectacle.last_error = Some(format!("{e}"));
            self.spectacle.visible_pill = true;
            return;
        }

        // Attach the GPU canvas live to the render output directory!
        let live_src = MapSource::blueprint_live(
            self.render_cfg.out_dir.clone(),
            format!("{clean_name} (live)"),
            grid,
            tile_size,
            self.render_cfg.output_format.ext(),
            wmin,
            wmax,
        );
        self.switch_map_source(live_src, subrange.is_none());
        self.spectacle.begin_session(
            self.render_cfg.out_dir.clone(),
            grid,
            tile_size,
            max_zoom,
            total_tiles,
            gpu_label,
        );
        self.spectacle.selected_subrange = subrange;

        if let (Some((x0, y0, x1, y1)), Some(gpu)) = (subrange, self.gpu.as_ref()) {
            self.cam.fly_to_tile_region(
                x0,
                y0,
                x1,
                y1,
                grid,
                &self.source,
                gpu.config.width,
                gpu.config.height,
            );
        }
        self.set_toast("Rendering map tiles");
    }

    fn start_image(&mut self) {
        self.render_cfg.live_preview = false;
        self.lighting.reset();
        let title = if self.render_cfg.product == RenderProduct::Depth {
            "Exporting depth map"
        } else {
            "Rendering 4K image"
        };
        self.spectacle.begin_image(title);
        if let Err(e) = self.render_runner.start_image(&self.render_cfg) {
            self.spectacle.active = false;
            self.spectacle.finished_at = Some(Instant::now());
            self.spectacle.phase = "Could not start render".into();
            self.spectacle.last_error = Some(e.to_string());
            self.spectacle.push_log(format!("[ERROR] {e:#}"));
            self.set_toast(e.to_string());
        }
    }

    fn start_pyramid_build(&mut self, out_dir: PathBuf) {
        if self.spectacle.pyramid_busy {
            return;
        }
        let (tx, rx) = unbounded::<PyramidProgress>();
        self.pyramid_rx = Some(rx);
        self.spectacle.pyramid_busy = true;
        self.spectacle.pyramid_progress = None;
        self.spectacle.started_at = Some(Instant::now());
        self.spectacle.finished_at = None;
        self.spectacle.last_error = None;
        self.spectacle.succeeded = false;
        self.spectacle.total_count = 0;
        self.spectacle.stage_counts = Some((0, 0));
        self.spectacle.visible_pill = true;
        self.spectacle.push_log(format!(
            "[Pyramid] Building mip levels & overview.png in {}...",
            out_dir.display()
        ));

        let (wmin, wmax, map_path) = read_scene_world_bounds(&self.render_cfg.scene_dir)
            .unwrap_or((self.source.world_min, self.source.world_max, self.source.map_name.clone()));

        let cfg = PyramidBuildConfig {
            out_dir,
            encode_opts: self.render_cfg.encode_options(),
            transcode_leaves: false,
            overwrite_upper: true,
            skip_empty_parents: !self.render_cfg.tile_range.trim().is_empty(),
            fallback_grid: self.render_cfg.grid.max(1),
            fallback_tile_size: self.render_cfg.tile_size.max(64),
            fallback_world_min: wmin,
            fallback_world_max: wmax,
            fallback_map_path: map_path,
        };

        std::thread::Builder::new()
            .name("pyramid-builder".into())
            .spawn(move || {
                let result = rayon::ThreadPoolBuilder::new().num_threads(2).build()
                    .map_err(anyhow::Error::from)
                    .and_then(|pool| pool.install(|| build_pyramid_and_overview(&cfg, Some(&tx))));
                if let Err(e) = result {
                    let _ = tx.send(PyramidProgress {
                        stage: format!("Pyramid build error: {e}"),
                        current_zoom: 0,
                        completed: 0,
                        total: 1,
                        done: true,
                        error: Some(format!("{e:#}")),
                        output_dir: cfg.out_dir,
                        overview_path: None,
                        total_bytes: 0,
                    });
                }
            })
            .ok();
    }

    fn poll_background_jobs(&mut self, now: Instant) -> bool {
        let mut changed = false;

        // 1. Poll GPU device probe
        if let Some(res) = self.render_runner.poll_probe() {
            changed = true;
            match res {
                Ok(devs) => {
                    self.gpu_probe_error = None;
                    if let Some(rec) = devs.iter().find(|d| d.recommended) {
                        self.spectacle.active_gpu = format!("{} ({})", rec.name, rec.backend);
                    }
                    self.gpu_devices = devs;
                }
                Err(e) => {
                    self.gpu_probe_error = Some(e);
                }
            }
        }

        // 2. Poll live Vulkan RT renderer events & preview completions
        let msgs = self.render_runner.drain_messages();
        let mut reload_completed_pyramid = false;
        let mut open_image_path: Option<PathBuf> = None;
        for msg in msgs {
            changed = true;
            match msg {
                RenderMsg::Event(ev) => {
                    let act = self.spectacle.apply_event(&ev, now);
                    match act {
                        LiveSpectacleAction::ReloadTile { z, tx, ty, .. } => {
                            if let Some(gpu) = self.gpu.as_mut()
                                && self.source.is_live_blueprint
                                && self.source.root == self.spectacle.out_dir
                            {
                                gpu.cache.invalidate(TileKey { z, x: tx, y: ty });
                            }
                        }
                        LiveSpectacleAction::RenderFinished { .. } => {}
                        LiveSpectacleAction::None => {}
                    }
                }
                RenderMsg::LogLine(line) => {
                    self.spectacle.push_log(line);
                }
                RenderMsg::ProcessExited {
                    image_path,
                    success,
                    code,
                    cancelled,
                } => {
                    self.spectacle.mark_exited(success, cancelled, code, now);
                    if success && !cancelled {
                        reload_completed_pyramid = image_path.is_none();
                        open_image_path = image_path;
                    }
                }
            }
        }
        if let Some(path) = open_image_path {
            self.discovered_maps = scan_map_sources(&self.tools.repo_root);
            match MapSource::open(&path) {
                Ok(opened) => {
                    self.spectacle.phase = format!("Saved {}", opened.map_name);
                    self.spectacle.push_log(format!("Saved {}", path.display()));
                    self.switch_map_source(opened, true);
                }
                Err(e) => {
                    self.spectacle.succeeded = false;
                    self.spectacle.phase = "Could not open image".into();
                    self.spectacle.last_error = Some(e.to_string());
                    self.spectacle.push_log(format!("[ERROR] {e:#}"));
                    self.set_toast(format!("Could not open image: {e}"));
                }
            }
        } else if reload_completed_pyramid {
            if self.render_cfg.auto_build_pyramid {
                if let Ok(opened) = MapSource::open(&self.render_cfg.out_dir) {
                    self.switch_map_source(opened, false);
                }
            }
            self.discovered_maps = scan_map_sources(&self.tools.repo_root);
            self.set_toast("Map tiles ready");
        }

        // 3. Poll native Rust pyramid builder
        let mut pyr_finished: Option<PyramidProgress> = None;
        if let Some(rx) = &self.pyramid_rx {
            while let Ok(p) = rx.try_recv() {
                changed = true;
                if p.done {
                    pyr_finished = Some(p);
                } else {
                    self.spectacle.pyramid_progress = Some(p);
                }
            }
        }
        if let Some(p) = pyr_finished {
            self.pyramid_rx = None;
            self.spectacle.pyramid_busy = false;
            self.spectacle.finished_at = Some(now);
            self.spectacle.succeeded = p.error.is_none();
            self.spectacle.phase = p.error.clone().unwrap_or_else(|| p.stage.clone());
            self.spectacle.last_error.clone_from(&p.error);
            if let Some(err) = &p.error {
                self.spectacle.push_log(format!("[Pyramid ERROR] {err}"));
                self.set_toast(format!("Pyramid error: {err}"));
            } else {
                self.spectacle.push_log(format!("[Pyramid] {}", p.stage));
                if let Ok(opened) = MapSource::open(&p.output_dir) {
                    self.switch_map_source(opened, false);
                }
                self.discovered_maps = scan_map_sources(&self.tools.repo_root);
                self.set_toast("Pyramid & overview.png ready!");
            }
            self.spectacle.pyramid_progress = Some(p);
        }

        // 4. Poll Extractor & NavMesh Studio runners
        let was_extracting = self.extractor_runner.running;
        if self.extractor_runner.poll() {
            changed = true;
            if was_extracting && !self.extractor_runner.running {
                self.discovered_scenes = scan_scene_dirs(&self.tools.repo_root);
                let output = self.tools.repo_root.join(&self.extractor_cfg.out_dir);
                if self.extractor_cfg.command == tools_runner::ExtractorCommand::Extract
                    && self.extractor_runner.completed
                    && discovery::is_render_scene(&output)
                {
                    self.render_cfg.scene_dir = output;
                    self.render_cfg.sync_default_out_dir(&self.tools.repo_root);
                }
            }
        }
        let (nav_studio_changed, built_nav_path) = self.nav_studio_runner.poll();
        if nav_studio_changed {
            changed = true;
        }
        if let Some(new_nav_bin) = built_nav_path {
            self.nav_studio_cfg.export_source_bin = new_nav_bin.clone();
            self.nav.reload_navmesh(new_nav_bin);
            self.nav.show_navmesh = true;
            self.discovered_navmeshes = scan_navmesh_files(&self.tools.repo_root);
            self.set_toast("NavMesh built and live-reloaded into map overlay!");
        }

        changed
    }

    fn apply_browser_selection(&mut self, target: BrowseTarget, path: PathBuf) {
        match target {
            BrowseTarget::MapSource => {
                self.map_path_input = path.to_string_lossy().to_string();
                match MapSource::open(&path) {
                    Ok(src) => {
                        self.switch_map_source(src, true);
                        self.set_toast(format!("Loaded {}", path.display()));
                    }
                    Err(e) => self.set_toast(format!("Open failed: {e}")),
                }
            }
            BrowseTarget::RendererBin => {
                self.render_cfg.renderer_bin = path;
                self.render_runner.probe_devices(&self.render_cfg);
            }
            BrowseTarget::RenderSceneDir => {
                self.render_cfg.scene_dir = path;
                self.render_cfg.sync_default_out_dir(&self.tools.repo_root);
            }
            BrowseTarget::RenderOutDir => {
                self.render_cfg.out_dir = path;
                self.render_cfg.out_dir_customized = true;
            }
            BrowseTarget::DotnetExe => self.extractor_cfg.dotnet_path = path,
            BrowseTarget::ExtractorConfig => self.extractor_cfg.config_path = path,
            BrowseTarget::ExtractorInputDir | BrowseTarget::CollisionInput => self.extractor_cfg.input_dir = path,
            BrowseTarget::ExtractorOutDir | BrowseTarget::CollisionOutDir | BrowseTarget::OpenSceneOutDir
            | BrowseTarget::OpenCollisionOutDir | BrowseTarget::GrassScene => self.extractor_cfg.out_dir = path,
            BrowseTarget::NavSceneDir => self.nav_studio_cfg.scene_dir = path,
            BrowseTarget::NavCollisionDir => self.nav_studio_cfg.collision_dir = path,
            BrowseTarget::NavBuildOutDir => self.nav_studio_cfg.build_out_dir = path,
            BrowseTarget::NavSourceBin => {
                self.nav_studio_cfg.export_source_bin = path.clone();
                if path.is_file() {
                    self.nav.reload_navmesh(path);
                }
            }
            BrowseTarget::NavExportOutFile => self.nav_studio_cfg.export_out_file = path,
        }
    }

    fn compute_target_zoom(&self) -> u32 {
        compute_target_zoom_for(&self.source, self.cam.zoom)
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().clamp(0.0001, 0.1);
        self.last_frame = now;
        let inst_fps = (1.0 / dt) as f32;
        self.fps_smooth = self.fps_smooth * 0.90 + inst_fps * 0.10;

        let jobs_changed = self.poll_background_jobs(now);
        self.spectacle.prune_arrivals(now);

        let Some(gpu) = self.gpu.as_ref() else { return };
        let (win_w, win_h) = (gpu.config.width, gpu.config.height);
        let scale_factor = gpu.window.scale_factor() as f32;
        let inset = if self.show_hud && self.inspector_open { self.inspector_width } else { 0. };
        let top = if self.show_hud { TOP_BAR_HEIGHT } else { 0. };
        let left_px = (inset * scale_factor) as f64;
        let top_px = (top * scale_factor) as f64;
        if !self.dragging {
            self.spectacle.update_follow_camera(
                &mut self.cam, &self.source, [win_w, win_h], [left_px, top_px],
            );
        }

        // Keyboard WASD / Arrow smooth pan & +/- zoom (disabled while typing inside egui inputs)
        let egui_typing = gpu.egui_ctx.wants_keyboard_input();
        let mut kb_moved = false;
        if !egui_typing && !self.file_browser.open {
            let pan_speed = (900.0 / self.cam.zoom) * dt;
            if self.keys_held.contains(&KeyCode::KeyW) || self.keys_held.contains(&KeyCode::ArrowUp)
            {
                self.cam.cy -= pan_speed;
                self.cam.fly_target = None;
                kb_moved = true;
            }
            if (self.keys_held.contains(&KeyCode::KeyS)
                && !self.keys_held.contains(&KeyCode::ControlLeft)
                && !self.keys_held.contains(&KeyCode::ControlRight))
                || self.keys_held.contains(&KeyCode::ArrowDown)
            {
                self.cam.cy += pan_speed;
                self.cam.fly_target = None;
                kb_moved = true;
            }
            if self.keys_held.contains(&KeyCode::KeyA)
                || self.keys_held.contains(&KeyCode::ArrowLeft)
            {
                self.cam.cx -= pan_speed;
                self.cam.fly_target = None;
                kb_moved = true;
            }
            if self.keys_held.contains(&KeyCode::KeyD)
                || self.keys_held.contains(&KeyCode::ArrowRight)
            {
                self.cam.cx += pan_speed;
                self.cam.fly_target = None;
                kb_moved = true;
            }
            if self.keys_held.contains(&KeyCode::Equal)
                || self.keys_held.contains(&KeyCode::NumpadAdd)
            {
                let f = (2.2f64).powf(dt);
                self.cam.zoom_at_cursor(
                    f,
                    win_w as f64 * 0.5,
                    win_h as f64 * 0.5,
                    self.source.total_width,
                    self.source.total_height,
                    win_w,
                    win_h,
                );
                kb_moved = true;
            }
            if self.keys_held.contains(&KeyCode::Minus)
                || self.keys_held.contains(&KeyCode::NumpadSubtract)
            {
                let f = (0.45f64).powf(dt);
                self.cam.zoom_at_cursor(
                    f,
                    win_w as f64 * 0.5,
                    win_h as f64 * 0.5,
                    self.source.total_width,
                    self.source.total_height,
                    win_w,
                    win_h,
                );
                kb_moved = true;
            }
            if kb_moved {
                self.cam
                    .clamp(self.source.total_width, self.source.total_height, win_w, win_h);
            }
        }

        let cam_animating = self.cam.update(
            dt,
            self.source.total_width,
            self.source.total_height,
            win_w,
            win_h,
        );

        let target_z = self.compute_target_zoom();
        let zoom_changed = target_z != self.last_target_z;
        self.last_target_z = target_z;

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        if zoom_changed {
            gpu.cache.bump_zoom_generation();
        }

        gpu.cache.begin_frame();
        let upload_limit = if self.render_runner.running { 1 } else { 2 };
        let any_uploaded = gpu.cache.pump_uploads(&gpu.device, &gpu.queue, upload_limit);
        let mut overview = gpu.cache.take_image_overview();
        if let Some(rx) = &gpu.overview_rx {
            match rx.try_recv() {
                Ok(rgba) => {
                    gpu.overview_rx = None;
                    overview = Some((768, 768, rgba));
                }
                Err(crossbeam_channel::TryRecvError::Disconnected) => gpu.overview_rx = None,
                Err(crossbeam_channel::TryRecvError::Empty) => {}
            }
        }
        if let Some((w, h, rgba)) = overview {
            let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            gpu.minimap_tex = Some(gpu.egui_ctx.load_texture(
                "minimap_overview", img, egui::TextureOptions::LINEAR,
            ));
            gpu.backdrop_gpu = Some(gpu.cache.create_standalone_tile(
                &gpu.device, &gpu.queue, w, h, &rgba,
            ));
        }

        let (draw_cmds, any_fading) = collect_tile_draw_cmds(
            &self.source,
            &self.cam,
            &mut gpu.cache,
            &self.spectacle,
            target_z,
            win_w,
            win_h,
            now,
        );

        let show_backdrop = self.source.is_live_blueprint && gpu.backdrop_gpu.is_some();
        let overview_slot = usize::from(show_backdrop);
        let show_overview = self.source.is_live_blueprint && gpu.cache.live_overview.is_some();
        let slot_base = overview_slot + usize::from(show_overview);
        if show_overview {
            let uni = compute_full_map_uniform(&self.source, &self.cam, 1.0, win_w as f64, win_h as f64);
            let offset = overview_slot as u64 * gpu.uni_stride as u64;
            gpu.queue.write_buffer(&gpu.tile_uni_buf, offset, bytemuck::bytes_of(&uni));
        }
        if show_backdrop {
            let bd_uni = compute_full_map_uniform(&self.source, &self.cam, 0.24, win_w as f64, win_h as f64);
            gpu.queue
                .write_buffer(&gpu.tile_uni_buf, 0, bytemuck::bytes_of(&bd_uni));
        }

        let max_tile_cmds = MAX_DRAW_SLOTS.saturating_sub(slot_base);
        for (i, cmd) in draw_cmds.iter().take(max_tile_cmds).enumerate() {
            let offset = ((slot_base + i) as u64) * (gpu.uni_stride as u64);
            gpu.queue
                .write_buffer(&gpu.tile_uni_buf, offset, bytemuck::bytes_of(&cmd.uni));
        }

        let output = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(wgpu::SurfaceError::Timeout) => return,
            Err(e) => {
                eprintln!("[Studio] Surface error: {e:?}");
                return;
            }
        };
        let frame_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let nav_changed = self.nav.poll(&gpu.egui_ctx);

        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let (res_tiles, cache_mb_used, inflight) = gpu.cache.stats();
        let screen_cm_per_px = self.source.cm_per_pixel as f64 / self.cam.zoom;
        let (vis_x0, vis_y0) = self.cam.screen_to_map(0.0, 0.0, win_w as f64, win_h as f64);
        let (vis_x1, vis_y1) =
            self.cam
                .screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);
        let (map_left, map_top) = self.cam.screen_to_map(
            left_px, top_px, win_w as f64, win_h as f64,
        );
        let (vwx0, vwy0) = self.source.map_px_to_world_cm(map_left, map_top);
        let (vwx1, vwy1) = self.source.map_px_to_world_cm(vis_x1, vis_y1);
        let current_view_bounds_cm = [vwx0 as f32, vwy0 as f32, vwx1 as f32, vwy1 as f32];

        let (cur_mx, cur_my) = self.cam.screen_to_map(
            self.cursor_px.0,
            self.cursor_px.1,
            win_w as f64,
            win_h as f64,
        );
        let (cur_wx_cm, cur_wy_cm) = self.source.map_px_to_world_cm(cur_mx, cur_my);
        let cursor_nav_area = self.nav.sample_area_at_world(
            cur_wx_cm as f32,
            cur_wy_cm as f32,
            screen_cm_per_px <= 260.0,
        );

        let mut ui_actions = StudioUiActions::default();
        let mut pill_actions = live_spectacle::TelemetryPillActions::default();
        let mut want_minimap_jump: Option<(f64, f64)> = None;
        let mut browser_picked: Option<(BrowseTarget, PathBuf)> = None;

        let tile_span =
            self.source.tile_size as f64 * self.source.level_scale(target_z) as f64;
        let mut sidebar_offset_x = if self.show_hud && self.inspector_open {
            self.inspector_width
        } else {
            0.0
        };

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            // 1. NavMesh overlay
            if self.nav.show_navmesh {
                let painter = ctx.layer_painter(egui::LayerId::background());
                self.nav.draw_navmesh_overlay(
                    &painter,
                    &self.source,
                    &self.cam,
                    win_w as f64,
                    win_h as f64,
                    scale_factor as f64,
                );
            }

            // 2. Adaptive world-meter coordinate grid
            if self.show_grid {
                let painter = ctx.layer_painter(egui::LayerId::background());
                draw_coord_grid(
                    &painter,
                    &self.source,
                    &self.cam,
                    win_w as f64,
                    win_h as f64,
                    scale_factor as f64,
                    sidebar_offset_x,
                );
            }

            // 3. LIVE TILE RENDERING SPECTACLE overlay (scan-line, corner reticles, macro-block, arrival glow, subrange)
            {
                let painter = ctx.layer_painter(egui::LayerId::background());
                self.spectacle.draw_canvas_overlay(
                    &painter,
                    &self.source,
                    &self.cam,
                    win_w as f64,
                    win_h as f64,
                    scale_factor as f64,
                    now,
                    self.render_cfg.grid,
                );
            }

            // 4. Point-to-point NavMesh route polyline & A/B pins
            if self.nav.has_route_or_pins() {
                let painter = ctx.layer_painter(egui::LayerId::background());
                self.nav.draw_route_overlay(
                    &painter,
                    &self.source,
                    &self.cam,
                    win_w as f64,
                    win_h as f64,
                    scale_factor as f64,
                );
            }

            // 5. Distance ruler overlay
            if let Some((ax, ay)) = self.ruler_a {
                let painter = ctx.layer_painter(egui::LayerId::background());
                let b_pt = self.ruler_b.unwrap_or((cur_mx, cur_my));
                draw_ruler(
                    &painter,
                    &self.source,
                    &self.cam,
                    (ax, ay),
                    b_pt,
                    win_w as f64,
                    win_h as f64,
                    scale_factor as f64,
                );
            }

            if !self.show_hud {
                self.lighting.reset();
                return;
            }

            // 6. Top Studio Navigation Bar
            draw_top_bar(
                ctx,
                &mut self.active_tab,
                &self.source,
                target_z,
                screen_cm_per_px,
                self.cam.zoom,
                self.fps_smooth,
                cache_mb_used,
                res_tiles,
                inflight,
                &mut self.inspector_open,
                &mut self.show_hud,
                &mut self.show_grid,
                &mut self.nav,
                &mut ui_actions,
            );

            if self.active_tab != StudioTab::RtRender || !self.inspector_open {
                self.spectacle.cancel_pick();
            }
            if self.active_tab != StudioTab::MapNav && self.inspector_open && self.nav.pick_slot.is_some() {
                self.nav.pick_slot = None;
                self.nav.show_route_panel = false;
            }
            // 7. Collapsible workspace panel
            if self.inspector_open {
                let actual_w = draw_left_inspector(
                    ctx,
                    &mut self.active_tab,
                    &self.source,
                    &mut self.map_path_input,
                    &self.discovered_maps,
                    &self.discovered_scenes,
                    &self.discovered_navmeshes,
                    &self.tools,
                    &mut self.nav,
                    &mut self.render_cfg,
                    &self.gpu_devices,
                    self.gpu_probe_error.as_deref(),
                    self.render_runner.probing,
                    self.render_runner.running,
                    &mut self.spectacle,
                    &mut self.extractor_cfg,
                    &self.extractor_runner,
                    &mut self.nav_studio_cfg,
                    &self.nav_studio_runner,
                    &mut self.show_grid,
                    &mut self.ruler_mode,
                    &mut self.ruler_a,
                    &mut self.ruler_b,
                    current_view_bounds_cm,
                    &mut self.file_browser,
                    &mut ui_actions,
                );
                self.inspector_width = actual_w;
                sidebar_offset_x = actual_w;
            } else {
                // When Inspector is collapsed, show clean floating NavMesh/Route panel if toggled on
                let pf = glass_panel_frame(ctx);
                self.nav.draw_panel(ctx, pf, TOP_BAR_HEIGHT + 12.0);
            }

            if self.active_tab == StudioTab::RtRender && !self.render_runner.running
                && !self.extractor_runner.running && !self.spectacle.pyramid_busy
                && !self.nav_studio_runner.busy && !self.spectacle.picking_subrange
            {
                let cx = (current_view_bounds_cm[0] + current_view_bounds_cm[2]) * 0.5;
                let cy = (current_view_bounds_cm[1] + current_view_bounds_cm[3]) * 0.5;
                let uv = [
                    (cx - self.source.world_min[0]) / (self.source.world_max[0] - self.source.world_min[0]).max(1.),
                    (cy - self.source.world_min[1]) / (self.source.world_max[1] - self.source.world_min[1]).max(1.),
                ];
                self.lighting.show(ctx, &mut self.render_cfg, uv, sidebar_offset_x);
            } else {
                self.lighting.reset();
            }

            if self.source.is_live_blueprint && gpu.backdrop_gpu.is_none() && !self.lighting.visible()
                && !self.spectacle.active && self.spectacle.completed_tiles.is_empty()
                && self.spectacle.skipped_tiles.is_empty() && !self.spectacle.picking_subrange
                && !self.nav.show_navmesh && !self.nav.has_route_or_pins() && !self.ruler_mode
                && ctx.available_rect().width() >= 320.
            {
                studio_ui::empty_map_prompt(ctx, &mut self.file_browser, &self.tools.repo_root);
            }

            // 8. Floating render progress and log
            pill_actions = self.spectacle.draw_telemetry_pill(ctx, now, sidebar_offset_x);
            self.spectacle.draw_log_drawer(ctx, sidebar_offset_x);

            let panel_frame = glass_panel_frame(ctx);

            // 9. Bottom-left cursor telemetry pill (cleanly offset past open sidebar & never wraps into a tall narrow box!)
            let screen_w = ctx.screen_rect().width();
            let show_minimap = screen_w - sidebar_offset_x >= 520. && !self.spectacle.show_log_drawer;
            let reserve = if show_minimap { 245. } else { 48. };
            let coords_max_w = (screen_w - sidebar_offset_x - reserve).max(120.);
            egui::Area::new(egui::Id::new("coords_hud"))
                .order(egui::Order::Foreground)
                .fade_in(false)
                .anchor(
                    egui::Align2::LEFT_BOTTOM,
                    egui::vec2(sidebar_offset_x + 12.0, -12.0),
                )
                .show(ctx, |ui| {
                    panel_frame.show(ui, |ui| {
                        ui.set_max_width(coords_max_w);
                        let gx = (cur_mx / self.source.total_width.max(1) as f64) * 1000.0;
                        let gy = (cur_my / self.source.total_height.max(1) as f64) * 1000.0;
                        let t_x = (cur_mx / tile_span.max(1.0)).floor() as i64;
                        let t_y = (cur_my / tile_span.max(1.0)).floor() as i64;
                        let nav_suffix = cursor_nav_area
                            .map(|a| format!("  |  Nav: {}", area_label(a)))
                            .unwrap_or_default();
                        let coords_text = format!("X  {:+.0} m     Y  {:+.0} m{nav_suffix}",
                            cur_wx_cm * 0.01, cur_wy_cm * 0.01);
                        ui.add(egui::Label::new(egui::RichText::new(coords_text)
                            .small().color(studio_ui::MUTED)).truncate())
                            .on_hover_text(format!("Grid  {gx:.1}, {gy:.1}   ·   Tile z{target_z}  {t_x}, {t_y}"));
                        if let Some((msg, ts)) = &self.status_toast {
                            let lifetime = std::time::Duration::from_secs(4);
                            if let Some(delay) = lifetime.checked_sub(ts.elapsed()) {
                                ctx.request_repaint_after(delay);
                                ui.label(
                                    egui::RichText::new(msg)
                                        .small()
                                        .color(egui::Color32::from_rgb(115, 240, 175)),
                                );
                            }
                        }
                    });
                });

            // 10. Bottom-right Interactive Mini-Map Navigator (with route + live tile radar!)
            if show_minimap && let Some(mm) = &gpu.minimap_tex {
                egui::Area::new(egui::Id::new("minimap_hud"))
                    .order(egui::Order::Foreground)
                    .fade_in(false)
                    .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
                    .show(ctx, |ui| {
                        panel_frame.show(ui, |ui| {
                            let sz = egui::vec2(196.0, 196.0);
                            let (rect, resp) =
                                ui.allocate_exact_size(sz, egui::Sense::click_and_drag());
                            ui.painter().image(
                                mm.id(),
                                rect,
                                egui::Rect::from_min_max(
                                    egui::pos2(0.0, 0.0),
                                    egui::pos2(1.0, 1.0),
                                ),
                                egui::Color32::WHITE,
                            );

                            self.spectacle.draw_minimap_overlay(ui.painter(), rect, now);
                            if self.nav.has_route_or_pins() {
                                self.nav
                                    .draw_route_on_minimap(ui.painter(), rect, &self.source);
                            }

                            let u0 = (vis_x0 / self.source.total_width.max(1) as f64)
                                .clamp(0.0, 1.0) as f32;
                            let v0 = (vis_y0 / self.source.total_height.max(1) as f64)
                                .clamp(0.0, 1.0) as f32;
                            let u1 = (vis_x1 / self.source.total_width.max(1) as f64)
                                .clamp(0.0, 1.0) as f32;
                            let v1 = (vis_y1 / self.source.total_height.max(1) as f64)
                                .clamp(0.0, 1.0) as f32;
                            let min_p = egui::pos2(
                                rect.left() + u0 * rect.width(),
                                rect.top() + v0 * rect.height(),
                            );
                            let max_p = egui::pos2(
                                (rect.left() + u1 * rect.width()).max(min_p.x + 4.0),
                                (rect.top() + v1 * rect.height()).max(min_p.y + 4.0),
                            );
                            ui.painter().rect_stroke(
                                egui::Rect::from_min_max(min_p, max_p),
                                1.0,
                                egui::Stroke::new(1.8, egui::Color32::from_rgb(255, 220, 80)),
                                egui::StrokeKind::Middle,
                            );

                            if (resp.clicked() || resp.dragged())
                                && resp.interact_pointer_pos().is_some()
                            {
                                let pos = resp.interact_pointer_pos().unwrap();
                                let nu =
                                    ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
                                let nv =
                                    ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) as f64;
                                want_minimap_jump = Some((nu, nv));
                            }
                        });
                    });
            }

            // 11. Pure-Rust Cross-Platform File/Folder Browser Modal
            browser_picked = self.file_browser.show(ctx);
        });

        self.ui_repaint = full_output.viewport_output.get(&egui::ViewportId::ROOT)
            .and_then(|view| now.checked_add(view.repaint_delay));
        gpu.egui_state
            .handle_platform_output(&gpu.window, full_output.platform_output);
        let tris = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [win_w, win_h],
            pixels_per_point: full_output.pixels_per_point,
        };
        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("studio_frame_enc"),
            });

        gpu.egui_renderer
            .update_buffers(&gpu.device, &gpu.queue, &mut encoder, &tris, &screen_desc);

        // Pass 1: GPU-accelerated slippy-tile map pass
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("map_tiles_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.004,
                            g: 0.009,
                            b: 0.012,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            pass.set_pipeline(&gpu.tile_pipe);
            if show_backdrop {
                if let Some(bd) = &gpu.backdrop_gpu {
                    pass.set_bind_group(0, &gpu.tile_uni_bg, &[0]);
                    pass.set_bind_group(1, &bd.bind_group, &[]);
                    pass.draw(0..6, 0..1);
                }
            }
            if show_overview && let Some(sheet) = &gpu.cache.live_overview {
                let offset = overview_slot as u32 * gpu.uni_stride;
                pass.set_bind_group(0, &gpu.tile_uni_bg, &[offset]);
                pass.set_bind_group(1, &sheet.bind_group, &[]);
                pass.draw(0..6, 0..1);
            }
            for (i, cmd) in draw_cmds.iter().take(max_tile_cmds).enumerate() {
                if let Some(tile) = gpu.cache.get(cmd.key) {
                    let dyn_off = ((slot_base + i) as u32) * gpu.uni_stride;
                    pass.set_bind_group(0, &gpu.tile_uni_bg, &[dyn_off]);
                    pass.set_bind_group(1, &tile.bind_group, &[]);
                    pass.draw(0..6, 0..1);
                }
            }
        }

        // Pass 2: Dark-Glass Studio UI + Live Tile Spectacle + NavMesh overlays
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            let mut pass = pass.forget_lifetime();
            gpu.egui_renderer.render(&mut pass, &tris, &screen_desc);
        }

        let take_snap = self.pending_snapshot || ui_actions.take_snapshot;
        self.pending_snapshot = false;

        let snap_buf = if take_snap {
            let unpadded = win_w * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let bpr = (unpadded + align - 1) / align * align;
            let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snap_readback"),
                size: (bpr as u64) * (win_h as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &output.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(win_h),
                    },
                },
                wgpu::Extent3d {
                    width: win_w,
                    height: win_h,
                    depth_or_array_layers: 1,
                },
            );
            Some((buf, bpr, gpu.config.format))
        } else {
            None
        };

        gpu.queue.submit(Some(encoder.finish()));

        if let Some((buf, bpr, fmt)) = snap_buf {
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let out_file = self.source.root.join(format!("snapshot_{ts}.png"));
            if readback_buffer_to_png(&gpu.device, buf, win_w, win_h, bpr, fmt, &out_file).is_ok() {
                self.status_toast = Some((format!("Saved {}", out_file.display()), Instant::now()));
            }
        }

        output.present();
        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        // Apply post-frame UI actions cleanly
        if let Some((target, path)) = browser_picked {
            self.apply_browser_selection(target, path);
        }
        if let Some(lm) = ui_actions.fly_landmark {
            if lm.name == GATEWAY_LANDMARKS[0].name {
                self.cam = Camera::fit_workspace(
                    &self.source, win_w, win_h, sidebar_offset_x, TOP_BAR_HEIGHT, scale_factor as f64,
                );
            } else {
                self.cam.fly_to_landmark(lm, &self.source, win_w, win_h);
            }
        }
        if let Some((nu, nv)) = want_minimap_jump {
            self.cam.fly_target = None;
            self.cam.vel_x = 0.0;
            self.cam.vel_y = 0.0;
            self.cam.cx = nu * self.source.total_width as f64;
            self.cam.cy = nv * self.source.total_height as f64;
            self.cam
                .clamp(self.source.total_width, self.source.total_height, win_w, win_h);
        }
        if let Some(p) = ui_actions.load_map_path {
            match MapSource::open(&p) {
                Ok(src) => {
                    self.switch_map_source(src, true);
                    self.set_toast(format!("Opened {}", p.display()));
                }
                Err(e) => self.set_toast(format!("Open failed: {e}")),
            }
        }
        if ui_actions.reload_tiles {
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.cache.clear_missing();
            }
            self.set_toast("Reloaded tile index");
        }
        if ui_actions.refresh_discovery {
            self.tools.refresh_tools();
            if !self.render_cfg.renderer_bin.is_file() {
                if let Some(bin) = &self.tools.renderer_bin {
                    self.render_cfg.renderer_bin = bin.clone();
                }
            }
            self.discovered_maps = scan_map_sources(&self.tools.repo_root);
            self.discovered_scenes = scan_scene_dirs(&self.tools.repo_root);
            self.discovered_navmeshes = scan_navmesh_files(&self.tools.repo_root);
            self.set_toast("Rescanned project folders");
        }
        if ui_actions.toggle_fullscreen {
            if let Some(gpu) = self.gpu.as_ref() {
                let fs = gpu.window.fullscreen();
                gpu.window.set_fullscreen(if fs.is_some() {
                    None
                } else {
                    Some(Fullscreen::Borderless(None))
                });
            }
        }
        if ui_actions.probe_gpu_devices {
            self.render_runner.probe_devices(&self.render_cfg);
        }
        if ui_actions.start_rt_render {
            self.start_rt_render();
        }
        if ui_actions.stop_rt_render || pill_actions.stop_render {
            self.render_runner.stop();
            self.spectacle.mark_exited(false, true, None, Instant::now());
            self.set_toast("Render stopped");
        }
        if pill_actions.dismiss_pill {
            self.spectacle.visible_pill = false;
            self.spectacle.show_log_drawer = false;
        }
        if ui_actions.build_pyramid {
            self.start_pyramid_build(self.render_cfg.out_dir.clone());
        }
        if ui_actions.render_image {
            self.start_image();
        }
        if ui_actions.start_extractor {
            if let Err(e) = self.extractor_runner.start(&self.extractor_cfg, &self.tools) {
                self.set_toast(format!("Extractor error: {e}"));
                self.extractor_runner.push_log(format!("[ERROR] {e:#}"));
            }
        }
        if ui_actions.stop_extractor {
            self.extractor_runner.stop();
            self.set_toast("Stopped extractor");
        }
        if ui_actions.start_navmesh_build {
            if let Err(e) = self.nav_studio_runner.start_build(&self.nav_studio_cfg) {
                self.set_toast(format!("NavMesh build error: {e}"));
            }
        }
        if ui_actions.start_navmesh_export {
            if let Err(e) = self.nav_studio_runner.start_export(&self.nav_studio_cfg) {
                self.set_toast(format!("NavMesh export error: {e}"));
            }
        }

        self.animate_frame = cam_animating || kb_moved || any_uploaded || any_fading
            || nav_changed || jobs_changed;
    }
}

impl ApplicationHandler for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            if let Err(e) = self.init_gpu(event_loop) {
                eprintln!("[Studio] Failed to initialize GPU window: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let egui_resp = gpu.egui_state.on_window_event(&gpu.window, &event);
        // egui also marks RedrawRequested itself for repaint. Echoing that
        // event here continuously redraws even when the application is idle.
        if egui_resp.repaint && !matches!(event, WindowEvent::RedrawRequested) {
            gpu.window.request_redraw();
        }
        let egui_wants_kb = self.file_browser.open || gpu.egui_ctx.wants_keyboard_input();

        let win_w = gpu.config.width;
        let win_h = gpu.config.height;

        match event {
            WindowEvent::CloseRequested => {
                self.render_runner.stop();
                self.extractor_runner.stop();
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                    self.cam.clamp(
                        self.source.total_width,
                        self.source.total_height,
                        new_size.width,
                        new_size.height,
                    );
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (nx, ny) = (position.x, position.y);
                if self.spectacle.picking_subrange && self.spectacle.subrange_drag_a.is_some() {
                    let mpt = self.cam.screen_to_map(nx, ny, win_w as f64, win_h as f64);
                    self.spectacle.subrange_drag_b = Some(mpt);
                    gpu.window.request_redraw();
                } else if self.dragging {
                    let dx = nx - self.last_drag_px.0;
                    let dy = ny - self.last_drag_px.1;
                    let dt = self.last_drag_time.elapsed().as_secs_f64().max(0.004);
                    self.cam.cx -= dx / self.cam.zoom;
                    self.cam.cy -= dy / self.cam.zoom;
                    self.cam.vel_x = (-dx / self.cam.zoom) / dt * 0.45;
                    self.cam.vel_y = (-dy / self.cam.zoom) / dt * 0.45;
                    self.cam.fly_target = None;
                    self.cam
                        .clamp(self.source.total_width, self.source.total_height, win_w, win_h);
                    self.last_drag_px = (nx, ny);
                    self.last_drag_time = Instant::now();
                    gpu.window.request_redraw();
                } else if self.show_hud || self.ruler_a.is_some() {
                    gpu.window.request_redraw();
                }
                self.cursor_px = (nx, ny);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if self.file_browser.open || egui_resp.consumed {
                    if state == ElementState::Released && button == MouseButton::Left {
                        self.dragging = false;
                        self.spectacle.subrange_drag_a = None;
                        self.spectacle.subrange_drag_b = None;
                    }
                    return;
                }
                match (button, state) {
                    (MouseButton::Left, ElementState::Pressed) => {
                        if self.spectacle.picking_subrange {
                            let mpt = self.cam.screen_to_map(
                                self.cursor_px.0,
                                self.cursor_px.1,
                                win_w as f64,
                                win_h as f64,
                            );
                            self.spectacle.subrange_drag_a = Some(mpt);
                            self.spectacle.subrange_drag_b = Some(mpt);
                            gpu.window.request_redraw();
                            return;
                        }
                        let shift_held = self.keys_held.contains(&KeyCode::ShiftLeft)
                            || self.keys_held.contains(&KeyCode::ShiftRight);
                        if self.nav.pick_slot.is_some() || shift_held {
                            let mpt = self.cam.screen_to_map(
                                self.cursor_px.0,
                                self.cursor_px.1,
                                win_w as f64,
                                win_h as f64,
                            );
                            let (wx, wy) = self.source.map_px_to_world_cm(mpt.0, mpt.1);
                            if self.inspector_open {
                                self.active_tab = StudioTab::MapNav;
                            }
                            self.nav.set_point_from_click(wx as f32, wy as f32);
                            self.ruler_mode = false;
                            gpu.window.request_redraw();
                            return;
                        }
                        if self.ruler_mode {
                            let mpt = self.cam.screen_to_map(
                                self.cursor_px.0,
                                self.cursor_px.1,
                                win_w as f64,
                                win_h as f64,
                            );
                            if self.ruler_a.is_none() || self.ruler_b.is_some() {
                                self.ruler_a = Some(mpt);
                                self.ruler_b = None;
                            } else {
                                self.ruler_b = Some(mpt);
                                self.ruler_mode = false;
                            }
                            gpu.window.request_redraw();
                            return;
                        }
                        let now = Instant::now();
                        if now.duration_since(self.last_click_time).as_millis() < 280 {
                            let (mx, my) = self.cam.screen_to_map(
                                self.cursor_px.0,
                                self.cursor_px.1,
                                win_w as f64,
                                win_h as f64,
                            );
                            let tz = (self.cam.zoom * 2.4).min(4.0);
                            self.cam.fly_target = Some((mx, my, tz));
                            self.dragging = false;
                        } else {
                            self.dragging = true;
                            self.last_drag_px = self.cursor_px;
                            self.last_drag_time = now;
                            self.cam.vel_x = 0.0;
                            self.cam.vel_y = 0.0;
                            self.cam.fly_target = None;
                        }
                        self.last_click_time = now;
                        gpu.window.request_redraw();
                    }
                    (MouseButton::Left, ElementState::Released) => {
                        if self.spectacle.picking_subrange {
                            if let (Some(a), Some(b)) =
                                (self.spectacle.subrange_drag_a.take(), self.spectacle.subrange_drag_b.take())
                            {
                                let (x0, y0, x1, y1) = LiveSpectacleState::drag_to_tile_range(
                                    &self.source,
                                    a,
                                    b,
                                    self.render_cfg.grid,
                                );
                                self.spectacle.selected_subrange = Some((x0, y0, x1, y1));
                                self.spectacle.picking_subrange = false;
                                self.render_cfg.tile_range = format!("{x0},{y0}..{x1},{y1}");
                                let count = (x1 - x0 + 1) * (y1 - y0 + 1);
                                self.status_toast = Some((
                                    format!("Selected tile region {x0},{y0}..{x1},{y1} ({count} tiles)"),
                                    Instant::now(),
                                ));
                            }
                        }
                        self.dragging = false;
                        gpu.window.request_redraw();
                    }
                    (MouseButton::Right, ElementState::Pressed) => {
                        let mpt = self.cam.screen_to_map(
                            self.cursor_px.0,
                            self.cursor_px.1,
                            win_w as f64,
                            win_h as f64,
                        );
                        if self.ruler_a.is_none() || self.ruler_b.is_some() {
                            self.ruler_a = Some(mpt);
                            self.ruler_b = None;
                        } else {
                            self.ruler_b = Some(mpt);
                        }
                        gpu.window.request_redraw();
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.file_browser.open || egui_resp.consumed {
                    return;
                }
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(pos) => pos.y / 60.0,
                };
                if lines.abs() > 1e-4 {
                    let factor = 1.22f64.powf(lines);
                    self.cam.zoom_at_cursor(
                        factor,
                        self.cursor_px.0,
                        self.cursor_px.1,
                        self.source.total_width,
                        self.source.total_height,
                        win_w,
                        win_h,
                    );
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                if event.state == ElementState::Released {
                    self.keys_held.remove(&code);
                    return;
                }
                if egui_wants_kb {
                    return;
                }
                self.keys_held.insert(code);
                if !event.repeat {
                    let ctrl = self.keys_held.contains(&KeyCode::ControlLeft)
                        || self.keys_held.contains(&KeyCode::ControlRight);
                    match code {
                        KeyCode::Escape => {
                            if self.spectacle.picking_subrange {
                                self.spectacle.cancel_pick();
                            } else if self.nav.pick_slot.is_some() {
                                self.nav.pick_slot = None;
                            } else if self.ruler_a.is_some() || self.ruler_mode {
                                self.ruler_a = None;
                                self.ruler_b = None;
                                self.ruler_mode = false;
                            } else if self.nav.has_route_or_pins() {
                                self.nav.clear_route();
                            } else if self.render_runner.running || self.extractor_runner.running {
                                self.status_toast = Some((
                                    "Background job running: click Stop or close window to exit."
                                        .into(),
                                    Instant::now(),
                                ));
                            } else {
                                event_loop.exit();
                            }
                        }
                        KeyCode::Tab => {
                            if !self.show_hud {
                                self.show_hud = true;
                                self.inspector_open = true;
                            } else {
                                self.inspector_open = !self.inspector_open;
                            }
                        }
                        KeyCode::KeyH => self.show_hud = !self.show_hud,
                        KeyCode::KeyG => self.show_grid = !self.show_grid,
                        KeyCode::KeyN => self.nav.show_navmesh = !self.nav.show_navmesh,
                        KeyCode::KeyP => {
                            if self.inspector_open {
                                self.active_tab = StudioTab::MapNav;
                            }
                            self.nav.show_route_panel = !self.nav.show_route_panel;
                            if self.nav.show_route_panel && self.nav.start_world.is_none() {
                                self.nav.pick_slot = Some(RoutePickSlot::Start);
                                self.ruler_mode = false;
                            } else if !self.nav.show_route_panel {
                                self.nav.pick_slot = None;
                            }
                        }
                        KeyCode::KeyM => {
                            if self.ruler_mode || self.ruler_a.is_some() {
                                self.ruler_a = None;
                                self.ruler_b = None;
                                self.ruler_mode = false;
                            } else {
                                self.ruler_mode = true;
                                self.nav.pick_slot = None;
                            }
                        }
                        KeyCode::KeyR | KeyCode::Home => {
                            self.cam = Camera::fit_workspace(
                                &self.source, win_w, win_h,
                                if self.show_hud && self.inspector_open { self.inspector_width } else { 0. },
                                if self.show_hud { TOP_BAR_HEIGHT } else { 0. },
                                gpu.window.scale_factor(),
                            );
                        }
                        KeyCode::KeyF | KeyCode::F11 => {
                            let fs = gpu.window.fullscreen();
                            gpu.window.set_fullscreen(if fs.is_some() {
                                None
                            } else {
                                Some(Fullscreen::Borderless(None))
                            });
                        }
                        KeyCode::KeyS if ctrl => {
                            self.pending_snapshot = true;
                        }
                        KeyCode::F5 => {
                            gpu.cache.clear_missing();
                            self.status_toast =
                                Some(("Reloaded tile index".into(), Instant::now()));
                        }
                        _ => {}
                    }
                }
                gpu.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let now = Instant::now();
        let moving = self.dragging || self.cam.fly_target.is_some() || !self.keys_held.is_empty();
        // The reader and folder walker send results over channels, not window events.
        // Keep polling until they finish even if the cursor never moves.
        let polling = self.lighting.pending() || self.file_browser.scanning();
        let busy = polling || self.animate_frame || moving || gpu.cache.pending() || gpu.overview_rx.is_some()
            || self.nav.is_busy() || self.spectacle.is_animating(now)
            || self.render_runner.running || self.render_runner.probing
            || self.extractor_runner.running || self.nav_studio_runner.busy;
        // Pointer and keyboard events can still trigger immediate redraws.
        // Poll background workers at a bounded rate instead of spinning.
        let interval_ms = if moving || !(self.render_runner.running || polling) { 16 } else { 33 };
        let next = self.last_frame + std::time::Duration::from_millis(interval_ms);
        let deadline = if busy { Some(next) } else { self.ui_repaint.map(|t| t.max(next)) };
        match deadline {
            Some(when) if when > now => event_loop.set_control_flow(ControlFlow::WaitUntil(when)),
            Some(_) => {
                event_loop.set_control_flow(ControlFlow::Wait);
                gpu.window.request_redraw();
            }
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }
}

fn pick_best_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter> {
    let adapters: Vec<wgpu::Adapter> = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
    adapters
        .into_iter()
        .filter(|a| match surface {
            Some(s) => a.is_surface_supported(s),
            None => true,
        })
        .max_by_key(|a| {
            let info = a.get_info();
            let mut score = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => 1000,
                wgpu::DeviceType::IntegratedGpu => 100,
                wgpu::DeviceType::VirtualGpu => 50,
                _ => 10,
            };
            let n = info.name.to_lowercase();
            if n.contains("9070") || n.contains("radeon rx") || n.contains("rtx") {
                score += 400;
            }
            score
        })
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                force_fallback_adapter: false,
            }))
        })
        .context("No compatible GPU adapter found")
}

fn create_tile_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    tile_bgl: &wgpu::BindGroupLayout,
) -> (wgpu::RenderPipeline, wgpu::Buffer, wgpu::BindGroup, u32) {
    let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
    let uni_size = std::mem::size_of::<TileUniforms>() as u32;
    let uni_stride = (uni_size + align - 1) / align * align;

    let tile_uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_uni_ring"),
        size: (uni_stride as u64) * (MAX_DRAW_SLOTS as u64),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let uni_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tile_uni_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(uni_size as u64),
            },
            count: None,
        }],
    });

    let tile_uni_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tile_uni_bg"),
        layout: &uni_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &tile_uni_buf,
                offset: 0,
                size: wgpu::BufferSize::new(uni_size as u64),
            }),
        }],
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("viewer_tile_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("viewer_shader.wgsl").into()),
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("viewer_tile_pl"),
        bind_group_layouts: &[&uni_bgl, tile_bgl],
        push_constant_ranges: &[],
    });
    let tile_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("viewer_tile_pipe"),
        layout: Some(&pipe_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_tile"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_tile"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    (tile_pipe, tile_uni_buf, tile_uni_bg, uni_stride)
}

fn load_overview_rgba(source: &MapSource, dst: usize) -> Option<Vec<u8>> {
    let ov_path = source.overview_path()?;
    let (w, h, rgba) = decode_rgba8(&ov_path).ok()?;
    let (sw, sh, src_rgba) = if source.layout == MapLayout::Pyramid
        && ov_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.starts_with("000."))
            .unwrap_or(false)
    {
        let span = (1u32 << source.max_zoom) as f64;
        let valid = ((source.grid as f64 / span) * w as f64)
            .round()
            .clamp(1.0, w as f64) as usize;
        let mut crop = vec![0u8; valid * valid * 4];
        for r in 0..valid {
            crop[r * valid * 4..(r + 1) * valid * 4]
                .copy_from_slice(&rgba[r * w as usize * 4..r * w as usize * 4 + valid * 4]);
        }
        (valid, valid, crop)
    } else {
        (w as usize, h as usize, rgba)
    };

    let mut thumb = vec![255u8; dst * dst * 4];
    for y in 0..dst {
        let sy = (y * sh / dst).min(sh.saturating_sub(1));
        for x in 0..dst {
            let sx = (x * sw / dst).min(sw.saturating_sub(1));
            let s = (sy * sw + sx) * 4;
            let d = (y * dst + x) * 4;
            thumb[d..d + 4].copy_from_slice(&src_rgba[s..s + 4]);
        }
    }
    Some(thumb)
}

fn load_overview_texture(
    source: &MapSource,
    ctx: &egui::Context,
    name: &str,
    dst: usize,
) -> Option<egui::TextureHandle> {
    let thumb = load_overview_rgba(source, dst)?;
    let img = egui::ColorImage::from_rgba_unmultiplied([dst, dst], &thumb);
    Some(ctx.load_texture(name, img, egui::TextureOptions::LINEAR))
}

// Decode the overview once off the event thread. A new source drops the
// receiver, so an older decode can never replace the current map.
fn load_map_overview(source: &MapSource) -> Option<Receiver<Vec<u8>>> {
    if source.layout == MapLayout::SingleImage || source.is_live_blueprint {
        return None;
    }
    let source = source.clone();
    let (tx, rx) = crossbeam_channel::bounded(1);
    std::thread::Builder::new().name("map-overview".into()).spawn(move || {
        if let Some(pixels) = load_overview_rgba(&source, 768) {
            let _ = tx.send(pixels);
        }
    }).ok()?;
    Some(rx)
}

fn compute_full_map_uniform(
    source: &MapSource,
    cam: &Camera,
    alpha: f32,
    win_w: f64,
    win_h: f64,
) -> TileUniforms {
    let (sx0, sy0) = cam.map_to_screen(0.0, 0.0, win_w, win_h);
    let (sx1, sy1) = cam.map_to_screen(
        source.total_width as f64,
        source.total_height as f64,
        win_w,
        win_h,
    );
    let ndc_x0 = (sx0 / win_w * 2.0 - 1.0) as f32;
    let ndc_y_top = (1.0 - sy0 / win_h * 2.0) as f32;
    let ndc_w = ((sx1 - sx0) / win_w * 2.0) as f32;
    let ndc_h = ((sy1 - sy0) / win_h * 2.0) as f32;
    TileUniforms {
        ndc_rect: [ndc_x0, ndc_y_top, ndc_w, ndc_h],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        params: [alpha, 0.0, 0.0, 0.0],
    }
}

fn compute_target_zoom_for(source: &MapSource, cam_zoom: f64) -> u32 {
    match source.layout {
        MapLayout::Pyramid => {
            let desired_scale = (1.0 / cam_zoom).max(1.0);
            let down = desired_scale.log2().floor().max(0.0) as u32;
            source.max_zoom.saturating_sub(down)
        }
        MapLayout::FlatGrid | MapLayout::SingleImage => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_tile_draw_cmds(
    source: &MapSource,
    cam: &Camera,
    cache: &mut TileCache,
    spectacle: &LiveSpectacleState,
    target_z: u32,
    win_w: u32,
    win_h: u32,
    now: Instant,
) -> (Vec<DrawCmd>, bool) {
    let (vis_x0, vis_y0) = cam.screen_to_map(0.0, 0.0, win_w as f64, win_h as f64);
    let (vis_x1, vis_y1) = cam.screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);

    // During a live RT blueprint session, NEVER pull stale or mismatched z0..z{max-1} tiles from disk!
    // Draw ONLY the verified leaf tiles (max_zoom) confirmed by this live render session on top of
    // the clean dimmed full-island backdrop (which covers the exact [0..grid] world square).
    if source.is_live_blueprint && source.layout == MapLayout::Pyramid {
        let leaf_z = source.max_zoom;
        let leaf_span = source.tile_size as f64;
        let ltx0 = ((vis_x0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let ltx1 = ((vis_x1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty0 = ((vis_y0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty1 = ((vis_y1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;

        let visible = (ltx1 - ltx0 + 1) as u64 * (lty1 - lty0 + 1) as u64;
        cache.set_live_detail(visible, cam.zoom);
        let mut draw_cmds: Vec<DrawCmd> = Vec::new();
        let mut any_fading = false;
        for &(tx, ty) in spectacle.completed_tiles.union(&spectacle.skipped_tiles) {
            if tx < ltx0 || tx > ltx1 || ty < lty0 || ty > lty1 {
                continue;
            }
            let lk = TileKey {
                z: leaf_z,
                x: tx,
                y: ty,
            };
            cache.request(lk);
            if let Some(t) = cache.touch_and_get(lk) {
                let age = now.saturating_duration_since(t.loaded_at).as_secs_f32();
                let fade = (age / 0.22).clamp(0.0, 1.0);
                let smooth_fade = fade * fade * (3.0 - 2.0 * fade);
                if smooth_fade < 0.999 {
                    any_fading = true;
                }
                if draw_cmds.len() < MAX_DRAW_SLOTS {
                    if let Some(uni) = compute_tile_uniform(
                        source,
                        cam,
                        lk,
                        smooth_fade,
                        win_w as f64,
                        win_h as f64,
                    ) {
                        draw_cmds.push(DrawCmd { key: lk, uni });
                    }
                }
            }
        }
        return (draw_cmds, any_fading);
    }

    // Keep root levels z0..z1 warm when viewing a completed pyramid
    if source.layout == MapLayout::Pyramid {
        for rz in 0..=source.max_zoom.min(1) {
            let g = source.level_grid(rz);
            for ty in 0..g {
                for tx in 0..g {
                    cache.request(TileKey {
                        z: rz,
                        x: tx,
                        y: ty,
                    });
                }
            }
        }
    }

    let scale = source.level_scale(target_z) as f64;
    let tile_span = source.tile_size as f64 * scale;
    let level_g = source.level_grid(target_z);

    let tx0 = ((vis_x0 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
    let tx1 = ((vis_x1 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
    let ty0 = ((vis_y0 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
    let ty1 = ((vis_y1 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;

    let center_tx = (cam.cx / tile_span) as f32;
    let center_ty = (cam.cy / tile_span) as f32;
    let mut vis_tiles: Vec<(u32, u32)> = Vec::new();
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            vis_tiles.push((tx, ty));
        }
    }
    vis_tiles.sort_by(|&(ax, ay), &(bx, by)| {
        let da = (ax as f32 + 0.5 - center_tx).powi(2) + (ay as f32 + 0.5 - center_ty).powi(2);
        let db = (bx as f32 + 0.5 - center_tx).powi(2) + (by as f32 + 0.5 - center_ty).powi(2);
        da.total_cmp(&db)
    });

    let mut ancestors: Vec<TileKey> = Vec::new();
    let mut ancestor_seen: HashSet<TileKey> = HashSet::new();
    let mut foreground: Vec<(TileKey, f32)> = Vec::new();
    let mut any_fading = false;

    for &(tx, ty) in &vis_tiles {
        let key = TileKey {
            z: target_z,
            x: tx,
            y: ty,
        };
        cache.request(key);

        let mut need_ancestor = true;
        if let Some(t) = cache.touch_and_get(key) {
            let age = now.saturating_duration_since(t.loaded_at).as_secs_f32();
            let fade = (age / 0.14).clamp(0.0, 1.0);
            let smooth_fade = fade * fade * (3.0 - 2.0 * fade);
            foreground.push((key, smooth_fade));
            if smooth_fade >= 0.999 {
                need_ancestor = false;
            } else {
                any_fading = true;
            }
        }

        if need_ancestor && source.layout == MapLayout::Pyramid {
            let mut az = target_z;
            let mut ax = tx;
            let mut ay = ty;
            while az > 0 {
                az -= 1;
                ax /= 2;
                ay /= 2;
                let ak = TileKey {
                    z: az,
                    x: ax,
                    y: ay,
                };
                if cache.touch_and_get(ak).is_some() {
                    if ancestor_seen.insert(ak) {
                        ancestors.push(ak);
                    }
                    break;
                }
            }
        }
    }

    // 1-tile prefetch ring around viewport
    if vis_tiles.len() <= 36 {
        let ptx0 = tx0.saturating_sub(1);
        let ptx1 = (tx1 + 1).min(level_g - 1);
        let pty0 = ty0.saturating_sub(1);
        let pty1 = (ty1 + 1).min(level_g - 1);
        for ty in pty0..=pty1 {
            for tx in ptx0..=ptx1 {
                if tx < tx0 || tx > tx1 || ty < ty0 || ty > ty1 {
                    cache.request(TileKey {
                        z: target_z,
                        x: tx,
                        y: ty,
                    });
                }
            }
        }
    }

    // During live RT renders, also project any freshly rendered leaf tiles immediately onto the
    // canvas even when zoomed out (before upper mip levels z0..z{max-1} have been built)!
    let mut live_leaves: Vec<(TileKey, f32)> = Vec::new();
    if spectacle.active && source.root == spectacle.out_dir
        && source.layout == MapLayout::Pyramid
        && target_z < source.max_zoom
    {
        let leaf_z = source.max_zoom;
        let leaf_span = source.tile_size as f64;
        let ltx0 = ((vis_x0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let ltx1 = ((vis_x1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty0 = ((vis_y0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty1 = ((vis_y1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        for &(tx, ty) in spectacle.completed_tiles.union(&spectacle.skipped_tiles) {
            if tx < ltx0 || tx > ltx1 || ty < lty0 || ty > lty1 {
                continue;
            }
            let lk = TileKey {
                z: leaf_z,
                x: tx,
                y: ty,
            };
            cache.request(lk);
            if let Some(t) = cache.touch_and_get(lk) {
                let age = now.saturating_duration_since(t.loaded_at).as_secs_f32();
                let fade = (age / 0.22).clamp(0.0, 1.0);
                let smooth_fade = fade * fade * (3.0 - 2.0 * fade);
                if smooth_fade < 0.999 {
                    any_fading = true;
                }
                live_leaves.push((lk, smooth_fade));
            }
        }
    }

    ancestors.sort_by_key(|k| k.z);
    let mut draw_cmds: Vec<DrawCmd> =
        Vec::with_capacity(ancestors.len() + foreground.len() + live_leaves.len());
    for ak in ancestors {
        if draw_cmds.len() >= MAX_DRAW_SLOTS {
            break;
        }
        if let Some(uni) =
            compute_tile_uniform(source, cam, ak, 1.0, win_w as f64, win_h as f64)
        {
            draw_cmds.push(DrawCmd { key: ak, uni });
        }
    }
    for (fk, alpha) in foreground {
        if draw_cmds.len() >= MAX_DRAW_SLOTS {
            break;
        }
        if let Some(uni) =
            compute_tile_uniform(source, cam, fk, alpha, win_w as f64, win_h as f64)
        {
            draw_cmds.push(DrawCmd { key: fk, uni });
        }
    }
    for (lk, alpha) in live_leaves {
        if draw_cmds.len() >= MAX_DRAW_SLOTS {
            break;
        }
        if let Some(uni) =
            compute_tile_uniform(source, cam, lk, alpha, win_w as f64, win_h as f64)
        {
            draw_cmds.push(DrawCmd { key: lk, uni });
        }
    }

    (draw_cmds, any_fading)
}

fn compute_tile_uniform(
    source: &MapSource,
    cam: &Camera,
    key: TileKey,
    alpha: f32,
    win_w: f64,
    win_h: f64,
) -> Option<TileUniforms> {
    let scale = source.level_scale(key.z) as f64;
    let tile_map_px = source.tile_size as f64 * scale;
    let mx0 = key.x as f64 * tile_map_px;
    let my0 = key.y as f64 * tile_map_px;
    let mx1 = mx0 + tile_map_px;
    let my1 = my0 + tile_map_px;

    let cx0 = mx0.max(0.0);
    let cy0 = my0.max(0.0);
    let cx1 = mx1.min(source.total_width as f64);
    let cy1 = my1.min(source.total_height as f64);
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }

    let u0 = ((cx0 - mx0) / tile_map_px) as f32;
    let v0 = ((cy0 - my0) / tile_map_px) as f32;
    let u1 = ((cx1 - mx0) / tile_map_px) as f32;
    let v1 = ((cy1 - my0) / tile_map_px) as f32;

    let (sx0, sy0) = cam.map_to_screen(cx0, cy0, win_w, win_h);
    let (sx1, sy1) = cam.map_to_screen(cx1, cy1, win_w, win_h);

    let ndc_x0 = (sx0 / win_w * 2.0 - 1.0) as f32;
    let ndc_y_top = (1.0 - sy0 / win_h * 2.0) as f32;
    let ndc_w = ((sx1 - sx0) / win_w * 2.0) as f32;
    let ndc_h = ((sy1 - sy0) / win_h * 2.0) as f32;

    Some(TileUniforms {
        ndc_rect: [ndc_x0, ndc_y_top, ndc_w, ndc_h],
        uv_rect: [u0, v0, u1, v1],
        params: [alpha, 0.0, 0.0, 0.0],
    })
}

fn draw_coord_grid(
    painter: &egui::Painter,
    source: &MapSource,
    cam: &Camera,
    win_w: f64,
    win_h: f64,
    ppp: f64,
    left_inset: f32,
) {
    let meters_per_px = (source.cm_per_pixel as f64 * 0.01) / cam.zoom;
    let target_spacing_m = meters_per_px * 180.0;
    let step_m = [10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0]
        .into_iter()
        .find(|&s| s >= target_spacing_m)
        .unwrap_or(2000.0);

    let (mx0, my0) = cam.screen_to_map(0.0, 0.0, win_w, win_h);
    let (mx1, my1) = cam.screen_to_map(win_w, win_h, win_w, win_h);
    let (wx0_cm, wy0_cm) = source.map_px_to_world_cm(mx0, my0);
    let (wx1_cm, wy1_cm) = source.map_px_to_world_cm(mx1, my1);

    let x_start = ((wx0_cm * 0.01) / step_m).floor() as i64;
    let x_end = ((wx1_cm * 0.01) / step_m).ceil() as i64;
    let y_start = ((wy0_cm * 0.01) / step_m).floor() as i64;
    let y_end = ((wy1_cm * 0.01) / step_m).ceil() as i64;

    let stroke = egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 42));
    let txt_col = egui::Color32::from_rgba_unmultiplied(220, 238, 255, 175);
    let world_w_m = source.world_span_meters();
    let ox_m = source.world_min[0] as f64 * 0.01;
    let oy_m = source.world_min[1] as f64 * 0.01;

    for gx in x_start..=x_end {
        let xm = gx as f64 * step_m;
        let mx = ((xm - ox_m) / world_w_m) * source.total_width as f64;
        let (sx, _) = cam.map_to_screen(mx, 0.0, win_w, win_h);
        let lx = (sx / ppp) as f32;
        painter.line_segment(
            [egui::pos2(lx, 0.0), egui::pos2(lx, (win_h / ppp) as f32)],
            stroke,
        );
        if lx >= left_inset + 6.0 {
            painter.text(
                egui::pos2(lx + 3.0, TOP_BAR_HEIGHT + 6.0),
                egui::Align2::LEFT_TOP,
                format!("{xm:+.0}m"),
                egui::FontId::monospace(10.0),
                txt_col,
            );
        }
    }
    for gy in y_start..=y_end {
        let ym = gy as f64 * step_m;
        let my = ((ym - oy_m) / world_w_m) * source.total_height as f64;
        let (_, sy) = cam.map_to_screen(0.0, my, win_w, win_h);
        let ly = (sy / ppp) as f32;
        painter.line_segment(
            [egui::pos2(0.0, ly), egui::pos2((win_w / ppp) as f32, ly)],
            stroke,
        );
        if ly >= TOP_BAR_HEIGHT + 16.0 {
            painter.text(
                egui::pos2(left_inset + 8.0, ly + 2.0),
                egui::Align2::LEFT_TOP,
                format!("{ym:+.0}m"),
                egui::FontId::monospace(10.0),
                txt_col,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_ruler(
    painter: &egui::Painter,
    source: &MapSource,
    cam: &Camera,
    a: (f64, f64),
    b: (f64, f64),
    win_w: f64,
    win_h: f64,
    ppp: f64,
) {
    let (sax, say) = cam.map_to_screen(a.0, a.1, win_w, win_h);
    let (sbx, sby) = cam.map_to_screen(b.0, b.1, win_w, win_h);
    let pa = egui::pos2((sax / ppp) as f32, (say / ppp) as f32);
    let pb = egui::pos2((sbx / ppp) as f32, (sby / ppp) as f32);

    let (awx, awy) = source.map_px_to_world_cm(a.0, a.1);
    let (bwx, bwy) = source.map_px_to_world_cm(b.0, b.1);
    let dx_m = (bwx - awx) * 0.01;
    let dy_m = (bwy - awy) * 0.01;
    let dist_m = (dx_m * dx_m + dy_m * dy_m).sqrt();
    let bearing = (dx_m.atan2(-dy_m).to_degrees() + 360.0) % 360.0;

    painter.line_segment(
        [pa, pb],
        egui::Stroke::new(4.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 160)),
    );
    painter.line_segment(
        [pa, pb],
        egui::Stroke::new(2.0, egui::Color32::from_rgb(255, 224, 90)),
    );
    painter.circle_filled(pa, 4.5, egui::Color32::from_rgb(255, 224, 90));
    painter.circle_filled(pb, 4.5, egui::Color32::from_rgb(90, 235, 255));

    let mid = egui::pos2((pa.x + pb.x) * 0.5, (pa.y + pb.y) * 0.5 - 12.0);
    let label = if dist_m >= 1000.0 {
        format!("{:.3} km  ({:.0} deg)", dist_m * 0.001, bearing)
    } else {
        format!("{:.1} m  ({:.0} deg)", dist_m, bearing)
    };
    let galley = painter.layout_no_wrap(
        label,
        egui::FontId::proportional(13.0),
        egui::Color32::from_rgb(255, 245, 200),
    );
    let bg = egui::Rect::from_center_size(mid, galley.size() + egui::vec2(12.0, 6.0));
    painter.rect_filled(bg, 5.0, egui::Color32::from_rgba_unmultiplied(12, 18, 28, 220));
    painter.galley(bg.min + egui::vec2(6.0, 3.0), galley, egui::Color32::WHITE);
}

fn readback_buffer_to_png(
    device: &wgpu::Device,
    buf: wgpu::Buffer,
    win_w: u32,
    win_h: u32,
    bpr: u32,
    fmt: wgpu::TextureFormat,
    out_file: &Path,
) -> Result<()> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .context("GPU readback channel dropped")?
        .context("GPU readback map failed")?;
    let mapped = slice.get_mapped_range();
    let is_bgra = matches!(
        fmt,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let mut rgb = vec![0u8; (win_w as usize) * (win_h as usize) * 3];
    for y in 0..win_h as usize {
        let row = &mapped[y * bpr as usize..y * bpr as usize + (win_w as usize) * 4];
        for x in 0..win_w as usize {
            let o = (y * win_w as usize + x) * 3;
            if is_bgra {
                rgb[o] = row[x * 4 + 2];
                rgb[o + 1] = row[x * 4 + 1];
                rgb[o + 2] = row[x * 4];
            } else {
                rgb[o] = row[x * 4];
                rgb[o + 1] = row[x * 4 + 1];
                rgb[o + 2] = row[x * 4 + 2];
            }
        }
    }
    drop(mapped);
    buf.unmap();
    buf.destroy();
    save_png_rgb8(out_file, &rgb, win_w, win_h)?;
    Ok(())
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

/// Renders real offscreen GPU frames using the exact wgpu tile pipeline + egui Studio UI
/// for deterministic visual verification and smoke screenshots!
pub fn render_smoke_screenshots(
    out_dir: &Path,
    source: &MapSource,
    navmesh_path: Option<PathBuf>,
    tools: &DiscoveredTools,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir)?;
    let win_w = 1600u32;
    let win_h = 960u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pick_best_adapter(&instance, None)?;
    println!("[Smoke] Adapter: {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("smoke_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
        },
        None,
    ))?;

    let mut cache = TileCache::new(&device, source.clone(), 1024, 4);
    let (tile_pipe, tile_uni_buf, tile_uni_bg, uni_stride) =
        create_tile_pipeline(&device, format, cache.tile_bind_group_layout());

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("smoke_target"),
        size: wgpu::Extent3d {
            width: win_w,
            height: win_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let egui_ctx = egui::Context::default();
    apply_studio_theme(&egui_ctx);
    let mut egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

    let minimap_tex = load_overview_texture(source, &egui_ctx, "minimap_overview", 384);

    // Preload the image or z0 and z1 tiles for the offscreen screenshots.
    if let Some(path) = &source.single_file {
        cache.upload_tile_sync(&device, &queue, TileKey { z: 0, x: 0, y: 0 }, path);
    } else if source.layout == MapLayout::Pyramid {
        for z in 0..=source.max_zoom.min(1) {
            let g = source.level_grid(z);
            for ty in 0..g {
                for tx in 0..g {
                    let p = source.tile_path(z, tx, ty);
                    if p.is_file() {
                        cache.upload_tile_sync(&device, &queue, TileKey { z, x: tx, y: ty }, &p);
                    }
                }
            }
        }
    }

    let mut nav = NavOverlayState::new(None);
    if let Some(np) = navmesh_path {
        if nav.load_sync(&egui_ctx, np) {
            // Compute a real water-aware route (Waterfalls -> SW Compound)
            if let Some(nm) = nav.navmesh.as_ref() {
                let start = [347_472.0f32, -168_249.0];
                let goal = [-359_664.0f32, 298_704.0];
                nav.start_world = Some(start);
                nav.goal_world = Some(goal);
                nav.active_route = nm.find_route(start, goal, isle_navmesh::WaterMode::Normal);
            }
        }
    }

    let mut render_cfg = RenderConfig::new(&tools.repo_root, tools.renderer_bin.clone());
    render_cfg.grid = source.grid;
    render_cfg.tile_size = source.tile_size;
    render_cfg.grid_preset = match source.grid {
        4 => render_runner::GridPreset::FastPreview4,
        16 => render_runner::GridPreset::Medium16,
        38 => render_runner::GridPreset::High38,
        75 => render_runner::GridPreset::Ultra75,
        _ => render_runner::GridPreset::Custom,
    };
    let gpu_devices = vec![
        GpuDeviceInfo {
            id: "Vulkan:1002:7550:AMD Radeon RX 9070 XT (RADV GFX1201)".into(),
            name: "AMD Radeon RX 9070 XT (RADV GFX1201)".into(),
            backend: "Vulkan".into(),
            is_discrete: true,
            is_igpu: false,
            has_hw_rt: true,
            recommended: true,
        },
        GpuDeviceInfo {
            id: "Vulkan:1002:164e:AMD Ryzen 7 7800X3D 8-Core Processor (RADV RAPHAEL_MENDOCINO)".into(),
            name: "AMD Ryzen 7 7800X3D 8-Core Processor (RADV RAPHAEL_MENDOCINO)".into(),
            backend: "Vulkan".into(),
            is_discrete: false,
            is_igpu: true,
            has_hw_rt: true,
            recommended: false,
        },
    ];
    let mut extractor_cfg = ExtractorUiConfig::new(tools);
    let extractor_runner = ExtractorRunner::new();
    let mut nav_studio_cfg = NavStudioConfig::new(&tools.repo_root);
    let nav_studio_runner = NavStudioRunner::new();
    let mut browser = FileBrowserModal::new(tools.repo_root.clone());
    let discovered_maps = scan_map_sources(&tools.repo_root);
    let discovered_scenes = scan_scene_dirs(&tools.repo_root);
    let discovered_navmeshes = scan_navmesh_files(&tools.repo_root);
    let mut map_path_input = source.single_file.as_ref().unwrap_or(&source.root).to_string_lossy().to_string();

    let mut saved = Vec::new();

    // Helper closure to render one full GPU frame (tiles + Studio egui UI) into a PNG file
    let mut render_shot = |filename: &str,
                           mut active_tab: StudioTab,
                           product: RenderProduct,
                           cam: &Camera,
                           spectacle: &mut LiveSpectacleState,
                           nav_ref: &mut NavOverlayState,
                           show_grid: bool|
     -> Result<PathBuf> {
        render_cfg.product = product;
        let now = Instant::now();
        let target_z = compute_target_zoom_for(source, cam.zoom);

        // Synchronously load visible target_z tiles for crisp full-res screenshots
        if source.layout == MapLayout::Pyramid {
            let scale = source.level_scale(target_z) as f64;
            let tile_span = source.tile_size as f64 * scale;
            let lg = source.level_grid(target_z);
            let (vx0, vy0) = cam.screen_to_map(0.0, 0.0, win_w as f64, win_h as f64);
            let (vx1, vy1) = cam.screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);
            let tx0 = ((vx0 / tile_span).floor() as isize).clamp(0, lg as isize - 1) as u32;
            let tx1 = ((vx1 / tile_span).floor() as isize).clamp(0, lg as isize - 1) as u32;
            let ty0 = ((vy0 / tile_span).floor() as isize).clamp(0, lg as isize - 1) as u32;
            let ty1 = ((vy1 / tile_span).floor() as isize).clamp(0, lg as isize - 1) as u32;
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let k = TileKey {
                        z: target_z,
                        x: tx,
                        y: ty,
                    };
                    if cache.get(k).is_none() {
                        let p = source.tile_path(target_z, tx, ty);
                        if p.is_file() {
                            cache.upload_tile_sync(&device, &queue, k, &p);
                        }
                    }
                }
            }
        }

        cache.begin_frame();
        let (draw_cmds, _) =
            collect_tile_draw_cmds(source, cam, &mut cache, spectacle, target_z, win_w, win_h, now);
        for (i, cmd) in draw_cmds.iter().enumerate() {
            let offset = (i as u64) * (uni_stride as u64);
            queue.write_buffer(&tile_uni_buf, offset, bytemuck::bytes_of(&cmd.uni));
        }

        // Run 2 warm-up egui passes so layouts settle crisply
        let mut final_output = None;
        for _ in 0..2 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(win_w as f32, win_h as f32),
                )),
                ..Default::default()
            };
            let (res_tiles, cache_mb_used, inflight) = cache.stats();
            let screen_cm_per_px = source.cm_per_pixel as f64 / cam.zoom;
            let mut inspector_open = true;
            let mut show_hud = true;
            let mut grid_flag = show_grid;
            let mut ruler_mode = false;
            let mut ruler_a = None;
            let mut ruler_b = None;
            let mut ui_actions = StudioUiActions::default();

            let (vis_x0, vis_y0) = cam.screen_to_map(0.0, 0.0, win_w as f64, win_h as f64);
            let (vis_x1, vis_y1) =
                cam.screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);
            let (vwx0, vwy0) = source.map_px_to_world_cm(vis_x0, vis_y0);
            let (vwx1, vwy1) = source.map_px_to_world_cm(vis_x1, vis_y1);
            let view_bounds = [vwx0 as f32, vwy0 as f32, vwx1 as f32, vwy1 as f32];

            let out = egui_ctx.run(raw_input, |ctx| {
                if nav_ref.show_navmesh {
                    let painter = ctx.layer_painter(egui::LayerId::background());
                    nav_ref.draw_navmesh_overlay(
                        &painter,
                        source,
                        cam,
                        win_w as f64,
                        win_h as f64,
                        1.0,
                    );
                }
                if grid_flag {
                    let painter = ctx.layer_painter(egui::LayerId::background());
                    draw_coord_grid(
                        &painter,
                        source,
                        cam,
                        win_w as f64,
                        win_h as f64,
                        1.0,
                        INSPECTOR_WIDTH,
                    );
                }
                {
                    let painter = ctx.layer_painter(egui::LayerId::background());
                    spectacle.draw_canvas_overlay(
                        &painter,
                        source,
                        cam,
                        win_w as f64,
                        win_h as f64,
                        1.0,
                        now,
                        render_cfg.grid,
                    );
                }
                if nav_ref.has_route_or_pins() {
                    let painter = ctx.layer_painter(egui::LayerId::background());
                    nav_ref.draw_route_overlay(
                        &painter,
                        source,
                        cam,
                        win_w as f64,
                        win_h as f64,
                        1.0,
                    );
                }
                draw_top_bar(
                    ctx,
                    &mut active_tab,
                    source,
                    target_z,
                    screen_cm_per_px,
                    cam.zoom,
                    120.0,
                    cache_mb_used,
                    res_tiles,
                    inflight,
                    &mut inspector_open,
                    &mut show_hud,
                    &mut grid_flag,
                    nav_ref,
                    &mut ui_actions,
                );
                let actual_sidebar_w = draw_left_inspector(
                    ctx,
                    &mut active_tab,
                    source,
                    &mut map_path_input,
                    &discovered_maps,
                    &discovered_scenes,
                    &discovered_navmeshes,
                    tools,
                    nav_ref,
                    &mut render_cfg,
                    &gpu_devices,
                    None,
                    false,
                    spectacle.active,
                    spectacle,
                    &mut extractor_cfg,
                    &extractor_runner,
                    &mut nav_studio_cfg,
                    &nav_studio_runner,
                    &mut grid_flag,
                    &mut ruler_mode,
                    &mut ruler_a,
                    &mut ruler_b,
                    view_bounds,
                    &mut browser,
                    &mut ui_actions,
                );
                spectacle.draw_telemetry_pill(ctx, now, actual_sidebar_w);
                spectacle.draw_log_drawer(ctx, actual_sidebar_w);

                let pf_coords = glass_panel_frame(ctx);
                egui::Area::new(egui::Id::new("coords_hud"))
                    .order(egui::Order::Foreground)
                    .fade_in(false)
                    .anchor(
                        egui::Align2::LEFT_BOTTOM,
                        egui::vec2(actual_sidebar_w + 12.0, -12.0),
                    )
                    .show(ctx, |ui| {
                        pf_coords.show(ui, |ui| {
                            let (cwx, cwy) = source.map_px_to_world_cm(cam.cx, cam.cy);
                            let label = format!("X  {:+.0} m     Y  {:+.0} m", cwx * 0.01, cwy * 0.01);
                            ui.add(egui::Label::new(egui::RichText::new(label)
                                .small().color(studio_ui::MUTED)).extend());
                        });
                    });

                if let Some(mm) = &minimap_tex {
                    let pf = glass_panel_frame(ctx);
                    egui::Area::new(egui::Id::new("minimap_hud"))
                        .order(egui::Order::Foreground)
                        .fade_in(false)
                        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
                        .show(ctx, |ui| {
                            pf.show(ui, |ui| {
                                let sz = egui::vec2(196.0, 196.0);
                                let (rect, _) = ui.allocate_exact_size(sz, egui::Sense::hover());
                                ui.painter().image(
                                    mm.id(),
                                    rect,
                                    egui::Rect::from_min_max(
                                        egui::pos2(0.0, 0.0),
                                        egui::pos2(1.0, 1.0),
                                    ),
                                    egui::Color32::WHITE,
                                );
                                spectacle.draw_minimap_overlay(ui.painter(), rect, now);
                                if nav_ref.has_route_or_pins() {
                                    nav_ref.draw_route_on_minimap(ui.painter(), rect, source);
                                }
                                let u0 = (vis_x0 / source.total_width.max(1) as f64)
                                    .clamp(0.0, 1.0) as f32;
                                let v0 = (vis_y0 / source.total_height.max(1) as f64)
                                    .clamp(0.0, 1.0) as f32;
                                let u1 = (vis_x1 / source.total_width.max(1) as f64)
                                    .clamp(0.0, 1.0) as f32;
                                let v1 = (vis_y1 / source.total_height.max(1) as f64)
                                    .clamp(0.0, 1.0) as f32;
                                let min_p = egui::pos2(
                                    rect.left() + u0 * rect.width(),
                                    rect.top() + v0 * rect.height(),
                                );
                                let max_p = egui::pos2(
                                    (rect.left() + u1 * rect.width()).max(min_p.x + 4.0),
                                    (rect.top() + v1 * rect.height()).max(min_p.y + 4.0),
                                );
                                ui.painter().rect_stroke(
                                    egui::Rect::from_min_max(min_p, max_p),
                                    1.0,
                                    egui::Stroke::new(1.8, egui::Color32::from_rgb(255, 220, 80)),
                                    egui::StrokeKind::Middle,
                                );
                            });
                        });
                }
            });
            for (id, delta) in &out.textures_delta.set {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
            final_output = Some(out);
        }

        let full_output = final_output.unwrap();
        let tris = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [win_w, win_h],
            pixels_per_point: full_output.pixels_per_point,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smoke_enc"),
        });
        egui_renderer.update_buffers(&device, &queue, &mut encoder, &tris, &screen_desc);

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smoke_tiles_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.004,
                            g: 0.009,
                            b: 0.012,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&tile_pipe);
            for (i, cmd) in draw_cmds.iter().enumerate() {
                if let Some(tile) = cache.get(cmd.key) {
                    let dyn_off = (i as u32) * uni_stride;
                    pass.set_bind_group(0, &tile_uni_bg, &[dyn_off]);
                    pass.set_bind_group(1, &tile.bind_group, &[]);
                    pass.draw(0..6, 0..1);
                }
            }
        }
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smoke_egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            let mut pass = pass.forget_lifetime();
            egui_renderer.render(&mut pass, &tris, &screen_desc);
        }

        let unpadded = win_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let bpr = (unpadded + align - 1) / align * align;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smoke_readback"),
            size: (bpr as u64) * (win_h as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(win_h),
                },
            },
            wgpu::Extent3d {
                width: win_w,
                height: win_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let out_file = out_dir.join(filename);
        readback_buffer_to_png(&device, buf, win_w, win_h, bpr, format, &out_file)?;
        for id in &full_output.textures_delta.free {
            egui_renderer.free_texture(id);
        }
        Ok(out_file)
    };

    // Shot 1: RT Render + Live Tile Rendering Spectacle zoomed around Dome macro-block!
    let mut spec = LiveSpectacleState::new();
    spec.seed_demo_spectacle(
        &source.root,
        source.grid,
        source.tile_size,
        source.max_zoom,
        Instant::now(),
    );
    spec.show_log_drawer = true;
    let mut cam_dome = Camera::fit_full(source.total_width, source.total_height, win_w, win_h);
    if let Some(blk) = spec.active_block {
        let g = source.grid.max(1) as f64;
        cam_dome.cx = ((blk.x0 as f64 + blk.x1 as f64 + 1.0) * 0.5 / g) * source.total_width as f64;
        cam_dome.cy = ((blk.y0 as f64 + blk.y1 as f64 + 1.0) * 0.5 / g) * source.total_height as f64;
        // Slightly offset right so Dome sits centered in unobstructed canvas right of sidebar
        let span_px = (4.5 / g) * source.total_width as f64;
        cam_dome.zoom = ((win_w as f64 - INSPECTOR_WIDTH as f64) * 0.65 / span_px).clamp(0.01, 1.5);
        cam_dome.cx -= (INSPECTOR_WIDTH as f64 * 0.5) / cam_dome.zoom;
    }
    nav.show_navmesh = false;
    let saved_route = nav.active_route.take();
    let saved_start = nav.start_world.take();
    let saved_goal = nav.goal_world.take();
    saved.push(render_shot(
        "studio_live_spectacle.png",
        StudioTab::RtRender,
        RenderProduct::Tiles,
        &cam_dome,
        &mut spec,
        &mut nav,
        false,
    )?);

    // Shot 2: Map & Nav tab with NavMesh overlay + Water-aware route over full island!
    let mut idle_spec = LiveSpectacleState::new();
    nav.show_navmesh = true;
    nav.show_route_panel = true;
    nav.active_route = saved_route;
    nav.start_world = saved_start;
    nav.goal_world = saved_goal;
    let cam_island = Camera::fit_workspace(source, win_w, win_h, INSPECTOR_WIDTH, TOP_BAR_HEIGHT, 1.);
    saved.push(render_shot(
        "studio_map_nav.png",
        StudioTab::MapNav,
        RenderProduct::Tiles,
        &cam_island,
        &mut idle_spec,
        &mut nav,
        true,
    )?);

    // Shot 3: Extract & Export tab
    saved.push(render_shot(
        "studio_extract_tab.png",
        StudioTab::ExtractExport,
        RenderProduct::Tiles,
        &cam_island,
        &mut idle_spec,
        &mut nav,
        false,
    )?);

    // Shot 4: NavMesh Studio tab cleanly showing Build + Open-Format Export
    saved.push(render_shot(
        "studio_navmesh_tab.png",
        StudioTab::NavMeshStudio,
        RenderProduct::Tiles,
        &cam_island,
        &mut idle_spec,
        &mut nav,
        false,
    )?);

    nav.show_navmesh = false;
    for (name, product) in [
        ("studio_render.png", RenderProduct::Image),
        ("studio_depth.png", RenderProduct::Depth),
    ] {
        saved.push(render_shot(
            name, StudioTab::RtRender, product, &cam_island, &mut idle_spec, &mut nav, false,
        )?);
    }
    Ok(saved)
}

pub fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    if cli.check_package { return portable::check(); }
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
            .unwrap_or_else(|| MapSource::empty_gateway(tools.repo_root.join("output").join("gateway_z7")))
    };

    let initial_tab = match cli.tab.as_deref() {
        Some("map") => StudioTab::MapNav,
        Some("render") | Some("rt") => StudioTab::RtRender,
        Some("extract") => StudioTab::ExtractExport,
        Some("navmesh") => StudioTab::NavMeshStudio,
        _ => {
            if source.is_live_blueprint {
                StudioTab::RtRender
            } else {
                StudioTab::MapNav
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::is_likely_igpu;
    use crate::encode::{
        EncodeOptions, OutputFormat, blit_downsample_2x2_quadrant, load_tile_rgb8, save_rgb8,
        save_rgb8_atomic,
    };
    use crate::pyramid_builder::{PyramidBuildConfig, build_pyramid_and_overview, pyramid_tile_path};
    use crate::render_runner::{RenderEvent, parse_devices_array, parse_event_line};

    #[test]
    fn parses_all_rt_jsonl_events_and_devices() {
        let dev_line = r#"@@ISLE_EVENT@@ {"event":"devices","devices":[{"id":"Vulkan:1002:7550:RX9070XT","name":"AMD Radeon RX 9070 XT","backend":"Vulkan","is_discrete":true,"is_igpu":false,"has_hw_rt":true,"recommended":true},{"id":"Vulkan:1002:164e:iGPU","name":"AMD Ryzen 7 7800X3D","backend":"Vulkan","is_discrete":false,"is_igpu":true,"has_hw_rt":true}]}"#;
        match parse_event_line(dev_line).expect("devices event") {
            RenderEvent::Devices { devices } => {
                assert_eq!(devices.len(), 2);
                assert!(
                    devices[0].is_discrete
                        && !devices[0].is_igpu
                        && devices[0].has_hw_rt
                        && devices[0].recommended
                );
                assert!(devices[1].is_igpu);
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Verify LightingPreset defaults match renderer/src/main.rs exactly
        assert_eq!(render_runner::LightingPreset::Reference.defaults(), (47.0, 225.0, 1.82, 1.06));
        assert_eq!(render_runner::LightingPreset::GoldenHour.defaults(), (19.0, 240.0, 2.08, 1.12));
        assert_eq!(render_runner::LightingPreset::Dramatic.defaults(), (28.0, 215.0, 1.94, 1.08));
        assert_eq!(render_runner::LightingPreset::Overcast.defaults(), (56.0, 225.0, 1.98, 0.96));

        let raw_arr = r#"[{"id":"Vulkan:0","name":"NVIDIA GeForce RTX 4090","backend":"Vulkan","is_discrete":true,"has_hw_rt":true,"recommended":true}]"#;
        let devs = parse_devices_array(raw_arr).expect("plain array parse");
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].backend, "Vulkan");
        assert!(devs[0].is_discrete && devs[0].has_hw_rt && devs[0].recommended);

        let init_line = r#"@@ISLE_EVENT@@ {"event":"init","grid":75,"tile_size":2048,"max_zoom":7,"total_tiles":5625,"device_name":"AMD Radeon RX 9070 XT (Vulkan)"}"#;
        assert!(matches!(
            parse_event_line(init_line),
            Some(RenderEvent::Init {
                grid: Some(75),
                tile_size: Some(2048),
                max_zoom: Some(7),
                total_tiles: Some(5625),
                ..
            })
        ));

        let blk_line = r#"@@ISLE_EVENT@@ {"event":"block_loading","bx":2,"by":3,"block_size":8,"tx0":16,"ty0":24,"tx1":23,"ty1":31}"#;
        assert!(matches!(
            parse_event_line(blk_line),
            Some(RenderEvent::BlockLoading {
                x0: 16,
                y0: 24,
                x1: 23,
                y1: 31,
                ..
            })
        ));

        let start_line = r#"@@ISLE_EVENT@@ {"event":"tile_start","tx":10,"ty":13,"zoom":7}"#;
        assert_eq!(
            parse_event_line(start_line),
            Some(RenderEvent::TileStart {
                tx: 10,
                ty: 13,
                zoom: 7
            })
        );

        let done_line = r#"@@ISLE_EVENT@@ {"event":"tile_done","tx":10,"ty":13,"zoom":7,"path":"tiles/z7/013/010.jxl","secs":0.42,"eta_s":84.5,"bytes":451234}"#;
        match parse_event_line(done_line).expect("tile_done") {
            RenderEvent::TileDone {
                tx,
                ty,
                zoom,
                path,
                elapsed_s,
                eta_s,
                skipped,
                ..
            } => {
                assert_eq!((tx, ty, zoom), (10, 13, 7));
                assert_eq!(path, "tiles/z7/013/010.jxl");
                assert!((elapsed_s - 0.42).abs() < 1e-3);
                assert_eq!(eta_s, Some(84.5));
                assert!(!skipped);
            }
            other => panic!("unexpected: {other:?}"),
        }

        let skip_line = r#"@@ISLE_EVENT@@ {"event":"tile_skipped","tx":11,"ty":13,"zoom":7,"path":"tiles/z7/013/011.jxl"}"#;
        assert!(matches!(
            parse_event_line(skip_line),
            Some(RenderEvent::TileSkipped { tx: 11, ty: 13, .. })
        ));

        let err_line = r#"@@ISLE_EVENT@@ {"event":"error","message":"Out of VRAM","fatal":true}"#;
        assert!(matches!(
            parse_event_line(err_line),
            Some(RenderEvent::Error { fatal: true, .. })
        ));

        let fin_line = r#"@@ISLE_EVENT@@ {"event":"finished","rendered":256,"skipped":12,"elapsed_s":112.5}"#;
        assert!(matches!(
            parse_event_line(fin_line),
            Some(RenderEvent::Finished {
                completed: 256,
                skipped: 12,
                ..
            })
        ));

        assert!(parse_event_line("Regular renderer log line without prefix").is_none());
    }

    #[test]
    fn zoom_work_outlives_the_last_tile_and_survives_out_of_order_events() {
        let mut live = LiveSpectacleState::new();
        live.begin_session(PathBuf::new(), 4, 2048, 2, 16, "Auto".into());
        live.completed_count = 16;
        for count in [0, 3, 2] {
            let line = format!(r#"@@ISLE_EVENT@@ {{"event":"stage","step":3,"name":"Building zoom levels","completed":{count},"total":5}}"#);
            live.apply_event(&parse_event_line(&line).unwrap(), Instant::now());
        }
        assert_eq!(live.stage_counts, Some((3, 5)));
        assert!(live.active && !live.succeeded);
        live.mark_exited(false, false, Some(1), Instant::now());
        assert!(!live.active && !live.succeeded);
    }

    #[test]
    fn image_progress_does_not_reuse_tile_counts_or_area_selection() {
        let mut live = LiveSpectacleState::new();
        live.begin_session(PathBuf::new(), 4, 2048, 2, 16, "Auto".into());
        live.completed_tiles.insert((1, 1));
        live.picking_subrange = true;
        live.begin_image("Exporting depth map");
        assert!(live.active && live.visible_pill && !live.picking_subrange);
        assert!(live.completed_tiles.is_empty() && live.total_count == 0);
        let event = parse_event_line(
            r#"@@ISLE_EVENT@@ {"event":"depth_progress","completed":2,"total":4}"#,
        ).unwrap();
        live.apply_event(&event, Instant::now());
        assert_eq!(live.stage_counts, Some((2, 4)));
        let event = parse_event_line(
            r#"@@ISLE_EVENT@@ {"event":"depth_progress","saving":true,"completed":8192,"total":32768}"#,
        ).unwrap();
        live.apply_event(&event, Instant::now());
        assert!(live.phase.contains("Saving"));
        assert_eq!(live.stage_counts, Some((8192, 32768)));
        live.mark_exited(false, true, None, Instant::now());
        assert!(!live.active && live.last_error.is_none());

        let mut cfg = RenderConfig::new(Path::new("."), None);
        assert_eq!(cfg.image_filename().as_deref(), Some("preview_4096.png"));
        assert!(cfg.build_image_args().windows(2).any(|a| a == ["--preview", "4096"]));
        cfg.product = RenderProduct::Depth;
        assert_eq!(cfg.image_filename().as_deref(), Some("depth_4096.png"));
        for size in [2048, 4096, 8192, 16384, 32768] {
            cfg.depth_size = size;
            let file = cfg.image_filename().unwrap();
            assert!(crate::map_source::DEPTH_FILES.contains(&file.as_str()));
            assert!(cfg.build_image_args().windows(2).any(|a| a[0] == "--depth-map" && a[1] == size.to_string()));
        }
        cfg.grass = false;
        assert!(cfg.build_image_args().iter().any(|a| a == "--no-grass"));
        cfg.output_format = OutputFormat::Png;
        cfg.sync_default_out_dir(Path::new("."));
        assert!(cfg.out_dir.ends_with("gateway_z7_png"));
    }

    #[test]
    fn live_spectacle_tracks_tiles_eta_and_subrange() {
        let mut st = LiveSpectacleState::new();
        let now = Instant::now();
        st.begin_session(
            PathBuf::from("output/test_rt"),
            8,
            2048,
            3,
            64,
            "RX 9070 XT".into(),
        );
        st.apply_event(
            &RenderEvent::BlockLoading {
                bx: 0,
                by: 0,
                x0: 0,
                y0: 0,
                x1: 7,
                y1: 7,
                message: None,
            },
            now,
        );
        assert!(st.active_block.is_some());

        st.apply_event(
            &RenderEvent::TileStart {
                tx: 2,
                ty: 1,
                zoom: 3,
            },
            now,
        );
        assert_eq!(st.active_tile.as_ref().map(|t| (t.tx, t.ty)), Some((2, 1)));

        let act = st.apply_event(
            &RenderEvent::TileDone {
                tx: 2,
                ty: 1,
                zoom: 3,
                path: "tiles/z3/001/002.jxl".into(),
                elapsed_s: 0.5,
                eta_s: Some(24.),
                completed: 1,
                total: 64,
                skipped: false,
            },
            now,
        );
        assert!(matches!(act, LiveSpectacleAction::ReloadTile { z: 3, tx: 2, ty: 1, .. }));
        assert!(st.active_tile.is_none());
        assert!(st.completed_tiles.contains(&(2, 1)));
        assert!(st.recent_arrivals.contains_key(&(3, 2, 1)));
        assert!((st.avg_sec_per_tile().unwrap() - 0.5).abs() < 1e-4);
        assert_eq!(st.eta_seconds(now), Some(24.));
        assert_eq!(st.eta_seconds(now + std::time::Duration::from_secs(3)), Some(21.));

        assert_eq!(parse_tile_range_str("34,43..35,44", 75), Some((34, 43, 35, 44)));
        assert_eq!(parse_tile_range_str("10,12", 75), Some((10, 12, 10, 12)));
        assert_eq!(parse_tile_range_str("99,99", 75), None);

        let cfg = RenderConfig::new(Path::new("."), None);
        let args = cfg.build_render_args();
        assert!(args.contains(&"--pyramid".to_string()));
        assert!(args.contains(&"--events-jsonl".to_string()));
        assert!(args.contains(&"--preset".to_string()));
    }

    #[test]
    fn cross_platform_discovery_and_igpu_classifier_work() {
        assert!(!is_likely_igpu("AMD Radeon RX 9070 XT", "HIP"));
        assert!(!is_likely_igpu("NVIDIA GeForce RTX 4080", "OPTIX"));
        assert!(!is_likely_igpu("AMD Ryzen 7 7800X3D 8-Core", "CPU"));
        assert!(is_likely_igpu("AMD Radeon(TM) Graphics", "HIP"));
        assert!(is_likely_igpu("AMD Ryzen 7 7800X3D Radeon Graphics", "HIP"));
        assert!(is_likely_igpu("Intel UHD Graphics 770", "ONEAPI"));

        let tools = DiscoveredTools::discover();
        assert!(tools.repo_root.exists());
    }

    #[test]
    fn builds_png_and_jxl_pyramids_and_overviews_in_pure_rust() {
        let tmp = std::env::temp_dir().join(format!(
            "isle_studio_pyramid_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Create a synthetic 4x4 leaf grid (max_zoom = 2, tile_size = 64) in PNG
        let dim = 64u32;
        let grid = 4u32;
        let max_z = max_zoom_for_grid(grid);
        assert_eq!(max_z, 2);

        for ty in 0..grid {
            for tx in 0..grid {
                let mut rgb = vec![0u8; (dim * dim * 3) as usize];
                for y in 0..dim {
                    for x in 0..dim {
                        let o = ((y * dim + x) * 3) as usize;
                        rgb[o] = ((tx * 60 + x / 2) % 256) as u8;
                        rgb[o + 1] = ((ty * 60 + y / 2) % 256) as u8;
                        rgb[o + 2] = 140;
                    }
                }
                let p = pyramid_tile_path(&tmp, max_z, tx, ty, "png");
                save_rgb8(
                    &p,
                    &rgb,
                    dim,
                    dim,
                    EncodeOptions {
                        format: OutputFormat::Png,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
        }

        // Build full pyramid + overview in JXL format (also exercises PNG->JXL pure-Rust encoder & jxl-oxide decoder!)
        let build_cfg = PyramidBuildConfig {
            out_dir: tmp.clone(),
            encode_opts: EncodeOptions {
                format: OutputFormat::Jxl,
                jxl_distance: 1.5,
                jxl_effort: 5,
            },
            transcode_leaves: true,
            overwrite_upper: true,
            skip_empty_parents: false,
            fallback_grid: grid,
            fallback_tile_size: dim,
            fallback_world_min: [-609_600.0, -609_600.0],
            fallback_world_max: [609_600.0, 609_600.0],
            fallback_map_path: "Gateway.umap".to_string(),
        };
        let manifest = build_pyramid_and_overview(&build_cfg, None).expect("pyramid build failed");
        assert_eq!(manifest.format, "jxl");
        assert_eq!(manifest.max_zoom, 2);
        assert_eq!(manifest.levels.len(), 3);
        assert!(tmp.join("overview.png").is_file());
        assert!(tmp.join("pyramid_manifest.json").is_file());
        assert!(pyramid_tile_path(&tmp, 0, 0, 0, "jxl").is_file());
        assert!(pyramid_tile_path(&tmp, 1, 1, 1, "jxl").is_file());
        assert!(pyramid_tile_path(&tmp, 2, 3, 3, "jxl").is_file());

        // Verify MapSource opens the generated pyramid and decodes z0 + overview cleanly!
        let src = MapSource::open(&tmp).expect("MapSource::open generated JXL pyramid");
        assert_eq!(src.layout, MapLayout::Pyramid);
        assert_eq!(src.format, "jxl");
        let (zw, zh, zrgb) = load_tile_rgb8(&src.tile_path(0, 0, 0)).unwrap();
        assert_eq!((zw, zh), (dim, dim));
        assert_eq!(zrgb.len(), (dim * dim * 3) as usize);

        let (ow, oh, orgba) = decode_rgba8(&tmp.join("overview.png")).unwrap();
        assert_eq!((ow, oh), (dim * 2, dim * 2));
        assert_eq!(orgba.len(), (ow * oh * 4) as usize);

        // Verify linear-space 2x2 downsampler and atomic save helper
        let mut parent = vec![0u8; (dim * dim * 3) as usize];
        blit_downsample_2x2_quadrant(&zrgb, &mut parent, dim as usize, 1, 1);
        let atomic_path = tmp.join("atomic_test.png");
        save_rgb8_atomic(
            &atomic_path,
            &parent,
            dim,
            dim,
            EncodeOptions::default(),
        )
        .unwrap();
        assert!(atomic_path.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn opens_and_decodes_gateway_z7_pyramid_if_present() {
        let dir = std::path::Path::new("../output/gateway_z7");
        if !dir.join("pyramid_manifest.json").exists() {
            return;
        }
        let src = MapSource::open(dir).expect("MapSource::open failed");
        assert_eq!(src.layout, MapLayout::Pyramid);
        assert!(src.grid >= 1);
        assert!(src.tile_size >= 512);
        assert_eq!(src.total_width, src.grid * src.tile_size);
        assert_eq!(src.total_height, src.grid * src.tile_size);

        let z0 = src.tile_path(0, 0, 0);
        if z0.is_file() {
            let (w, h, rgba) = decode_rgba8(&z0).expect("decode z0 failed");
            assert!(w > 0 && h > 0);
            assert_eq!(rgba.len(), (w * h * 4) as usize);
        }

        let (wx, wy) = src.map_px_to_world_cm(src.total_width as f64 * 0.48, src.total_height as f64 * 0.59);
        let (px, py) = src.world_cm_to_map_px(wx, wy);
        assert!((px - src.total_width as f64 * 0.48).abs() < 1e-6);
        assert!((py - src.total_height as f64 * 0.59).abs() < 1e-6);
    }

    #[test]
    fn bundled_inputs_and_render_revisions() {
        let project = std::env::temp_dir().join(format!("studio-inputs-{}", std::process::id()));
        std::fs::create_dir(&project).unwrap();
        let root = project.join("dist/linux");
        for file in ["viewer/Cargo.toml", "extractor/IsleMapExtractor.csproj", "setup.json",
            "extracted/gateway/manifest.json", "extracted/gateway/landscape/heightmap.u16"] {
            let path = project.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"").unwrap();
        }
        let old = root.join("output/gateway_z7");
        std::fs::create_dir_all(old.join("tiles")).unwrap();
        assert_eq!(discovery::default_input(&root, "setup.json"), project.join("setup.json"));
        std::fs::write(root.join("setup.json"), b"").unwrap();
        assert_eq!(discovery::default_input(&root, "setup.json"), root.join("setup.json"));
        let mut cfg = RenderConfig::new(&root, None);
        assert_eq!(cfg.scene_dir, project.join("extracted/gateway"));
        assert_eq!(cfg.out_dir, root.join("output/gateway_z7_v4"));
        std::fs::write(old.join("pyramid_manifest.json"), br#"{"render_revision":2}"#).unwrap();
        cfg.sync_default_out_dir(&root);
        assert_eq!(cfg.out_dir, root.join("output/gateway_z7_v4"));
        std::fs::write(old.join("pyramid_manifest.json"), br#"{"render_revision":4}"#).unwrap();
        cfg.sync_default_out_dir(&root);
        assert_eq!(cfg.out_dir, old);
        std::fs::remove_dir_all(project).unwrap();
    }

    #[test]
    fn render_config_auto_separates_output_dirs_per_grid_and_tile_size() {
        let root = std::path::Path::new("/tmp/isle_test_repo");
        let mut cfg = render_runner::RenderConfig::new(root, None);
        assert_eq!(cfg.out_dir, root.join("output/gateway_z7"));

        cfg.product = RenderProduct::Tiles;
        cfg.sync_default_out_dir(root);
        assert_eq!(cfg.grid_preset.label(), "Large");
        assert_eq!(cfg.grid, 38);
        assert!(cfg.build_render_args().windows(2).any(|a| a == ["--grid", "38"]));
        assert_eq!(cfg.out_dir, root.join("output/gateway_38x38_2048"));

        cfg.grid = 16;
        cfg.tile_size = 4096;
        cfg.sync_default_out_dir(root);
        assert_eq!(cfg.out_dir, root.join("output/gateway_16x16_4096"));

        cfg.grid_preset = render_runner::GridPreset::Ultra75;
        cfg.grid = cfg.grid_preset.grid_value().unwrap();
        cfg.tile_size = 2048;
        cfg.sync_default_out_dir(root);
        assert!(cfg.build_render_args().windows(2).any(|a| a == ["--grid", "75"]));
        assert_eq!(cfg.out_dir, root.join("output/gateway_z7"));

        let day = cfg.out_dir.clone();
        cfg.look.light = render_runner::LightingPreset::Moonlight.light();
        cfg.sync_default_out_dir(root);
        let night = cfg.out_dir.clone();
        assert_ne!(day, night);
        cfg.sun_samples = 4;
        cfg.sync_default_out_dir(root);
        assert_ne!(night, cfg.out_dir);
        cfg.sun_samples = 8;
        cfg.sync_default_out_dir(root);
        assert_eq!(night, cfg.out_dir);

        // Manual custom directory must never be overwritten by preset changes
        cfg.out_dir = root.join("output/my_custom_render");
        cfg.out_dir_customized = true;
        cfg.grid = 4;
        cfg.sync_default_out_dir(root);
        assert_eq!(cfg.out_dir, root.join("output/my_custom_render"));
    }

    #[test]
    fn auto_detects_and_routes_gateway_navmesh_if_present() {
        let map_dir = std::path::Path::new("../output/gateway_z7");
        let nav_path = NavOverlayState::auto_detect_navmesh(map_dir, None);
        let Some(p) = nav_path else {
            return;
        };
        let nav = isle_navmesh::NavMesh::load(&p).expect("NavMesh::load failed");
        assert!(nav.polys.len() > 100_000);
        let start = [347_472.0f32, -168_249.0];
        let goal = [-359_664.0f32, 298_704.0];
        let mut scratch = isle_navmesh::PathfinderScratch::new(nav.polys.len());
        let avoid = nav
            .find_route_with_scratch(start, goal, isle_navmesh::WaterMode::AvoidWater, &mut scratch)
            .expect("AvoidWater route failed");
        let normal = nav
            .find_route_with_scratch(start, goal, isle_navmesh::WaterMode::Normal, &mut scratch)
            .expect("Normal route failed");
        let follow = nav
            .find_route_with_scratch(start, goal, isle_navmesh::WaterMode::FollowWater, &mut scratch)
            .expect("FollowWater route failed");
        assert!(avoid.water_fraction() <= normal.water_fraction() + 0.01);
        assert!(follow.water_fraction() > 0.70);
    }

    #[test]
    fn concurrent_atomic_saves_and_dotnet_root_and_skipped_tiles() {
        use crate::tools_runner::resolve_dotnet_root_env;
        use rayon::prelude::*;

        let tmp = std::env::temp_dir().join(format!(
            "isle_studio_concurrent_atomic_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let dim = 32u32;
        let rgb = vec![120u8; (dim * dim * 3) as usize];
        // 8 parallel threads saving to distinct subdirs that all share the same filename stem ("000.png")
        (0..8u32).into_par_iter().for_each(|i| {
            let p = tmp.join(format!("row_{i}")).join("000.png");
            save_rgb8_atomic(&p, &rgb, dim, dim, EncodeOptions::default()).unwrap();
            assert!(p.is_file());
        });
        // And 4 parallel threads saving to the exact same path simultaneously
        let shared = tmp.join("shared_tile.png");
        (0..4u32).into_par_iter().for_each(|_| {
            save_rgb8_atomic(&shared, &rgb, dim, dim, EncodeOptions::default()).unwrap();
        });
        assert!(shared.is_file());

        // Verify DOTNET_ROOT resolution helper
        let fake_dotnet_dir = tmp.join("fake_dotnet");
        std::fs::create_dir_all(&fake_dotnet_dir).unwrap();
        let fake_dotnet = fake_dotnet_dir.join("dotnet");
        std::fs::write(&fake_dotnet, b"").unwrap();
        assert_eq!(
            resolve_dotnet_root_env(&fake_dotnet, None),
            Some(fake_dotnet_dir.clone())
        );
        assert_eq!(
            resolve_dotnet_root_env(Path::new("nonexistent_dotnet"), Some(&fake_dotnet)),
            Some(fake_dotnet_dir)
        );

        // Verify skipped_tiles tracking for --resume live zoom-out rendering
        let mut st = LiveSpectacleState::new();
        let now = Instant::now();
        st.begin_session(tmp.clone(), 4, 512, 2, 16, "RX 9070 XT".into());
        let act = st.apply_event(
            &RenderEvent::TileSkipped {
                tx: 1,
                ty: 2,
                zoom: 2,
                path: Some("tiles/z2/002/001.png".into()),
                completed: Some(1),
                total: Some(16),
            },
            now,
        );
        assert!(matches!(act, LiveSpectacleAction::ReloadTile { z: 2, tx: 1, ty: 2, .. }));
        assert!(st.skipped_tiles.contains(&(1, 2)));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
