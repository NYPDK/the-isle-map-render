mod events;
mod frame;
mod jobs;

use crate::Camera;
use crate::canvas::{create_tile_pipeline, load_map_overview, pick_best_adapter};
use crate::discovery::{DiscoveredTools, scan_map_sources, scan_navmesh_files, scan_scene_dirs};
use crate::file_browser::FileBrowserModal;
use crate::lighting_preview;
use crate::live_spectacle::LiveSpectacleState;
use crate::map_source::MapSource;
use crate::nav_overlay::NavOverlayState;
use crate::pyramid_builder::PyramidProgress;
use crate::render_runner::{GpuDeviceInfo, RenderConfig, RenderRunner};
use crate::studio_ui::{INSPECTOR_WIDTH, StudioTab, TOP_BAR_HEIGHT, apply_studio_theme};
use crate::tile_cache;
use crate::tile_cache::TileCache;
use crate::tools_runner::{ExtractorRunner, ExtractorUiConfig, NavStudioConfig, NavStudioRunner};
use anyhow::Result;
use crossbeam_channel::Receiver;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::dpi::PhysicalSize;
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::KeyCode;
use winit::window::Window;

struct GpuState {
    workspace_fit: Camera,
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

pub(crate) struct StudioApp {
    source: MapSource,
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
    pub(crate) fn new(
        source: MapSource,
        cache_mb: u64,
        decode_threads: usize,
        navmesh_path: Option<PathBuf>,
        initial_tab: StudioTab,
        tools: DiscoveredTools,
    ) -> Self {
        let cam = Camera::fit_full(source.total_width, source.total_height, 1600, 960);
        let now = Instant::now();
        let discovered_navmeshes = scan_navmesh_files(&tools.repo_root);
        let resolved_nav = NavOverlayState::auto_detect_navmesh(&source.root, navmesh_path)
            .or_else(|| discovered_navmeshes.first().cloned());
        if let Some(ref p) = resolved_nav {
            println!("[Studio] Loading NavMesh in background: {}", p.display());
        }

        let discovered_maps = scan_map_sources(&tools.repo_root);
        let discovered_scenes = scan_scene_dirs(&tools.repo_root);

        let mut render_cfg = RenderConfig::new(&tools.repo_root, tools.renderer_bin.clone());
        let extractor_cfg = ExtractorUiConfig::new(&tools);
        let mut nav_studio_cfg = NavStudioConfig::new(&tools.repo_root);
        // Only infer a non-default scene when the choice is unambiguous.
        if !crate::discovery::is_render_scene(&render_cfg.scene_dir)
            && let [only] = discovered_scenes.as_slice()
        {
            render_cfg.scene_dir = only.clone();
            render_cfg.sync_default_out_dir(&tools.repo_root);
            nav_studio_cfg.scene_dir = only.clone();
            let collision = crate::tools_runner::collision_folder(only);
            if crate::discovery::is_collision_scene(&collision) {
                nav_studio_cfg.collision_dir = collision;
            }
        }
        let inspector_open = !source.is_live_blueprint || initial_tab != StudioTab::MapNav;
        let file_browser = FileBrowserModal::new(tools.repo_root.clone());

        Self {
            source,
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
            inspector_open,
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

    pub(super) fn init_gpu(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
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
            &self.source,
            config.width,
            config.height,
            if self.inspector_open {
                self.inspector_width
            } else {
                0.
            },
            TOP_BAR_HEIGHT,
            window.scale_factor(),
        );

        // Kick off non-blocking GPU device probe if isle-map-render binary is available
        if self.render_cfg.renderer_bin.is_file() {
            self.render_runner.probe_devices(&self.render_cfg);
        }

        self.gpu = Some(GpuState {
            workspace_fit: self.cam.clone(),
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
                    &self.source,
                    gpu.config.width,
                    gpu.config.height,
                    if self.show_hud && self.inspector_open {
                        self.inspector_width
                    } else {
                        0.
                    },
                    if self.show_hud { TOP_BAR_HEIGHT } else { 0. },
                    gpu.window.scale_factor(),
                );
            }
        }
    }
}
