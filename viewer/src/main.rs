#![allow(dead_code)]

mod map_source;
mod nav_overlay;
mod tile_cache;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use clap::Parser;
use map_source::{GATEWAY_LANDMARKS, Landmark, MapLayout, MapSource, decode_rgba8};
use nav_overlay::{NavOverlayState, RoutePickSlot, area_label};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tile_cache::{TileCache, TileKey};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

const MAX_DRAW_SLOTS: usize = 512;

#[derive(Parser, Debug)]
#[command(
    name = "isle-map-viewer",
    about = "Native Rust GPU Tile Map Viewer for The Isle (23.6-Gigapixel z0-z7 Path-Traced Pyramids)"
)]
struct Cli {
    /// Path to pyramid directory, flat tile directory, or PNG/JXL map image
    #[arg(default_value = "output/gateway_z7")]
    path: PathBuf,

    /// GPU tile cache budget in megabytes (default: 2048 MB = 128 x 2K tiles)
    #[arg(long, default_value_t = 2048)]
    cache_mb: u64,

    /// Background JXL/PNG decode worker threads
    #[arg(long, default_value_t = 6)]
    decode_threads: usize,

    /// Optional path to navmesh.bin (auto-detected in output/gateway_navmesh/navmesh.bin if omitted)
    #[arg(long)]
    navmesh: Option<PathBuf>,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct TileUniforms {
    ndc_rect: [f32; 4],
    uv_rect: [f32; 4],
    params: [f32; 4],
}

#[derive(Clone, Debug)]
struct Camera {
    /// Center of viewport in leaf-level map pixels [0..total_width] x [0..total_height]
    cx: f64,
    cy: f64,
    /// Screen physical pixels per leaf map pixel (1.0 == native 1:1 3.97 cm/px!)
    zoom: f64,
    /// Smooth kinetic pan velocity (map px/sec)
    vel_x: f64,
    vel_y: f64,
    /// Optional smooth fly-to target (cx, cy, zoom)
    fly_target: Option<(f64, f64, f64)>,
}

impl Camera {
    fn fit_full(total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> Self {
        let zw = (win_w.max(1) as f64 * 0.94) / total_w.max(1) as f64;
        let zh = (win_h.max(1) as f64 * 0.94) / total_h.max(1) as f64;
        Self {
            cx: total_w as f64 * 0.5,
            cy: total_h as f64 * 0.5,
            zoom: zw.min(zh).max(1e-5),
            vel_x: 0.0,
            vel_y: 0.0,
            fly_target: None,
        }
    }

    fn min_zoom(&self, total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> f64 {
        let zw = (win_w.max(1) as f64 * 0.65) / total_w.max(1) as f64;
        let zh = (win_h.max(1) as f64 * 0.65) / total_h.max(1) as f64;
        zw.min(zh).max(1e-5)
    }

    fn screen_to_map(&self, sx: f64, sy: f64, win_w: f64, win_h: f64) -> (f64, f64) {
        let mx = self.cx + (sx - win_w * 0.5) / self.zoom;
        let my = self.cy + (sy - win_h * 0.5) / self.zoom;
        (mx, my)
    }

    fn map_to_screen(&self, mx: f64, my: f64, win_w: f64, win_h: f64) -> (f64, f64) {
        let sx = (mx - self.cx) * self.zoom + win_w * 0.5;
        let sy = (my - self.cy) * self.zoom + win_h * 0.5;
        (sx, sy)
    }

    fn clamp(&mut self, total_w: u32, total_h: u32, win_w: u32, win_h: u32) {
        let min_z = self.min_zoom(total_w, total_h, win_w, win_h);
        self.zoom = self.zoom.clamp(min_z, 4.0);
        let pad_x = total_w as f64 * 0.12;
        let pad_y = total_h as f64 * 0.12;
        self.cx = self.cx.clamp(-pad_x, total_w as f64 + pad_x);
        self.cy = self.cy.clamp(-pad_y, total_h as f64 + pad_y);
    }

    fn zoom_at_cursor(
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

    fn fly_to_landmark(&mut self, lm: &Landmark, source: &MapSource, win_w: u32, win_h: u32) {
        let target_cx = lm.u * source.total_width as f64;
        let target_cy = lm.v * source.total_height as f64;
        let map_px_span = (lm.view_meters * 100.0) / source.cm_per_pixel.max(0.01) as f64;
        let win_min = (win_w.min(win_h).max(1)) as f64 * 0.92;
        let target_zoom = (win_min / map_px_span.max(1.0))
            .clamp(self.min_zoom(source.total_width, source.total_height, win_w, win_h), 3.0);
        self.vel_x = 0.0;
        self.vel_y = 0.0;
        self.fly_target = Some((target_cx, target_cy, target_zoom));
    }

    /// Advances smooth fly-to and kinetic inertia. Returns true if camera moved.
    fn update(&mut self, dt: f64, total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> bool {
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

    cache: TileCache,
}

struct ViewerApp {
    source: MapSource,
    cache_mb: u64,
    decode_threads: usize,

    gpu: Option<GpuState>,
    cam: Camera,

    cursor_px: (f64, f64),
    dragging: bool,
    last_drag_px: (f64, f64),
    last_drag_time: Instant,
    last_click_time: Instant,
    keys_held: HashSet<KeyCode>,

    show_hud: bool,
    show_grid: bool,
    ruler_mode: bool,
    ruler_a: Option<(f64, f64)>,
    ruler_b: Option<(f64, f64)>,
    nav: NavOverlayState,
    pending_snapshot: bool,
    status_toast: Option<(String, Instant)>,

    last_frame: Instant,
    fps_smooth: f32,
    last_target_z: u32,
}

impl ViewerApp {
    fn new(
        source: MapSource,
        cache_mb: u64,
        decode_threads: usize,
        navmesh_path: Option<PathBuf>,
    ) -> Self {
        let cam = Camera::fit_full(source.total_width, source.total_height, 1600, 960);
        let now = Instant::now();
        let resolved_nav = NavOverlayState::auto_detect_navmesh(&source.root, navmesh_path);
        if let Some(ref p) = resolved_nav {
            println!("[Viewer] Loading NavMesh in background: {}", p.display());
        }
        Self {
            source,
            cache_mb,
            decode_threads,
            gpu: None,
            cam,
            cursor_px: (800.0, 480.0),
            dragging: false,
            last_drag_px: (0.0, 0.0),
            last_drag_time: now,
            last_click_time: now - std::time::Duration::from_secs(10),
            keys_held: HashSet::new(),
            show_hud: true,
            show_grid: false,
            ruler_mode: false,
            ruler_a: None,
            ruler_b: None,
            nav: NavOverlayState::new(resolved_nav),
            pending_snapshot: false,
            status_toast: None,
            last_frame: now,
            fps_smooth: 60.0,
            last_target_z: 0,
        }
    }

    fn init_gpu(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let title = format!(
            "The Isle Map Viewer - {} ({:.2} cm/px, {}x{})",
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
            backends: wgpu::Backends::VULKAN | wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance.create_surface(Arc::clone(&window))?;

        // Prefer discrete Vulkan GPU (AMD RX 9070 XT) over integrated GPU!
        let adapters: Vec<wgpu::Adapter> = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        let adapter = adapters
            .into_iter()
            .filter(|a| a.is_surface_supported(&surface))
            .max_by_key(|a| {
                let info = a.get_info();
                let mut score = match info.device_type {
                    wgpu::DeviceType::DiscreteGpu => 1000,
                    wgpu::DeviceType::IntegratedGpu => 100,
                    _ => 10,
                };
                let n = info.name.to_lowercase();
                if n.contains("9070") || n.contains("radeon rx") {
                    score += 500;
                }
                score
            })
            .or_else(|| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                }))
            })
            .context("No compatible Vulkan/GPU adapter found")?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        println!("[Viewer] GPU: {adapter_name}");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("viewer_device"),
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
            bind_group_layouts: &[&uni_bgl, cache.tile_bind_group_layout()],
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

        // egui setup
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        // Load mini-map overview thumbnail cleanly if available!
        let minimap_tex = self.load_minimap_texture(&egui_ctx);

        self.cam = Camera::fit_full(
            self.source.total_width,
            self.source.total_height,
            config.width,
            config.height,
        );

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
            minimap_tex,
            cache,
        });
        Ok(())
    }

    fn load_minimap_texture(&self, ctx: &egui::Context) -> Option<egui::TextureHandle> {
        let ov_path = self.source.overview_path()?;
        let (w, h, rgba) = decode_rgba8(&ov_path).ok()?;
        // Downsample to crisp 384x384 thumbnail for tiny memory & instant mini-map display
        let (sw, sh, src_rgba) = if self.source.layout == MapLayout::Pyramid
            && ov_path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.starts_with("000."))
                .unwrap_or(false)
        {
            // Crop z0 valid [0..grid/2^max_z] region
            let span = (1u32 << self.source.max_zoom) as f64;
            let valid = ((self.source.grid as f64 / span) * w as f64)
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

        let dst = 384usize;
        let mut thumb = vec![255u8; dst * dst * 4];
        for y in 0..dst {
            let sy = (y * sh / dst).min(sh - 1);
            for x in 0..dst {
                let sx = (x * sw / dst).min(sw - 1);
                let s = (sy * sw + sx) * 4;
                let d = (y * dst + x) * 4;
                thumb[d..d + 4].copy_from_slice(&src_rgba[s..s + 4]);
            }
        }
        let img = egui::ColorImage::from_rgba_unmultiplied([dst, dst], &thumb);
        Some(ctx.load_texture("minimap_overview", img, egui::TextureOptions::LINEAR))
    }

    fn compute_target_zoom(&self) -> u32 {
        match self.source.layout {
            MapLayout::Pyramid => {
                let desired_scale = (1.0 / self.cam.zoom).max(1.0);
                let down = desired_scale.log2().floor().max(0.0) as u32;
                self.source.max_zoom.saturating_sub(down)
            }
            MapLayout::FlatGrid | MapLayout::SingleImage => 0,
        }
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().clamp(0.0001, 0.1);
        self.last_frame = now;
        let inst_fps = (1.0 / dt) as f32;
        self.fps_smooth = self.fps_smooth * 0.90 + inst_fps * 0.10;

        let Some((win_w, win_h)) = self.gpu.as_ref().map(|g| (g.config.width, g.config.height)) else {
            return;
        };

        // Keyboard WASD / Arrow smooth pan & +/- zoom
        let pan_speed = (900.0 / self.cam.zoom) * dt;
        let mut kb_moved = false;
        if self.keys_held.contains(&KeyCode::KeyW) || self.keys_held.contains(&KeyCode::ArrowUp) {
            self.cam.cy -= pan_speed;
            self.cam.fly_target = None;
            kb_moved = true;
        }
        if self.keys_held.contains(&KeyCode::KeyS) && !self.keys_held.contains(&KeyCode::ControlLeft)
            || self.keys_held.contains(&KeyCode::ArrowDown)
        {
            self.cam.cy += pan_speed;
            self.cam.fly_target = None;
            kb_moved = true;
        }
        if self.keys_held.contains(&KeyCode::KeyA) || self.keys_held.contains(&KeyCode::ArrowLeft) {
            self.cam.cx -= pan_speed;
            self.cam.fly_target = None;
            kb_moved = true;
        }
        if self.keys_held.contains(&KeyCode::KeyD) || self.keys_held.contains(&KeyCode::ArrowRight) {
            self.cam.cx += pan_speed;
            self.cam.fly_target = None;
            kb_moved = true;
        }
        if self.keys_held.contains(&KeyCode::Equal) || self.keys_held.contains(&KeyCode::NumpadAdd) {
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
        if self.keys_held.contains(&KeyCode::Minus) || self.keys_held.contains(&KeyCode::NumpadSubtract) {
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
            self.cam.clamp(self.source.total_width, self.source.total_height, win_w, win_h);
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
        let any_uploaded = gpu.cache.pump_uploads(&gpu.device, &gpu.queue, 4);

        // Always keep root levels z0..z2 warm so there is NEVER a blank screen while zooming!
        if self.source.layout == MapLayout::Pyramid {
            for rz in 0..=self.source.max_zoom.min(1) {
                let g = self.source.level_grid(rz);
                for ty in 0..g {
                    for tx in 0..g {
                        gpu.cache.request(TileKey { z: rz, x: tx, y: ty });
                    }
                }
            }
        }

        // Visible map bounds in leaf map pixels
        let (vis_x0, vis_y0) = self.cam.screen_to_map(0.0, 0.0, win_w as f64, win_h as f64);
        let (vis_x1, vis_y1) =
            self.cam
                .screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);

        let scale = self.source.level_scale(target_z) as f64;
        let tile_span = self.source.tile_size as f64 * scale;
        let level_g = self.source.level_grid(target_z);

        let tx0 = ((vis_x0 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
        let tx1 = ((vis_x1 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
        let ty0 = ((vis_y0 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
        let ty1 = ((vis_y1 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;

        // Sort visible tiles closest to viewport center first!
        let center_tx = (self.cam.cx / tile_span) as f32;
        let center_ty = (self.cam.cy / tile_span) as f32;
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
            let key = TileKey { z: target_z, x: tx, y: ty };
            gpu.cache.request(key);

            let mut need_ancestor = true;
            if let Some(t) = gpu.cache.touch_and_get(key) {
                let age = now.saturating_duration_since(t.loaded_at).as_secs_f32();
                let fade = (age / 0.11).clamp(0.0, 1.0);
                let smooth_fade = fade * fade * (3.0 - 2.0 * fade);
                foreground.push((key, smooth_fade));
                if smooth_fade >= 0.999 {
                    need_ancestor = false;
                } else {
                    any_fading = true;
                }
            }

            if need_ancestor && self.source.layout == MapLayout::Pyramid {
                let mut az = target_z;
                let mut ax = tx;
                let mut ay = ty;
                while az > 0 {
                    az -= 1;
                    ax /= 2;
                    ay /= 2;
                    let ak = TileKey { z: az, x: ax, y: ay };
                    if gpu.cache.touch_and_get(ak).is_some() {
                        if ancestor_seen.insert(ak) {
                            ancestors.push(ak);
                        }
                        break;
                    }
                }
            }
        }

        // Gentle 1-tile prefetch ring around viewport for telepathic panning
        if vis_tiles.len() <= 36 {
            let ptx0 = tx0.saturating_sub(1);
            let ptx1 = (tx1 + 1).min(level_g - 1);
            let pty0 = ty0.saturating_sub(1);
            let pty1 = (ty1 + 1).min(level_g - 1);
            for ty in pty0..=pty1 {
                for tx in ptx0..=ptx1 {
                    if tx < tx0 || tx > tx1 || ty < ty0 || ty > ty1 {
                        gpu.cache.request(TileKey { z: target_z, x: tx, y: ty });
                    }
                }
            }
        }

        // Draw order: coarser ancestors first (sorted ascending by z), then crisp foreground tiles!
        ancestors.sort_by_key(|k| k.z);
        let mut draw_cmds: Vec<DrawCmd> = Vec::with_capacity(ancestors.len() + foreground.len());
        for ak in ancestors {
            if draw_cmds.len() >= MAX_DRAW_SLOTS {
                break;
            }
            if let Some(uni) =
                compute_tile_uniform(&self.source, &self.cam, ak, 1.0, win_w as f64, win_h as f64)
            {
                draw_cmds.push(DrawCmd { key: ak, uni });
            }
        }
        for (fk, alpha) in foreground {
            if draw_cmds.len() >= MAX_DRAW_SLOTS {
                break;
            }
            if let Some(uni) = compute_tile_uniform(
                &self.source,
                &self.cam,
                fk,
                alpha,
                win_w as f64,
                win_h as f64,
            ) {
                draw_cmds.push(DrawCmd { key: fk, uni });
            }
        }

        for (i, cmd) in draw_cmds.iter().enumerate() {
            let offset = (i as u64) * (gpu.uni_stride as u64);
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
                eprintln!("[Viewer] Surface error: {e:?}");
                return;
            }
        };
        let frame_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Poll background NavMesh loader & route calculation worker
        let nav_changed = self.nav.poll(&gpu.egui_ctx);

        // Build sleek egui HUD + optional NavMesh overlay + route planner + coordinate grid + ruler + mini-map
        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let (res_tiles, cache_mb_used, inflight) = gpu.cache.stats();
        let screen_cm_per_px = self.source.cm_per_pixel as f64 / self.cam.zoom;
        let scale_factor = gpu.window.scale_factor() as f32;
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

        let mut want_fly: Option<&'static Landmark> = None;
        let mut want_minimap_jump: Option<(f64, f64)> = None;
        let mut want_reload = false;
        let mut want_fullscreen = false;
        let mut want_snapshot = false;

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            // 0. Optional NavMesh walkability overlay (drawn right over the map tiles)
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

            // 1. Optional adaptive world-meter coordinate grid overlay
            if self.show_grid {
                let painter = ctx.layer_painter(egui::LayerId::background());
                draw_coord_grid(
                    &painter,
                    &self.source,
                    &self.cam,
                    win_w as f64,
                    win_h as f64,
                    scale_factor as f64,
                );
            }

            // 1b. Point-to-point NavMesh route polyline & A/B pins (stays visible even if HUD is hidden)
            if self.nav.has_route_or_pins() {
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Middle,
                    egui::Id::new("route_layer"),
                ));
                self.nav.draw_route_overlay(
                    &painter,
                    &self.source,
                    &self.cam,
                    win_w as f64,
                    win_h as f64,
                    scale_factor as f64,
                );
            }

            // 2. Optional distance ruler overlay
            if let Some((ax, ay)) = self.ruler_a {
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Middle,
                    egui::Id::new("ruler_layer"),
                ));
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
                return;
            }

            let panel_frame = egui::Frame::window(&ctx.style())
                .fill(egui::Color32::from_rgba_unmultiplied(12, 18, 28, 208))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(90, 140, 190, 90)))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(10, 7));

            // Top-left status & controls bar
            egui::Area::new(egui::Id::new("top_left_hud"))
                .fixed_pos(egui::pos2(12.0, 12.0))
                .show(ctx, |ui| {
                    panel_frame.show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.strong(
                                egui::RichText::new(format!("{} Map", self.source.map_name))
                                    .color(egui::Color32::from_rgb(230, 242, 255)),
                            );
                            ui.separator();
                            let res_txt = if screen_cm_per_px >= 100.0 {
                                format!("{:.2} m/px", screen_cm_per_px * 0.01)
                            } else {
                                format!("{:.1} cm/px", screen_cm_per_px)
                            };
                            ui.label(
                                egui::RichText::new(format!(
                                    "{res_txt}  |  z{target_z}/{}  |  {:.0}%  |  {:.0} FPS  |  VRAM {cache_mb_used} MB ({res_tiles} tiles{})",
                                    self.source.max_zoom,
                                    self.cam.zoom * 100.0,
                                    self.fps_smooth,
                                    if inflight > 0 { format!(", +{inflight} loading") } else { String::new() }
                                ))
                                .color(egui::Color32::from_rgb(175, 208, 238)),
                            );
                        });
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            if ui.selectable_label(self.show_grid, "Grid [G]").clicked() {
                                self.show_grid = !self.show_grid;
                            }
                            if ui.selectable_label(self.ruler_mode || self.ruler_a.is_some(), "Ruler [M]").clicked() {
                                if self.ruler_a.is_some() {
                                    self.ruler_a = None;
                                    self.ruler_b = None;
                                    self.ruler_mode = false;
                                } else {
                                    self.ruler_mode = true;
                                    self.nav.pick_slot = None;
                                }
                            }
                            let nav_label = if self.nav.loading {
                                "NavMesh..."
                            } else {
                                "NavMesh [N]"
                            };
                            if ui
                                .selectable_label(self.nav.show_navmesh, nav_label)
                                .on_hover_text("Toggle Worst-Dino NavMesh walkability overlay (N)")
                                .clicked()
                            {
                                self.nav.show_navmesh = !self.nav.show_navmesh;
                            }
                            if ui
                                .selectable_label(
                                    self.nav.show_route_panel || self.nav.has_route_or_pins(),
                                    "Route [P]",
                                )
                                .on_hover_text("Point-to-point NavMesh route planner with water preferences (P)")
                                .clicked()
                            {
                                self.nav.show_route_panel = !self.nav.show_route_panel;
                                if self.nav.show_route_panel && self.nav.start_world.is_none() {
                                    self.nav.pick_slot = Some(RoutePickSlot::Start);
                                    self.ruler_mode = false;
                                } else if !self.nav.show_route_panel {
                                    self.nav.pick_slot = None;
                                }
                            }
                            if ui.button("Reset [R]").clicked() {
                                want_fly = Some(&GATEWAY_LANDMARKS[0]);
                            }
                            if ui.button("Reload").on_hover_text("Re-scan tiles (great while rendering!)").clicked() {
                                want_reload = true;
                            }
                            if ui.button("Snapshot [S]").clicked() {
                                want_snapshot = true;
                            }
                            if ui.button("Fullscreen [F]").clicked() {
                                want_fullscreen = true;
                            }
                            if ui.button("Hide HUD [H]").clicked() {
                                self.show_hud = false;
                            }
                        });
                    });
                });

            // Floating NavMesh Legend & Point-to-Point Route Planner panel
            self.nav.draw_panel(ctx, panel_frame);

            // Top-right Landmark quick-jump bar
            egui::Area::new(egui::Id::new("landmarks_hud"))
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, 12.0))
                .show(ctx, |ui| {
                    panel_frame.show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.set_max_width(480.0);
                            for lm in GATEWAY_LANDMARKS {
                                if ui.button(lm.name).clicked() {
                                    want_fly = Some(lm);
                                }
                            }
                        });
                    });
                });

            // Bottom-left cursor coordinates & help readout
            egui::Area::new(egui::Id::new("coords_hud"))
                .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -12.0))
                .show(ctx, |ui| {
                    panel_frame.show(ui, |ui| {
                        let gx = (cur_mx / self.source.total_width as f64) * 1000.0;
                        let gy = (cur_my / self.source.total_height as f64) * 1000.0;
                        let t_x = (cur_mx / tile_span).floor() as i64;
                        let t_y = (cur_my / tile_span).floor() as i64;
                        let nav_suffix = cursor_nav_area
                            .map(|a| format!("  |  Nav: {}", area_label(a)))
                            .unwrap_or_default();
                        ui.label(
                            egui::RichText::new(format!(
                                "World: ({:+.0} m, {:+.0} m)  |  Grid: ({:.1}, {:.1})  |  Tile z{target_z}: ({t_x}, {t_y}){nav_suffix}  |  Shift+Click=Route  Right-Click=Ruler",
                                cur_wx_cm * 0.01,
                                cur_wy_cm * 0.01,
                                gx,
                                gy
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(190, 212, 232)),
                        );
                        if let Some((msg, ts)) = &self.status_toast {
                            if ts.elapsed().as_secs_f32() < 3.5 {
                                ui.label(
                                    egui::RichText::new(msg)
                                        .small()
                                        .color(egui::Color32::from_rgb(125, 235, 165)),
                                );
                            }
                        }
                    });
                });

            // Bottom-right interactive Mini-Map Navigator!
            if let Some(mm) = &gpu.minimap_tex {
                egui::Area::new(egui::Id::new("minimap_hud"))
                    .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
                    .show(ctx, |ui| {
                        panel_frame.show(ui, |ui| {
                            let sz = egui::vec2(204.0, 204.0);
                            let (rect, resp) = ui.allocate_exact_size(sz, egui::Sense::click_and_drag());
                            ui.painter().image(
                                mm.id(),
                                rect,
                                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                egui::Color32::WHITE,
                            );

                            // Overlay active route preview on mini-map
                            if self.nav.has_route_or_pins() {
                                self.nav.draw_route_on_minimap(ui.painter(), rect, &self.source);
                            }

                            // Draw live viewport rectangle on mini-map
                            let u0 = (vis_x0 / self.source.total_width as f64).clamp(0.0, 1.0) as f32;
                            let v0 = (vis_y0 / self.source.total_height as f64).clamp(0.0, 1.0) as f32;
                            let u1 = (vis_x1 / self.source.total_width as f64).clamp(0.0, 1.0) as f32;
                            let v1 = (vis_y1 / self.source.total_height as f64).clamp(0.0, 1.0) as f32;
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

                            if (resp.clicked() || resp.dragged()) && resp.interact_pointer_pos().is_some() {
                                let pos = resp.interact_pointer_pos().unwrap();
                                let nu = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
                                let nv = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) as f64;
                                want_minimap_jump = Some((nu, nv));
                            }
                        });
                    });
            }
        });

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
                label: Some("viewer_frame_enc"),
            });

        gpu.egui_renderer
            .update_buffers(&gpu.device, &gpu.queue, &mut encoder, &tris, &screen_desc);

        // Pass 1: Render tiled map directly to swapchain
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("map_tiles_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.008,
                            g: 0.025,
                            b: 0.062,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            pass.set_pipeline(&gpu.tile_pipe);
            for (i, cmd) in draw_cmds.iter().enumerate() {
                if let Some(tile) = gpu.cache.get(cmd.key) {
                    let dyn_off = (i as u32) * gpu.uni_stride;
                    pass.set_bind_group(0, &gpu.tile_uni_bg, &[dyn_off]);
                    pass.set_bind_group(1, &tile.bind_group, &[]);
                    pass.draw(0..6, 0..1);
                }
            }
        }

        // Pass 2: Render translucent egui HUD overlay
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

        let take_snap = self.pending_snapshot || want_snapshot;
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
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(wgpu::Maintain::Wait);
            if rx.recv().ok().and_then(|r| r.ok()).is_some() {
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
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let out_file = self.source.root.join(format!("snapshot_{ts}.png"));
                if write_png_rgb8(&out_file, &rgb, win_w, win_h).is_ok() {
                    self.status_toast = Some((
                        format!("Saved {}", out_file.display()),
                        Instant::now(),
                    ));
                }
            }
        }

        output.present();
        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        // Apply UI actions after frame submit
        if let Some(lm) = want_fly {
            self.cam.fly_to_landmark(lm, &self.source, win_w, win_h);
        }
        if let Some((nu, nv)) = want_minimap_jump {
            self.cam.fly_target = None;
            self.cam.vel_x = 0.0;
            self.cam.vel_y = 0.0;
            self.cam.cx = nu * self.source.total_width as f64;
            self.cam.cy = nv * self.source.total_height as f64;
            self.cam.clamp(self.source.total_width, self.source.total_height, win_w, win_h);
        }
        if want_reload {
            gpu.cache.clear_missing();
            self.status_toast = Some(("Reloaded tile index".into(), Instant::now()));
        }
        if want_fullscreen {
            let fs = gpu.window.fullscreen();
            gpu.window.set_fullscreen(if fs.is_some() {
                None
            } else {
                Some(Fullscreen::Borderless(None))
            });
        }

        // Request next redraw immediately while animating, loading tiles, or running NavMesh background work!
        if cam_animating
            || kb_moved
            || any_uploaded
            || any_fading
            || inflight > 0
            || self.dragging
            || nav_changed
            || self.nav.is_busy()
        {
            gpu.window.request_redraw();
        }
    }
}

impl ApplicationHandler for ViewerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            if let Err(e) = self.init_gpu(event_loop) {
                eprintln!("[Viewer] Failed to initialize GPU window: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let egui_resp = gpu.egui_state.on_window_event(&gpu.window, &event);
        if egui_resp.repaint {
            gpu.window.request_redraw();
        }

        let win_w = gpu.config.width;
        let win_h = gpu.config.height;

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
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
                if self.dragging {
                    let dx = nx - self.last_drag_px.0;
                    let dy = ny - self.last_drag_px.1;
                    let dt = self.last_drag_time.elapsed().as_secs_f64().max(0.004);
                    self.cam.cx -= dx / self.cam.zoom;
                    self.cam.cy -= dy / self.cam.zoom;
                    self.cam.vel_x = (-dx / self.cam.zoom) / dt * 0.45;
                    self.cam.vel_y = (-dy / self.cam.zoom) / dt * 0.45;
                    self.cam.fly_target = None;
                    self.cam.clamp(self.source.total_width, self.source.total_height, win_w, win_h);
                    self.last_drag_px = (nx, ny);
                    self.last_drag_time = Instant::now();
                    gpu.window.request_redraw();
                } else if self.show_hud || self.ruler_a.is_some() {
                    gpu.window.request_redraw();
                }
                self.cursor_px = (nx, ny);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if egui_resp.consumed {
                    if state == ElementState::Released && button == MouseButton::Left {
                        self.dragging = false;
                    }
                    return;
                }
                match (button, state) {
                    (MouseButton::Left, ElementState::Pressed) => {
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
                            // Double-click smooth zoom in toward cursor!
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
                if egui_resp.consumed {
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
                if event.state == ElementState::Pressed {
                    self.keys_held.insert(code);
                    if !event.repeat {
                        match code {
                            KeyCode::Escape => {
                                if self.nav.pick_slot.is_some() {
                                    self.nav.pick_slot = None;
                                } else if self.ruler_a.is_some() || self.ruler_mode {
                                    self.ruler_a = None;
                                    self.ruler_b = None;
                                    self.ruler_mode = false;
                                } else if self.nav.has_route_or_pins() {
                                    self.nav.clear_route();
                                } else {
                                    event_loop.exit();
                                }
                            }
                            KeyCode::KeyH | KeyCode::Tab => self.show_hud = !self.show_hud,
                            KeyCode::KeyG => self.show_grid = !self.show_grid,
                            KeyCode::KeyN => self.nav.show_navmesh = !self.nav.show_navmesh,
                            KeyCode::KeyP => {
                                self.nav.show_route_panel = !self.nav.show_route_panel;
                                if self.nav.show_route_panel && self.nav.start_world.is_none() {
                                    self.nav.pick_slot = Some(RoutePickSlot::Start);
                                    self.ruler_mode = false;
                                } else if !self.nav.show_route_panel {
                                    self.nav.pick_slot = None;
                                }
                            }
                            KeyCode::KeyM => {
                                if self.ruler_a.is_some() {
                                    self.ruler_a = None;
                                    self.ruler_b = None;
                                    self.ruler_mode = false;
                                } else {
                                    self.ruler_mode = true;
                                    self.nav.pick_slot = None;
                                }
                            }
                            KeyCode::KeyR | KeyCode::Home => {
                                self.cam
                                    .fly_to_landmark(&GATEWAY_LANDMARKS[0], &self.source, win_w, win_h);
                            }
                            KeyCode::KeyF | KeyCode::F11 => {
                                let fs = gpu.window.fullscreen();
                                gpu.window.set_fullscreen(if fs.is_some() {
                                    None
                                } else {
                                    Some(Fullscreen::Borderless(None))
                                });
                            }
                            KeyCode::KeyS if self.keys_held.contains(&KeyCode::ControlLeft) => {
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
                } else {
                    self.keys_held.remove(&code);
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = self.gpu.as_ref() {
            let (_, _, inflight) = gpu.cache.stats();
            if inflight > 0
                || self.cam.fly_target.is_some()
                || !self.keys_held.is_empty()
                || self.nav.is_busy()
            {
                gpu.window.request_redraw();
            }
        }
    }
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
    let txt_col = egui::Color32::from_rgba_unmultiplied(220, 238, 255, 165);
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
        painter.text(
            egui::pos2(lx + 3.0, 68.0),
            egui::Align2::LEFT_TOP,
            format!("{xm:+.0}m"),
            egui::FontId::monospace(10.0),
            txt_col,
        );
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
        painter.text(
            egui::pos2(8.0, ly + 2.0),
            egui::Align2::LEFT_TOP,
            format!("{ym:+.0}m"),
            egui::FontId::monospace(10.0),
            txt_col,
        );
    }
}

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
        format!("{:.3} km  ({:.0}°)", dist_m * 0.001, bearing)
    } else {
        format!("{:.1} m  ({:.0}°)", dist_m, bearing)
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

fn write_png_rgb8(path: &std::path::Path, rgb: &[u8], w: u32, h: u32) -> Result<()> {
    let f = std::fs::File::create(path)?;
    let bw = std::io::BufWriter::new(f);
    let mut enc = png::Encoder::new(bw, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(rgb)?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let source = MapSource::open(&cli.path)
        .with_context(|| format!("Failed to open map source at {}", cli.path.display()))?;
    println!(
        "[Viewer] Loaded {:?} '{}' | {}x{} px ({:.2} cm/px, grid {}x{}, z0..z{})",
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
    let mut app = ViewerApp::new(source, cli.cache_mb, cli.decode_threads, cli.navmesh);
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_and_decodes_gateway_z7_pyramid_if_present() {
        let dir = std::path::Path::new("../output/gateway_z7");
        if !dir.join("pyramid_manifest.json").exists() {
            return;
        }
        let src = MapSource::open(dir).expect("MapSource::open failed");
        assert_eq!(src.layout, MapLayout::Pyramid);
        assert_eq!(src.grid, 75);
        assert_eq!(src.tile_size, 2048);
        assert_eq!(src.max_zoom, 7);
        assert_eq!(src.total_width, 153_600);
        assert_eq!(src.total_height, 153_600);
        assert_eq!(src.level_grid(0), 1);
        assert_eq!(src.level_grid(4), 10);
        assert_eq!(src.level_grid(6), 38);
        assert_eq!(src.level_grid(7), 75);

        // Verify JXL decode across root (z0), mid-zoom (z4), and full-res 7.94 cm/px leaves (z7 Dome & River)
        for (z, x, y) in [(0, 0, 0), (4, 4, 5), (7, 36, 49), (7, 51, 32)] {
            let p = src.tile_path(z, x, y);
            let (w, h, rgba) = decode_rgba8(&p)
                .unwrap_or_else(|e| panic!("decode_rgba8 z{z} ({x},{y}) failed: {e:#}"));
            assert_eq!((w, h), (2048, 2048));
            assert_eq!(rgba.len(), 2048 * 2048 * 4);
        }

        // Verify mini-map overview loads cleanly
        let overview = src.overview_path().expect("overview.png should exist");
        let (ow, oh, orgba) = decode_rgba8(&overview).expect("decode overview.png failed");
        assert!(ow >= 256 && oh >= 256);
        assert_eq!(orgba.len(), (ow * oh * 4) as usize);

        // Verify camera & tile quad projection math
        let cam = Camera::fit_full(src.total_width, src.total_height, 1920, 1080);
        let uni = compute_tile_uniform(&src, &cam, TileKey { z: 0, x: 0, y: 0 }, 1.0, 1920.0, 1080.0)
            .expect("z0 uniform should be visible");
        assert!(uni.ndc_rect[2] > 0.0 && uni.ndc_rect[3] > 0.0);
        assert_eq!(uni.params[0], 1.0);

        // Verify world <-> map pixel exact inverse mapping
        let (wx, wy) = src.map_px_to_world_cm(73_421.5, 91_204.25);
        let (px, py) = src.world_cm_to_map_px(wx, wy);
        assert!((px - 73_421.5).abs() < 1e-6);
        assert!((py - 91_204.25).abs() < 1e-6);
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
        assert!((nav.header.max_slope_deg - 44.77).abs() < 0.05);

        // Verify Waterfalls -> SW Compound obeys AvoidWater <= Normal <= FollowWater water fractions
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
        assert!(follow.water_fraction() > 0.70, "FollowWater should heavily prefer rivers/coast");
    }
}
