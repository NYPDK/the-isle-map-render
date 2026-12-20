use crate::Camera;
use crate::canvas::{
    collect_tile_draw_cmds, compute_target_zoom_for, create_tile_pipeline, draw_coord_grid,
    load_overview_texture, pick_best_adapter, readback_buffer_to_png,
};
use crate::discovery::{DiscoveredTools, scan_map_sources, scan_navmesh_files, scan_scene_dirs};
use crate::file_browser::FileBrowserModal;
use crate::live_spectacle::LiveSpectacleState;
use crate::map_source::{MapLayout, MapSource};
use crate::nav_overlay::NavOverlayState;
use crate::render_runner;
use crate::render_runner::{GpuDeviceInfo, RenderConfig, RenderProduct};
use crate::studio_ui;
use crate::studio_ui::{
    INSPECTOR_WIDTH, StudioTab, StudioUiActions, TOP_BAR_HEIGHT, apply_studio_theme,
    draw_left_inspector, draw_top_bar, glass_panel_frame,
};
use crate::tile_cache::{TileCache, TileKey};
use crate::tools_runner::{ExtractorRunner, ExtractorUiConfig, NavStudioConfig, NavStudioRunner};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;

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
            id: "Vulkan:1002:164e:AMD Ryzen 7 7800X3D 8-Core Processor (RADV RAPHAEL_MENDOCINO)"
                .into(),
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
            let (vx1, vy1) =
                cam.screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);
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
        let (draw_cmds, _) = collect_tile_draw_cmds(
            source, cam, &mut cache, spectacle, target_z, win_w, win_h, now,
        );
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
                            let label =
                                format!("X  {:+.0} m     Y  {:+.0} m", cwx * 0.01, cwy * 0.01);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(label).small().color(studio_ui::MUTED),
                                )
                                .extend(),
                            );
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
                                let u0 = (vis_x0 / source.total_width.max(1) as f64).clamp(0.0, 1.0)
                                    as f32;
                                let v0 = (vis_y0 / source.total_height.max(1) as f64)
                                    .clamp(0.0, 1.0)
                                    as f32;
                                let u1 = (vis_x1 / source.total_width.max(1) as f64).clamp(0.0, 1.0)
                                    as f32;
                                let v1 = (vis_y1 / source.total_height.max(1) as f64)
                                    .clamp(0.0, 1.0)
                                    as f32;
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
        cam_dome.cy =
            ((blk.y0 as f64 + blk.y1 as f64 + 1.0) * 0.5 / g) * source.total_height as f64;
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
    let cam_island =
        Camera::fit_workspace(source, win_w, win_h, INSPECTOR_WIDTH, TOP_BAR_HEIGHT, 1.);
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
            name,
            StudioTab::RtRender,
            product,
            &cam_island,
            &mut idle_spec,
            &mut nav,
            false,
        )?);
    }
    Ok(saved)
}
