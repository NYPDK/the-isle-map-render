use super::StudioApp;
use crate::Camera;
use crate::canvas::{
    MAX_DRAW_SLOTS, collect_tile_draw_cmds, compute_full_map_uniform, compute_target_zoom_for,
    draw_coord_grid, draw_ruler, readback_buffer_to_png,
};
use crate::discovery::{scan_map_sources, scan_navmesh_files, scan_scene_dirs};
use crate::file_browser::BrowseTarget;
use crate::live_spectacle;
use crate::map_source::GATEWAY_LANDMARKS;
use crate::nav_overlay::area_label;
use crate::studio_ui;
use crate::studio_ui::{
    StudioTab, StudioUiActions, TOP_BAR_HEIGHT, draw_left_inspector, draw_top_bar,
    glass_panel_frame,
};
use std::path::PathBuf;
use std::time::Instant;
use winit::keyboard::KeyCode;
use winit::window::Fullscreen;

impl StudioApp {
    fn compute_target_zoom(&self) -> u32 {
        compute_target_zoom_for(&self.source, self.cam.zoom)
    }

    pub(super) fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().clamp(0.0001, 0.1);
        self.last_frame = now;
        let inst_fps = (1.0 / dt) as f32;
        self.fps_smooth = self.fps_smooth * 0.90 + inst_fps * 0.10;

        let jobs_changed = self.poll_background_jobs(now);
        self.spectacle.prune_arrivals(now);

        let Some(gpu) = self.gpu.as_mut() else { return };
        let (win_w, win_h) = (gpu.config.width, gpu.config.height);
        let scale_factor = gpu.window.scale_factor() as f32;
        let inset = if self.show_hud && self.inspector_open {
            self.inspector_width
        } else {
            0.
        };
        let top = if self.show_hud { TOP_BAR_HEIGHT } else { 0. };
        // Keep a fitted map framed when the window or side panel changes size.
        // User zooms, pans and animated camera moves keep their own view.
        let fit = Camera::fit_workspace(
            &self.source,
            win_w,
            win_h,
            inset,
            top,
            gpu.window.scale_factor(),
        );
        if self.cam == gpu.workspace_fit {
            self.cam = fit.clone();
        }
        gpu.workspace_fit = fit;
        let left_px = (inset * scale_factor) as f64;
        let top_px = (top * scale_factor) as f64;
        if !self.dragging {
            self.spectacle.update_follow_camera(
                &mut self.cam,
                &self.source,
                [win_w, win_h],
                [left_px, top_px],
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
                self.cam.clamp(
                    self.source.total_width,
                    self.source.total_height,
                    win_w,
                    win_h,
                );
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
        let any_uploaded = gpu
            .cache
            .pump_uploads(&gpu.device, &gpu.queue, upload_limit);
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
                "minimap_overview",
                img,
                egui::TextureOptions::LINEAR,
            ));
            gpu.backdrop_gpu =
                Some(
                    gpu.cache
                        .create_standalone_tile(&gpu.device, &gpu.queue, w, h, &rgba),
                );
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
            let uni =
                compute_full_map_uniform(&self.source, &self.cam, 1.0, win_w as f64, win_h as f64);
            let offset = overview_slot as u64 * gpu.uni_stride as u64;
            gpu.queue
                .write_buffer(&gpu.tile_uni_buf, offset, bytemuck::bytes_of(&uni));
        }
        if show_backdrop {
            let bd_uni =
                compute_full_map_uniform(&self.source, &self.cam, 0.24, win_w as f64, win_h as f64);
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

        let (vis_x1, vis_y1) =
            self.cam
                .screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);
        let (map_left, map_top) =
            self.cam
                .screen_to_map(left_px, top_px, win_w as f64, win_h as f64);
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

        let tile_span = self.source.tile_size as f64 * self.source.level_scale(target_z) as f64;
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
            if self.active_tab != StudioTab::MapNav
                && self.inspector_open
                && self.nav.pick_slot.is_some()
            {
                self.nav.pick_slot = None;
                self.nav.show_route_panel = false;
            }
            // 7. Collapsible workspace panel
            if self.inspector_open {
                let actual_w = draw_left_inspector(
                    ctx,
                    &mut self.active_tab,
                    &self.source,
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

            if self.active_tab == StudioTab::RtRender
                && !self.render_runner.running
                && !self.extractor_runner.running
                && !self.spectacle.pyramid_busy
                && !self.nav_studio_runner.busy
                && !self.spectacle.picking_subrange
            {
                let cx = (current_view_bounds_cm[0] + current_view_bounds_cm[2]) * 0.5;
                let cy = (current_view_bounds_cm[1] + current_view_bounds_cm[3]) * 0.5;
                let uv = [
                    (cx - self.source.world_min[0])
                        / (self.source.world_max[0] - self.source.world_min[0]).max(1.),
                    (cy - self.source.world_min[1])
                        / (self.source.world_max[1] - self.source.world_min[1]).max(1.),
                ];
                self.lighting
                    .show(ctx, &mut self.render_cfg, uv, sidebar_offset_x);
            } else {
                self.lighting.reset();
            }

            let empty = self.source.is_live_blueprint
                && gpu.backdrop_gpu.is_none()
                && !self.lighting.visible()
                && !self.spectacle.active
                && self.spectacle.completed_tiles.is_empty()
                && self.spectacle.skipped_tiles.is_empty()
                && !self.spectacle.picking_subrange
                && !self.nav.show_navmesh
                && !self.nav.has_route_or_pins()
                && !self.ruler_mode
                && self.ruler_a.is_none()
                && !self.show_grid
                && self.spectacle.selected_subrange.is_none()
                && !self.spectacle.show_log_drawer;
            if empty
                && ctx.available_rect().width() >= 290.
                && ctx.available_rect().height() >= 220.
            {
                ctx.layer_painter(egui::LayerId::background()).rect_filled(
                    ctx.available_rect(),
                    0.,
                    egui::Color32::from_rgb(14, 22, 27),
                );
                studio_ui::empty_canvas(
                    ctx,
                    self.inspector_open.then_some(self.active_tab),
                    &self.render_cfg,
                    self.extractor_cfg.command,
                    &mut self.file_browser,
                    &mut ui_actions,
                );
            }

            // 8. Floating render progress and log
            pill_actions = self
                .spectacle
                .draw_telemetry_pill(ctx, now, sidebar_offset_x);
            self.spectacle.draw_log_drawer(ctx, sidebar_offset_x);

            let panel_frame = glass_panel_frame(ctx);

            // 9. Bottom-left cursor telemetry pill (cleanly offset past open sidebar & never wraps into a tall narrow box!)
            let screen_w = ctx.screen_rect().width();
            let cropped = map_left > 0.
                || map_top > 0.
                || vis_x1 < self.source.total_width as f64
                || vis_y1 < self.source.total_height as f64;
            let show_minimap = (cropped || self.spectacle.active)
                && screen_w - sidebar_offset_x >= 520.
                && !self.spectacle.show_log_drawer;
            let reserve = if show_minimap { 245. } else { 48. };
            let coords_max_w = (screen_w - sidebar_offset_x - reserve).max(120.);
            if !empty
                || self
                    .status_toast
                    .as_ref()
                    .is_some_and(|(_, ts)| ts.elapsed().as_secs() < 4)
            {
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
                            if !empty {
                                let gx = (cur_mx / self.source.total_width.max(1) as f64) * 1000.0;
                                let gy = (cur_my / self.source.total_height.max(1) as f64) * 1000.0;
                                let t_x = (cur_mx / tile_span.max(1.0)).floor() as i64;
                                let t_y = (cur_my / tile_span.max(1.0)).floor() as i64;
                                let nav_suffix = cursor_nav_area
                                    .map(|a| format!("  |  Nav: {}", area_label(a)))
                                    .unwrap_or_default();
                                let coords_text = format!(
                                    "X  {:+.0} m     Y  {:+.0} m{nav_suffix}",
                                    cur_wx_cm * 0.01,
                                    cur_wy_cm * 0.01
                                );
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(coords_text)
                                            .small()
                                            .color(studio_ui::MUTED),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(format!(
                                    "Grid  {gx:.1}, {gy:.1}   ·   Tile z{target_z}  {t_x}, {t_y}"
                                ));
                            }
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
            }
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

                            let u0 = (map_left / self.source.total_width.max(1) as f64)
                                .clamp(0.0, 1.0) as f32;
                            let v0 = (map_top / self.source.total_height.max(1) as f64)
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
            if ui_actions.open_map {
                self.file_browser.open_map(&self.source);
            }
            browser_picked = self.file_browser.show(ctx);
        });

        self.ui_repaint = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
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

        gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );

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
        if let Some(tab) = ui_actions.use_extraction {
            let output = self.tools.repo_root.join(&self.extractor_cfg.out_dir);
            if tab == StudioTab::RtRender
                && !self.render_runner.running
                && !self.spectacle.pyramid_busy
            {
                self.render_cfg.scene_dir = output;
                self.render_cfg.sync_default_out_dir(&self.tools.repo_root);
            } else if tab == StudioTab::NavMeshStudio && !self.nav_studio_runner.busy {
                self.nav_studio_cfg.collision_dir = crate::tools_runner::collision_folder(&output);
                self.nav_studio_cfg.scene_dir = output;
                self.nav_studio_cfg.export_mode = false;
            }
            ui_actions.workspace = Some(tab);
        }
        if let Some(task) = ui_actions.extract_task {
            if !self.extractor_runner.running {
                self.extractor_cfg.select_task(task, &self.tools.repo_root);
            }
            ui_actions.workspace = Some(StudioTab::ExtractExport);
        }
        if let Some(tab) = ui_actions.workspace {
            self.active_tab = tab;
            self.inspector_open = true;
            gpu.window.request_redraw();
        }
        if let Some((target, path)) = browser_picked {
            self.apply_browser_selection(target, path);
        }
        if let Some(lm) = ui_actions.fly_landmark {
            if lm.name == GATEWAY_LANDMARKS[0].name {
                self.cam = Camera::fit_workspace(
                    &self.source,
                    win_w,
                    win_h,
                    sidebar_offset_x,
                    TOP_BAR_HEIGHT,
                    scale_factor as f64,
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
            self.cam.clamp(
                self.source.total_width,
                self.source.total_height,
                win_w,
                win_h,
            );
        }
        if let Some(p) = ui_actions.load_map_path {
            self.apply_browser_selection(BrowseTarget::MapSource, p);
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
            self.spectacle
                .mark_exited(false, true, None, Instant::now());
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
            if let Err(e) = self
                .extractor_runner
                .start(&self.extractor_cfg, &self.tools)
            {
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

        self.animate_frame =
            cam_animating || kb_moved || any_uploaded || any_fading || nav_changed || jobs_changed;
    }
}
