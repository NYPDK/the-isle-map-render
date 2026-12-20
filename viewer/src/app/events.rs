use super::StudioApp;
use crate::Camera;
use crate::live_spectacle::LiveSpectacleState;
use crate::nav_overlay::RoutePickSlot;
use crate::studio_ui::{StudioTab, TOP_BAR_HEIGHT};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, WindowId};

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
            WindowEvent::DroppedFile(path) if !self.file_browser.open => {
                gpu.window.request_redraw();
                self.show_hud = true;
                if self.render_runner.running || self.spectacle.pyramid_busy {
                    self.set_toast("Wait for the render to finish before dropping a new source.");
                } else if let Some((target, path)) =
                    crate::file_browser::FileBrowserModal::dropped_source(path)
                {
                    self.apply_browser_selection(target, path);
                } else {
                    self.set_toast("Drop a PNG, JPEG XL, map folder or extracted scene.");
                }
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                    if self.cam != gpu.workspace_fit {
                        self.cam.clamp(
                            self.source.total_width,
                            self.source.total_height,
                            new_size.width,
                            new_size.height,
                        );
                    }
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
                    self.cam.clamp(
                        self.source.total_width,
                        self.source.total_height,
                        win_w,
                        win_h,
                    );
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
                            self.ruler_a = None;
                            self.ruler_b = None;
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
                            if let (Some(a), Some(b)) = (
                                self.spectacle.subrange_drag_a.take(),
                                self.spectacle.subrange_drag_b.take(),
                            ) {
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
                                    format!(
                                        "Selected tile region {x0},{y0}..{x1},{y1} ({count} tiles)"
                                    ),
                                    Instant::now(),
                                ));
                            }
                        }
                        self.dragging = false;
                        gpu.window.request_redraw();
                    }
                    (MouseButton::Right, ElementState::Pressed) => {
                        self.nav.show_route_panel = false;
                        self.nav.pick_slot = None;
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
                            self.ruler_a = None;
                            self.ruler_b = None;
                            self.ruler_mode = false;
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
                                self.nav.show_route_panel = false;
                                self.ruler_mode = true;
                                self.nav.pick_slot = None;
                            }
                        }
                        KeyCode::KeyR | KeyCode::Home => {
                            self.cam = Camera::fit_workspace(
                                &self.source,
                                win_w,
                                win_h,
                                if self.show_hud && self.inspector_open {
                                    self.inspector_width
                                } else {
                                    0.
                                },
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
                        KeyCode::KeyO if ctrl => {
                            self.show_hud = true;
                            self.file_browser.open_map(&self.source);
                            gpu.window.request_redraw();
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
        let busy = polling
            || self.animate_frame
            || moving
            || gpu.cache.pending()
            || gpu.overview_rx.is_some()
            || self.nav.is_busy()
            || self.spectacle.is_animating(now)
            || self.render_runner.running
            || self.render_runner.probing
            || self.extractor_runner.running
            || self.nav_studio_runner.busy;
        // Pointer and keyboard events can still trigger immediate redraws.
        // Poll background workers at a bounded rate instead of spinning.
        let interval_ms = if moving || !(self.render_runner.running || polling) {
            16
        } else {
            33
        };
        let next = self.last_frame + std::time::Duration::from_millis(interval_ms);
        let deadline = if busy {
            Some(next)
        } else {
            self.ui_repaint.map(|t| t.max(next))
        };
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
