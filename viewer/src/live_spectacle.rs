use crate::Camera;
use crate::cycles_runner::{CyclesEvent, resolve_event_tile_path};
use crate::map_source::MapSource;
use crate::pyramid_builder::PyramidProgress;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const ARRIVAL_GLOW_SECS: f32 = 0.85;

#[derive(Clone, Debug)]
pub struct ActiveTileState {
    pub tx: u32,
    pub ty: u32,
    pub zoom: u32,
    pub started_at: Instant,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ActiveMacroBlock {
    pub bx: u32,
    pub by: u32,
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

#[derive(Clone, Debug)]
pub enum LiveSpectacleAction {
    None,
    ReloadTile {
        z: u32,
        tx: u32,
        ty: u32,
        path: PathBuf,
        follow_tile: bool,
    },
    FlyToTile {
        tx: u32,
        ty: u32,
        zoom: u32,
    },
    RenderFinished {
        completed: u32,
        skipped: u32,
        total: u32,
    },
}

#[derive(Default, Clone, Debug)]
pub struct TelemetryPillActions {
    pub stop_render: bool,
    pub dismiss_pill: bool,
    pub fly_to_active: bool,
}

pub struct LiveSpectacleState {
    pub active: bool,
    pub visible_pill: bool,
    pub out_dir: PathBuf,
    pub grid: u32,
    pub tile_size: u32,
    pub max_zoom: u32,

    pub active_tile: Option<ActiveTileState>,
    pub active_block: Option<ActiveMacroBlock>,
    pub recent_arrivals: HashMap<(u32, u32, u32), Instant>,
    pub completed_tiles: HashSet<(u32, u32)>,
    pub skipped_tiles: HashSet<(u32, u32)>,

    pub completed_count: u32,
    pub skipped_count: u32,
    pub total_count: u32,
    pub tile_times_s: VecDeque<f32>,

    pub started_at: Option<Instant>,
    pub finished_at: Option<Instant>,
    pub active_gpu: String,
    pub phase: String,
    pub last_error: Option<String>,

    pub follow_active_tile: bool,
    pub show_blueprint_grid: bool,
    pub show_log_drawer: bool,
    pub logs: VecDeque<String>,

    /// Interactive visual drag-to-pick tile sub-range on the map
    pub picking_subrange: bool,
    pub subrange_drag_a: Option<(f64, f64)>,
    pub subrange_drag_b: Option<(f64, f64)>,
    pub selected_subrange: Option<(u32, u32, u32, u32)>,

    /// Live status of native Rust pyramid builder
    pub pyramid_progress: Option<PyramidProgress>,
    pub pyramid_busy: bool,
}

impl Default for LiveSpectacleState {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveSpectacleState {
    pub fn new() -> Self {
        Self {
            active: false,
            visible_pill: false,
            out_dir: PathBuf::new(),
            grid: 16,
            tile_size: 1024,
            max_zoom: 4,
            active_tile: None,
            active_block: None,
            recent_arrivals: HashMap::new(),
            completed_tiles: HashSet::new(),
            skipped_tiles: HashSet::new(),
            completed_count: 0,
            skipped_count: 0,
            total_count: 0,
            tile_times_s: VecDeque::new(),
            started_at: None,
            finished_at: None,
            active_gpu: "Auto Discrete GPU".to_string(),
            phase: "Idle".to_string(),
            last_error: None,
            follow_active_tile: false,
            show_blueprint_grid: true,
            show_log_drawer: false,
            logs: VecDeque::new(),
            picking_subrange: false,
            subrange_drag_a: None,
            subrange_drag_b: None,
            selected_subrange: None,
            pyramid_progress: None,
            pyramid_busy: false,
        }
    }

    pub fn begin_session(
        &mut self,
        out_dir: PathBuf,
        grid: u32,
        tile_size: u32,
        max_zoom: u32,
        total_tiles: u32,
        gpu_label: String,
    ) {
        self.active = true;
        self.visible_pill = true;
        self.out_dir = out_dir;
        self.grid = grid.max(1);
        self.tile_size = tile_size.max(64);
        self.max_zoom = max_zoom;
        self.active_tile = None;
        self.active_block = None;
        self.recent_arrivals.clear();
        self.completed_tiles.clear();
        self.skipped_tiles.clear();
        self.completed_count = 0;
        self.skipped_count = 0;
        self.total_count = total_tiles.max(1);
        self.tile_times_s.clear();
        self.started_at = Some(Instant::now());
        self.finished_at = None;
        self.active_gpu = gpu_label;
        self.phase = "Initializing Cycles...".to_string();
        self.last_error = None;
        self.show_blueprint_grid = true;
        self.push_log(format!(
            "[Studio] Live Cycles render started: {}x{} grid @ {}px ({} tiles)",
            self.grid, self.grid, self.tile_size, self.total_count
        ));
    }

    pub fn push_log(&mut self, line: String) {
        if self.logs.len() >= 500 {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    pub fn apply_event(&mut self, ev: &CyclesEvent, now: Instant) -> LiveSpectacleAction {
        match ev {
            CyclesEvent::Devices { devices } => {
                if let Some(sel) = devices.iter().find(|d| d.recommended) {
                    self.active_gpu = format!("{} ({})", sel.name, sel.backend);
                }
                LiveSpectacleAction::None
            }
            CyclesEvent::Init {
                grid,
                tile_size,
                max_zoom,
                total_tiles,
                device_name,
                ..
            } => {
                if let Some(g) = grid {
                    self.grid = (*g).max(1);
                }
                if let Some(ts) = tile_size {
                    self.tile_size = (*ts).max(64);
                }
                if let Some(mz) = max_zoom {
                    self.max_zoom = *mz;
                }
                if let Some(t) = total_tiles {
                    self.total_count = (*t).max(1);
                }
                if let Some(dev) = device_name {
                    if !dev.trim().is_empty() {
                        self.active_gpu = dev.clone();
                    }
                }
                self.phase = "Cycles Ready".to_string();
                self.push_log(format!(
                    "[Cycles] Init {}x{} (z{}, {}px) on {} | {} target tiles",
                    self.grid, self.grid, self.max_zoom, self.tile_size, self.active_gpu, self.total_count
                ));
                LiveSpectacleAction::None
            }
            CyclesEvent::BlockLoading {
                bx,
                by,
                x0,
                y0,
                x1,
                y1,
                message,
            } => {
                self.active_block = Some(ActiveMacroBlock {
                    bx: *bx,
                    by: *by,
                    x0: *x0,
                    y0: *y0,
                    x1: *x1,
                    y1: *y1,
                });
                self.phase = format!("Loading Block [{x0},{y0}..{x1},{y1}]");
                let msg = message
                    .clone()
                    .unwrap_or_else(|| format!("Building Cycles BVH for macro-block ({bx},{by}) [{x0},{y0}..{x1},{y1}]"));
                self.push_log(format!("[Cycles] {msg}"));
                LiveSpectacleAction::None
            }
            CyclesEvent::TileStart { tx, ty, zoom } => {
                let z = if *zoom == 0 && self.max_zoom > 0 {
                    self.max_zoom
                } else {
                    *zoom
                };
                self.active_tile = Some(ActiveTileState {
                    tx: *tx,
                    ty: *ty,
                    zoom: z,
                    started_at: now,
                });
                self.phase = format!("Tracing Tile ({tx}, {ty})");
                if self.follow_active_tile {
                    LiveSpectacleAction::FlyToTile {
                        tx: *tx,
                        ty: *ty,
                        zoom: z,
                    }
                } else {
                    LiveSpectacleAction::None
                }
            }
            CyclesEvent::TileDone {
                tx,
                ty,
                zoom,
                path,
                elapsed_s,
                completed,
                total,
                skipped,
            } => {
                let z = if *zoom == 0 && self.max_zoom > 0 {
                    self.max_zoom
                } else {
                    *zoom
                };
                if let Some(cur) = &self.active_tile {
                    if cur.tx == *tx && cur.ty == *ty {
                        self.active_tile = None;
                    }
                }
                if *skipped {
                    self.skipped_tiles.insert((*tx, *ty));
                    self.skipped_count = self.skipped_count.saturating_add(1);
                } else {
                    self.completed_tiles.insert((*tx, *ty));
                    if *elapsed_s > 0.001 {
                        if self.tile_times_s.len() >= 32 {
                            self.tile_times_s.pop_front();
                        }
                        self.tile_times_s.push_back(*elapsed_s);
                    }
                }
                if *completed > 0 {
                    self.completed_count = *completed;
                } else {
                    self.completed_count =
                        (self.completed_tiles.len() + self.skipped_tiles.len()) as u32;
                }
                if *total > 0 {
                    self.total_count = *total;
                }
                self.recent_arrivals.insert((z, *tx, *ty), now);
                self.push_log(format!(
                    "[Cycles] Tile z{z} ({tx:03},{ty:03}) {} in {:.2}s ({}/{})",
                    if *skipped { "skipped" } else { "done" },
                    elapsed_s,
                    self.completed_count,
                    self.total_count
                ));
                let full_path = if path.trim().is_empty() {
                    self.out_dir
                        .join("tiles")
                        .join(format!("z{z}"))
                        .join(format!("{ty:03}"))
                        .join(format!("{tx:03}.png"))
                } else {
                    resolve_event_tile_path(&self.out_dir, path)
                };
                LiveSpectacleAction::ReloadTile {
                    z,
                    tx: *tx,
                    ty: *ty,
                    path: full_path,
                    follow_tile: self.follow_active_tile,
                }
            }
            CyclesEvent::TileSkipped {
                tx,
                ty,
                zoom,
                path,
                completed,
                total,
            } => {
                let z = if *zoom == 0 && self.max_zoom > 0 {
                    self.max_zoom
                } else {
                    *zoom
                };
                self.skipped_tiles.insert((*tx, *ty));
                self.skipped_count = self.skipped_count.saturating_add(1);
                if let Some(c) = completed {
                    self.completed_count = *c;
                } else {
                    self.completed_count =
                        (self.completed_tiles.len() + self.skipped_tiles.len()) as u32;
                }
                if let Some(t) = total {
                    self.total_count = (*t).max(1);
                }
                let full_path = path
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|p| resolve_event_tile_path(&self.out_dir, p))
                    .unwrap_or_else(|| {
                        self.out_dir
                            .join("tiles")
                            .join(format!("z{z}"))
                            .join(format!("{ty:03}"))
                            .join(format!("{tx:03}.png"))
                    });
                LiveSpectacleAction::ReloadTile {
                    z,
                    tx: *tx,
                    ty: *ty,
                    path: full_path,
                    follow_tile: false,
                }
            }
            CyclesEvent::Error { message, fatal } => {
                self.last_error = Some(message.clone());
                self.push_log(format!("[ERROR] {message}"));
                if *fatal {
                    self.active = false;
                    self.active_tile = None;
                    self.phase = "Render Failed".to_string();
                }
                LiveSpectacleAction::None
            }
            CyclesEvent::Finished {
                completed,
                skipped,
                total,
                elapsed_s,
                ..
            } => {
                self.active = false;
                self.active_tile = None;
                self.active_block = None;
                self.finished_at = Some(now);
                if *completed > 0 {
                    self.completed_count = *completed;
                }
                if *skipped > 0 {
                    self.skipped_count = *skipped;
                }
                if *total > 0 {
                    self.total_count = *total;
                }
                self.phase = format!("Render Complete ({:.1}s)", elapsed_s);
                self.push_log(format!(
                    "[Cycles] Finished: {}/{} tiles ({} skipped) in {:.1}s",
                    self.completed_count, self.total_count, self.skipped_count, elapsed_s
                ));
                LiveSpectacleAction::RenderFinished {
                    completed: self.completed_count,
                    skipped: self.skipped_count,
                    total: self.total_count,
                }
            }
        }
    }

    pub fn mark_exited(&mut self, success: bool, cancelled: bool, code: Option<i32>, now: Instant) {
        if self.active {
            self.active = false;
            self.active_tile = None;
            self.active_block = None;
            self.finished_at = Some(now);
            if cancelled {
                self.phase = "Render Stopped".to_string();
                self.push_log("[Studio] Cycles render stopped by user.".to_string());
            } else if success {
                self.phase = "Render Complete".to_string();
            } else {
                let msg = format!("Blender exited with code {:?}", code);
                self.phase = msg.clone();
                self.last_error = Some(msg.clone());
                self.push_log(format!("[ERROR] {msg}"));
            }
        }
    }

    pub fn prune_arrivals(&mut self, now: Instant) {
        self.recent_arrivals
            .retain(|_, ts| now.saturating_duration_since(*ts).as_secs_f32() < ARRIVAL_GLOW_SECS);
    }

    pub fn is_animating(&self, now: Instant) -> bool {
        self.active
            || self.pyramid_busy
            || self
                .recent_arrivals
                .values()
                .any(|ts| now.saturating_duration_since(*ts).as_secs_f32() < ARRIVAL_GLOW_SECS)
    }

    pub fn progress_fraction(&self) -> f32 {
        if self.total_count == 0 {
            return 0.0;
        }
        (self.completed_count as f32 / self.total_count as f32).clamp(0.0, 1.0)
    }

    pub fn avg_sec_per_tile(&self) -> Option<f32> {
        if self.tile_times_s.is_empty() {
            return None;
        }
        let sum: f32 = self.tile_times_s.iter().sum();
        Some(sum / self.tile_times_s.len() as f32)
    }

    pub fn eta_seconds(&self) -> Option<f32> {
        let spt = self.avg_sec_per_tile()?;
        let remaining = self.total_count.saturating_sub(self.completed_count);
        Some(remaining as f32 * spt)
    }

    pub fn elapsed_seconds(&self, now: Instant) -> f32 {
        let Some(start) = self.started_at else {
            return 0.0;
        };
        let end = self.finished_at.unwrap_or(now);
        end.saturating_duration_since(start).as_secs_f32()
    }

    /// Populates a deterministic showcase spectacle state for visual verification / smoke screenshots.
    pub fn seed_demo_spectacle(
        &mut self,
        out_dir: &Path,
        grid: u32,
        tile_size: u32,
        max_zoom: u32,
        now: Instant,
    ) {
        self.active = true;
        self.visible_pill = true;
        self.out_dir = out_dir.to_path_buf();
        self.grid = grid;
        self.tile_size = tile_size;
        self.max_zoom = max_zoom;
        self.total_count = 16;
        self.completed_count = 10;
        self.skipped_count = 0;
        self.started_at = Some(now - Duration::from_secs(34));
        self.finished_at = None;
        self.active_gpu = "AMD Radeon RX 9070 XT (HIP)".to_string();
        self.phase = "Tracing Tile (36, 44)".to_string();
        self.follow_active_tile = false;
        self.show_blueprint_grid = true;

        // Place an active 4x4 macro-block around Dome (tiles 34..37, 42..45 at grid=75)
        let bx0 = (grid * 45 / 100).min(grid.saturating_sub(4));
        let by0 = (grid * 56 / 100).min(grid.saturating_sub(4));
        self.active_block = Some(ActiveMacroBlock {
            bx: bx0 / 4,
            by: by0 / 4,
            x0: bx0,
            y0: by0,
            x1: bx0 + 3,
            y1: by0 + 3,
        });

        self.completed_tiles.clear();
        for dy in 0..4 {
            for dx in 0..4 {
                let idx = dy * 4 + dx;
                if idx < 10 {
                    self.completed_tiles.insert((bx0 + dx, by0 + dy));
                }
            }
        }

        // Two recent arrival flashes (just completed tiles!)
        self.recent_arrivals.clear();
        self.recent_arrivals
            .insert((max_zoom, bx0 + 1, by0 + 2), now - Duration::from_millis(120));
        self.recent_arrivals
            .insert((max_zoom, bx0, by0 + 2), now - Duration::from_millis(420));

        // Active tile currently tracing with live laser scan-line!
        self.active_tile = Some(ActiveTileState {
            tx: bx0 + 2,
            ty: by0 + 2,
            zoom: max_zoom,
            started_at: now - Duration::from_millis(1650),
        });
        self.phase = format!("Tracing Tile ({}, {})", bx0 + 2, by0 + 2);
        self.tile_times_s = VecDeque::from([3.4, 3.2, 3.6, 3.1, 3.5]);
        self.logs = VecDeque::from([
            "[Cycles] Discrete GPU: AMD Radeon RX 9070 XT (HIP) | Disabled iGPU: AMD Ryzen 7 7800X3D".into(),
            format!("[Cycles] Building persistent BVH for macro-block [{bx0},{by0}..{},{}]", bx0 + 3, by0 + 3),
            format!("[Cycles] Tile z{max_zoom} ({:03},{:03}) done in 3.24s (9/16)", bx0, by0 + 2),
            format!("[Cycles] Tile z{max_zoom} ({:03},{:03}) done in 3.12s (10/16)", bx0 + 1, by0 + 2),
            format!("[Cycles] Tracing tile z{max_zoom} ({:03},{:03}) @ 64 spp + OIDN...", bx0 + 2, by0 + 2),
        ]);
    }

    /// Converts a drag rectangle in leaf map pixels into tile coordinates `(x0, y0, x1, y1)` for a target grid.
    pub fn drag_to_tile_range(
        source: &MapSource,
        a_map: (f64, f64),
        b_map: (f64, f64),
        target_grid: u32,
    ) -> (u32, u32, u32, u32) {
        let g = target_grid.max(1) as f64;
        let u0 = (a_map.0.min(b_map.0) / source.total_width.max(1) as f64).clamp(0.0, 0.999999);
        let u1 = (a_map.0.max(b_map.0) / source.total_width.max(1) as f64).clamp(0.0, 0.999999);
        let v0 = (a_map.1.min(b_map.1) / source.total_height.max(1) as f64).clamp(0.0, 0.999999);
        let v1 = (a_map.1.max(b_map.1) / source.total_height.max(1) as f64).clamp(0.0, 0.999999);
        let tx0 = (u0 * g).floor() as u32;
        let ty0 = (v0 * g).floor() as u32;
        let tx1 = (u1 * g).floor().min(g - 1.0) as u32;
        let ty1 = (v1 * g).floor().min(g - 1.0) as u32;
        (tx0, ty0, tx1.max(tx0), ty1.max(ty0))
    }

    /// Draws the Live Tile Rendering Spectacle directly on the map canvas:
    /// blueprint grid, macro-block frame, active scan-line tile reticle, arrival glow flashes,
    /// and interactive sub-range selector box.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_canvas_overlay(
        &self,
        painter: &egui::Painter,
        source: &MapSource,
        cam: &Camera,
        win_w: f64,
        win_h: f64,
        ppp: f64,
        now: Instant,
        config_grid: u32,
    ) {
        let tile_rect_screen = |tx0: u32, ty0: u32, tx1: u32, ty1: u32, grid: u32| -> egui::Rect {
            let g = grid.max(1) as f64;
            let mx0 = (tx0 as f64 / g) * source.total_width as f64;
            let my0 = (ty0 as f64 / g) * source.total_height as f64;
            let mx1 = ((tx1 + 1) as f64 / g) * source.total_width as f64;
            let my1 = ((ty1 + 1) as f64 / g) * source.total_height as f64;
            let (sx0, sy0) = cam.map_to_screen(mx0, my0, win_w, win_h);
            let (sx1, sy1) = cam.map_to_screen(mx1, my1, win_w, win_h);
            egui::Rect::from_min_max(
                egui::pos2((sx0 / ppp) as f32, (sy0 / ppp) as f32),
                egui::pos2((sx1 / ppp) as f32, (sy1 / ppp) as f32),
            )
        };

        // 1. Sleek Blueprint Island Bounds & Tile Grid during live render or empty blueprint mode
        if self.active || source.is_live_blueprint {
            let full_rect = tile_rect_screen(0, 0, self.grid.saturating_sub(1), self.grid.saturating_sub(1), self.grid);
            if source.is_live_blueprint {
                painter.rect_filled(
                    full_rect,
                    0.0,
                    egui::Color32::from_rgba_unmultiplied(8, 20, 34, 95),
                );
            }
            if self.show_blueprint_grid {
                let g = self.grid.max(1);
                let cell_px = full_rect.width() / g as f32;
                let stride = if cell_px < 10.0 {
                    4
                } else if cell_px < 22.0 {
                    2
                } else {
                    1
                };
                let grid_col = egui::Color32::from_rgba_unmultiplied(64, 175, 225, 36);
                let major_col = egui::Color32::from_rgba_unmultiplied(86, 204, 242, 68);
                for i in (0..=g).step_by(stride) {
                    let t = i as f32 / g as f32;
                    let stroke_col = if i % 4 == 0 { major_col } else { grid_col };
                    let x = full_rect.left() + t * full_rect.width();
                    let y = full_rect.top() + t * full_rect.height();
                    painter.line_segment(
                        [egui::pos2(x, full_rect.top()), egui::pos2(x, full_rect.bottom())],
                        egui::Stroke::new(1.0, stroke_col),
                    );
                    painter.line_segment(
                        [egui::pos2(full_rect.left(), y), egui::pos2(full_rect.right(), y)],
                        egui::Stroke::new(1.0, stroke_col),
                    );
                }
            }
            // Crisp island frame border
            painter.rect_stroke(
                full_rect,
                0.0,
                egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(72, 196, 240, 125)),
                egui::StrokeKind::Middle,
            );
        }

        // 2. Interactive visual sub-range drag preview or selected sub-range outline
        let active_subrange = if let (Some(a), Some(b)) = (self.subrange_drag_a, self.subrange_drag_b) {
            Some(Self::drag_to_tile_range(source, a, b, config_grid))
        } else {
            self.selected_subrange
        };
        if let Some((x0, y0, x1, y1)) = active_subrange {
            if self.picking_subrange || self.subrange_drag_a.is_some() {
                let r = tile_rect_screen(x0, y0, x1, y1, config_grid);
                painter.rect_filled(
                    r,
                    2.0,
                    egui::Color32::from_rgba_unmultiplied(56, 189, 248, 36),
                );
                painter.rect_stroke(
                    r,
                    2.0,
                    egui::Stroke::new(2.0, egui::Color32::from_rgb(56, 189, 248)),
                    egui::StrokeKind::Middle,
                );
                let count = (x1 - x0 + 1) * (y1 - y0 + 1);
                let badge = format!(
                    "REGION {x0},{y0}..{x1},{y1}  ({}x{} = {count} tiles)",
                    x1 - x0 + 1,
                    y1 - y0 + 1
                );
                draw_floating_tag(
                    painter,
                    egui::pos2(r.center().x, r.top() - 14.0),
                    &badge,
                    egui::Color32::from_rgb(56, 189, 248),
                );
            }
        }

        // 3. Active Macro-Block outline
        if let Some(blk) = self.active_block {
            let r = tile_rect_screen(blk.x0, blk.y0, blk.x1, blk.y1, self.grid);
            painter.rect_filled(
                r,
                2.0,
                egui::Color32::from_rgba_unmultiplied(16, 185, 129, 14),
            );
            // Outer soft glow + crisp border
            painter.rect_stroke(
                r.expand(2.0),
                3.0,
                egui::Stroke::new(4.0, egui::Color32::from_rgba_unmultiplied(56, 189, 248, 45)),
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                r,
                2.0,
                egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(94, 234, 212, 185)),
                egui::StrokeKind::Middle,
            );
            if r.width() > 48.0 {
                let tag = format!("MACRO-BLOCK [{},{}..{},{}]", blk.x0, blk.y0, blk.x1, blk.y1);
                draw_floating_tag(
                    painter,
                    egui::pos2(r.left() + 82.0, r.top() - 13.0),
                    &tag,
                    egui::Color32::from_rgb(94, 234, 212),
                );
            }
        }

        // 4. Tile Arrival Glow & Fade-In Flash (~0.85s) on freshly completed tiles!
        for (&(_z, tx, ty), &arrived_at) in &self.recent_arrivals {
            let age = now.saturating_duration_since(arrived_at).as_secs_f32();
            if age >= ARRIVAL_GLOW_SECS {
                continue;
            }
            let t = (age / ARRIVAL_GLOW_SECS).clamp(0.0, 1.0);
            let flash_strength = (1.0 - t).powf(2.4);
            let border_strength = (1.0 - t).powf(1.4);
            let r = tile_rect_screen(tx, ty, tx, ty, self.grid);

            // Soft luminous white-emerald bloom fading out cleanly into crisp tile
            let fill_a = (flash_strength * 135.0) as u8;
            painter.rect_filled(
                r,
                0.0,
                egui::Color32::from_rgba_unmultiplied(165, 255, 220, fill_a),
            );

            // Expanding soft outer halo + crisp inner border
            let halo_a = (border_strength * 120.0) as u8;
            let edge_a = (border_strength * 245.0) as u8;
            painter.rect_stroke(
                r.expand(1.5 + t * 5.0),
                2.0,
                egui::Stroke::new(4.0, egui::Color32::from_rgba_unmultiplied(52, 211, 153, halo_a)),
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                r,
                1.0,
                egui::Stroke::new(2.2, egui::Color32::from_rgba_unmultiplied(110, 255, 200, edge_a)),
                egui::StrokeKind::Middle,
            );
        }

        // 5. Active Rendering Tile: Pulsing Scan-Line Laser + Tactical Corner Reticles!
        if let Some(cur) = &self.active_tile {
            let r = tile_rect_screen(cur.tx, cur.ty, cur.tx, cur.ty, self.grid);
            let elapsed = now.saturating_duration_since(cur.started_at).as_secs_f32();
            let pulse = 0.5 + 0.5 * (elapsed * 5.2).sin();

            // Translucent scan chamber fill
            painter.rect_filled(
                r,
                1.0,
                egui::Color32::from_rgba_unmultiplied(14, 165, 233, (26.0 + pulse * 18.0) as u8),
            );

            // Animated laser scan-line sweeping cleanly top-to-bottom across the tile
            let sweep = (elapsed * 0.85) % 1.0;
            let scan_y = r.top() + sweep * r.height();
            let trail_h = (r.height() * 0.22).clamp(6.0, 48.0);
            let trail_top = (scan_y - trail_h).max(r.top());
            if scan_y > trail_top + 1.0 {
                let trail_rect = egui::Rect::from_min_max(
                    egui::pos2(r.left(), trail_top),
                    egui::pos2(r.right(), scan_y),
                );
                painter.rect_filled(
                    trail_rect,
                    0.0,
                    egui::Color32::from_rgba_unmultiplied(56, 189, 248, 42),
                );
            }
            // Bright scan beam core + glow
            painter.line_segment(
                [egui::pos2(r.left(), scan_y), egui::pos2(r.right(), scan_y)],
                egui::Stroke::new(4.5, egui::Color32::from_rgba_unmultiplied(56, 189, 248, 95)),
            );
            painter.line_segment(
                [egui::pos2(r.left(), scan_y), egui::pos2(r.right(), scan_y)],
                egui::Stroke::new(1.8, egui::Color32::from_rgb(186, 242, 255)),
            );

            // Subtle pulsing frame
            let border_a = (155.0 + pulse * 95.0) as u8;
            painter.rect_stroke(
                r,
                1.0,
                egui::Stroke::new(
                    1.6,
                    egui::Color32::from_rgba_unmultiplied(56, 189, 248, border_a),
                ),
                egui::StrokeKind::Middle,
            );

            // Corner reticles (L-shaped brackets on all 4 corners)
            let arm = (r.width().min(r.height()) * 0.24).clamp(6.0, 22.0);
            let ret_col = egui::Color32::from_rgb(250, 204, 21);
            let ret_stroke = egui::Stroke::new(2.6, ret_col);
            let ret_glow = egui::Stroke::new(
                5.0,
                egui::Color32::from_rgba_unmultiplied(250, 204, 21, (65.0 + pulse * 60.0) as u8),
            );
            let corners = [
                (r.left_top(), egui::vec2(arm, 0.0), egui::vec2(0.0, arm)),
                (r.right_top(), egui::vec2(-arm, 0.0), egui::vec2(0.0, arm)),
                (r.left_bottom(), egui::vec2(arm, 0.0), egui::vec2(0.0, -arm)),
                (r.right_bottom(), egui::vec2(-arm, 0.0), egui::vec2(0.0, -arm)),
            ];
            for (c, dx, dy) in corners {
                painter.line_segment([c, c + dx], ret_glow);
                painter.line_segment([c, c + dy], ret_glow);
                painter.line_segment([c, c + dx], ret_stroke);
                painter.line_segment([c, c + dy], ret_stroke);
            }

            // Crisp floating label above active tile
            let tag = format!("TRACING ({}, {})  |  {:.1}s", cur.tx, cur.ty, elapsed);
            draw_floating_tag(
                painter,
                egui::pos2(r.center().x, r.top() - 14.0),
                &tag,
                egui::Color32::from_rgb(250, 204, 21),
            );
        }
    }

    /// Draws completed tile highlights & pulsing radar dot for active tile on the mini-map.
    pub fn draw_minimap_overlay(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        now: Instant,
    ) {
        if !self.active && self.completed_tiles.is_empty() {
            return;
        }
        let g = self.grid.max(1) as f32;
        let cw = (rect.width() / g).max(1.5);
        let ch = (rect.height() / g).max(1.5);

        let done_col = egui::Color32::from_rgba_unmultiplied(52, 211, 153, 85);
        for &(tx, ty) in &self.completed_tiles {
            let p = egui::pos2(
                rect.left() + (tx as f32 / g) * rect.width(),
                rect.top() + (ty as f32 / g) * rect.height(),
            );
            painter.rect_filled(egui::Rect::from_min_size(p, egui::vec2(cw, ch)), 0.0, done_col);
        }

        if let Some(blk) = self.active_block {
            let p0 = egui::pos2(
                rect.left() + (blk.x0 as f32 / g) * rect.width(),
                rect.top() + (blk.y0 as f32 / g) * rect.height(),
            );
            let p1 = egui::pos2(
                rect.left() + ((blk.x1 + 1) as f32 / g) * rect.width(),
                rect.top() + ((blk.y1 + 1) as f32 / g) * rect.height(),
            );
            painter.rect_stroke(
                egui::Rect::from_min_max(p0, p1),
                1.0,
                egui::Stroke::new(1.2, egui::Color32::from_rgb(94, 234, 212)),
                egui::StrokeKind::Middle,
            );
        }

        if let Some(cur) = &self.active_tile {
            let elapsed = now.saturating_duration_since(cur.started_at).as_secs_f32();
            let pulse = 0.5 + 0.5 * (elapsed * 6.0).sin();
            let center = egui::pos2(
                rect.left() + ((cur.tx as f32 + 0.5) / g) * rect.width(),
                rect.top() + ((cur.ty as f32 + 0.5) / g) * rect.height(),
            );
            painter.circle_stroke(
                center,
                4.0 + pulse * 4.0,
                egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(250, 204, 21, 180)),
            );
            painter.circle_filled(center, 2.8, egui::Color32::from_rgb(250, 204, 21));
        }
    }

    /// Floating live Render Telemetry Pill anchored top-center over the map canvas.
    pub fn draw_telemetry_pill(
        &mut self,
        ctx: &egui::Context,
        now: Instant,
        sidebar_offset_x: f32,
    ) -> TelemetryPillActions {
        let mut actions = TelemetryPillActions::default();
        if !self.visible_pill && !self.pyramid_busy {
            return actions;
        }

        let pill_frame = egui::Frame::window(&ctx.style())
            .fill(egui::Color32::from_rgba_unmultiplied(10, 16, 26, 244))
            .stroke(egui::Stroke::new(
                1.2,
                if self.active {
                    egui::Color32::from_rgba_unmultiplied(56, 189, 248, 175)
                } else if self.last_error.is_some() {
                    egui::Color32::from_rgba_unmultiplied(248, 113, 113, 175)
                } else {
                    egui::Color32::from_rgba_unmultiplied(52, 211, 153, 165)
                },
            ))
            .corner_radius(egui::CornerRadius::same(10))
            .inner_margin(egui::Margin::symmetric(14, 8));

        egui::Area::new(egui::Id::new("live_telemetry_pill"))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .anchor(
                egui::Align2::CENTER_TOP,
                egui::vec2(sidebar_offset_x * 0.5, 48.0),
            )
            .show(ctx, |ui| {
                pill_frame.show(ui, |ui| {
                    ui.set_min_width(470.0);
                    ui.horizontal(|ui| {
                        // Pulsing status LED
                        let led_col = if self.active {
                            let p = 0.55 + 0.45 * (self.elapsed_seconds(now) * 4.5).sin();
                            egui::Color32::from_rgba_unmultiplied(56, 224, 255, (p * 255.0) as u8)
                        } else if self.pyramid_busy {
                            egui::Color32::from_rgb(250, 204, 21)
                        } else if self.last_error.is_some() {
                            egui::Color32::from_rgb(248, 113, 113)
                        } else {
                            egui::Color32::from_rgb(52, 211, 153)
                        };
                        let (dot_r, _) =
                            ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                        ui.painter().circle_filled(dot_r.center(), 4.5, led_col);

                        let title = if self.pyramid_busy {
                            self.pyramid_progress
                                .as_ref()
                                .map(|p| p.stage.as_str())
                                .unwrap_or("Building Pyramid...")
                        } else {
                            self.phase.as_str()
                        };
                        ui.strong(
                            egui::RichText::new(title)
                                .color(egui::Color32::from_rgb(235, 245, 255)),
                        );

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if self.active {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new("Stop")
                                                .small()
                                                .color(egui::Color32::WHITE),
                                        )
                                        .fill(egui::Color32::from_rgb(185, 45, 55)),
                                    )
                                    .clicked()
                                {
                                    actions.stop_render = true;
                                }
                            } else if !self.pyramid_busy && ui.small_button("X").clicked() {
                                actions.dismiss_pill = true;
                            }
                            if ui
                                .selectable_label(self.show_log_drawer, "Logs")
                                .on_hover_text("Toggle live Cycles console log drawer")
                                .clicked()
                            {
                                self.show_log_drawer = !self.show_log_drawer;
                            }
                            if ui
                                .selectable_label(self.follow_active_tile, "Follow")
                                .on_hover_text("Smoothly track the tile currently being traced")
                                .clicked()
                            {
                                self.follow_active_tile = !self.follow_active_tile;
                                if self.follow_active_tile {
                                    actions.fly_to_active = true;
                                }
                            }
                        });
                    });

                    ui.add_space(4.0);
                    let frac = if self.pyramid_busy {
                        self.pyramid_progress
                            .as_ref()
                            .map(|p| p.completed as f32 / p.total.max(1) as f32)
                            .unwrap_or(0.0)
                    } else {
                        self.progress_fraction()
                    };
                    let bar = egui::ProgressBar::new(frac)
                        .desired_height(6.0)
                        .fill(if self.pyramid_busy {
                            egui::Color32::from_rgb(250, 204, 21)
                        } else if self.active {
                            egui::Color32::from_rgb(56, 189, 248)
                        } else {
                            egui::Color32::from_rgb(52, 211, 153)
                        });
                    ui.add(bar);

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let pct = frac * 100.0;
                        let elapsed = format_duration_mmss(self.elapsed_seconds(now));
                        let spt_txt = self
                            .avg_sec_per_tile()
                            .map(|v| format!("{v:.2} s/tile"))
                            .unwrap_or_else(|| "-- s/tile".to_string());
                        let eta_txt = if self.active {
                            self.eta_seconds()
                                .map(|e| format!("ETA {}", format_duration_mmss(e)))
                                .unwrap_or_else(|| "ETA --:--".to_string())
                        } else {
                            "Done".to_string()
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "{}/{} tiles ({pct:.1}%)  |  {elapsed}  |  {spt_txt}  |  {eta_txt}",
                                self.completed_count, self.total_count
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(180, 214, 240)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(&self.active_gpu)
                                    .small()
                                    .color(egui::Color32::from_rgb(125, 224, 180)),
                            );
                        });
                    });
                });
            });

        actions
    }

    /// Collapsible live log drawer at the bottom of the canvas.
    pub fn draw_log_drawer(&mut self, ctx: &egui::Context, sidebar_offset_x: f32) {
        if !self.show_log_drawer {
            return;
        }
        let drawer_frame = egui::Frame::window(&ctx.style())
            .fill(egui::Color32::from_rgba_unmultiplied(8, 12, 20, 246))
            .stroke(egui::Stroke::new(
                1.1,
                egui::Color32::from_rgba_unmultiplied(72, 138, 198, 145),
            ))
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin::symmetric(10, 8));

        egui::Area::new(egui::Id::new("live_log_drawer"))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .anchor(
                egui::Align2::CENTER_BOTTOM,
                egui::vec2(sidebar_offset_x * 0.5, -52.0),
            )
            .show(ctx, |ui| {
                drawer_frame.show(ui, |ui| {
                    ui.set_width(640.0);
                    ui.horizontal(|ui| {
                        ui.strong(
                            egui::RichText::new("Live Cycles Console")
                                .small()
                                .color(egui::Color32::from_rgb(140, 210, 250)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Close").clicked() {
                                self.show_log_drawer = false;
                            }
                            if ui.small_button("Clear").clicked() {
                                self.logs.clear();
                            }
                        });
                    });
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .max_height(155.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for line in &self.logs {
                                let col = if line.contains("[ERROR]") || line.contains("[stderr]") {
                                    egui::Color32::from_rgb(252, 140, 140)
                                } else if line.contains("done in") {
                                    egui::Color32::from_rgb(134, 239, 172)
                                } else {
                                    egui::Color32::from_rgb(192, 210, 228)
                                };
                                ui.label(egui::RichText::new(line).monospace().size(11.0).color(col));
                            }
                        });
                });
            });
    }
}

fn draw_floating_tag(
    painter: &egui::Painter,
    center: egui::Pos2,
    text: &str,
    accent: egui::Color32,
) {
    let galley = painter.layout_no_wrap(
        text.to_string(),
        egui::FontId::monospace(10.5),
        accent,
    );
    let bg = egui::Rect::from_center_size(center, galley.size() + egui::vec2(10.0, 5.0));
    painter.rect_filled(bg, 4.0, egui::Color32::from_rgba_unmultiplied(8, 13, 22, 228));
    painter.rect_stroke(
        bg,
        4.0,
        egui::Stroke::new(1.0, accent.gamma_multiply(0.7)),
        egui::StrokeKind::Inside,
    );
    painter.galley(bg.min + egui::vec2(5.0, 2.5), galley, egui::Color32::WHITE);
}

pub fn format_duration_mmss(secs: f32) -> String {
    let total = secs.max(0.0).round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}
