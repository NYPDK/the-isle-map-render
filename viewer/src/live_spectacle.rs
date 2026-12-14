use crate::Camera;
use crate::render_runner::{RenderEvent, resolve_event_tile_path};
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
    tile_eta: Option<(Instant, f32)>,

    pub started_at: Option<Instant>,
    pub finished_at: Option<Instant>,
    pub active_gpu: String,
    pub phase: String,
    step: u8,
    pub(crate) stage_counts: Option<(u64, u64)>,
    pub(crate) succeeded: bool,
    pub last_error: Option<String>,

    pub follow_active_tile: bool,
    last_follow_target: Option<(f64, f64, f64)>,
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
            tile_eta: None,
            started_at: None,
            finished_at: None,
            active_gpu: "Auto Discrete GPU".to_string(),
            phase: "Idle".to_string(),
            step: 1,
            stage_counts: Some((0, 0)),
            succeeded: false,
            last_error: None,
            follow_active_tile: false,
            last_follow_target: None,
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

    pub fn cancel_pick(&mut self) {
        self.picking_subrange = false;
        self.subrange_drag_a = None;
        self.subrange_drag_b = None;
    }

    pub fn begin_image(&mut self, title: &str) {
        *self = Self {
            active: true,
            visible_pill: true,
            started_at: Some(Instant::now()),
            phase: title.to_string(),
            follow_active_tile: self.follow_active_tile,
            logs: std::mem::take(&mut self.logs),
            ..Self::new()
        };
        self.push_log(title.to_string());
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
        self.last_follow_target = None;
        self.active_block = None;
        self.recent_arrivals.clear();
        self.completed_tiles.clear();
        self.skipped_tiles.clear();
        self.completed_count = 0;
        self.skipped_count = 0;
        self.total_count = total_tiles.max(1);
        self.tile_times_s.clear();
        self.tile_eta = None;
        self.started_at = Some(Instant::now());
        self.finished_at = None;
        self.active_gpu = gpu_label;
        self.phase = "Preparing map tiles".to_string();
        self.step = 1;
        self.stage_counts = Some((0, 0));
        self.succeeded = false;
        self.last_error = None;
        self.show_blueprint_grid = true;
        self.push_log(format!(
            "[Studio] Live RT render started: {}x{} grid @ {}px ({} tiles)",
            self.grid, self.grid, self.tile_size, self.total_count
        ));
    }

    pub fn push_log(&mut self, line: String) {
        if self.logs.len() >= 500 {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    /// Follow the newest render start once per frame. Encoder workers finish
    /// independently, so a tile arriving on disk never sets the camera target.
    pub(crate) fn update_follow_camera(
        &mut self,
        cam: &mut Camera,
        source: &MapSource,
        [width, height]: [u32; 2],
        [left, top]: [f64; 2],
    ) {
        if !self.follow_active_tile
            || !self.active
            || !source.is_live_blueprint
            || source.root != self.out_dir
        {
            // Leave unrelated navigation (e.g. a landmark) alone.
            if let Some(previous) = self.last_follow_target.take()
                && cam.fly_target == Some(previous)
            {
                cam.fly_target = None;
            }
            return;
        }
        let Some(tile) = &self.active_tile else {
            return;
        };
        if tile.zoom != self.max_zoom || tile.tx >= self.grid || tile.ty >= self.grid {
            return;
        }

        // Both render paths visit the four children of a pyramid tile together.
        // Hold their frame steady while the highlight advances through the group.
        let bounds = (0, 0, self.grid - 1, self.grid - 1);
        let (x0, y0, x1, y1) = self.selected_subrange.unwrap_or(bounds);
        let center = |index: u32, lo: u32, hi: u32| {
            let pair = (index / 2) * 2;
            let first = pair.max(lo);
            let last = (pair + 1).min(hi);
            (first + last + 1) as f64 * 0.5 * source.tile_size as f64
        };
        // Keep the same scale at partial groups along map and selection edges.
        let span = (width as f64 - left).min(height as f64 - top).max(1.0);
        let mut view = cam.clone();
        let min_zoom = cam.min_zoom(source.total_width, source.total_height, width, height);
        view.zoom = (span / (3.0 * source.tile_size as f64)).clamp(min_zoom, 4.0);
        view.cx = center(tile.tx, x0, x1) - left * 0.5 / view.zoom;
        view.cy = center(tile.ty, y0, y1) - top * 0.5 / view.zoom;
        view.clamp(source.total_width, source.total_height, width, height);
        let target = (view.cx, view.cy, view.zoom);
        if self.last_follow_target != Some(target) {
            self.last_follow_target = Some(target);
            cam.vel_x = 0.0;
            cam.vel_y = 0.0;
            cam.fly_target = Some(target);
        }
    }

    pub fn apply_event(&mut self, ev: &RenderEvent, now: Instant) -> LiveSpectacleAction {
        match ev {
            RenderEvent::Stage { step, name, completed, total } => {
                self.step = *step;
                let n = if self.phase == *name {
                    self.stage_counts.map(|p| p.0).unwrap_or(0).max(u64::from(*completed))
                } else { u64::from(*completed) };
                self.phase.clone_from(name);
                self.stage_counts = Some((n, u64::from(*total)));
                self.active_tile = None;
                self.active_block = None;
                LiveSpectacleAction::None
            }
            RenderEvent::DepthProgress { completed, total, saving } => {
                self.step = if *saving || completed >= total { 3 } else { 2 };
                self.stage_counts = Some((u64::from(*completed), u64::from(*total)));
                self.phase = if *saving && completed >= total {
                    "Finishing depth map".into()
                } else if *saving || completed >= total {
                    "Saving depth map".into()
                } else {
                    "Exporting depth map".into()
                };
                LiveSpectacleAction::None
            }
            RenderEvent::Devices { devices } => {
                if let Some(sel) = devices.iter().find(|d| d.recommended) {
                    self.active_gpu = format!("{} ({})", sel.name, sel.backend);
                }
                LiveSpectacleAction::None
            }
            RenderEvent::Init {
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
                self.step = 2;
                self.phase = "Preparing map tiles".into();
                self.stage_counts = None;
                self.push_log(format!(
                    "[RT] Init {}x{} (z{}, {}px) on {} | {} target tiles",
                    self.grid, self.grid, self.max_zoom, self.tile_size, self.active_gpu, self.total_count
                ));
                LiveSpectacleAction::None
            }
            RenderEvent::BlockLoading {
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
                self.phase = "Loading next map section".into();
                let msg = message
                    .clone()
                    .unwrap_or_else(|| format!("Building RT TLAS for block ({bx},{by}) [{x0},{y0}..{x1},{y1}]"));
                self.push_log(format!("[RT] {msg}"));
                LiveSpectacleAction::None
            }
            RenderEvent::TileStart { tx, ty, zoom } => {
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
                self.phase = format!("Rendering tile ({tx}, {ty})");
                self.stage_counts = None;
                LiveSpectacleAction::None
            }
            RenderEvent::TileDone {
                tx,
                ty,
                zoom,
                path,
                elapsed_s,
                eta_s,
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
                    if cur.tx == *tx && cur.ty == *ty && cur.zoom == z {
                        self.active_tile = None;
                    }
                }
                if *skipped {
                    self.skipped_tiles.insert((*tx, *ty));
                    self.skipped_count = self.skipped_count.saturating_add(1);
                } else {
                    self.completed_tiles.insert((*tx, *ty));
                    self.tile_eta = eta_s.map(|eta| (now, eta));
                    if *elapsed_s > 0.001 {
                        if self.tile_times_s.len() >= 32 {
                            self.tile_times_s.pop_front();
                        }
                        self.tile_times_s.push_back(*elapsed_s);
                    }
                }
                if *completed > 0 {
                    self.completed_count = self.completed_count.max(*completed);
                } else {
                    self.completed_count =
                        (self.completed_tiles.len() + self.skipped_tiles.len()) as u32;
                }
                if *total > 0 {
                    self.total_count = *total;
                }
                self.recent_arrivals.insert((z, *tx, *ty), now);
                self.push_log(format!(
                    "[RT] Tile z{z} ({tx:03},{ty:03}) {} in {:.2}s ({}/{})",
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
                        .join(format!("{tx:03}.jxl"))
                } else {
                    resolve_event_tile_path(&self.out_dir, path)
                };
                LiveSpectacleAction::ReloadTile {
                    z,
                    tx: *tx,
                    ty: *ty,
                    path: full_path,
                }
            }
            RenderEvent::TileSkipped {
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
                    self.completed_count = self.completed_count.max(*c);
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
                            .join(format!("{tx:03}.jxl"))
                    });
                LiveSpectacleAction::ReloadTile {
                    z,
                    tx: *tx,
                    ty: *ty,
                    path: full_path,
                }
            }
            RenderEvent::Error { message, fatal } => {
                self.last_error = Some(message.clone());
                self.push_log(format!("[ERROR] {message}"));
                if *fatal {
                    self.active = false;
                    self.finished_at = Some(now);
                    self.succeeded = false;
                    self.active_tile = None;
                    self.phase = "Render failed. Open the log for details.".into();
                }
                LiveSpectacleAction::None
            }
            RenderEvent::Finished {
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
                    self.completed_count = self.completed_count.max(*completed);
                }
                if *skipped > 0 {
                    self.skipped_count = *skipped;
                }
                if *total > 0 {
                    self.total_count = *total;
                }
                self.phase = format!("Render complete ({:.1}s)", elapsed_s);
                self.succeeded = true;
                self.push_log(format!(
                    "[RT] Finished: {}/{} tiles ({} skipped) in {:.1}s",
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
        if self.active || (self.succeeded && (!success || cancelled)) {
            self.succeeded = success && !cancelled;
            self.active = false;
            self.active_tile = None;
            self.active_block = None;
            self.finished_at = Some(now);
            if cancelled {
                self.phase = "Render stopped".into();
                self.push_log("[Studio] Render stopped.".to_string());
            } else if success {
                self.phase = "Render complete".into();
            } else {
                let msg = match code {
                    Some(code) => format!("Renderer exited with code {code}"),
                    None => "Renderer stopped unexpectedly".into(),
                };
                self.phase = "Render failed. Open the log for details.".into();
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

    pub fn eta_seconds(&self, now: Instant) -> Option<f32> {
        let (reported, eta) = self.tile_eta?;
        Some((eta - now.saturating_duration_since(reported).as_secs_f32()).max(0.))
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
        self.active_gpu = "AMD Radeon RX 9070 XT (Vulkan RT)".to_string();
        self.phase = "Rendering tile (36, 44)".to_string();
        self.stage_counts = None;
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
        self.phase = format!("Rendering tile ({}, {})", bx0 + 2, by0 + 2);
        self.tile_times_s = VecDeque::from([0.44, 0.41, 0.46, 0.39, 0.43]);
        self.logs = VecDeque::from([
            "[RT] Discrete GPU: AMD Radeon RX 9070 XT (Vulkan RT) | 8 sun / 16 GI samples".into(),
            format!("[RT] Building persistent TLAS for block [{bx0},{by0}..{},{}]", bx0 + 3, by0 + 3),
            format!("[RT] Tile z{max_zoom} ({:03},{:03}) done in 0.41s (9/16)", bx0, by0 + 2),
            format!("[RT] Tile z{max_zoom} ({:03},{:03}) done in 0.39s (10/16)", bx0 + 1, by0 + 2),
            format!("[RT] Tracing tile z{max_zoom} ({:03},{:03}) with Snell RT water + GI...", bx0 + 2, by0 + 2),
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
        // (Backdrop itself is drawn in the wgpu pass UNDER tiles so freshly landed tiles are never tinted!)
        if (self.active && self.total_count > 0) || source.is_live_blueprint {
            let full_rect = tile_rect_screen(0, 0, self.grid.saturating_sub(1), self.grid.saturating_sub(1), self.grid);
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
                let badge = format!("{count} tiles selected");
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
            let tag = format!("Tile {}, {}   ·   {:.1}s", cur.tx, cur.ty, elapsed);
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

        let width = (ctx.screen_rect().width() - sidebar_offset_x - 56.).clamp(220., 430.);
        let tiles = self.total_count > 0 && !self.pyramid_busy;
        egui::Area::new(egui::Id::new("render_progress"))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(sidebar_offset_x * 0.5, crate::studio_ui::TOP_BAR_HEIGHT + 12.))
            .show(ctx, |ui| {
                crate::studio_ui::glass_panel_frame(ctx).show(ui, |ui| {
                    ui.set_width(width);
                    if self.active {
                        crate::progress::steps(ui, if tiles { "Tiles" } else { "Render" }, self.step);
                    }
                    ui.horizontal(|ui| {
                        if self.active || self.pyramid_busy { ui.spinner(); }
                        let title = if self.pyramid_busy {
                            self.pyramid_progress.as_ref().map(|p| p.stage.as_str()).unwrap_or("Building zoom levels")
                        } else { &self.phase };
                        let color = if self.last_error.is_some() { crate::studio_ui::ERROR } else { crate::studio_ui::ACCENT };
                        ui.add(egui::Label::new(egui::RichText::new(title).strong().color(color)).wrap());
                    });
                    let counts = if self.pyramid_busy {
                        self.pyramid_progress.as_ref().map(|p| (p.completed, p.total)).unwrap_or((0, 0))
                    } else {
                        self.stage_counts.unwrap_or((self.completed_count.into(), self.total_count.into()))
                    };
                    let detail = if tiles && self.stage_counts.is_none() && self.active {
                        match self.eta_seconds(now) {
                            Some(eta) if eta > 0. => Some(format!("About {} left for tiles", format_duration_mmss(eta.ceil()))),
                            _ if self.total_count.saturating_sub(self.completed_count) > 5 => Some("Estimating tile time…".into()),
                            _ => None,
                        }
                    } else if tiles && self.succeeded {
                        Some(format!("{} tiles · {} reused", self.total_count, self.skipped_count))
                    } else { None };
                    crate::progress::meter(ui, counts, self.active || self.pyramid_busy,
                        self.succeeded, self.elapsed_seconds(now), detail);
                    ui.horizontal_wrapped(|ui| {
                        if self.active {
                            if ui.button("Stop").clicked() { actions.stop_render = true; }
                        } else if !self.pyramid_busy && ui.button("Dismiss").clicked() {
                            actions.dismiss_pill = true;
                        }
                        if ui.selectable_label(self.show_log_drawer, "Log").clicked() {
                            self.show_log_drawer = !self.show_log_drawer;
                        }
                        if tiles && self.active && self.step < 3 && ui.selectable_label(self.follow_active_tile, "Follow tile")
                            .on_hover_text("Keep the active tile and its neighbors in view as the render advances.")
                            .clicked()
                        {
                            self.follow_active_tile = !self.follow_active_tile;
                        }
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
        let drawer_frame = crate::studio_ui::glass_panel_frame(ctx);
        egui::Area::new(egui::Id::new("live_log_drawer"))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .anchor(
                egui::Align2::CENTER_BOTTOM,
                egui::vec2(sidebar_offset_x * 0.5, -52.0),
            )
            .show(ctx, |ui| {
                drawer_frame.show(ui, |ui| {
                    ui.set_width((ctx.screen_rect().width() - sidebar_offset_x - 56.).clamp(220., 640.));
                    ui.horizontal(|ui| {
                        ui.strong(
                            egui::RichText::new("Render log")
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

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: [u32; 2] = [1536, 976];
    const INSETS: [f64; 2] = [336., 76.];

    fn session() -> (LiveSpectacleState, MapSource, Camera) {
        let source = MapSource::blueprint_live(
            "live".into(),
            "Test",
            7,
            1024,
            "png",
            [0., 0.],
            [700., 700.],
        );
        let mut live = LiveSpectacleState::new();
        live.begin_session(source.root.clone(), 7, 1024, 3, 49, "Test".into());
        live.follow_active_tile = true;
        let cam = Camera::fit_full(
            source.total_width,
            source.total_height,
            WINDOW[0],
            WINDOW[1],
        );
        (live, source, cam)
    }

    fn start(live: &mut LiveSpectacleState, tx: u32, ty: u32) {
        live.apply_event(&RenderEvent::TileStart { tx, ty, zoom: 3 }, Instant::now());
    }

    #[test]
    fn late_writes_and_skips_never_reverse_a_pan() {
        let (mut live, source, mut cam) = session();
        let now = Instant::now();
        start(&mut live, 0, 0);
        start(&mut live, 2, 0);
        start(&mut live, 4, 0);
        live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
        let target = cam.fly_target.unwrap();
        assert!(target.0 > cam.cx);
        let done = |tx| RenderEvent::TileDone {
            tx,
            ty: 0,
            zoom: 3,
            path: String::new(),
            elapsed_s: 0.2,
            eta_s: None,
            completed: 0,
            total: 49,
            skipped: false,
        };
        let skip = RenderEvent::TileSkipped {
            tx: 6,
            ty: 0,
            zoom: 3,
            path: None,
            completed: None,
            total: None,
        };
        for event in [done(2), skip, done(4), done(0)] {
            let previous_x = cam.cx;
            assert!(matches!(
                live.apply_event(&event, now),
                LiveSpectacleAction::ReloadTile { .. }
            ));
            live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
            assert_eq!(cam.fly_target, Some(target));
            cam.update(
                1. / 60.,
                source.total_width,
                source.total_height,
                WINDOW[0],
                WINDOW[1],
            );
            assert!(cam.cx > previous_x && cam.cx < target.0);
        }
        assert_eq!(live.completed_tiles.len(), 3);
        assert!(live.skipped_tiles.contains(&(6, 0)));
        assert!(live.active_tile.is_none());
    }

    #[test]
    fn one_steady_view_per_group_with_constant_zoom_at_the_edges() {
        let (mut live, source, mut cam) = session();
        start(&mut live, 2, 2);
        live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
        for _ in 0..90 {
            cam.update(
                1. / 60.,
                source.total_width,
                source.total_height,
                WINDOW[0],
                WINDOW[1],
            );
        }
        assert!(cam.fly_target.is_none());
        let (x, y) = cam.map_to_screen(3. * 1024., 3. * 1024., WINDOW[0].into(), WINDOW[1].into());
        assert!((x - 936.).abs() < 0.01 && (y - 526.).abs() < 0.01);
        for (tx, ty) in [(3, 2), (2, 3), (3, 3)] {
            start(&mut live, tx, ty);
            live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
            assert!(cam.fly_target.is_none());
            assert_eq!(
                live.active_tile.as_ref().map(|t| (t.tx, t.ty)),
                Some((tx, ty))
            );
        }
        live.selected_subrange = Some((2, 2, 6, 4));
        start(&mut live, 6, 4);
        live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
        let (cx, cy, zoom) = cam.fly_target.unwrap();
        assert_eq!(zoom, cam.zoom);
        assert!((cx + INSETS[0] * 0.5 / zoom - 6.5 * 1024.).abs() < 0.01);
        assert!((cy + INSETS[1] * 0.5 / zoom - 4.5 * 1024.).abs() < 0.01);
    }

    #[test]
    fn toggling_follow_only_controls_the_live_map() {
        let (mut live, mut source, mut cam) = session();
        start(&mut live, 2, 3);
        for enabled in [false, true, false, true] {
            live.follow_active_tile = enabled;
            live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
            assert_eq!(cam.fly_target.is_some(), enabled);
        }
        source.root = "another-map".into();
        live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
        assert!(cam.fly_target.is_none());
        source.root = live.out_dir.clone();
        live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
        let landmark = Some((1024., 1024., 1.0));
        cam.fly_target = landmark;
        live.mark_exited(false, true, None, Instant::now());
        live.update_follow_camera(&mut cam, &source, WINDOW, INSETS);
        assert_eq!(cam.fly_target, landmark);
    }
}
