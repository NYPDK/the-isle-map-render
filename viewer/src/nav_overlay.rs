use crate::Camera;
use crate::map_source::MapSource;
use crossbeam_channel::{Receiver, Sender, unbounded};
use isle_navmesh::{NavArea, NavMesh, PathfinderScratch, RouteResult, WaterMode};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RoutePickSlot {
    Start,
    Goal,
}

struct RouteJob {
    id: u64,
    start_xy: [f32; 2],
    start_z: Option<f32>,
    goal_xy: [f32; 2],
    goal_z: Option<f32>,
    mode: WaterMode,
}

pub struct RouteDone {
    pub id: u64,
    pub mode: WaterMode,
    pub result: Option<RouteResult>,
}

pub struct NavOverlayState {
    pub path: Option<PathBuf>,
    pub loading: bool,
    pub load_error: Option<String>,
    pub navmesh: Option<Arc<NavMesh>>,
    pub overview_tex: Option<egui::TextureHandle>,

    load_rx: Option<Receiver<Result<Arc<NavMesh>, String>>>,
    job_tx: Option<Sender<RouteJob>>,
    done_rx: Option<Receiver<RouteDone>>,

    pub show_navmesh: bool,
    pub navmesh_opacity: f32,

    pub show_route_panel: bool,
    pub pick_slot: Option<RoutePickSlot>,
    pub water_mode: WaterMode,
    pub start_world: Option<[f32; 2]>,
    pub start_world_z: Option<f32>,
    pub goal_world: Option<[f32; 2]>,
    pub goal_world_z: Option<f32>,

    next_job_id: u64,
    pending_job_id: Option<u64>,
    pub active_route: Option<RouteResult>,
    pub no_route_found: bool,
}

impl NavOverlayState {
    pub fn new(navmesh_path: Option<PathBuf>) -> Self {
        let mut s = Self {
            path: navmesh_path.clone(),
            loading: false,
            load_error: None,
            navmesh: None,
            overview_tex: None,
            load_rx: None,
            job_tx: None,
            done_rx: None,
            show_navmesh: false,
            navmesh_opacity: 0.48,
            show_route_panel: false,
            pick_slot: None,
            water_mode: WaterMode::Normal,
            start_world: None,
            start_world_z: None,
            goal_world: None,
            goal_world_z: None,
            next_job_id: 1,
            pending_job_id: None,
            active_route: None,
            no_route_found: false,
        };
        if let Some(p) = navmesh_path {
            s.start_loading(p);
        }
        s
    }

    pub fn auto_detect_navmesh(map_root: &Path, explicit: Option<PathBuf>) -> Option<PathBuf> {
        if let Some(p) = explicit {
            return Some(p);
        }
        let candidates = [
            map_root.join("navmesh.bin"),
            map_root.join("../gateway_navmesh/navmesh.bin"),
            PathBuf::from("output/gateway_navmesh/navmesh.bin"),
            PathBuf::from("../output/gateway_navmesh/navmesh.bin"),
        ];
        candidates.into_iter().find(|p| p.is_file())
    }

    fn start_loading(&mut self, path: PathBuf) {
        self.loading = true;
        self.load_error = None;
        let (tx, rx) = unbounded();
        self.load_rx = Some(rx);
        thread::Builder::new()
            .name("navmesh-loader".into())
            .spawn(move || {
                let res = NavMesh::load(&path)
                    .map(Arc::new)
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(res);
            })
            .ok();
    }

    /// Polls background NavMesh loader and route worker. Returns true if UI should redraw.
    pub fn poll(&mut self, ctx: &egui::Context) -> bool {
        let mut changed = false;

        if let Some(rx) = &self.load_rx {
            if let Ok(res) = rx.try_recv() {
                self.loading = false;
                self.load_rx = None;
                match res {
                    Ok(nav) => {
                        println!(
                            "[Viewer] NavMesh loaded: {} polys, {} portals (max slope {:.2} deg, R={:.0}cm, H={:.0}cm)",
                            nav.polys.len(),
                            nav.portals.len(),
                            nav.header.max_slope_deg,
                            nav.header.agent_radius_cm,
                            nav.header.agent_height_cm
                        );
                        self.overview_tex = Some(build_navmesh_overview_texture(ctx, &nav));
                        self.spawn_route_worker(Arc::clone(&nav));
                        self.navmesh = Some(nav);
                        // If user already picked points while loading, compute immediately
                        if self.start_world.is_some() && self.goal_world.is_some() {
                            self.request_route();
                        }
                    }
                    Err(e) => {
                        eprintln!("[Viewer] Failed to load NavMesh: {e}");
                        self.load_error = Some(e);
                    }
                }
                changed = true;
            }
        }

        if let Some(rx) = &self.done_rx {
            while let Ok(done) = rx.try_recv() {
                if self.pending_job_id == Some(done.id) {
                    self.pending_job_id = None;
                    if done.mode == self.water_mode {
                        self.no_route_found = done.result.is_none();
                        self.active_route = done.result;
                    }
                    changed = true;
                }
            }
        }

        changed
    }

    fn spawn_route_worker(&mut self, nav: Arc<NavMesh>) {
        let (job_tx, job_rx) = unbounded::<RouteJob>();
        let (done_tx, done_rx) = unbounded::<RouteDone>();
        self.job_tx = Some(job_tx);
        self.done_rx = Some(done_rx);

        thread::Builder::new()
            .name("navmesh-router".into())
            .spawn(move || {
                let mut scratch = PathfinderScratch::new(nav.polys.len());
                while let Ok(mut job) = job_rx.recv() {
                    // Drain any superseded requests so only the latest user click/toggle runs
                    while let Ok(newer) = job_rx.try_recv() {
                        job = newer;
                    }
                    let result = match (job.start_z, job.goal_z) {
                        (Some(sz), Some(gz)) => nav.find_route_3d_with_scratch(
                            [job.start_xy[0], job.start_xy[1], sz],
                            [job.goal_xy[0], job.goal_xy[1], gz],
                            job.mode,
                            &mut scratch,
                        ),
                        (Some(sz), None) => {
                            let gz = nav
                                .find_nearest_poly(job.goal_xy[0], job.goal_xy[1], job.mode, 80_000.0)
                                .map(|(_, pt)| pt[2])
                                .unwrap_or(sz);
                            nav.find_route_3d_with_scratch(
                                [job.start_xy[0], job.start_xy[1], sz],
                                [job.goal_xy[0], job.goal_xy[1], gz],
                                job.mode,
                                &mut scratch,
                            )
                        }
                        (None, Some(gz)) => {
                            let sz = nav
                                .find_nearest_poly(job.start_xy[0], job.start_xy[1], job.mode, 80_000.0)
                                .map(|(_, pt)| pt[2])
                                .unwrap_or(gz);
                            nav.find_route_3d_with_scratch(
                                [job.start_xy[0], job.start_xy[1], sz],
                                [job.goal_xy[0], job.goal_xy[1], gz],
                                job.mode,
                                &mut scratch,
                            )
                        }
                        (None, None) => nav.find_route_with_scratch(
                            job.start_xy,
                            job.goal_xy,
                            job.mode,
                            &mut scratch,
                        ),
                    };
                    if done_tx
                        .send(RouteDone {
                            id: job.id,
                            mode: job.mode,
                            result,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .ok();
    }

    pub fn is_busy(&self) -> bool {
        self.loading || self.pending_job_id.is_some()
    }

    pub fn has_route_or_pins(&self) -> bool {
        self.start_world.is_some() || self.goal_world.is_some() || self.active_route.is_some()
    }

    pub fn set_point_from_click(&mut self, wx: f32, wy: f32) {
        self.set_point_from_click_opt_z(wx, wy, None);
    }

    pub fn set_point_from_click_3d(&mut self, wx: f32, wy: f32, wz: f32) {
        self.set_point_from_click_opt_z(wx, wy, Some(wz));
    }

    fn set_point_from_click_opt_z(&mut self, wx: f32, wy: f32, wz: Option<f32>) {
        let slot = self.pick_slot.unwrap_or_else(|| {
            if self.start_world.is_none() || self.goal_world.is_some() {
                RoutePickSlot::Start
            } else {
                RoutePickSlot::Goal
            }
        });
        match slot {
            RoutePickSlot::Start => {
                self.start_world = Some([wx, wy]);
                self.start_world_z = wz;
                if self.goal_world.is_none() {
                    self.pick_slot = Some(RoutePickSlot::Goal);
                } else {
                    self.pick_slot = None;
                }
            }
            RoutePickSlot::Goal => {
                self.goal_world = Some([wx, wy]);
                self.goal_world_z = wz;
                self.pick_slot = None;
            }
        }
        self.show_route_panel = true;
        self.request_route();
    }

    pub fn set_water_mode(&mut self, mode: WaterMode) {
        if self.water_mode != mode {
            self.water_mode = mode;
            self.request_route();
        }
    }

    pub fn swap_endpoints(&mut self) {
        std::mem::swap(&mut self.start_world, &mut self.goal_world);
        std::mem::swap(&mut self.start_world_z, &mut self.goal_world_z);
        self.request_route();
    }

    pub fn clear_route(&mut self) {
        self.start_world = None;
        self.start_world_z = None;
        self.goal_world = None;
        self.goal_world_z = None;
        self.active_route = None;
        self.no_route_found = false;
        self.pending_job_id = None;
        self.pick_slot = None;
    }

    pub fn request_route(&mut self) {
        let (Some(a), Some(b)) = (self.start_world, self.goal_world) else {
            self.active_route = None;
            self.no_route_found = false;
            self.pending_job_id = None;
            return;
        };
        let Some(tx) = &self.job_tx else {
            return;
        };
        let id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
        self.pending_job_id = Some(id);
        self.no_route_found = false;
        let _ = tx.send(RouteJob {
            id,
            start_xy: a,
            start_z: self.start_world_z,
            goal_xy: b,
            goal_z: self.goal_world_z,
            mode: self.water_mode,
        });
    }

    /// Counts distinct vertical walkable layers (>2.5 m apart) at world `(wx, wy)` (e.g. tunnel under hill, bridge over river).
    pub fn sample_layer_count_at_world(&self, wx: f32, wy: f32) -> usize {
        let Some(nav) = self.navmesh.as_ref() else {
            return 0;
        };
        let (tx, ty) = nav.world_to_tile(wx, wy);
        if tx < 0 || ty < 0 || (tx as u32) >= nav.header.tiles_x || (ty as u32) >= nav.header.tiles_y {
            return 0;
        }
        let mut zs: Vec<f32> = Vec::new();
        for p in nav.tile_polys(tx as u32, ty as u32) {
            if p.contains_xy(wx, wy) {
                let z = p.sample_z(wx, wy);
                if !zs.iter().any(|&oz| (oz - z).abs() < 250.0) {
                    zs.push(z);
                }
            }
        }
        zs.len()
    }

    /// Fast O(1) cursor area lookup (uses exact NavPolys when zoomed in, overview grid otherwise).
    pub fn sample_area_at_world(&self, wx: f32, wy: f32, exact_poly_check: bool) -> Option<NavArea> {
        let nav = self.navmesh.as_ref()?;
        if exact_poly_check {
            let (tx, ty) = nav.world_to_tile(wx, wy);
            if tx >= 0 && ty >= 0 && (tx as u32) < nav.header.tiles_x && (ty as u32) < nav.header.tiles_y {
                let mut best: Option<(NavArea, f32)> = None;
                for p in nav.tile_polys(tx as u32, ty as u32) {
                    if p.contains_xy(wx, wy) {
                        let a = p.area_enum();
                        let z = p.sample_z(wx, wy);
                        if best.map_or(true, |(_, bz)| z > bz) {
                            best = Some((a, z));
                        }
                    }
                }
                return Some(best.map_or(NavArea::Unwalkable, |(a, _)| a));
            }
        }
        let u = (wx - nav.header.origin_x) / nav.header.world_size_x;
        let v = (wy - nav.header.origin_y) / nav.header.world_size_y;
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return None;
        }
        let ox = (u * nav.header.overview_w as f32).floor() as usize;
        let oy = (v * nav.header.overview_h as f32).floor() as usize;
        let idx = oy.min(nav.header.overview_h as usize - 1) * nav.header.overview_w as usize
            + ox.min(nav.header.overview_w as usize - 1);
        Some(NavArea::from_u8(nav.overview_area[idx]))
    }

    /// Renders the NavMesh overlay (GPU overview texture when zoomed out, crisp vector polygons when zoomed in).
    pub fn draw_navmesh_overlay(
        &self,
        painter: &egui::Painter,
        source: &MapSource,
        cam: &Camera,
        win_w: f64,
        win_h: f64,
        ppp: f64,
    ) {
        if !self.show_navmesh {
            return;
        }
        let Some(nav) = self.navmesh.as_ref() else {
            return;
        };

        let (vis_x0, vis_y0) = cam.screen_to_map(0.0, 0.0, win_w, win_h);
        let (vis_x1, vis_y1) = cam.screen_to_map(win_w, win_h, win_w, win_h);
        let (wx0, wy0) = source.map_px_to_world_cm(vis_x0, vis_y0);
        let (wx1, wy1) = source.map_px_to_world_cm(vis_x1, vis_y1);

        let (tx0, ty0) = nav.world_to_tile(wx0 as f32, wy0 as f32);
        let (tx1, ty1) = nav.world_to_tile(wx1 as f32, wy1 as f32);
        let tx_lo = tx0.clamp(0, nav.header.tiles_x as i32 - 1) as u32;
        let tx_hi = tx1.clamp(0, nav.header.tiles_x as i32 - 1) as u32;
        let ty_lo = ty0.clamp(0, nav.header.tiles_y as i32 - 1) as u32;
        let ty_hi = ty1.clamp(0, nav.header.tiles_y as i32 - 1) as u32;

        let vis_tile_count = (tx_hi.saturating_sub(tx_lo) + 1) as usize
            * (ty_hi.saturating_sub(ty_lo) + 1) as usize;
        let screen_cm_per_px = source.cm_per_pixel as f64 / cam.zoom;

        // Count visible vector polys when zoomed in; fall back to crisp 2K overview texture if too many
        let mut use_vectors = vis_tile_count <= 260 && screen_cm_per_px <= 260.0;
        if use_vectors {
            let mut poly_total = 0usize;
            for ty in ty_lo..=ty_hi {
                for tx in tx_lo..=tx_hi {
                    poly_total += nav.tile_poly_range(tx, ty).len();
                    if poly_total > 42_000 {
                        use_vectors = false;
                        break;
                    }
                }
                if !use_vectors {
                    break;
                }
            }
        }

        if use_vectors {
            let fill_a = (self.navmesh_opacity * 155.0).clamp(15.0, 235.0) as u8;
            let ocean_a = (self.navmesh_opacity * 105.0).clamp(10.0, 190.0) as u8;
            let draw_wire = screen_cm_per_px <= 75.0;
            let wire_a = (self.navmesh_opacity * 120.0).clamp(10.0, 175.0) as u8;
            let wire_stroke = egui::Stroke::new(
                0.75,
                egui::Color32::from_rgba_unmultiplied(12, 22, 18, wire_a),
            );

            for ty in ty_lo..=ty_hi {
                for tx in tx_lo..=tx_hi {
                    for p in nav.tile_polys(tx, ty) {
                        if (p.max_x as f64) < wx0
                            || (p.min_x as f64) > wx1
                            || (p.max_y as f64) < wy0
                            || (p.min_y as f64) > wy1
                        {
                            continue;
                        }
                        let (mx0, my0) = source.world_cm_to_map_px(p.min_x as f64, p.min_y as f64);
                        let (mx1, my1) = source.world_cm_to_map_px(p.max_x as f64, p.max_y as f64);
                        let (sx0, sy0) = cam.map_to_screen(mx0, my0, win_w, win_h);
                        let (sx1, sy1) = cam.map_to_screen(mx1, my1, win_w, win_h);
                        let rect = egui::Rect::from_min_max(
                            egui::pos2((sx0 / ppp) as f32, (sy0 / ppp) as f32),
                            egui::pos2((sx1 / ppp) as f32, (sy1 / ppp) as f32),
                        );
                        if rect.width() < 0.4 && rect.height() < 0.4 {
                            continue;
                        }
                        let col = match p.area_enum() {
                            NavArea::Land => egui::Color32::from_rgba_unmultiplied(68, 220, 108, fill_a),
                            NavArea::WaterShallow => egui::Color32::from_rgba_unmultiplied(62, 232, 238, fill_a),
                            NavArea::WaterDeep => egui::Color32::from_rgba_unmultiplied(54, 152, 255, fill_a),
                            NavArea::Ocean => egui::Color32::from_rgba_unmultiplied(36, 102, 210, ocean_a),
                            NavArea::Unwalkable => continue,
                        };
                        painter.rect_filled(rect, 0.0, col);
                        if draw_wire && rect.width() >= 3.5 && rect.height() >= 3.5 {
                            painter.rect_stroke(rect, 0.0, wire_stroke, egui::StrokeKind::Inside);
                        }
                    }
                }
            }
        } else if let Some(tex) = &self.overview_tex {
            let (mx0, my0) = source.world_cm_to_map_px(
                nav.header.origin_x as f64,
                nav.header.origin_y as f64,
            );
            let (mx1, my1) = source.world_cm_to_map_px(
                (nav.header.origin_x + nav.header.world_size_x) as f64,
                (nav.header.origin_y + nav.header.world_size_y) as f64,
            );
            let (sx0, sy0) = cam.map_to_screen(mx0, my0, win_w, win_h);
            let (sx1, sy1) = cam.map_to_screen(mx1, my1, win_w, win_h);
            let rect = egui::Rect::from_min_max(
                egui::pos2((sx0 / ppp) as f32, (sy0 / ppp) as f32),
                egui::pos2((sx1 / ppp) as f32, (sy1 / ppp) as f32),
            );
            let alpha_u8 = (self.navmesh_opacity * 225.0).clamp(15.0, 245.0) as u8;
            painter.image(
                tex.id(),
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, alpha_u8),
            );
        }
    }

    /// Renders the active point-to-point route polyline and A/B markers on the main map canvas.
    pub fn draw_route_overlay(
        &self,
        painter: &egui::Painter,
        source: &MapSource,
        cam: &Camera,
        win_w: f64,
        win_h: f64,
        ppp: f64,
    ) {
        let to_screen = |wx: f32, wy: f32| -> egui::Pos2 {
            let (mx, my) = source.world_cm_to_map_px(wx as f64, wy as f64);
            let (sx, sy) = cam.map_to_screen(mx, my, win_w, win_h);
            egui::pos2((sx / ppp) as f32, (sy / ppp) as f32)
        };

        if let Some(route) = &self.active_route {
            if route.points.len() >= 2 {
                // First pass: dark high-contrast casing underneath the entire route
                let casing = egui::Stroke::new(
                    6.0,
                    egui::Color32::from_rgba_unmultiplied(8, 12, 20, 215),
                );
                let mut prev = to_screen(route.points[0].x, route.points[0].y);
                for pt in &route.points[1..] {
                    let cur = to_screen(pt.x, pt.y);
                    painter.line_segment([prev, cur], casing);
                    prev = cur;
                }

                // Second pass: area-coded colored segments (gold=land, aqua=shallow, blue=river/ocean;
                // underground/tunnel segments passing beneath an upper walkable layer render in bright violet-cyan)
                let is_underground = |wx: f32, wy: f32, wz: f32| -> bool {
                    let Some(nav) = self.navmesh.as_ref() else {
                        return false;
                    };
                    let (tx, ty) = nav.world_to_tile(wx, wy);
                    if tx < 0 || ty < 0 || (tx as u32) >= nav.header.tiles_x || (ty as u32) >= nav.header.tiles_y {
                        return false;
                    }
                    for p in nav.tile_polys(tx as u32, ty as u32) {
                        if p.contains_xy(wx, wy) && p.sample_z(wx, wy) > wz + 400.0 {
                            return true;
                        }
                    }
                    false
                };
                let mut prev_pt = route.points[0];
                let mut prev_s = to_screen(prev_pt.x, prev_pt.y);
                for &pt in &route.points[1..] {
                    let cur_s = to_screen(pt.x, pt.y);
                    let seg_area = if prev_pt.area == pt.area { prev_pt.area } else { pt.area };
                    let mid_x = 0.5 * (prev_pt.x + pt.x);
                    let mid_y = 0.5 * (prev_pt.y + pt.y);
                    let mid_z = 0.5 * (prev_pt.z + pt.z);
                    let under = is_underground(mid_x, mid_y, mid_z);
                    let col = if under {
                        egui::Color32::from_rgb(208, 132, 255)
                    } else {
                        route_area_color(seg_area, route.mode)
                    };
                    painter.line_segment([prev_s, cur_s], egui::Stroke::new(3.2, col));
                    prev_pt = pt;
                    prev_s = cur_s;
                }

                // Subtle snap connectors if user clicked slightly off-navmesh (e.g. on a steep cliff)
                if let Some(sw) = self.start_world {
                    let clicked = to_screen(sw[0], sw[1]);
                    let snapped = to_screen(route.points[0].x, route.points[0].y);
                    if clicked.distance(snapped) > 4.0 {
                        painter.line_segment(
                            [clicked, snapped],
                            egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(150, 255, 175, 165)),
                        );
                    }
                }
                if let Some(gw) = self.goal_world {
                    let clicked = to_screen(gw[0], gw[1]);
                    let last = route.points.last().unwrap();
                    let snapped = to_screen(last.x, last.y);
                    if clicked.distance(snapped) > 4.0 {
                        painter.line_segment(
                            [clicked, snapped],
                            egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(255, 145, 130, 165)),
                        );
                    }
                }
            }
        }

        // Draw A (Start) and B (Goal) pins
        if let Some(sw) = self.start_world {
            let p = to_screen(sw[0], sw[1]);
            draw_pin(painter, p, "A", egui::Color32::from_rgb(56, 214, 118));
        }
        if let Some(gw) = self.goal_world {
            let p = to_screen(gw[0], gw[1]);
            draw_pin(painter, p, "B", egui::Color32::from_rgb(248, 86, 86));
        }
    }

    /// Renders a miniature preview of the active route and A/B pins on the bottom-right mini-map.
    pub fn draw_route_on_minimap(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        source: &MapSource,
    ) {
        let to_mm = |wx: f32, wy: f32| -> egui::Pos2 {
            let (mx, my) = source.world_cm_to_map_px(wx as f64, wy as f64);
            let u = (mx / source.total_width as f64).clamp(0.0, 1.0) as f32;
            let v = (my / source.total_height as f64).clamp(0.0, 1.0) as f32;
            egui::pos2(rect.left() + u * rect.width(), rect.top() + v * rect.height())
        };

        if let Some(route) = &self.active_route {
            if route.points.len() >= 2 {
                let stride = (route.points.len() / 220).max(1);
                let mut prev = to_mm(route.points[0].x, route.points[0].y);
                let mut i = stride;
                while i < route.points.len() {
                    let pt = route.points[i];
                    let cur = to_mm(pt.x, pt.y);
                    let col = route_area_color(pt.area, route.mode);
                    painter.line_segment([prev, cur], egui::Stroke::new(1.8, col));
                    prev = cur;
                    i += stride;
                }
                let last = *route.points.last().unwrap();
                painter.line_segment(
                    [prev, to_mm(last.x, last.y)],
                    egui::Stroke::new(1.8, route_area_color(last.area, route.mode)),
                );
            }
        }
        if let Some(sw) = self.start_world {
            painter.circle_filled(to_mm(sw[0], sw[1]), 3.5, egui::Color32::from_rgb(56, 214, 118));
        }
        if let Some(gw) = self.goal_world {
            painter.circle_filled(to_mm(gw[0], gw[1]), 3.5, egui::Color32::from_rgb(248, 86, 86));
        }
    }

    /// Draws the floating Route Planner & NavMesh Legend panel inside egui.
    pub fn draw_panel(&mut self, ctx: &egui::Context, panel_frame: egui::Frame) {
        if !self.show_route_panel && !self.show_navmesh {
            return;
        }

        egui::Area::new(egui::Id::new("navmesh_route_panel"))
            .fixed_pos(egui::pos2(12.0, 92.0))
            .show(ctx, |ui| {
                panel_frame.show(ui, |ui| {
                    ui.set_width(308.0);

                    if self.show_navmesh {
                        ui.horizontal(|ui| {
                            ui.strong(
                                egui::RichText::new("NavMesh Overlay (Worst Dino)")
                                    .color(egui::Color32::from_rgb(130, 238, 162)),
                            );
                        });
                        if let Some(nav) = &self.navmesh {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Slope <= {:.2} deg | R {:.0}cm | H {:.0}cm | Step <= {:.0}cm | No climb",
                                    nav.header.max_slope_deg,
                                    nav.header.agent_radius_cm,
                                    nav.header.agent_height_cm,
                                    nav.header.max_step_height_cm
                                ))
                                .small()
                                .color(egui::Color32::from_rgb(175, 204, 224)),
                            );
                        } else if self.loading {
                            ui.label(
                                egui::RichText::new("Loading navmesh.bin...")
                                    .small()
                                    .color(egui::Color32::from_rgb(255, 215, 110)),
                            );
                        } else if let Some(err) = &self.load_error {
                            ui.label(
                                egui::RichText::new(format!("Load error: {err}"))
                                    .small()
                                    .color(egui::Color32::from_rgb(255, 120, 120)),
                            );
                        } else {
                            ui.label(
                                egui::RichText::new("No navmesh.bin found (pass --navmesh <path>).")
                                    .small()
                                    .color(egui::Color32::from_rgb(255, 175, 120)),
                            );
                        }

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Opacity").small());
                            ui.add(
                                egui::Slider::new(&mut self.navmesh_opacity, 0.12..=0.90)
                                    .show_value(false),
                            );
                            ui.label(
                                egui::RichText::new(format!("{:.0}%", self.navmesh_opacity * 100.0))
                                    .small(),
                            );
                        });

                        ui.horizontal_wrapped(|ui| {
                            legend_chip(ui, egui::Color32::from_rgb(68, 220, 108), "Land");
                            legend_chip(ui, egui::Color32::from_rgb(62, 232, 238), "Shallow");
                            legend_chip(ui, egui::Color32::from_rgb(54, 152, 255), "River/Lake");
                            legend_chip(ui, egui::Color32::from_rgb(36, 102, 210), "Coast");
                            legend_chip(ui, egui::Color32::from_rgb(208, 132, 255), "Tunnel Route");
                        });
                    }

                    if self.show_navmesh && self.show_route_panel {
                        ui.separator();
                    }

                    if self.show_route_panel {
                        ui.horizontal(|ui| {
                            ui.strong(
                                egui::RichText::new("Point-to-Point Route")
                                    .color(egui::Color32::from_rgb(255, 218, 125)),
                            );
                            if self.pending_job_id.is_some() {
                                ui.label(
                                    egui::RichText::new("calculating...")
                                        .small()
                                        .color(egui::Color32::from_rgb(130, 215, 255)),
                                );
                            }
                        });

                        // Water preference 3-way selector
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Water:").small());
                            for mode in [
                                WaterMode::AvoidWater,
                                WaterMode::Normal,
                                WaterMode::FollowWater,
                            ] {
                                let label = match mode {
                                    WaterMode::AvoidWater => "Avoid",
                                    WaterMode::Normal => "Normal",
                                    WaterMode::FollowWater => "Follow",
                                };
                                let tip = match mode {
                                    WaterMode::AvoidWater => {
                                        "Avoid water as much as physically possible; only enter water if unavoidable."
                                    }
                                    WaterMode::Normal => "Balanced shortest route across land and water.",
                                    WaterMode::FollowWater => {
                                        "Follow rivers, lakes, swamps, and coastlines; only go on land if unavoidable."
                                    }
                                };
                                if ui
                                    .selectable_label(self.water_mode == mode, label)
                                    .on_hover_text(tip)
                                    .clicked()
                                {
                                    self.set_water_mode(mode);
                                }
                            }
                        });

                        // Point A / B picking buttons
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let picking_a = self.pick_slot == Some(RoutePickSlot::Start);
                            let picking_b = self.pick_slot == Some(RoutePickSlot::Goal);
                            if ui
                                .selectable_label(picking_a, if picking_a { "Click A..." } else { "Pick A" })
                                .clicked()
                            {
                                self.pick_slot = if picking_a { None } else { Some(RoutePickSlot::Start) };
                            }
                            if ui
                                .selectable_label(picking_b, if picking_b { "Click B..." } else { "Pick B" })
                                .clicked()
                            {
                                self.pick_slot = if picking_b { None } else { Some(RoutePickSlot::Goal) };
                            }
                            if ui.button("Swap").clicked() {
                                self.swap_endpoints();
                            }
                            if ui.button("Clear").clicked() {
                                self.clear_route();
                            }
                        });

                        if let Some(slot) = self.pick_slot {
                            let cue = match slot {
                                RoutePickSlot::Start => "Left-click anywhere on the map to place Start (A)",
                                RoutePickSlot::Goal => "Left-click anywhere on the map to place Goal (B)",
                            };
                            ui.label(
                                egui::RichText::new(cue)
                                    .small()
                                    .color(egui::Color32::from_rgb(135, 240, 175)),
                            );
                        } else if self.start_world.is_none() || self.goal_world.is_none() {
                            ui.label(
                                egui::RichText::new("Tip: Shift+Click the map anytime to drop A and B.")
                                    .small()
                                    .color(egui::Color32::from_rgb(160, 190, 215)),
                            );
                        }

                        // Endpoint coordinate readout
                        if let Some(a) = self.start_world {
                            ui.label(
                                egui::RichText::new(format!("A: ({:+.0} m, {:+.0} m)", a[0] * 0.01, a[1] * 0.01))
                                    .small()
                                    .color(egui::Color32::from_rgb(120, 232, 162)),
                            );
                        }
                        if let Some(b) = self.goal_world {
                            ui.label(
                                egui::RichText::new(format!("B: ({:+.0} m, {:+.0} m)", b[0] * 0.01, b[1] * 0.01))
                                    .small()
                                    .color(egui::Color32::from_rgb(252, 140, 140)),
                            );
                        }

                        // Route metrics summary
                        if let Some(r) = &self.active_route {
                            ui.separator();
                            let total_m = r.total_distance_cm * 0.01;
                            let dist_str = if total_m >= 1000.0 {
                                format!("{:.2} km", total_m * 0.001)
                            } else {
                                format!("{:.0} m", total_m)
                            };
                            let land_pct = 100.0 * (1.0 - r.water_fraction());
                            let water_pct = 100.0 * r.water_fraction();
                            let land_m = r.land_distance_cm * 0.01;
                            let water_m = r.water_distance_cm() * 0.01;

                            ui.label(
                                egui::RichText::new(format!(
                                    "Distance: {dist_str}   (+{:.0}m / -{:.0}m)   [{:.0} ms]",
                                    r.elevation_gain_cm * 0.01,
                                    r.elevation_loss_cm * 0.01,
                                    r.compute_ms
                                ))
                                .color(egui::Color32::from_rgb(245, 245, 250)),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "Land: {:.0} m ({:.1}%)  |  Water: {:.0} m ({:.1}%)",
                                    land_m, land_pct, water_m, water_pct
                                ))
                                .small()
                                .color(egui::Color32::from_rgb(175, 222, 248)),
                            );
                            if water_m > 0.5 {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "  Shallow {:.0}m | River/Lake {:.0}m | Ocean {:.0}m",
                                        r.shallow_water_distance_cm * 0.01,
                                        r.deep_water_distance_cm * 0.01,
                                        r.ocean_distance_cm * 0.01
                                    ))
                                    .small()
                                    .color(egui::Color32::from_rgb(130, 200, 240)),
                                );
                            }
                        } else if self.no_route_found {
                            ui.separator();
                            ui.label(
                                egui::RichText::new("No walkable route between A and B.")
                                    .small()
                                    .color(egui::Color32::from_rgb(255, 125, 115)),
                            );
                        }
                    }
                });
            });
    }
}

pub fn area_label(area: NavArea) -> &'static str {
    match area {
        NavArea::Land => "Walkable Land",
        NavArea::WaterShallow => "Shallow Water",
        NavArea::WaterDeep => "Inland Water",
        NavArea::Ocean => "Coastal Ocean",
        NavArea::Unwalkable => "Unwalkable",
    }
}

pub fn route_area_color_linear(area: NavArea, mode: WaterMode) -> [f32; 3] {
    let c = route_area_color(area, mode);
    let to_lin = |v: u8| -> f32 {
        let s = v as f32 / 255.0;
        if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    [to_lin(c.r()), to_lin(c.g()), to_lin(c.b())]
}

fn route_area_color(area: NavArea, mode: WaterMode) -> egui::Color32 {
    match area {
        NavArea::Land => match mode {
            WaterMode::AvoidWater => egui::Color32::from_rgb(255, 168, 48),
            WaterMode::Normal => egui::Color32::from_rgb(255, 224, 92),
            WaterMode::FollowWater => egui::Color32::from_rgb(255, 138, 86),
        },
        NavArea::WaterShallow => egui::Color32::from_rgb(72, 244, 248),
        NavArea::WaterDeep => egui::Color32::from_rgb(56, 178, 255),
        NavArea::Ocean => egui::Color32::from_rgb(98, 152, 255),
        NavArea::Unwalkable => egui::Color32::from_rgb(255, 100, 100),
    }
}

fn draw_pin(painter: &egui::Painter, pos: egui::Pos2, label: &str, fill: egui::Color32) {
    painter.circle_filled(
        pos,
        10.5,
        egui::Color32::from_rgba_unmultiplied(10, 14, 22, 230),
    );
    painter.circle_filled(pos, 8.5, fill);
    painter.circle_stroke(pos, 8.5, egui::Stroke::new(1.5, egui::Color32::WHITE));
    painter.text(
        pos,
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(12.0),
        egui::Color32::from_rgb(10, 16, 22),
    );
}

fn legend_chip(ui: &mut egui::Ui, color: egui::Color32, text: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 2.0, color);
        ui.label(egui::RichText::new(text).small());
    });
}

fn build_navmesh_overview_texture(ctx: &egui::Context, nav: &NavMesh) -> egui::TextureHandle {
    let w = nav.header.overview_w as usize;
    let h = nav.header.overview_h as usize;
    let mut rgba = vec![0u8; w * h * 4];
    for i in 0..(w * h) {
        let px: [u8; 4] = match NavArea::from_u8(nav.overview_area[i]) {
            NavArea::Unwalkable => [0, 0, 0, 0],
            NavArea::Land => [68, 220, 108, 220],
            NavArea::WaterShallow => [62, 232, 238, 235],
            NavArea::WaterDeep => [54, 152, 255, 235],
            NavArea::Ocean => [36, 102, 210, 155],
        };
        let o = i * 4;
        rgba[o..o + 4].copy_from_slice(&px);
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    ctx.load_texture("navmesh_overview_tex", img, egui::TextureOptions::LINEAR)
}
