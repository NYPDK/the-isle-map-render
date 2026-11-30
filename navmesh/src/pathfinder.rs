use crate::format::{INVALID_POLY, NavArea, NavMesh, NavPortal, WaterMode};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

#[derive(Copy, Clone, Debug)]
pub struct RoutePoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub area: NavArea,
}

#[derive(Clone, Debug)]
pub struct RouteResult {
    pub points: Vec<RoutePoint>,
    pub mode: WaterMode,
    pub total_distance_cm: f64,
    pub land_distance_cm: f64,
    pub shallow_water_distance_cm: f64,
    pub deep_water_distance_cm: f64,
    pub ocean_distance_cm: f64,
    pub elevation_gain_cm: f64,
    pub elevation_loss_cm: f64,
    pub polygons_visited: usize,
    pub compute_ms: f64,
}

impl RouteResult {
    pub fn water_distance_cm(&self) -> f64 {
        self.shallow_water_distance_cm + self.deep_water_distance_cm + self.ocean_distance_cm
    }

    pub fn water_fraction(&self) -> f64 {
        if self.total_distance_cm > 1e-3 {
            self.water_distance_cm() / self.total_distance_cm
        } else {
            0.0
        }
    }
}

struct SearchHalf {
    seen_stamp: Vec<u32>,
    g_score: Vec<f32>,
    parent_poly: Vec<u32>,
    parent_portal: Vec<u32>,
    entry_pt: Vec<[f32; 3]>,
    open: BinaryHeap<OpenNode>,
}

impl SearchHalf {
    fn new(poly_count: usize) -> Self {
        Self {
            seen_stamp: vec![0; poly_count],
            g_score: vec![f32::INFINITY; poly_count],
            parent_poly: vec![INVALID_POLY; poly_count],
            parent_portal: vec![u32::MAX; poly_count],
            entry_pt: vec![[0.0; 3]; poly_count],
            open: BinaryHeap::with_capacity(8192),
        }
    }

    fn ensure_len(&mut self, poly_count: usize) -> bool {
        if self.seen_stamp.len() != poly_count {
            self.seen_stamp.resize(poly_count, 0);
            self.g_score.resize(poly_count, f32::INFINITY);
            self.parent_poly.resize(poly_count, INVALID_POLY);
            self.parent_portal.resize(poly_count, u32::MAX);
            self.entry_pt.resize(poly_count, [0.0; 3]);
            true
        } else {
            false
        }
    }

    fn reset_stamps(&mut self) {
        self.seen_stamp.fill(0);
    }
}

/// Reusable generation-stamped Bidirectional A* workspace so interactive viewer queries allocate
/// nothing and stay fast across 6M+ polygon navmeshes even under extreme water preferences.
pub struct PathfinderScratch {
    stamp: u32,
    fwd: SearchHalf,
    bwd: SearchHalf,
}

impl PathfinderScratch {
    pub fn new(poly_count: usize) -> Self {
        Self {
            stamp: 0,
            fwd: SearchHalf::new(poly_count),
            bwd: SearchHalf::new(poly_count),
        }
    }

    fn prepare(&mut self, poly_count: usize) {
        let r1 = self.fwd.ensure_len(poly_count);
        let r2 = self.bwd.ensure_len(poly_count);
        if r1 || r2 {
            self.stamp = 0;
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.fwd.reset_stamps();
            self.bwd.reset_stamps();
            self.stamp = 1;
        }
        self.fwd.open.clear();
        self.bwd.open.clear();
    }
}

#[derive(Copy, Clone)]
struct OpenNode {
    f: f32,
    g: f32,
    poly: u32,
}

impl PartialEq for OpenNode {
    fn eq(&self, other: &Self) -> bool {
        self.f == other.f && self.poly == other.poly
    }
}
impl Eq for OpenNode {}
impl PartialOrd for OpenNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OpenNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| self.g.total_cmp(&other.g))
            .then_with(|| other.poly.cmp(&self.poly))
    }
}

/// 2D signed double-area in UE/map coords (+X East/Right, +Y South/Down).
/// Looking from `a` toward `b`, point `c` is to the RIGHT when `triarea2 > 0`, LEFT when `< 0`.
#[inline]
fn triarea2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn dist3d(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = (b[0] - a[0]) as f64;
    let dy = (b[1] - a[1]) as f64;
    let dz = (b[2] - a[2]) as f64;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Best crossing point on an axis-aligned portal segment for a ray heading from `cur` toward `goal`.
#[inline]
fn portal_crossing_point(portal: &NavPortal, cur: [f32; 3], goal: [f32; 3]) -> [f32; 3] {
    let dx = portal.bx - portal.ax;
    let dy = portal.by - portal.ay;
    if dx.abs() < 1e-2 && dy.abs() > 1e-2 {
        // Vertical seam at x = ax
        let gdx = goal[0] - cur[0];
        let y_est = if gdx.abs() > 1e-2 {
            let t = ((portal.ax - cur[0]) / gdx).clamp(0.0, 1.0);
            cur[1] + t * (goal[1] - cur[1])
        } else {
            0.5 * (cur[1] + goal[1])
        };
        let u = ((y_est - portal.ay) / dy).clamp(0.0, 1.0);
        return [portal.ax, portal.ay + dy * u, portal.az + (portal.bz - portal.az) * u];
    }
    if dy.abs() < 1e-2 && dx.abs() > 1e-2 {
        // Horizontal seam at y = ay
        let gdy = goal[1] - cur[1];
        let x_est = if gdy.abs() > 1e-2 {
            let t = ((portal.ay - cur[1]) / gdy).clamp(0.0, 1.0);
            cur[0] + t * (goal[0] - cur[0])
        } else {
            0.5 * (cur[0] + goal[0])
        };
        let u = ((x_est - portal.ax) / dx).clamp(0.0, 1.0);
        return [portal.ax + dx * u, portal.ay, portal.az + (portal.bz - portal.az) * u];
    }
    portal.midpoint()
}

impl NavMesh {
    /// Finds the nearest navigable polygon to world `(x, y)` within `max_search_radius_cm`.
    /// When multiple layers overlap (e.g. bridge over river), prefers the layer matching `mode`.
    pub fn find_nearest_poly(
        &self,
        x: f32,
        y: f32,
        mode: WaterMode,
        max_search_radius_cm: f32,
    ) -> Option<(u32, [f32; 3])> {
        let (cx, cy) = self.world_to_tile(x, y);
        let max_ring = ((max_search_radius_cm / self.header.tile_world_size_cm).ceil() as i32).max(1);
        let max_dist_sq = max_search_radius_cm * max_search_radius_cm;

        let mut best: Option<(u32, [f32; 3], f32, f32)> = None;

        for ring in 0..=max_ring {
            let min_possible_dist = if ring <= 1 {
                0.0
            } else {
                (ring - 1) as f32 * self.header.tile_world_size_cm
            };
            if let Some((_, _, best_d2, _)) = best {
                if min_possible_dist * min_possible_dist > best_d2 {
                    break;
                }
            }

            let y0 = (cy - ring).max(0);
            let y1 = (cy + ring).min(self.header.tiles_y as i32 - 1);
            let x0 = (cx - ring).max(0);
            let x1 = (cx + ring).min(self.header.tiles_x as i32 - 1);

            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    if ring > 0 && tx > cx - ring && tx < cx + ring && ty > cy - ring && ty < cy + ring {
                        continue;
                    }
                    let range = self.tile_poly_range(tx as u32, ty as u32);
                    for pid in range {
                        let p = &self.polys[pid as usize];
                        let (pt, d2) = p.closest_point(x, y);
                        if d2 > max_dist_sq {
                            continue;
                        }
                        let tie = mode.area_cost(p.area_enum());
                        let better = match best {
                            None => true,
                            Some((_, bpt, bd2, btie)) => {
                                if d2 < 1.0 && bd2 < 1.0 {
                                    if (tie - btie).abs() > 1e-3 {
                                        tie < btie
                                    } else {
                                        pt[2] > bpt[2]
                                    }
                                } else {
                                    d2 < bd2
                                }
                            }
                        };
                        if better {
                            best = Some((pid, pt, d2, tie));
                        }
                    }
                }
            }
        }

        best.map(|(pid, pt, _, _)| (pid, pt))
    }

    /// Finds the nearest navigable polygon to 3D `(x, y, ref_z)`, keeping stacked multi-layer
    /// queries (e.g. bridge over river) locked onto the same vertical layer.
    pub fn find_nearest_poly_near_z(
        &self,
        x: f32,
        y: f32,
        ref_z: f32,
        prefer_water: Option<bool>,
        max_search_radius_cm: f32,
    ) -> Option<(u32, [f32; 3])> {
        let (cx, cy) = self.world_to_tile(x, y);
        let max_ring = ((max_search_radius_cm / self.header.tile_world_size_cm).ceil() as i32).max(1);
        let max_dist_sq = max_search_radius_cm * max_search_radius_cm;

        let mut best: Option<(u32, [f32; 3], f32)> = None;

        for ring in 0..=max_ring {
            let y0 = (cy - ring).max(0);
            let y1 = (cy + ring).min(self.header.tiles_y as i32 - 1);
            let x0 = (cx - ring).max(0);
            let x1 = (cx + ring).min(self.header.tiles_x as i32 - 1);

            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    if ring > 0 && tx > cx - ring && tx < cx + ring && ty > cy - ring && ty < cy + ring {
                        continue;
                    }
                    let range = self.tile_poly_range(tx as u32, ty as u32);
                    for pid in range {
                        let p = &self.polys[pid as usize];
                        let (pt, d2) = p.closest_point(x, y);
                        if d2 > max_dist_sq {
                            continue;
                        }
                        let dz = (pt[2] - ref_z).abs();
                        let water_pen = match prefer_water {
                            Some(pw) if p.area_enum().is_water() != pw => 40.0,
                            _ => 0.0,
                        };
                        let score = d2.sqrt() + dz * 1.5 + water_pen;
                        if best.map_or(true, |(_, _, bs)| score < bs) {
                            best = Some((pid, pt, score));
                        }
                    }
                }
            }
            if best.is_some() && ring >= 1 {
                break;
            }
        }

        best.map(|(pid, pt, _)| (pid, pt))
    }

    pub fn find_route(
        &self,
        start_xy: [f32; 2],
        goal_xy: [f32; 2],
        mode: WaterMode,
    ) -> Option<RouteResult> {
        let mut scratch = PathfinderScratch::new(self.polys.len());
        self.find_route_with_scratch(start_xy, goal_xy, mode, &mut scratch)
    }

    pub fn find_route_3d(
        &self,
        start_xyz: [f32; 3],
        goal_xyz: [f32; 3],
        mode: WaterMode,
    ) -> Option<RouteResult> {
        let mut scratch = PathfinderScratch::new(self.polys.len());
        self.find_route_3d_with_scratch(start_xyz, goal_xyz, mode, &mut scratch)
    }

    /// Calculates a point-to-point route using Symmetric Bidirectional A* over the polygon
    /// portal graph followed by area-preserving Stupid Simple Funnel string pulling.
    pub fn find_route_with_scratch(
        &self,
        start_xy: [f32; 2],
        goal_xy: [f32; 2],
        mode: WaterMode,
        scratch: &mut PathfinderScratch,
    ) -> Option<RouteResult> {
        let (start_poly, start_pt) = self.find_nearest_poly(start_xy[0], start_xy[1], mode, 80_000.0)?;
        let (goal_poly, goal_pt) = self.find_nearest_poly(goal_xy[0], goal_xy[1], mode, 80_000.0)?;
        self.find_route_between_polys(start_poly, start_pt, goal_poly, goal_pt, mode, scratch)
    }

    /// 3D layer-aware route calculation (snaps start/goal near their exact 3D Z height so
    /// clicks inside a tunnel or on a bridge deck stay locked to that vertical layer).
    pub fn find_route_3d_with_scratch(
        &self,
        start_xyz: [f32; 3],
        goal_xyz: [f32; 3],
        mode: WaterMode,
        scratch: &mut PathfinderScratch,
    ) -> Option<RouteResult> {
        let (start_poly, start_pt) = self
            .find_nearest_poly_near_z(start_xyz[0], start_xyz[1], start_xyz[2], None, 80_000.0)?;
        let (goal_poly, goal_pt) = self
            .find_nearest_poly_near_z(goal_xyz[0], goal_xyz[1], goal_xyz[2], None, 80_000.0)?;
        self.find_route_between_polys(start_poly, start_pt, goal_poly, goal_pt, mode, scratch)
    }

    fn find_route_between_polys(
        &self,
        start_poly: u32,
        start_pt: [f32; 3],
        goal_poly: u32,
        goal_pt: [f32; 3],
        mode: WaterMode,
        scratch: &mut PathfinderScratch,
    ) -> Option<RouteResult> {
        let t0 = Instant::now();

        if start_poly == goal_poly {
            let area = self.polys[start_poly as usize].area_enum();
            let pts = vec![
                RoutePoint { x: start_pt[0], y: start_pt[1], z: start_pt[2], area },
                RoutePoint { x: goal_pt[0], y: goal_pt[1], z: goal_pt[2], area },
            ];
            return Some(finalize_route(pts, mode, 1, t0.elapsed().as_secs_f64() * 1000.0));
        }

        let poly_count = self.polys.len();
        scratch.prepare(poly_count);
        let stamp = scratch.stamp;

        let h0 = dist2d([start_pt[0], start_pt[1]], [goal_pt[0], goal_pt[1]]);
        let sp = start_poly as usize;
        let gp = goal_poly as usize;

        scratch.fwd.seen_stamp[sp] = stamp;
        scratch.fwd.g_score[sp] = 0.0;
        scratch.fwd.parent_poly[sp] = INVALID_POLY;
        scratch.fwd.parent_portal[sp] = u32::MAX;
        scratch.fwd.entry_pt[sp] = start_pt;
        scratch.fwd.open.push(OpenNode { f: h0, g: 0.0, poly: start_poly });

        scratch.bwd.seen_stamp[gp] = stamp;
        scratch.bwd.g_score[gp] = 0.0;
        scratch.bwd.parent_poly[gp] = INVALID_POLY;
        scratch.bwd.parent_portal[gp] = u32::MAX;
        scratch.bwd.entry_pt[gp] = goal_pt;
        scratch.bwd.open.push(OpenNode { f: h0, g: 0.0, poly: goal_poly });

        let mut visited_count = 0usize;
        let mut best_mu = f32::INFINITY;
        let mut meet_poly = INVALID_POLY;
        let max_expansions = poly_count;

        let expand_one = |nav: &NavMesh,
                          half: &mut SearchHalf,
                          other: &SearchHalf,
                          target_pt: [f32; 3],
                          stamp: u32,
                          mode: WaterMode,
                          visited_count: &mut usize,
                          best_mu: &mut f32,
                          meet_poly: &mut u32| {
            let Some(cur) = half.open.pop() else {
                return;
            };
            let cp = cur.poly as usize;
            if half.seen_stamp[cp] == stamp && cur.g > half.g_score[cp] + 1e-2 {
                return;
            }
            *visited_count += 1;

            // Check meeting at popped node as well
            if other.seen_stamp[cp] == stamp {
                let area_cost = mode.area_cost(nav.polys[cp].area_enum());
                let bridge = dist2d(
                    [half.entry_pt[cp][0], half.entry_pt[cp][1]],
                    [other.entry_pt[cp][0], other.entry_pt[cp][1]],
                ) * area_cost;
                let cand = cur.g + other.g_score[cp] + bridge;
                if cand < *best_mu {
                    *best_mu = cand;
                    *meet_poly = cur.poly;
                }
            }

            let cur_p = &nav.polys[cp];
            let cur_area = cur_p.area_enum();
            let cur_cost = mode.area_cost(cur_area);
            let cur_pos = half.entry_pt[cp];
            let p_start = cur_p.portal_start as usize;
            let p_count = cur_p.portal_count as usize;

            for local_pi in 0..p_count {
                let gpi = p_start + local_pi;
                let portal = nav.portals[gpi];
                let nxt = portal.target_poly;
                if nxt == INVALID_POLY {
                    continue;
                }
                let np = nxt as usize;

                let cross = portal_crossing_point(&portal, cur_pos, target_pt);
                let step_d = dist2d([cur_pos[0], cur_pos[1]], [cross[0], cross[1]]).max(1.0);
                let nxt_area = nav.polys[np].area_enum();
                let nxt_cost = mode.area_cost(nxt_area);

                // Strictly symmetric shoreline switching hysteresis
                let transition_pen = if cur_area.is_water() != nxt_area.is_water() {
                    match mode {
                        WaterMode::AvoidWater | WaterMode::FollowWater => 1000.0,
                        WaterMode::Normal => 20.0,
                    }
                } else {
                    0.0
                };

                let edge_w = 0.5 * (cur_cost + nxt_cost);
                let tentative_g = cur.g + step_d * edge_w + transition_pen;
                if tentative_g >= *best_mu {
                    continue;
                }

                let is_better = half.seen_stamp[np] != stamp || tentative_g < half.g_score[np] - 1e-2;
                if is_better {
                    half.seen_stamp[np] = stamp;
                    half.g_score[np] = tentative_g;
                    half.parent_poly[np] = cur.poly;
                    half.parent_portal[np] = gpi as u32;
                    half.entry_pt[np] = cross;
                    let h = dist2d([cross[0], cross[1]], [target_pt[0], target_pt[1]]);
                    let f = tentative_g + h;
                    if f < *best_mu {
                        half.open.push(OpenNode { f, g: tentative_g, poly: nxt });
                    }
                    if other.seen_stamp[np] == stamp {
                        let bridge = dist2d(
                            [cross[0], cross[1]],
                            [other.entry_pt[np][0], other.entry_pt[np][1]],
                        ) * nxt_cost;
                        let cand = tentative_g + other.g_score[np] + bridge;
                        if cand < *best_mu {
                            *best_mu = cand;
                            *meet_poly = nxt;
                        }
                    }
                }
            }
        };

        while !scratch.fwd.open.is_empty() && !scratch.bwd.open.is_empty() && visited_count < max_expansions {
            let fwd_f = scratch.fwd.open.peek().unwrap().f;
            let bwd_f = scratch.bwd.open.peek().unwrap().f;
            if best_mu.is_finite() && fwd_f.max(bwd_f) * 1.02 >= best_mu {
                break;
            }
            // Balance search work by expanding the frontier with fewer queued nodes
            let expand_fwd = scratch.fwd.open.len() <= scratch.bwd.open.len();
            if expand_fwd {
                expand_one(
                    self,
                    &mut scratch.fwd,
                    &scratch.bwd,
                    goal_pt,
                    stamp,
                    mode,
                    &mut visited_count,
                    &mut best_mu,
                    &mut meet_poly,
                );
            } else {
                expand_one(
                    self,
                    &mut scratch.bwd,
                    &scratch.fwd,
                    start_pt,
                    stamp,
                    mode,
                    &mut visited_count,
                    &mut best_mu,
                    &mut meet_poly,
                );
            }
        }

        if meet_poly == INVALID_POLY {
            return None;
        }

        // Reconstruct forward half: start_poly -> ... -> meet_poly
        let mut corridor_polys: Vec<u32> = Vec::new();
        let mut corridor_portals: Vec<NavPortal> = Vec::new();
        let mut c = meet_poly;
        corridor_polys.push(c);
        while c != start_poly {
            let prev = scratch.fwd.parent_poly[c as usize];
            if prev == INVALID_POLY {
                return None;
            }
            let portal_gidx = scratch.fwd.parent_portal[c as usize] as usize;
            corridor_portals.push(self.portals[portal_gidx]);
            corridor_polys.push(prev);
            c = prev;
        }
        corridor_polys.reverse();
        corridor_portals.reverse();

        // Append backward half: meet_poly -> ... -> goal_poly (flipping portal left/right orientation)
        let mut c = meet_poly;
        while c != goal_poly {
            let next_toward_goal = scratch.bwd.parent_poly[c as usize];
            if next_toward_goal == INVALID_POLY {
                return None;
            }
            let rev_gidx = scratch.bwd.parent_portal[c as usize] as usize;
            let rev = self.portals[rev_gidx];
            corridor_portals.push(NavPortal {
                target_poly: next_toward_goal,
                ax: rev.bx,
                ay: rev.by,
                az: rev.bz,
                bx: rev.ax,
                by: rev.ay,
                bz: rev.az,
            });
            corridor_polys.push(next_toward_goal);
            c = next_toward_goal;
        }

        let split_on_water_change = mode != WaterMode::Normal;
        let points = string_pull_corridor(
            self,
            &corridor_polys,
            &corridor_portals,
            start_pt,
            goal_pt,
            split_on_water_change,
        );

        Some(finalize_route(
            points,
            mode,
            visited_count,
            t0.elapsed().as_secs_f64() * 1000.0,
        ))
    }
}

fn string_pull_corridor(
    nav: &NavMesh,
    polys: &[u32],
    portals: &[NavPortal],
    start_pt: [f32; 3],
    goal_pt: [f32; 3],
    pin_area_transitions: bool,
) -> Vec<RoutePoint> {
    if portals.is_empty() {
        let a = nav.polys[polys[0] as usize].area_enum();
        return vec![
            RoutePoint { x: start_pt[0], y: start_pt[1], z: start_pt[2], area: a },
            RoutePoint { x: goal_pt[0], y: goal_pt[1], z: goal_pt[2], area: a },
        ];
    }

    let mut split_indices: Vec<usize> = Vec::new();
    if pin_area_transitions {
        for i in 0..portals.len() {
            let a0 = nav.polys[polys[i] as usize].area_enum().is_water();
            let a1 = nav.polys[polys[i + 1] as usize].area_enum().is_water();
            if a0 != a1 {
                split_indices.push(i);
            }
        }
    }

    let mut out: Vec<RoutePoint> = Vec::new();
    let mut seg_start_idx = 0usize;
    let mut seg_start_pt = start_pt;

    let mut boundaries: Vec<(usize, [f32; 3])> = split_indices
        .into_iter()
        .map(|pi| (pi, portals[pi].midpoint()))
        .collect();
    boundaries.push((portals.len(), goal_pt));

    for (end_portal_idx, end_pt) in boundaries {
        let seg_polys = &polys[seg_start_idx..=end_portal_idx];
        let seg_portals = &portals[seg_start_idx..end_portal_idx];
        let seg_pts = funnel_segment(nav, seg_polys, seg_portals, seg_start_pt, end_pt);
        for rp in seg_pts {
            if let Some(last) = out.last() {
                if dist2d([last.x, last.y], [rp.x, rp.y]) < 1.0 && last.area == rp.area {
                    continue;
                }
            }
            out.push(rp);
        }
        seg_start_idx = end_portal_idx + 1;
        seg_start_pt = end_pt;
        if seg_start_idx >= polys.len() {
            break;
        }
    }

    out
}

/// Classic Stupid Simple Funnel Algorithm over oriented portals `(left=a, right=b)`.
fn funnel_segment(
    nav: &NavMesh,
    polys: &[u32],
    portals: &[NavPortal],
    start: [f32; 3],
    goal: [f32; 3],
) -> Vec<RoutePoint> {
    let n = portals.len();
    let mut p_left: Vec<[f32; 3]> = Vec::with_capacity(n + 2);
    let mut p_right: Vec<[f32; 3]> = Vec::with_capacity(n + 2);
    let mut p_area: Vec<NavArea> = Vec::with_capacity(n + 2);

    p_left.push(start);
    p_right.push(start);
    p_area.push(nav.polys[polys[0] as usize].area_enum());

    for (i, prt) in portals.iter().enumerate() {
        p_left.push([prt.ax, prt.ay, prt.az]);
        p_right.push([prt.bx, prt.by, prt.bz]);
        p_area.push(nav.polys[polys[i + 1] as usize].area_enum());
    }

    p_left.push(goal);
    p_right.push(goal);
    p_area.push(nav.polys[*polys.last().unwrap() as usize].area_enum());

    let mut out = vec![RoutePoint {
        x: start[0],
        y: start[1],
        z: start[2],
        area: p_area[0],
    }];

    let mut apex = start;
    let mut left = start;
    let mut right = start;
    let mut left_idx = 0usize;
    let mut right_idx = 0usize;

    let mut i = 1usize;
    while i < p_left.len() {
        let new_left = p_left[i];
        let new_right = p_right[i];

        if triarea2([apex[0], apex[1]], [right[0], right[1]], [new_right[0], new_right[1]]) <= 0.0 {
            if dist2d([apex[0], apex[1]], [right[0], right[1]]) < 1e-3
                || triarea2([apex[0], apex[1]], [left[0], left[1]], [new_right[0], new_right[1]]) >= 0.0
            {
                right = new_right;
                right_idx = i;
            } else {
                out.push(RoutePoint {
                    x: left[0],
                    y: left[1],
                    z: left[2],
                    area: p_area[left_idx],
                });
                apex = left;
                let apex_idx = left_idx;
                left = apex;
                right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        if triarea2([apex[0], apex[1]], [left[0], left[1]], [new_left[0], new_left[1]]) >= 0.0 {
            if dist2d([apex[0], apex[1]], [left[0], left[1]]) < 1e-3
                || triarea2([apex[0], apex[1]], [right[0], right[1]], [new_left[0], new_left[1]]) <= 0.0
            {
                left = new_left;
                left_idx = i;
            } else {
                out.push(RoutePoint {
                    x: right[0],
                    y: right[1],
                    z: right[2],
                    area: p_area[right_idx],
                });
                apex = right;
                let apex_idx = right_idx;
                left = apex;
                right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        i += 1;
    }

    let last = *out.last().unwrap();
    let goal_area = *p_area.last().unwrap();
    if dist2d([last.x, last.y], [goal[0], goal[1]]) > 1e-2 {
        out.push(RoutePoint {
            x: goal[0],
            y: goal[1],
            z: goal[2],
            area: goal_area,
        });
    }

    // Sample along each pulled straight segment at 1m resolution to emit exact area-transition
    // points (land <-> shallow <-> deep water) and terrain elevation changes without bloating flat runs.
    let mut dense: Vec<RoutePoint> = Vec::with_capacity(out.len() * 2);
    dense.push(out[0]);
    for w in out.windows(2) {
        let a = w[0];
        let b = w[1];
        let seg_len = dist2d([a.x, a.y], [b.x, b.y]);
        let steps = ((seg_len / 100.0).ceil() as usize).max(1);
        let mut last_emitted = *dense.last().unwrap();
        let mut prev_area = last_emitted.area;
        let mut prev_pt = last_emitted;

        for s in 1..steps {
            let t = s as f32 / steps as f32;
            let px = a.x + (b.x - a.x) * t;
            let py = a.y + (b.y - a.y) * t;
            let z_interp = a.z + (b.z - a.z) * t;
            let (mut pz, area) = nav
                .find_nearest_poly_near_z(px, py, z_interp, Some(prev_area.is_water()), 250.0)
                .map(|(pid, pt)| (pt[2], nav.polys[pid as usize].area_enum()))
                .unwrap_or((z_interp, b.area));
            if (pz - prev_pt.z).abs() > 250.0 {
                pz = z_interp;
            }
            let cur = RoutePoint { x: px, y: py, z: pz, area };

            let area_changed = area != prev_area;
            let far_from_last = dist2d([last_emitted.x, last_emitted.y], [px, py]) >= 2500.0;
            let z_expected = last_emitted.z
                + (b.z - last_emitted.z)
                    * (dist2d([last_emitted.x, last_emitted.y], [px, py])
                        / dist2d([last_emitted.x, last_emitted.y], [b.x, b.y]).max(1.0));
            let z_deviated = (pz - z_expected).abs() > 40.0;

            if area_changed {
                if dist2d([last_emitted.x, last_emitted.y], [prev_pt.x, prev_pt.y]) > 1.0 {
                    dense.push(prev_pt);
                }
                dense.push(cur);
                last_emitted = cur;
            } else if far_from_last || z_deviated {
                dense.push(cur);
                last_emitted = cur;
            }
            prev_area = area;
            prev_pt = cur;
        }
        dense.push(b);
    }
    dense
}

fn finalize_route(
    points: Vec<RoutePoint>,
    mode: WaterMode,
    polygons_visited: usize,
    compute_ms: f64,
) -> RouteResult {
    let mut total = 0.0;
    let mut land = 0.0;
    let mut shallow = 0.0;
    let mut deep = 0.0;
    let mut ocean = 0.0;
    let mut gain = 0.0;
    let mut loss = 0.0;

    for w in points.windows(2) {
        let a = w[0];
        let b = w[1];
        let d = dist3d([a.x, a.y, a.z], [b.x, b.y, b.z]);
        total += d;
        let seg_area = if a.area == b.area { a.area } else { b.area };
        match seg_area {
            NavArea::Land => land += d,
            NavArea::WaterShallow => shallow += d,
            NavArea::WaterDeep => deep += d,
            NavArea::Ocean => ocean += d,
            NavArea::Unwalkable => land += d,
        }
        let dz = (b.z - a.z) as f64;
        if dz > 0.0 {
            gain += dz;
        } else {
            loss += -dz;
        }
    }

    RouteResult {
        points,
        mode,
        total_distance_cm: total,
        land_distance_cm: land,
        shallow_water_distance_cm: shallow,
        deep_water_distance_cm: deep,
        ocean_distance_cm: ocean,
        elevation_gain_cm: gain,
        elevation_loss_cm: loss,
        polygons_visited,
        compute_ms,
    }
}
