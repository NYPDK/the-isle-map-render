use crate::collision_scene::CollisionScene;
use crate::format::{
    INVALID_POLY, NAVMESH_MAGIC, NAVMESH_VERSION, NavArea, NavMesh, NavMeshConfig, NavMeshHeader,
    NavMeshStats, NavPoly, NavPortal, NavTileIndex,
};
use anyhow::Result;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const SPAN_NOT_CONNECTED: u8 = 0xFF;
const SPAN_FLAG_SLOPED: u8 = 1 << 7; // high bit in heightfield span area byte for smooth-ramp connectivity
const AREA_MASK: u8 = 0x7F;
const MAX_OPEN_HEIGHT: u16 = u16::MAX;

#[derive(Copy, Clone, Debug)]
struct InstHit {
    smin: i32,
    smax: i32,
    dir: i8, // -1 = underside (entering solid going +Z), +1 = topside (exiting solid going +Z), 0 = vertical wall
    area_flags: u8,
}

/// Reusable per-tile buffer for 1D vertical winding solid-fill of a single collision mesh instance.
/// Fills the interior between matched underside (-1) and topside (+1) faces of the same object so
/// solid boulders/cliffs/walls never contain hollow walkable/water cavities, while bridges, arches,
/// tunnels, and multi-story interiors remain completely open.
struct SolidVolumeBuffer {
    w: usize,
    stamp: u32,
    cell_stamp: Vec<u32>,
    cell_hits: Vec<Vec<InstHit>>,
    touched: Vec<usize>,
    entries: Vec<InstHit>,
    exits: Vec<InstHit>,
    merged_entries: Vec<InstHit>,
    merged_exits: Vec<InstHit>,
    events: Vec<InstHit>,
}

impl SolidVolumeBuffer {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            stamp: 0,
            cell_stamp: vec![0; w * h],
            cell_hits: vec![Vec::new(); w * h],
            touched: Vec::with_capacity(256),
            entries: Vec::with_capacity(8),
            exits: Vec::with_capacity(8),
            merged_entries: Vec::with_capacity(8),
            merged_exits: Vec::with_capacity(8),
            events: Vec::with_capacity(16),
        }
    }

    #[inline]
    fn begin_instance(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.cell_stamp.fill(0);
            self.stamp = 1;
        }
        self.touched.clear();
    }

    #[inline]
    fn push_hit(&mut self, ix: usize, iy: usize, hit: InstHit) {
        let cidx = iy * self.w + ix;
        if self.cell_stamp[cidx] != self.stamp {
            self.cell_stamp[cidx] = self.stamp;
            self.cell_hits[cidx].clear();
            self.touched.push(cidx);
        }
        self.cell_hits[cidx].push(hit);
    }

    fn flush_to_heightfield(&mut self, hf: &mut Heightfield, merge_thr: i32) {
        let w = self.w;
        for &cidx in &self.touched {
            let ix = cidx % w;
            let iy = cidx / w;
            let hits = &self.cell_hits[cidx];

            self.entries.clear();
            self.exits.clear();
            for &h in hits {
                if h.dir == 0 {
                    hf.add_span(ix, iy, h.smin, h.smax.max(h.smin + 1), h.area_flags, merge_thr);
                } else if h.dir < 0 {
                    self.entries.push(h);
                } else {
                    self.exits.push(h);
                }
            }

            if self.entries.is_empty() {
                for &h in &self.exits {
                    hf.add_span(ix, iy, h.smin, h.smax.max(h.smin + 1), h.area_flags, merge_thr);
                }
                continue;
            }
            if self.exits.is_empty() {
                for &h in &self.entries {
                    hf.add_span(ix, iy, h.smin, h.smax.max(h.smin + 1), 0, merge_thr);
                }
                continue;
            }

            // Coalesce same-sign seam triangles within 4 voxels (48 cm) so curved-surface triangle
            // seams inside a single 50 cm cell never double-count entry/exit winding depth.
            self.entries.sort_unstable_by_key(|h| (h.smin, h.smax));
            self.merged_entries.clear();
            for &h in &self.entries {
                if let Some(last) = self.merged_entries.last_mut() {
                    if h.smin <= last.smax + 4 {
                        last.smax = last.smax.max(h.smax);
                        continue;
                    }
                }
                self.merged_entries.push(h);
            }

            self.exits.sort_unstable_by_key(|h| (h.smin, h.smax));
            self.merged_exits.clear();
            for &h in &self.exits {
                if let Some(last) = self.merged_exits.last_mut() {
                    if h.smin <= last.smax + 4 {
                        if h.smax > last.smax {
                            let keep_old = (h.smax - last.smax) <= merge_thr
                                && (last.area_flags & AREA_MASK) != 0
                                && (h.area_flags & AREA_MASK) == 0;
                            if !keep_old {
                                last.area_flags = h.area_flags;
                            }
                            last.smax = h.smax;
                        } else if h.smax == last.smax {
                            let a_old = last.area_flags & AREA_MASK;
                            let a_new = h.area_flags & AREA_MASK;
                            if a_new > a_old {
                                last.area_flags = h.area_flags;
                            } else if a_new == a_old {
                                last.area_flags |= h.area_flags & SPAN_FLAG_SLOPED;
                            }
                        }
                        continue;
                    }
                }
                self.merged_exits.push(h);
            }

            // Merge and sweep bottom-to-top by vertical midpoint (-1 entry before +1 exit on tie)
            self.events.clear();
            self.events.extend_from_slice(&self.merged_entries);
            self.events.extend_from_slice(&self.merged_exits);
            self.events.sort_unstable_by_key(|h| (h.smin + h.smax, h.dir));

            let mut depth = 0i32;
            let mut enter_smin = 0i32;
            let mut last_exit: Option<(i32, u8)> = None;

            for &ev in &self.events {
                if ev.dir < 0 {
                    if depth == 0 {
                        enter_smin = ev.smin;
                        last_exit = None;
                    }
                    depth += 1;
                } else if depth > 0 {
                    depth -= 1;
                    last_exit = Some((ev.smax, ev.area_flags));
                    if depth == 0 {
                        hf.add_span(ix, iy, enter_smin, ev.smax.max(enter_smin + 1), ev.area_flags, merge_thr);
                        last_exit = None;
                    }
                } else {
                    // Unpaired top surface with no underside beneath it in this column
                    hf.add_span(ix, iy, ev.smin, ev.smax.max(ev.smin + 1), ev.area_flags, merge_thr);
                }
            }

            if depth > 0 {
                if let Some((ex_smax, ex_af)) = last_exit {
                    // Irregular concave underside grazed twice before exiting the top: still fill solid
                    hf.add_span(ix, iy, enter_smin, ex_smax.max(enter_smin + 1), ex_af, merge_thr);
                } else {
                    // Pure overhang underside with no top in this column: emit thin ceiling block only
                    for &e in &self.merged_entries {
                        if e.smin >= enter_smin {
                            hf.add_span(ix, iy, e.smin, e.smax.max(e.smin + 1), 0, merge_thr);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct SolidSpan {
    smin: i32,
    smax: i32,
    area_flags: u8, // bits 0..6 = NavArea, bit 7 = SPAN_FLAG_SLOPED
}

struct Heightfield {
    w: usize,
    h: usize,
    bmin_x: f32,
    bmin_y: f32,
    cs: f32,
    ch: f32,
    cols: Vec<Vec<SolidSpan>>,
}

impl Heightfield {
    fn new(w: usize, h: usize, bmin_x: f32, bmin_y: f32, cs: f32, ch: f32) -> Self {
        Self {
            w,
            h,
            bmin_x,
            bmin_y,
            cs,
            ch,
            cols: vec![Vec::new(); w * h],
        }
    }

    #[inline]
    fn add_span(&mut self, ix: usize, iy: usize, mut smin: i32, mut smax: i32, mut area_flags: u8, merge_thr: i32) {
        if smax <= smin {
            smax = smin + 1;
        }
        let col = &mut self.cols[iy * self.w + ix];
        if col.is_empty() {
            col.push(SolidSpan { smin, smax, area_flags });
            return;
        }

        // Merge any overlapping spans in sorted smin order
        let mut insert_idx = col.len();
        let mut i = 0;
        while i < col.len() {
            let cur = col[i];
            if cur.smin > smax {
                if insert_idx == col.len() {
                    insert_idx = i;
                }
                break;
            }
            if cur.smax < smin {
                i += 1;
                continue;
            }
            // Overlapping: merge intervals and resolve top area (Recast rcAddSpan rule)
            if cur.smin < smin {
                smin = cur.smin;
            }
            if cur.smax > smax {
                smax = cur.smax;
                // Keep the higher span's area unless within merge_thr and new span is walkable
                if (cur.smax - smax).abs() <= merge_thr && (area_flags & AREA_MASK) != 0 && (cur.area_flags & AREA_MASK) == 0 {
                    // keep new walkable
                } else {
                    area_flags = cur.area_flags;
                }
            } else if cur.smax == smax {
                // Equal top: prefer walkable area over unwalkable, OR preserve sloped flag
                let a_cur = cur.area_flags & AREA_MASK;
                let a_new = area_flags & AREA_MASK;
                if a_cur > a_new {
                    area_flags = cur.area_flags;
                } else if a_cur == a_new {
                    area_flags |= cur.area_flags & SPAN_FLAG_SLOPED;
                }
            }
            col.remove(i);
            if insert_idx > i {
                insert_idx = i;
            }
        }
        if insert_idx > col.len() {
            insert_idx = col.len();
        }
        col.insert(insert_idx, SolidSpan { smin, smax, area_flags });
    }

    fn rasterize_triangle(
        &mut self,
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        area_flags: u8,
        smin_pad: i32,
        solid_bottom_vox: Option<i32>,
        merge_thr: i32,
    ) {
        let w = self.w;
        let h = self.h;
        let bmin_x = self.bmin_x;
        let bmin_y = self.bmin_y;
        let cs = self.cs;
        let inv_ch = 1.0 / self.ch;
        clip_triangle_to_cells(w, h, bmin_x, bmin_y, cs, v0, v1, v2, |ix, iy, zmin, zmax| {
            let smin = match solid_bottom_vox {
                Some(b) => b.min((zmin * inv_ch).floor() as i32 - smin_pad),
                None => (zmin * inv_ch).floor() as i32 - smin_pad,
            };
            let smax = (zmax * inv_ch).ceil() as i32;
            self.add_span(ix, iy, smin, smax.max(smin + 1), area_flags, merge_thr);
        });
    }

    fn rasterize_triangle_to_solid_buf(
        &self,
        buf: &mut SolidVolumeBuffer,
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        dir: i8,
        area_flags: u8,
    ) {
        let inv_ch = 1.0 / self.ch;
        clip_triangle_to_cells(
            self.w,
            self.h,
            self.bmin_x,
            self.bmin_y,
            self.cs,
            v0,
            v1,
            v2,
            |ix, iy, zmin, zmax| {
                let smin = (zmin * inv_ch).floor() as i32;
                let smax = (zmax * inv_ch).ceil() as i32;
                buf.push_hit(
                    ix,
                    iy,
                    InstHit {
                        smin,
                        smax: smax.max(smin + 1),
                        dir,
                        area_flags,
                    },
                );
            },
        );
    }

    fn filter_low_hanging_walkable_obstacles(&mut self, walkable_climb: i32) {
        for col in &mut self.cols {
            let mut prev_walkable = false;
            let mut prev_area = 0u8;
            let mut prev_smax = i32::MIN;
            for span in col.iter_mut() {
                let walkable = (span.area_flags & AREA_MASK) != 0;
                if !walkable && prev_walkable && (span.smax - prev_smax) <= walkable_climb {
                    span.area_flags = prev_area;
                }
                prev_walkable = (span.area_flags & AREA_MASK) != 0;
                prev_area = span.area_flags;
                prev_smax = span.smax;
            }
        }
    }

    fn filter_walkable_low_height_spans(&mut self, walkable_height: i32) {
        for col in &mut self.cols {
            for i in 0..col.len() {
                if (col[i].area_flags & AREA_MASK) == 0 {
                    continue;
                }
                let bot = col[i].smax;
                let top = if i + 1 < col.len() { col[i + 1].smin } else { i32::MAX / 2 };
                if top - bot < walkable_height {
                    col[i].area_flags = 0;
                }
            }
        }
    }

    fn filter_ledge_spans(&mut self, walkable_height: i32, walkable_climb: i32, sloped_climb: i32) {
        let w = self.w;
        let h = self.h;
        let dirs: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        let mut to_clear: Vec<(usize, usize)> = Vec::new();

        for iy in 0..h {
            for ix in 0..w {
                let cidx = iy * w + ix;
                for si in 0..self.cols[cidx].len() {
                    let s = self.cols[cidx][si];
                    if (s.area_flags & AREA_MASK) == 0 {
                        continue;
                    }
                    let bot = s.smax;
                    let top = if si + 1 < self.cols[cidx].len() {
                        self.cols[cidx][si + 1].smin
                    } else {
                        i32::MAX / 2
                    };
                    let climb_lim = if (s.area_flags & SPAN_FLAG_SLOPED) != 0 {
                        sloped_climb
                    } else {
                        walkable_climb
                    };

                    let mut minh = i32::MAX;
                    let mut asmin = bot;
                    let mut asmax = bot;

                    for &(dx, dy) in &dirs {
                        let nx = ix as i32 + dx;
                        let ny = iy as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            minh = minh.min(-climb_lim - 1);
                            continue;
                        }
                        let ncol = &self.cols[ny as usize * w + nx as usize];
                        if ncol.is_empty() {
                            minh = minh.min(-climb_lim - 1);
                            continue;
                        }

                        // Find best matching neighbor open span
                        let mut best_diff = i32::MIN;
                        for nsi in 0..ncol.len() {
                            let ns = ncol[nsi];
                            let nbot = ns.smax;
                            let ntop = if nsi + 1 < ncol.len() {
                                ncol[nsi + 1].smin
                            } else {
                                i32::MAX / 2
                            };
                            let min_top = top.min(ntop);
                            let max_bot = bot.max(nbot);
                            if min_top - max_bot >= walkable_height {
                                let diff = nbot - bot;
                                if diff > best_diff {
                                    best_diff = diff;
                                }
                                if diff.abs() <= climb_lim {
                                    asmin = asmin.min(nbot);
                                    asmax = asmax.max(nbot);
                                }
                            }
                        }
                        if best_diff == i32::MIN {
                            minh = minh.min(-climb_lim - 1);
                        } else {
                            minh = minh.min(best_diff);
                        }
                    }

                    // Steep drop-off on any side (> climb_lim), OR extreme divergence across neighbors (> 2 * sloped_climb)
                    if minh < -climb_lim || (asmax - asmin) > sloped_climb * 2 {
                        to_clear.push((cidx, si));
                    }
                }
            }
        }

        for (cidx, si) in to_clear {
            self.cols[cidx][si].area_flags = 0;
        }
    }
}

/// Splits a 3D polygon along axis (0=X, 1=Y) at coordinate `split`.
/// Outputs vertices with `v[axis] <= split` in `out_lo`, and `v[axis] >= split` in `out_hi`.
#[inline]
fn clip_triangle_to_cells(
    w: usize,
    h: usize,
    bmin_x: f32,
    bmin_y: f32,
    cs: f32,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    mut on_cell: impl FnMut(usize, usize, f32, f32),
) {
    let min_x = v0[0].min(v1[0]).min(v2[0]);
    let max_x = v0[0].max(v1[0]).max(v2[0]);
    let min_y = v0[1].min(v1[1]).min(v2[1]);
    let max_y = v0[1].max(v1[1]).max(v2[1]);

    let bmax_x = bmin_x + w as f32 * cs;
    let bmax_y = bmin_y + h as f32 * cs;
    if max_x < bmin_x || min_x > bmax_x || max_y < bmin_y || min_y > bmax_y {
        return;
    }

    let inv_cs = 1.0 / cs;
    let y0 = (((min_y - bmin_y) * inv_cs).floor() as i32).clamp(0, h as i32 - 1);
    let y1 = (((max_y - bmin_y) * inv_cs).floor() as i32).clamp(0, h as i32 - 1);

    let mut row_in = [[0f32; 3]; 12];
    let mut row_out = [[0f32; 3]; 12];
    let mut row_rem = [[0f32; 3]; 12];
    let mut cell_in = [[0f32; 3]; 12];
    let mut cell_out = [[0f32; 3]; 12];
    let mut cell_rem = [[0f32; 3]; 12];

    row_in[0] = v0;
    row_in[1] = v1;
    row_in[2] = v2;
    let mut n_row_in = 3usize;

    let cy_start = bmin_y + y0 as f32 * cs;
    if min_y < cy_start {
        let (_, n_hi) = divide_poly_axis(&row_in[..n_row_in], cy_start, 1, &mut row_out, &mut row_rem);
        if n_hi < 3 {
            return;
        }
        row_in[..n_hi].copy_from_slice(&row_rem[..n_hi]);
        n_row_in = n_hi;
    }

    for iy in y0..=y1 {
        let cy_max = bmin_y + (iy + 1) as f32 * cs;
        let (n_strip, n_rem) = divide_poly_axis(&row_in[..n_row_in], cy_max, 1, &mut row_out, &mut row_rem);
        row_in[..n_rem].copy_from_slice(&row_rem[..n_rem]);
        n_row_in = n_rem;

        if n_strip < 3 {
            if n_row_in < 3 { break; }
            continue;
        }

        let mut sx_min = row_out[0][0];
        let mut sx_max = row_out[0][0];
        for p in &row_out[1..n_strip] {
            if p[0] < sx_min { sx_min = p[0]; }
            if p[0] > sx_max { sx_max = p[0]; }
        }
        let x0 = (((sx_min - bmin_x) * inv_cs).floor() as i32).clamp(0, w as i32 - 1);
        let x1 = (((sx_max - bmin_x) * inv_cs).floor() as i32).clamp(0, w as i32 - 1);

        cell_in[..n_strip].copy_from_slice(&row_out[..n_strip]);
        let mut n_cell_in = n_strip;

        let cx_start = bmin_x + x0 as f32 * cs;
        if sx_min < cx_start {
            let (_, n_hi) = divide_poly_axis(&cell_in[..n_cell_in], cx_start, 0, &mut cell_out, &mut cell_rem);
            if n_hi < 3 {
                if n_row_in < 3 { break; }
                continue;
            }
            cell_in[..n_hi].copy_from_slice(&cell_rem[..n_hi]);
            n_cell_in = n_hi;
        }

        for ix in x0..=x1 {
            let cx_max = bmin_x + (ix + 1) as f32 * cs;
            let (n_cell, n_crem) = divide_poly_axis(&cell_in[..n_cell_in], cx_max, 0, &mut cell_out, &mut cell_rem);
            cell_in[..n_crem].copy_from_slice(&cell_rem[..n_crem]);
            n_cell_in = n_crem;

            if n_cell < 3 {
                if n_cell_in < 3 { break; }
                continue;
            }

            let mut zmin = cell_out[0][2];
            let mut zmax = cell_out[0][2];
            for p in &cell_out[1..n_cell] {
                if p[2] < zmin { zmin = p[2]; }
                if p[2] > zmax { zmax = p[2]; }
            }

            on_cell(ix as usize, iy as usize, zmin, zmax);

            if n_cell_in < 3 { break; }
        }

        if n_row_in < 3 { break; }
    }
}

#[inline]
fn divide_poly_axis(
    verts: &[[f32; 3]],
    split: f32,
    axis: usize,
    out_lo: &mut [[f32; 3]; 12],
    out_hi: &mut [[f32; 3]; 12],
) -> (usize, usize) {
    let n = verts.len();
    if n < 3 {
        return (0, 0);
    }
    let mut d = [0f32; 12];
    for i in 0..n {
        d[i] = split - verts[i][axis];
    }
    let mut n_lo = 0usize;
    let mut n_hi = 0usize;
    let mut j = n - 1;
    for i in 0..n {
        let ina = d[j] >= 0.0;
        let inb = d[i] >= 0.0;
        if ina != inb {
            let denom = d[j] - d[i];
            let s = if denom.abs() > 1e-12 { d[j] / denom } else { 0.5 };
            let p = [
                verts[j][0] + (verts[i][0] - verts[j][0]) * s,
                verts[j][1] + (verts[i][1] - verts[j][1]) * s,
                verts[j][2] + (verts[i][2] - verts[j][2]) * s,
            ];
            if n_lo < 12 { out_lo[n_lo] = p; n_lo += 1; }
            if n_hi < 12 { out_hi[n_hi] = p; n_hi += 1; }
            if d[i] > 0.0 {
                if n_lo < 12 { out_lo[n_lo] = verts[i]; n_lo += 1; }
            } else if d[i] < 0.0 {
                if n_hi < 12 { out_hi[n_hi] = verts[i]; n_hi += 1; }
            }
        } else {
            if d[i] >= 0.0 && n_lo < 12 {
                out_lo[n_lo] = verts[i];
                n_lo += 1;
            }
            if d[i] <= 0.0 && n_hi < 12 {
                out_hi[n_hi] = verts[i];
                n_hi += 1;
            }
        }
        j = i;
    }
    (n_lo, n_hi)
}

#[derive(Copy, Clone, Debug)]
struct WaterCell {
    z: f32,
    kind: u8, // 0=none, 1=Ocean, 2=Lake, 3=Swamp, 4=River
}

fn rasterize_water_triangle(
    grid: &mut [WaterCell],
    w: usize,
    h: usize,
    bmin_x: f32,
    bmin_y: f32,
    cs: f32,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    kind: u8,
) {
    let min_x = v0[0].min(v1[0]).min(v2[0]);
    let max_x = v0[0].max(v1[0]).max(v2[0]);
    let min_y = v0[1].min(v1[1]).min(v2[1]);
    let max_y = v0[1].max(v1[1]).max(v2[1]);

    let bmax_x = bmin_x + w as f32 * cs;
    let bmax_y = bmin_y + h as f32 * cs;
    if max_x < bmin_x || min_x > bmax_x || max_y < bmin_y || min_y > bmax_y {
        return;
    }

    let inv_cs = 1.0 / cs;
    let x0 = (((min_x - bmin_x) * inv_cs).floor() as i32).clamp(0, w as i32 - 1);
    let x1 = (((max_x - bmin_x) * inv_cs).floor() as i32).clamp(0, w as i32 - 1);
    let y0 = (((min_y - bmin_y) * inv_cs).floor() as i32).clamp(0, h as i32 - 1);
    let y1 = (((max_y - bmin_y) * inv_cs).floor() as i32).clamp(0, h as i32 - 1);

    // 2D barycentric sampling at cell centers (with tiny epsilon for watertight adjacent water tris)
    let e0x = v1[0] - v0[0];
    let e0y = v1[1] - v0[1];
    let e1x = v2[0] - v0[0];
    let e1y = v2[1] - v0[1];
    let det = e0x * e1y - e0y * e1x;
    if det.abs() < 1e-4 {
        return;
    }
    let inv_det = 1.0 / det;

    for iy in y0..=y1 {
        let py = bmin_y + (iy as f32 + 0.5) * cs;
        for ix in x0..=x1 {
            let px = bmin_x + (ix as f32 + 0.5) * cs;
            let dx = px - v0[0];
            let dy = py - v0[1];
            let u = (dx * e1y - dy * e1x) * inv_det;
            let v = (e0x * dy - e0y * dx) * inv_det;
            if u >= -0.02 && v >= -0.02 && (u + v) <= 1.02 {
                let z = v0[2] + u * (v1[2] - v0[2]) + v * (v2[2] - v0[2]);
                let cell = &mut grid[iy as usize * w + ix as usize];
                if z > cell.z {
                    cell.z = z;
                    cell.kind = kind;
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct OpenSpan {
    y: i32,
    h: u16,
    area: u8,     // NavArea (0..=4)
    sloped: bool,
    con: [u8; 4], // 0=-X, 1=+X, 2=-Y, 3=+Y; SPAN_NOT_CONNECTED if none
    poly_id: u32, // local polygon index in tile, or INVALID_POLY
}

#[derive(Copy, Clone, Debug, Default)]
struct OpenCell {
    index: u32,
    count: u16,
}

struct CompactHeightfield {
    w: usize,
    h: usize,
    cells: Vec<OpenCell>,
    spans: Vec<OpenSpan>,
}

impl CompactHeightfield {
    fn build(
        hf: &Heightfield,
        water: &[WaterCell],
        walkable_height: i32,
        walkable_climb: i32,
        sloped_climb: i32,
        shallow_vox: i32,
    ) -> Self {
        let w = hf.w;
        let h = hf.h;
        let ch = hf.ch;
        let mut cells = vec![OpenCell::default(); w * h];
        let mut spans: Vec<OpenSpan> = Vec::with_capacity(w * h + w * h / 8);

        for cidx in 0..(w * h) {
            let col = &hf.cols[cidx];
            let wcell = water[cidx];
            let has_water = wcell.kind != 0 && wcell.z.is_finite();
            let w_vox = if has_water { (wcell.z / ch).round() as i32 } else { i32::MIN / 2 };

            let start = spans.len() as u32;
            let mut water_emitted = false;

            if col.is_empty() {
                if has_water {
                    let area = if wcell.kind == 1 {
                        NavArea::Ocean as u8
                    } else {
                        NavArea::WaterDeep as u8
                    };
                    spans.push(OpenSpan {
                        y: w_vox,
                        h: MAX_OPEN_HEIGHT,
                        area,
                        sloped: false,
                        con: [SPAN_NOT_CONNECTED; 4],
                        poly_id: INVALID_POLY,
                    });
                }
            } else {
                for si in 0..col.len() {
                    let s = col[si];
                    let bot = s.smax;
                    let top = if si + 1 < col.len() {
                        col[si + 1].smin
                    } else {
                        i32::MAX / 2
                    };
                    let gap = top - bot;
                    let raw_area = s.area_flags & AREA_MASK;
                    let is_sloped = (s.area_flags & SPAN_FLAG_SLOPED) != 0;

                    if has_water && !water_emitted && w_vox > bot && w_vox < top {
                        let depth_vox = w_vox - bot;
                        if depth_vox <= shallow_vox {
                            // Shallow wading water on walkable ground
                            if raw_area != 0 && gap >= walkable_height {
                                spans.push(OpenSpan {
                                    y: bot,
                                    h: gap.min(MAX_OPEN_HEIGHT as i32) as u16,
                                    area: NavArea::WaterShallow as u8,
                                    sloped: is_sloped,
                                    con: [SPAN_NOT_CONNECTED; 4],
                                    poly_id: INVALID_POLY,
                                });
                            }
                            water_emitted = true;
                            continue;
                        } else {
                            // Deep swimmable water surface (float at w_vox if overhead clearance >= 344 cm)
                            let water_gap = top - w_vox;
                            if water_gap >= walkable_height {
                                let area = if wcell.kind == 1 {
                                    NavArea::Ocean as u8
                                } else {
                                    NavArea::WaterDeep as u8
                                };
                                spans.push(OpenSpan {
                                    y: w_vox,
                                    h: water_gap.min(MAX_OPEN_HEIGHT as i32) as u16,
                                    area,
                                    sloped: false,
                                    con: [SPAN_NOT_CONNECTED; 4],
                                    poly_id: INVALID_POLY,
                                });
                            }
                            water_emitted = true;
                            // Deep submerged seabed below water is not walkable for land/swim routing
                            continue;
                        }
                    }

                    // Normal dry land span (above water or no water in this open gap)
                    if raw_area != 0 && gap >= walkable_height {
                        // Ignore submerged ground deeper than water surface
                        if has_water && bot < w_vox - shallow_vox {
                            continue;
                        }
                        let area = if has_water && bot <= w_vox {
                            NavArea::WaterShallow as u8
                        } else {
                            NavArea::Land as u8
                        };
                        spans.push(OpenSpan {
                            y: bot,
                            h: gap.min(MAX_OPEN_HEIGHT as i32) as u16,
                            area,
                            sloped: is_sloped,
                            con: [SPAN_NOT_CONNECTED; 4],
                            poly_id: INVALID_POLY,
                        });
                    }
                }
            }

            let count = (spans.len() as u32 - start).min(u16::MAX as u32) as u16;
            cells[cidx] = OpenCell { index: start, count };
        }

        let mut chf = Self { w, h, cells, spans };
        chf.link_neighbors(walkable_height, walkable_climb, sloped_climb);
        chf
    }

    fn link_neighbors(&mut self, walkable_height: i32, walkable_climb: i32, sloped_climb: i32) {
        let w = self.w;
        let h = self.h;
        let dirs: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

        for iy in 0..h {
            for ix in 0..w {
                let c = self.cells[iy * w + ix];
                for i in 0..c.count as usize {
                    let si = c.index as usize + i;
                    let s = self.spans[si];
                    if s.area == 0 {
                        continue;
                    }
                    let bot = s.y;
                    let top = s.y + s.h as i32;

                    for (dir, &(dx, dy)) in dirs.iter().enumerate() {
                        let nx = ix as i32 + dx;
                        let ny = iy as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            continue;
                        }
                        let nc = self.cells[ny as usize * w + nx as usize];
                        let mut best_k = SPAN_NOT_CONNECTED;
                        let mut best_dz = i32::MAX;
                        for k in 0..(nc.count as usize).min(254) {
                            let nsi = nc.index as usize + k;
                            let ns = self.spans[nsi];
                            if ns.area == 0 {
                                continue;
                            }
                            let nbot = ns.y;
                            let ntop = ns.y + ns.h as i32;
                            let min_top = top.min(ntop);
                            let max_bot = bot.max(nbot);
                            if min_top - max_bot < walkable_height {
                                continue;
                            }
                            let dz = (nbot - bot).abs();
                            let climb_lim = if s.sloped || ns.sloped {
                                sloped_climb
                            } else {
                                walkable_climb
                            };
                            if dz <= climb_lim && dz < best_dz {
                                best_dz = dz;
                                best_k = k as u8;
                            }
                        }
                        self.spans[si].con[dir] = best_k;
                    }
                }
            }
        }
    }

    /// Exact 2-pass Chamfer distance erosion by `agent_radius_cm` away from blocked/unwalkable boundaries.
    /// Does NOT erode away from navigable water transitions (water is not a wall).
    fn erode_walkable_area(&mut self, agent_radius_cm: f32, cs: f32) {
        let w = self.w;
        let h = self.h;
        let n = self.spans.len();
        if n == 0 {
            return;
        }
        // Scaled by 10: orthogonal step = 10 (= cs), diagonal step = 14 (~sqrt(2)*cs)
        let threshold = ((agent_radius_cm / cs) * 10.0).round() as u16;
        if threshold == 0 {
            return;
        }

        let mut dist = vec![u16::MAX / 2; n];

        // Mark boundary spans (any 4-neighbor missing or unwalkable) as distance 0
        for iy in 0..h {
            for ix in 0..w {
                let c = self.cells[iy * w + ix];
                for i in 0..c.count as usize {
                    let si = c.index as usize + i;
                    let s = self.spans[si];
                    if s.area == 0 {
                        dist[si] = 0;
                        continue;
                    }
                    let mut boundary = false;
                    for dir in 0..4 {
                        if s.con[dir] == SPAN_NOT_CONNECTED {
                            boundary = true;
                            break;
                        }
                    }
                    if boundary {
                        dist[si] = 0;
                    }
                }
            }
        }

        let step_span = |cells: &[OpenCell], spans: &[OpenSpan], ix: usize, iy: usize, si: usize, dir: usize| -> Option<(usize, usize, usize)> {
            let k = spans[si].con[dir];
            if k == SPAN_NOT_CONNECTED {
                return None;
            }
            let (nx, ny) = match dir {
                0 => (ix.checked_sub(1)?, iy),
                1 => (ix + 1, iy),
                2 => (ix, iy.checked_sub(1)?),
                _ => (ix, iy + 1),
            };
            if nx >= w || ny >= h {
                return None;
            }
            let nc = cells[ny * w + nx];
            Some((nx, ny, nc.index as usize + k as usize))
        };

        // Pass 1: top-left to bottom-right (-X, -Y, and diagonals (-X,-Y), (+X,-Y))
        for iy in 0..h {
            for ix in 0..w {
                let c = self.cells[iy * w + ix];
                for i in 0..c.count as usize {
                    let si = c.index as usize + i;
                    let mut d = dist[si];
                    if let Some((nx, ny, nsi)) = step_span(&self.cells, &self.spans, ix, iy, si, 0) {
                        d = d.min(dist[nsi].saturating_add(10));
                        if let Some((_, _, dsi)) = step_span(&self.cells, &self.spans, nx, ny, nsi, 2) {
                            d = d.min(dist[dsi].saturating_add(14));
                        }
                    }
                    if let Some((nx, ny, nsi)) = step_span(&self.cells, &self.spans, ix, iy, si, 2) {
                        d = d.min(dist[nsi].saturating_add(10));
                        if let Some((_, _, dsi)) = step_span(&self.cells, &self.spans, nx, ny, nsi, 1) {
                            d = d.min(dist[dsi].saturating_add(14));
                        }
                    }
                    dist[si] = d;
                }
            }
        }

        // Pass 2: bottom-right to top-left (+X, +Y, and diagonals (+X,+Y), (-X,+Y))
        for iy in (0..h).rev() {
            for ix in (0..w).rev() {
                let c = self.cells[iy * w + ix];
                for i in 0..c.count as usize {
                    let si = c.index as usize + i;
                    let mut d = dist[si];
                    if let Some((nx, ny, nsi)) = step_span(&self.cells, &self.spans, ix, iy, si, 1) {
                        d = d.min(dist[nsi].saturating_add(10));
                        if let Some((_, _, dsi)) = step_span(&self.cells, &self.spans, nx, ny, nsi, 3) {
                            d = d.min(dist[dsi].saturating_add(14));
                        }
                    }
                    if let Some((nx, ny, nsi)) = step_span(&self.cells, &self.spans, ix, iy, si, 3) {
                        d = d.min(dist[nsi].saturating_add(10));
                        if let Some((_, _, dsi)) = step_span(&self.cells, &self.spans, nx, ny, nsi, 0) {
                            d = d.min(dist[dsi].saturating_add(14));
                        }
                    }
                    dist[si] = d;
                }
            }
        }

        // Clear spans closer to obstacles than agent radius
        for si in 0..n {
            if dist[si] < threshold {
                self.spans[si].area = 0;
            }
        }

        // Clean broken neighbor links pointing to eroded spans
        for iy in 0..h {
            for ix in 0..w {
                let c = self.cells[iy * w + ix];
                for i in 0..c.count as usize {
                    let si = c.index as usize + i;
                    if self.spans[si].area == 0 {
                        self.spans[si].con = [SPAN_NOT_CONNECTED; 4];
                        continue;
                    }
                    for dir in 0..4 {
                        if let Some((_, _, nsi)) = step_span(&self.cells, &self.spans, ix, iy, si, dir) {
                            if self.spans[nsi].area == 0 {
                                self.spans[si].con[dir] = SPAN_NOT_CONNECTED;
                            }
                        } else {
                            self.spans[si].con[dir] = SPAN_NOT_CONNECTED;
                        }
                    }
                }
            }
        }
    }
}

/// Border edge cell entry kept per tile for exact cross-tile portal stitching.
#[derive(Copy, Clone, Debug)]
struct BorderSpan {
    y: i32,
    h: u16,
    sloped: bool,
    local_poly: u32,
}

struct BuiltTile {
    tx: u32,
    ty: u32,
    polys: Vec<NavPoly>,
    local_portals: Vec<(u32, NavPortal)>, // (src_local_poly, portal with local target_poly)
    // Border cells along the 4 edges of the 128x128 interior for cross-tile stitching
    edge_west: Vec<Vec<BorderSpan>>,  // len = tile_cells (indexed by ly)
    edge_east: Vec<Vec<BorderSpan>>,  // len = tile_cells (indexed by ly)
    edge_north: Vec<Vec<BorderSpan>>, // len = tile_cells (indexed by lx)
    edge_south: Vec<Vec<BorderSpan>>, // len = tile_cells (indexed by lx)
}

/// Builds a single tile's polygons and intra-tile portals from its compact heightfield.
fn build_tile_polygons(
    tx: u32,
    ty: u32,
    chf: &mut CompactHeightfield,
    tile_bmin_x: f32,
    tile_bmin_y: f32,
    cs: f32,
    ch: f32,
    tile_cells: usize,
    border: usize,
) -> BuiltTile {
    let w = chf.w;
    let mut polys: Vec<NavPoly> = Vec::new();
    // Planar bilinear fit tolerance (in voxels) so smooth ramps merge into large quads
    // while ridges, valleys, and steps split cleanly to preserve 3D elevation fidelity.
    let planar_tol_vox = ((48.0 / ch).ceil() as i32).max(3);

    // Greedy maximal-rectangle decomposition over the interior [border .. border + tile_cells)
    for ly in 0..tile_cells {
        let iy = border + ly;
        for lx in 0..tile_cells {
            let ix = border + lx;
            let cell = chf.cells[iy * w + ix];
            for si_off in 0..cell.count as usize {
                let seed_si = cell.index as usize + si_off;
                let seed = chf.spans[seed_si];
                if seed.area == 0 || seed.poly_id != INVALID_POLY {
                    continue;
                }

                let area = seed.area;
                let poly_id = polys.len() as u32;
                let check_planar = area == NavArea::Land as u8 || area == NavArea::WaterShallow as u8;

                // Track the active row's span indices as we grow right (+X) and then down (+Y)
                let mut row_spans: Vec<usize> = vec![seed_si];
                let mut cur_si = seed_si;
                let mut rx = lx;
                let mut z_lo = seed.y;
                let mut z_hi = seed.y;

                // Grow along +X as far as connected, same area, unassigned, and planar within tolerance
                let max_poly_side = if area == NavArea::Ocean as u8 { 64 } else { 32 };
                while rx + 1 < tile_cells && (rx + 1 - lx) < max_poly_side {
                    let k = chf.spans[cur_si].con[1]; // +X
                    if k == SPAN_NOT_CONNECTED {
                        break;
                    }
                    let ncell = chf.cells[iy * w + (border + rx + 1)];
                    let nsi = ncell.index as usize + k as usize;
                    let ns = chf.spans[nsi];
                    if ns.area != area || ns.poly_id != INVALID_POLY {
                        break;
                    }
                    if check_planar && row_spans.len() >= 2 {
                        let z0 = seed.y as f32;
                        let z1 = ns.y as f32;
                        let n_steps = row_spans.len() as f32;
                        let mut linear_ok = true;
                        for (k_idx, &rsi) in row_spans.iter().enumerate().skip(1) {
                            let z_pred = z0 + (z1 - z0) * (k_idx as f32 / n_steps);
                            if (chf.spans[rsi].y as f32 - z_pred).abs() > planar_tol_vox as f32 {
                                linear_ok = false;
                                break;
                            }
                        }
                        if !linear_ok {
                            break;
                        }
                    }
                    rx += 1;
                    cur_si = nsi;
                    z_lo = z_lo.min(ns.y);
                    z_hi = z_hi.max(ns.y);
                    row_spans.push(nsi);
                }

                let width = row_spans.len();
                let mut rect_rows: Vec<Vec<usize>> = vec![row_spans];
                let mut ry = ly;

                // Grow along +Y while the entire width [lx..=rx] steps cleanly via +Y connections,
                // remains mutually connected horizontally, and stays planar to the 4 corner heights.
                while ry + 1 < tile_cells && (ry + 1 - ly) < max_poly_side {
                    let prev_row = rect_rows.last().unwrap();
                    let mut next_row: Vec<usize> = Vec::with_capacity(width);
                    let mut ok = true;
                    let mut row_lo = z_lo;
                    let mut row_hi = z_hi;

                    for c in 0..width {
                        let psi = prev_row[c];
                        let k = chf.spans[psi].con[3]; // +Y
                        if k == SPAN_NOT_CONNECTED {
                            ok = false;
                            break;
                        }
                        let ncell = chf.cells[(border + ry + 1) * w + (border + lx + c)];
                        let nsi = ncell.index as usize + k as usize;
                        let ns = chf.spans[nsi];
                        if ns.area != area || ns.poly_id != INVALID_POLY {
                            ok = false;
                            break;
                        }
                        // Ensure horizontal continuity inside the new row
                        if c > 0 {
                            let prev_k = chf.spans[next_row[c - 1]].con[1];
                            if prev_k == SPAN_NOT_CONNECTED || (ncell.index as usize + prev_k as usize) != nsi {
                                ok = false;
                                break;
                            }
                        }
                        row_lo = row_lo.min(ns.y);
                        row_hi = row_hi.max(ns.y);
                        next_row.push(nsi);
                    }

                    if ok && check_planar {
                        let z00 = chf.spans[rect_rows[0][0]].y as f32;
                        let z10 = chf.spans[rect_rows[0][width - 1]].y as f32;
                        let z01 = chf.spans[next_row[0]].y as f32;
                        let z11 = chf.spans[next_row[width - 1]].y as f32;
                        let tol = planar_tol_vox as f32;

                        // Check bottom row linearity along X
                        if width >= 3 {
                            let inv_w = 1.0 / (width - 1) as f32;
                            for c in 1..(width - 1) {
                                let z_pred = z01 + (z11 - z01) * (c as f32 * inv_w);
                                if (chf.spans[next_row[c]].y as f32 - z_pred).abs() > tol {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        // Check left, middle, and right columns of existing rows against bilinear plane
                        if ok && rect_rows.len() >= 2 {
                            let h_steps = rect_rows.len() as f32;
                            let mid_c = width / 2;
                            let mid_u = if width > 1 { mid_c as f32 / (width - 1) as f32 } else { 0.0 };
                            let z_top_mid = z00 + (z10 - z00) * mid_u;
                            let z_bot_mid = z01 + (z11 - z01) * mid_u;
                            for r in 1..rect_rows.len() {
                                let v = r as f32 / h_steps;
                                let row_r = &rect_rows[r];
                                let z_l = z00 + (z01 - z00) * v;
                                if (chf.spans[row_r[0]].y as f32 - z_l).abs() > tol {
                                    ok = false;
                                    break;
                                }
                                if width > 1 {
                                    let z_r = z10 + (z11 - z10) * v;
                                    if (chf.spans[row_r[width - 1]].y as f32 - z_r).abs() > tol {
                                        ok = false;
                                        break;
                                    }
                                    if width >= 3 {
                                        let z_m = z_top_mid + (z_bot_mid - z_top_mid) * v;
                                        if (chf.spans[row_r[mid_c]].y as f32 - z_m).abs() > tol {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if !ok {
                        break;
                    }
                    ry += 1;
                    z_lo = row_lo;
                    z_hi = row_hi;
                    rect_rows.push(next_row);
                }

                // Mark all spans in the rectangle with `poly_id`
                for row in &rect_rows {
                    for &si in row {
                        chf.spans[si].poly_id = poly_id;
                    }
                }

                let first_row = &rect_rows[0];
                let last_row = rect_rows.last().unwrap();
                let z00 = chf.spans[first_row[0]].y as f32 * ch;
                let z10 = chf.spans[*first_row.last().unwrap()].y as f32 * ch;
                let z11 = chf.spans[*last_row.last().unwrap()].y as f32 * ch;
                let z01 = chf.spans[last_row[0]].y as f32 * ch;

                polys.push(NavPoly {
                    min_x: tile_bmin_x + lx as f32 * cs,
                    min_y: tile_bmin_y + ly as f32 * cs,
                    max_x: tile_bmin_x + (rx + 1) as f32 * cs,
                    max_y: tile_bmin_y + (ry + 1) as f32 * cs,
                    z_corners: [z00, z10, z11, z01],
                    z_min: z_lo as f32 * ch,
                    z_max: z_hi as f32 * ch,
                    portal_start: 0,
                    portal_count: 0,
                    area,
                    pad: 0,
                });
            }
        }
    }

    // Build exact intra-tile portals by merging contiguous shared cell edges along +X and +Y
    let mut local_portals: Vec<(u32, NavPortal)> = Vec::with_capacity(polys.len() * 4);

    // Vertical seams (between lx and lx + 1, sweeping ly = 0..tile_cells)
    for lx in 0..(tile_cells - 1) {
        let ix = border + lx;
        let seam_x = tile_bmin_x + (lx + 1) as f32 * cs;
        // Track active runs keyed by (poly_a, poly_b) -> (start_ly, end_ly, z_start, z_end)
        let mut active: HashMap<(u32, u32), (usize, usize, f32, f32)> = HashMap::new();

        for ly in 0..tile_cells {
            let iy = border + ly;
            let mut seen_this_y: Vec<(u32, u32, f32)> = Vec::new();
            let c = chf.cells[iy * w + ix];
            let nc = chf.cells[iy * w + (ix + 1)];
            for i in 0..c.count as usize {
                let si = c.index as usize + i;
                let s = chf.spans[si];
                if s.poly_id == INVALID_POLY { continue; }
                let k = s.con[1]; // +X
                if k == SPAN_NOT_CONNECTED { continue; }
                let ns = chf.spans[nc.index as usize + k as usize];
                if ns.poly_id == INVALID_POLY || ns.poly_id == s.poly_id { continue; }
                let z = 0.5 * (s.y + ns.y) as f32 * ch;
                seen_this_y.push((s.poly_id, ns.poly_id, z));
            }

            // Flush any runs that did not continue at this ly
            let mut to_flush: Vec<((u32, u32), (usize, usize, f32, f32))> = Vec::new();
            active.retain(|&(pa, pb), val| {
                if let Some(&(_, _, z)) = seen_this_y.iter().find(|x| x.0 == pa && x.1 == pb) {
                    val.1 = ly;
                    val.3 = z;
                    true
                } else {
                    to_flush.push(((pa, pb), *val));
                    false
                }
            });
            for ((pa, pb), (y0, y1, z0, z1)) in to_flush {
                emit_vertical_portal_pair(&mut local_portals, pa, pb, seam_x, tile_bmin_y + y0 as f32 * cs, tile_bmin_y + (y1 + 1) as f32 * cs, z0, z1);
            }
            for (pa, pb, z) in seen_this_y {
                active.entry((pa, pb)).or_insert((ly, ly, z, z));
            }
        }
        for ((pa, pb), (y0, y1, z0, z1)) in active {
            emit_vertical_portal_pair(&mut local_portals, pa, pb, seam_x, tile_bmin_y + y0 as f32 * cs, tile_bmin_y + (y1 + 1) as f32 * cs, z0, z1);
        }
    }

    // Horizontal seams (between ly and ly + 1, sweeping lx = 0..tile_cells)
    for ly in 0..(tile_cells - 1) {
        let iy = border + ly;
        let seam_y = tile_bmin_y + (ly + 1) as f32 * cs;
        let mut active: HashMap<(u32, u32), (usize, usize, f32, f32)> = HashMap::new();

        for lx in 0..tile_cells {
            let ix = border + lx;
            let mut seen_this_x: Vec<(u32, u32, f32)> = Vec::new();
            let c = chf.cells[iy * w + ix];
            let nc = chf.cells[(iy + 1) * w + ix];
            for i in 0..c.count as usize {
                let si = c.index as usize + i;
                let s = chf.spans[si];
                if s.poly_id == INVALID_POLY { continue; }
                let k = s.con[3]; // +Y
                if k == SPAN_NOT_CONNECTED { continue; }
                let ns = chf.spans[nc.index as usize + k as usize];
                if ns.poly_id == INVALID_POLY || ns.poly_id == s.poly_id { continue; }
                let z = 0.5 * (s.y + ns.y) as f32 * ch;
                seen_this_x.push((s.poly_id, ns.poly_id, z));
            }

            let mut to_flush: Vec<((u32, u32), (usize, usize, f32, f32))> = Vec::new();
            active.retain(|&(pa, pb), val| {
                if let Some(&(_, _, z)) = seen_this_x.iter().find(|x| x.0 == pa && x.1 == pb) {
                    val.1 = lx;
                    val.3 = z;
                    true
                } else {
                    to_flush.push(((pa, pb), *val));
                    false
                }
            });
            for ((pa, pb), (x0, x1, z0, z1)) in to_flush {
                emit_horizontal_portal_pair(&mut local_portals, pa, pb, seam_y, tile_bmin_x + x0 as f32 * cs, tile_bmin_x + (x1 + 1) as f32 * cs, z0, z1);
            }
            for (pa, pb, z) in seen_this_x {
                active.entry((pa, pb)).or_insert((lx, lx, z, z));
            }
        }
        for ((pa, pb), (x0, x1, z0, z1)) in active {
            emit_horizontal_portal_pair(&mut local_portals, pa, pb, seam_y, tile_bmin_x + x0 as f32 * cs, tile_bmin_x + (x1 + 1) as f32 * cs, z0, z1);
        }
    }

    // Collect the 4 interior boundary strips for exact cross-tile portal stitching
    let collect_strip = |is_vertical: bool, fixed: usize| -> Vec<Vec<BorderSpan>> {
        let mut strip = vec![Vec::new(); tile_cells];
        for t in 0..tile_cells {
            let (ix, iy) = if is_vertical {
                (border + fixed, border + t)
            } else {
                (border + t, border + fixed)
            };
            let c = chf.cells[iy * w + ix];
            for i in 0..c.count as usize {
                let s = chf.spans[c.index as usize + i];
                if s.poly_id != INVALID_POLY {
                    strip[t].push(BorderSpan {
                        y: s.y,
                        h: s.h,
                        sloped: s.sloped,
                        local_poly: s.poly_id,
                    });
                }
            }
        }
        strip
    };

    let edge_west = collect_strip(true, 0);
    let edge_east = collect_strip(true, tile_cells - 1);
    let edge_north = collect_strip(false, 0);
    let edge_south = collect_strip(false, tile_cells - 1);

    BuiltTile {
        tx,
        ty,
        polys,
        local_portals,
        edge_west,
        edge_east,
        edge_north,
        edge_south,
    }
}

/// Vertical seam at `x = seam_x` spanning `y in [y0, y1]`, where `pa` is on the West (-X) and `pb` is on the East (+X).
/// In UE/map coordinates (+X East/Right, +Y South/Down):
/// - Looking East (pa -> pb): Left is North (y0), Right is South (y1).
/// - Looking West (pb -> pa): Left is South (y1), Right is North (y0).
#[inline]
fn emit_vertical_portal_pair(
    out: &mut Vec<(u32, NavPortal)>,
    pa: u32,
    pb: u32,
    seam_x: f32,
    y0: f32,
    y1: f32,
    z0: f32,
    z1: f32,
) {
    out.push((
        pa,
        NavPortal { target_poly: pb, ax: seam_x, ay: y0, az: z0, bx: seam_x, by: y1, bz: z1 },
    ));
    out.push((
        pb,
        NavPortal { target_poly: pa, ax: seam_x, ay: y1, az: z1, bx: seam_x, by: y0, bz: z0 },
    ));
}

/// Horizontal seam at `y = seam_y` spanning `x in [x0, x1]`, where `pa` is on the North (-Y) and `pb` is on the South (+Y).
/// In UE/map coordinates (+X East/Right, +Y South/Down):
/// - Looking South (pa -> pb): Left is East (x1), Right is West (x0).
/// - Looking North (pb -> pa): Left is West (x0), Right is East (x1).
#[inline]
fn emit_horizontal_portal_pair(
    out: &mut Vec<(u32, NavPortal)>,
    pa: u32,
    pb: u32,
    seam_y: f32,
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
) {
    out.push((
        pa,
        NavPortal { target_poly: pb, ax: x1, ay: seam_y, az: z1, bx: x0, by: seam_y, bz: z0 },
    ));
    out.push((
        pb,
        NavPortal { target_poly: pa, ax: x0, ay: seam_y, az: z0, bx: x1, by: seam_y, bz: z1 },
    ));
}

pub fn build_navmesh(scene: &CollisionScene, cfg: &NavMeshConfig) -> Result<(NavMesh, NavMeshStats)> {
    build_navmesh_with_progress(scene, cfg, |_, _, _, _| {})
}

pub fn build_navmesh_with_progress(
    scene: &CollisionScene,
    cfg: &NavMeshConfig,
    report: impl Fn(u8, &'static str, usize, usize) + Sync,
) -> Result<(NavMesh, NavMeshStats)> {
    report(1, "Indexing collision geometry", 0, 0);
    let t_start = Instant::now();
    let ls = &scene.manifest.landscape;

    let origin_x = ls.origin_x;
    let origin_y = ls.origin_y;
    let world_size_x = (ls.grid_width.saturating_sub(1)) as f32 * ls.scale_x;
    let world_size_y = (ls.grid_height.saturating_sub(1)) as f32 * ls.scale_y;
    let tile_cells = cfg.tile_cells as usize;
    let border = cfg.border_cells as usize;
    let cs = cfg.cell_size_cm;
    let ch = cfg.cell_height_cm;
    let tile_world = tile_cells as f32 * cs;
    let border_world = border as f32 * cs;

    let tiles_x = (world_size_x / tile_world).ceil() as usize;
    let tiles_y = (world_size_y / tile_world).ceil() as usize;
    let total_tiles = tiles_x * tiles_y;

    let walkable_height = (cfg.agent_height_cm / ch).ceil() as i32;
    let walkable_climb = (cfg.max_step_height_cm / ch).floor().max(1.0) as i32;
    let max_ramp_rise = cs * cfg.max_slope_deg.to_radians().tan();
    let sloped_climb = ((max_ramp_rise.max(cfg.max_step_height_cm) / ch).ceil() as i32) + 1;
    let shallow_vox = (cfg.shallow_water_depth_cm / ch).round().max(1.0) as i32;

    println!(
        "[NavMesh] Grid: {}x{} tiles ({} total) | tile={}m | cs={}cm ch={}cm | border={} cells",
        tiles_x,
        tiles_y,
        total_tiles,
        tile_world * 0.01,
        cs,
        ch,
        border
    );
    println!(
        "[NavMesh] Worst-Dino Agent: max_slope={:.2} deg (Z>={:.4}), radius={:.0}cm, height={:.0}cm ({} vox), step={:.0}cm ({} vox, ramp={} vox)",
        cfg.max_slope_deg,
        cfg.walkable_floor_z,
        cfg.agent_radius_cm,
        cfg.agent_height_cm,
        walkable_height,
        cfg.max_step_height_cm,
        walkable_climb,
        sloped_climb
    );

    // 1. Determine active tiles (any tile with terrain above ocean_height - 100cm, or solid/water instances, dilated by coastal_ocean_margin_cm)
    let mut land_mask = vec![false; total_tiles];
    let gw = ls.grid_width;
    let gh = ls.grid_height;
    let hm = scene.heightmap();
    let ocean_z = ls.ocean_height;

    for gy in (0..gh).step_by(4) {
        let wy = origin_y + gy as f32 * ls.scale_y;
        let ty = ((wy - origin_y) / tile_world).floor() as i32;
        if ty < 0 || ty >= tiles_y as i32 { continue; }
        for gx in (0..gw).step_by(4) {
            let h16 = hm[gy * gw + gx] as f64;
            let wz = (ls.origin_z as f64 + ((h16 - 32768.0) / 128.0) * ls.scale_z as f64) as f32;
            if wz >= ocean_z - 150.0 {
                let wx = origin_x + gx as f32 * ls.scale_x;
                let tx = ((wx - origin_x) / tile_world).floor() as i32;
                if tx >= 0 && tx < tiles_x as i32 {
                    land_mask[ty as usize * tiles_x + tx as usize] = true;
                }
            }
        }
    }

    // 2. Bucket solid and water instances into padded tiles
    let mut solid_buckets: Vec<Vec<u32>> = vec![Vec::new(); total_tiles];
    let mut water_buckets: Vec<Vec<u32>> = vec![Vec::new(); total_tiles];

    let instances = scene.instances();
    for (idx, inst) in instances.iter().enumerate() {
        let (mn, mx) = scene.instance_world_aabb(inst);
        if !mn[0].is_finite() || !mx[0].is_finite() {
            continue;
        }
        let tx0 = (((mn[0] - border_world - origin_x) / tile_world).floor() as i32).clamp(0, tiles_x as i32 - 1);
        let tx1 = (((mx[0] + border_world - origin_x) / tile_world).floor() as i32).clamp(0, tiles_x as i32 - 1);
        let ty0 = (((mn[1] - border_world - origin_y) / tile_world).floor() as i32).clamp(0, tiles_y as i32 - 1);
        let ty1 = (((mx[1] + border_world - origin_y) / tile_world).floor() as i32).clamp(0, tiles_y as i32 - 1);
        let target = if inst.is_water() {
            &mut water_buckets
        } else {
            &mut solid_buckets
        };
        for ty in ty0..=ty1 {
            let row = ty as usize * tiles_x;
            for tx in tx0..=tx1 {
                target[row + tx as usize].push(idx as u32);
                land_mask[row + tx as usize] = true;
            }
        }
    }

    // Dilate active tile mask by coastal ocean margin (e.g. 5 tiles = 320m offshore)
    let margin_tiles = (cfg.coastal_ocean_margin_cm / tile_world).ceil() as i32;
    let mut active_mask = vec![false; total_tiles];
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            if !land_mask[ty * tiles_x + tx] {
                continue;
            }
            let y0 = (ty as i32 - margin_tiles).max(0) as usize;
            let y1 = (ty as i32 + margin_tiles).min(tiles_y as i32 - 1) as usize;
            let x0 = (tx as i32 - margin_tiles).max(0) as usize;
            let x1 = (tx as i32 + margin_tiles).min(tiles_x as i32 - 1) as usize;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let dx = nx as i32 - tx as i32;
                    let dy = ny as i32 - ty as i32;
                    if dx * dx + dy * dy <= margin_tiles * margin_tiles {
                        active_mask[ny * tiles_x + nx] = true;
                    }
                }
            }
        }
    }

    let active_coords: Vec<(u32, u32)> = (0..tiles_y)
        .flat_map(|ty| (0..tiles_x).map(move |tx| (tx as u32, ty as u32)))
        .filter(|&(tx, ty)| active_mask[ty as usize * tiles_x + tx as usize])
        .collect();

    println!(
        "[NavMesh] Spatial index ready in {:.1}s: {} / {} active tiles (island + {:.0}m coastal margin).",
        t_start.elapsed().as_secs_f64(),
        active_coords.len(),
        total_tiles,
        cfg.coastal_ocean_margin_cm * 0.01
    );

    // 3. Build all active tiles in parallel
    let done_counter = AtomicUsize::new(0);
    let total_active = active_coords.len();
    report(2, "Building navigation tiles", 0, total_active);
    let built_tiles: Vec<BuiltTile> = active_coords
        .par_iter()
        .map(|&(tx, ty)| {
            let tidx = ty as usize * tiles_x + tx as usize;
            let tile_bmin_x = origin_x + tx as f32 * tile_world;
            let tile_bmin_y = origin_y + ty as f32 * tile_world;
            let pad_bmin_x = tile_bmin_x - border_world;
            let pad_bmin_y = tile_bmin_y - border_world;
            let pad_bmax_x = tile_bmin_x + tile_world + border_world;
            let pad_bmax_y = tile_bmin_y + tile_world + border_world;
            let grid_n = tile_cells + 2 * border;

            let mut hf = Heightfield::new(grid_n, grid_n, pad_bmin_x, pad_bmin_y, cs, ch);

            // 3a. Rasterize landscape triangles overlapping padded tile
            let gx0 = (((pad_bmin_x - ls.origin_x) / ls.scale_x).floor() as i32).clamp(0, gw as i32 - 2) as usize;
            let gx1 = (((pad_bmax_x - ls.origin_x) / ls.scale_x).ceil() as i32).clamp(0, gw as i32 - 2) as usize;
            let gy0 = (((pad_bmin_y - ls.origin_y) / ls.scale_y).floor() as i32).clamp(0, gh as i32 - 2) as usize;
            let gy1 = (((pad_bmax_y - ls.origin_y) / ls.scale_y).ceil() as i32).clamp(0, gh as i32 - 2) as usize;

            for gy in gy0..=gy1 {
                let y0 = ls.origin_y + gy as f32 * ls.scale_y;
                let y1 = y0 + ls.scale_y;
                for gx in gx0..=gx1 {
                    // Respect landscape visibility holes (cave openings)
                    if scene.is_landscape_hole(gx, gy) {
                        continue;
                    }
                    let x0 = ls.origin_x + gx as f32 * ls.scale_x;
                    let x1 = x0 + ls.scale_x;
                    let z00 = scene.landscape_height_at(gx, gy);
                    let z10 = scene.landscape_height_at(gx + 1, gy);
                    let z01 = scene.landscape_height_at(gx, gy + 1);
                    let z11 = scene.landscape_height_at(gx + 1, gy + 1);

                    // Skip quads far below deep ocean unless solid instances overlap this tile
                    let qmax = z00.max(z10).max(z01).max(z11);
                    if qmax < ocean_z - 300.0 && solid_buckets[tidx].is_empty() && water_buckets[tidx].is_empty() {
                        continue;
                    }

                    let p00 = [x0, y0, z00];
                    let p10 = [x1, y0, z10];
                    let p01 = [x0, y1, z01];
                    let p11 = [x1, y1, z11];

                    for (a, b, c) in [(p00, p10, p01), (p10, p11, p01)] {
                        let nz = tri_normal_z(a, b, c);
                        let af = if nz >= cfg.walkable_floor_z {
                            let sloped = if nz < 0.94 { SPAN_FLAG_SLOPED } else { 0 };
                            (NavArea::Land as u8) | sloped
                        } else {
                            0
                        };
                        // Keep landscape as a watertight surface crust (~1.2 m thick) rather than
                        // filling solid down to -inf, so underground tunnels and caves passing
                        // beneath non-hole landscape hills remain open while surface cliffs stay sealed.
                        hf.rasterize_triangle(a, b, c, af, 10, None, walkable_climb);
                    }
                }
            }

            // 3b. Rasterize colliding solid instances with 1D vertical winding solid-fill
            // so closed rocks/boulders/cliffs/walls never contain hollow interior rooms or water.
            let mut solid_buf = SolidVolumeBuffer::new(grid_n, grid_n);
            for &inst_idx in &solid_buckets[tidx] {
                let inst = &instances[inst_idx as usize];
                let mesh = &scene.meshes[inst.mesh_id as usize];
                let neg_det = inst.is_negative_det();
                let min_nz = effective_min_nz(cfg, inst.slope_behavior, inst.slope_angle_deg);

                if mesh.indices.len() >= 4 {
                    solid_buf.begin_instance();
                    for &[i0, i1, i2] in &mesh.indices {
                        let v0 = inst.transform_point(mesh.verts[i0 as usize]);
                        let (v1, v2) = if neg_det {
                            (inst.transform_point(mesh.verts[i2 as usize]), inst.transform_point(mesh.verts[i1 as usize]))
                        } else {
                            (inst.transform_point(mesh.verts[i1 as usize]), inst.transform_point(mesh.verts[i2 as usize]))
                        };
                        let nz = tri_normal_z(v0, v1, v2);
                        let dir = if nz > 0.05 { 1 } else if nz < -0.05 { -1 } else { 0 };
                        let af = if nz >= min_nz {
                            let sloped = if nz < 0.94 { SPAN_FLAG_SLOPED } else { 0 };
                            (NavArea::Land as u8) | sloped
                        } else {
                            0
                        };
                        hf.rasterize_triangle_to_solid_buf(&mut solid_buf, v0, v1, v2, dir, af);
                    }
                    solid_buf.flush_to_heightfield(&mut hf, walkable_climb);
                } else {
                    for &[i0, i1, i2] in &mesh.indices {
                        let v0 = inst.transform_point(mesh.verts[i0 as usize]);
                        let (v1, v2) = if neg_det {
                            (inst.transform_point(mesh.verts[i2 as usize]), inst.transform_point(mesh.verts[i1 as usize]))
                        } else {
                            (inst.transform_point(mesh.verts[i1 as usize]), inst.transform_point(mesh.verts[i2 as usize]))
                        };
                        let nz = tri_normal_z(v0, v1, v2);
                        let af = if nz >= min_nz {
                            let sloped = if nz < 0.94 { SPAN_FLAG_SLOPED } else { 0 };
                            (NavArea::Land as u8) | sloped
                        } else {
                            0
                        };
                        hf.rasterize_triangle(v0, v1, v2, af, 1, None, walkable_climb);
                    }
                }
            }

            // 3c. Recast walkable span filters
            hf.filter_low_hanging_walkable_obstacles(walkable_climb);
            hf.filter_ledge_spans(walkable_height, walkable_climb, sloped_climb);
            hf.filter_walkable_low_height_spans(walkable_height);

            // 3d. Build water surface grid (Ocean only where terrain is near/below sea level, plus inland Lake/Swamp/River meshes)
            let mut water = vec![WaterCell { z: f32::NEG_INFINITY, kind: 0 }; grid_n * grid_n];
            for iy in 0..grid_n {
                let py = pad_bmin_y + (iy as f32 + 0.5) * cs;
                let gy = (((py - ls.origin_y) / ls.scale_y).round() as i32).clamp(0, gh as i32 - 1) as usize;
                for ix in 0..grid_n {
                    let px = pad_bmin_x + (ix as f32 + 0.5) * cs;
                    let gx = (((px - ls.origin_x) / ls.scale_x).round() as i32).clamp(0, gw as i32 - 1) as usize;
                    if scene.landscape_height_at(gx, gy) < ocean_z + 200.0 {
                        water[iy * grid_n + ix] = WaterCell { z: ocean_z, kind: 1 };
                    }
                }
            }
            for &inst_idx in &water_buckets[tidx] {
                let inst = &instances[inst_idx as usize];
                let mesh = &scene.meshes[inst.mesh_id as usize];
                let wk = inst.water_kind;
                if wk == 0 || wk == 5 || wk == 6 || wk == 7 {
                    continue;
                }
                for &[i0, i1, i2] in &mesh.indices {
                    let v0 = inst.transform_point(mesh.verts[i0 as usize]);
                    let v1 = inst.transform_point(mesh.verts[i1 as usize]);
                    let v2 = inst.transform_point(mesh.verts[i2 as usize]);
                    // Exclude near-vertical waterfall geometry from swimmable water surface
                    if tri_normal_z(v0, v1, v2).abs() < cfg.walkable_floor_z {
                        continue;
                    }
                    rasterize_water_triangle(&mut water, grid_n, grid_n, pad_bmin_x, pad_bmin_y, cs, v0, v1, v2, wk);
                }
            }

            // 3e. Compact open heightfield + 88 cm Triceratops radius erosion
            let mut chf = CompactHeightfield::build(&hf, &water, walkable_height, walkable_climb, sloped_climb, shallow_vox);
            chf.erode_walkable_area(cfg.agent_radius_cm, cs);

            // 3f. Build convex polygons + intra-tile portals
            let built = build_tile_polygons(tx, ty, &mut chf, tile_bmin_x, tile_bmin_y, cs, ch, tile_cells, border);

            let done = done_counter.fetch_add(1, Ordering::Relaxed) + 1;
            if done % (total_active / 200).max(1) == 0 || done == total_active {
                report(2, "Building navigation tiles", done, total_active);
            }
            if done % 2500 == 0 || done == total_active {
                println!(
                    "  [NavMesh] Tiles built: {}/{} ({:.1}%) | {:.1}s",
                    done,
                    total_active,
                    100.0 * done as f64 / total_active as f64,
                    t_start.elapsed().as_secs_f64()
                );
            }
            built
        })
        .collect();

    println!(
        "[NavMesh] Tile build finished in {:.1}s. Stitching global portals across tile boundaries...",
        t_start.elapsed().as_secs_f64()
    );

    report(2, "Connecting routes across tiles", 0, 0);
    // 4. Assemble global polygon array & map (tx, ty) -> BuiltTile index + global poly_start
    let mut tile_indices = vec![NavTileIndex { poly_start: 0, poly_count: 0 }; total_tiles];
    let mut tile_lookup: Vec<Option<usize>> = vec![None; total_tiles];
    let mut polys: Vec<NavPoly> = Vec::new();
    let mut tiles_non_empty = 0u32;

    for (bi, bt) in built_tiles.iter().enumerate() {
        let tidx = bt.ty as usize * tiles_x + bt.tx as usize;
        let p_start = polys.len() as u32;
        let p_count = bt.polys.len() as u32;
        tile_indices[tidx] = NavTileIndex { poly_start: p_start, poly_count: p_count };
        if p_count > 0 {
            tiles_non_empty += 1;
            tile_lookup[tidx] = Some(bi);
            polys.extend_from_slice(&bt.polys);
        }
    }

    // 5. Collect per-polygon portal lists (intra-tile + cross-tile seams!)
    let mut poly_portals: Vec<Vec<NavPortal>> = vec![Vec::new(); polys.len()];

    // 5a. Intra-tile portals
    for bt in &built_tiles {
        let tidx = bt.ty as usize * tiles_x + bt.tx as usize;
        let base = tile_indices[tidx].poly_start;
        for &(src_local, mut portal) in &bt.local_portals {
            portal.target_poly += base;
            poly_portals[(base + src_local) as usize].push(portal);
        }
    }

    // 5b. Cross-tile portals (East-West seams & North-South seams!)
    let stitch_seam = |strip_a: &[Vec<BorderSpan>],
                       base_a: u32,
                       strip_b: &[Vec<BorderSpan>],
                       base_b: u32,
                       is_vertical: bool,
                       seam_coord: f32,
                       run_origin: f32,
                       poly_portals: &mut [Vec<NavPortal>]| {
        let mut active: HashMap<(u32, u32), (usize, usize, f32, f32)> = HashMap::new();
        for t in 0..tile_cells {
            let mut pairs_here: Vec<(u32, u32, f32)> = Vec::new();
            for sa in &strip_a[t] {
                let top_a = sa.y + sa.h as i32;
                let mut best_b: Option<&BorderSpan> = None;
                let mut best_dz = i32::MAX;
                for sb in &strip_b[t] {
                    let top_b = sb.y + sb.h as i32;
                    let min_top = top_a.min(top_b);
                    let max_bot = sa.y.max(sb.y);
                    if min_top - max_bot < walkable_height {
                        continue;
                    }
                    let dz = (sb.y - sa.y).abs();
                    let climb_lim = if sa.sloped || sb.sloped {
                        sloped_climb
                    } else {
                        walkable_climb
                    };
                    if dz <= climb_lim && dz < best_dz {
                        best_dz = dz;
                        best_b = Some(sb);
                    }
                }
                if let Some(sb) = best_b {
                    let ga = base_a + sa.local_poly;
                    let gb = base_b + sb.local_poly;
                    let z = 0.5 * (sa.y + sb.y) as f32 * ch;
                    pairs_here.push((ga, gb, z));
                }
            }

            let mut flush_list: Vec<((u32, u32), (usize, usize, f32, f32))> = Vec::new();
            active.retain(|&(ga, gb), val| {
                if let Some(&(_, _, z)) = pairs_here.iter().find(|x| x.0 == ga && x.1 == gb) {
                    val.1 = t;
                    val.3 = z;
                    true
                } else {
                    flush_list.push(((ga, gb), *val));
                    false
                }
            });
            for ((ga, gb), (t0, t1, z0, z1)) in flush_list {
                let mut tmp = Vec::with_capacity(2);
                if is_vertical {
                    emit_vertical_portal_pair(&mut tmp, ga, gb, seam_coord, run_origin + t0 as f32 * cs, run_origin + (t1 + 1) as f32 * cs, z0, z1);
                } else {
                    emit_horizontal_portal_pair(&mut tmp, ga, gb, seam_coord, run_origin + t0 as f32 * cs, run_origin + (t1 + 1) as f32 * cs, z0, z1);
                }
                for (src, p) in tmp {
                    poly_portals[src as usize].push(p);
                }
            }
            for (ga, gb, z) in pairs_here {
                active.entry((ga, gb)).or_insert((t, t, z, z));
            }
        }
        for ((ga, gb), (t0, t1, z0, z1)) in active {
            let mut tmp = Vec::with_capacity(2);
            if is_vertical {
                emit_vertical_portal_pair(&mut tmp, ga, gb, seam_coord, run_origin + t0 as f32 * cs, run_origin + (t1 + 1) as f32 * cs, z0, z1);
            } else {
                emit_horizontal_portal_pair(&mut tmp, ga, gb, seam_coord, run_origin + t0 as f32 * cs, run_origin + (t1 + 1) as f32 * cs, z0, z1);
            }
            for (src, p) in tmp {
                poly_portals[src as usize].push(p);
            }
        }
    };

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let tidx = ty * tiles_x + tx;
            let Some(bi_a) = tile_lookup[tidx] else { continue };
            let base_a = tile_indices[tidx].poly_start;
            let tile_bmin_x = origin_x + tx as f32 * tile_world;
            let tile_bmin_y = origin_y + ty as f32 * tile_world;

            // East neighbor (tx + 1, ty)
            if tx + 1 < tiles_x {
                let nidx = ty * tiles_x + (tx + 1);
                if let Some(bi_b) = tile_lookup[nidx] {
                    let base_b = tile_indices[nidx].poly_start;
                    stitch_seam(
                        &built_tiles[bi_a].edge_east,
                        base_a,
                        &built_tiles[bi_b].edge_west,
                        base_b,
                        true,
                        tile_bmin_x + tile_world,
                        tile_bmin_y,
                        &mut poly_portals,
                    );
                }
            }

            // South neighbor (tx, ty + 1)
            if ty + 1 < tiles_y {
                let nidx = (ty + 1) * tiles_x + tx;
                if let Some(bi_b) = tile_lookup[nidx] {
                    let base_b = tile_indices[nidx].poly_start;
                    stitch_seam(
                        &built_tiles[bi_a].edge_south,
                        base_a,
                        &built_tiles[bi_b].edge_north,
                        base_b,
                        false,
                        tile_bmin_y + tile_world,
                        tile_bmin_x,
                        &mut poly_portals,
                    );
                }
            }
        }
    }

    // 5c. Prune unreachable isolated components (< 10,000 m^2, e.g. cliff-ringed boulder tops, flat
    // rock plateaus, building roofs, and trapped ledges that no non-climbing dinosaur can ever reach).
    let min_component_cm2 = 100_000_000.0f64; // 10,000 m^2 (100 m x 100 m)
    let mut comp_visited = vec![false; polys.len()];
    let mut keep_poly = vec![true; polys.len()];
    let mut bfs_queue: Vec<usize> = Vec::new();
    let mut pruned_polys = 0usize;
    let mut pruned_components = 0usize;
    let mut kept_comp_areas_m2: Vec<(f64, usize)> = Vec::new();
    let mut largest_pruned_m2: Vec<(f64, usize)> = Vec::new();

    for start_pi in 0..polys.len() {
        if comp_visited[start_pi] {
            continue;
        }
        bfs_queue.clear();
        bfs_queue.push(start_pi);
        comp_visited[start_pi] = true;
        let mut head = 0usize;
        let mut comp_area = 0.0f64;
        while head < bfs_queue.len() {
            let u = bfs_queue[head];
            head += 1;
            comp_area += polys[u].area_cm2();
            for p in &poly_portals[u] {
                let v = p.target_poly as usize;
                if v < polys.len() && !comp_visited[v] {
                    comp_visited[v] = true;
                    bfs_queue.push(v);
                }
            }
        }
        if comp_area < min_component_cm2 {
            pruned_components += 1;
            pruned_polys += bfs_queue.len();
            if comp_area >= 2_500_000.0 {
                largest_pruned_m2.push((comp_area * 1e-4, bfs_queue.len()));
            }
            for &u in &bfs_queue {
                keep_poly[u] = false;
            }
        } else {
            kept_comp_areas_m2.push((comp_area * 1e-4, bfs_queue.len()));
        }
    }

    kept_comp_areas_m2.sort_by(|a, b| b.0.total_cmp(&a.0));
    largest_pruned_m2.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "[NavMesh] Connected components kept (>=10,000 m^2): {} | top areas (m^2): {:?}",
        kept_comp_areas_m2.len(),
        kept_comp_areas_m2.iter().take(10).map(|(a, n)| format!("{a:.0}m^2({n})")).collect::<Vec<_>>()
    );
    if !largest_pruned_m2.is_empty() {
        println!(
            "[NavMesh] Largest pruned unreachable islands (250..10,000 m^2): {:?}",
            largest_pruned_m2.iter().take(10).map(|(a, n)| format!("{a:.0}m^2({n})")).collect::<Vec<_>>()
        );
    }

    if pruned_polys > 0 {
        println!(
            "[NavMesh] Pruned {} isolated unreachable components ({} boulder-top/ledge/roof polys < 10,000 m^2).",
            pruned_components, pruned_polys
        );
        let mut old_to_new = vec![INVALID_POLY; polys.len()];
        let mut new_polys: Vec<NavPoly> = Vec::with_capacity(polys.len() - pruned_polys);
        let mut new_poly_portals: Vec<Vec<NavPortal>> = Vec::with_capacity(polys.len() - pruned_polys);
        let mut new_tiles_non_empty = 0u32;

        for tidx in 0..total_tiles {
            let old_start = tile_indices[tidx].poly_start as usize;
            let old_count = tile_indices[tidx].poly_count as usize;
            let new_start = new_polys.len() as u32;
            for old_pi in old_start..(old_start + old_count) {
                if keep_poly[old_pi] {
                    let new_pi = new_polys.len() as u32;
                    old_to_new[old_pi] = new_pi;
                    new_polys.push(polys[old_pi]);
                    new_poly_portals.push(std::mem::take(&mut poly_portals[old_pi]));
                }
            }
            let new_count = new_polys.len() as u32 - new_start;
            tile_indices[tidx] = NavTileIndex { poly_start: new_start, poly_count: new_count };
            if new_count > 0 {
                new_tiles_non_empty += 1;
            }
        }

        for plist in &mut new_poly_portals {
            plist.retain_mut(|prt| {
                let mapped = old_to_new[prt.target_poly as usize];
                if mapped != INVALID_POLY {
                    prt.target_poly = mapped;
                    true
                } else {
                    false
                }
            });
        }

        polys = new_polys;
        poly_portals = new_poly_portals;
        tiles_non_empty = new_tiles_non_empty;
    }

    // Flatten portals into contiguous Vec<NavPortal>
    let total_portals: usize = poly_portals.iter().map(|v| v.len()).sum();
    let mut portals: Vec<NavPortal> = Vec::with_capacity(total_portals);
    for (pi, plist) in poly_portals.into_iter().enumerate() {
        polys[pi].portal_start = portals.len() as u32;
        polys[pi].portal_count = plist.len().min(u16::MAX as usize) as u16;
        portals.extend_from_slice(&plist[..polys[pi].portal_count as usize]);
    }

    // 6. Build overview raster (overview_size x overview_size) directly from final surviving polygons
    // so zoomed-out texture and zoomed-in vector NavMesh match 1:1 with zero pruned artifacts.
    let ov_w = cfg.overview_size as usize;
    let ov_h = cfg.overview_size as usize;
    let mut overview_area = vec![0u8; ov_w * ov_h];
    let inv_wx = ov_w as f32 / world_size_x;
    let inv_wy = ov_h as f32 / world_size_y;
    for p in &polys {
        let a = p.area;
        if a == 0 { continue; }
        let x0 = (((p.min_x - origin_x) * inv_wx).floor() as i32).clamp(0, ov_w as i32 - 1) as usize;
        let x1 = ((((p.max_x - origin_x) * inv_wx).ceil() as i32) - 1).clamp(x0 as i32, ov_w as i32 - 1) as usize;
        let y0 = (((p.min_y - origin_y) * inv_wy).floor() as i32).clamp(0, ov_h as i32 - 1) as usize;
        let y1 = ((((p.max_y - origin_y) * inv_wy).ceil() as i32) - 1).clamp(y0 as i32, ov_h as i32 - 1) as usize;
        for oy in y0..=y1 {
            let row = oy * ov_w;
            for ox in x0..=x1 {
                let dst = &mut overview_area[row + ox];
                if *dst == 0 || a == NavArea::Land as u8 || (a == NavArea::WaterShallow as u8 && *dst != NavArea::Land as u8) {
                    *dst = a;
                }
            }
        }
    }

    // Compute exact walkable surface areas (km^2)
    let mut area_cm2 = [0.0f64; 5];
    for p in &polys {
        let a = (p.area as usize).min(4);
        area_cm2[a] += p.area_cm2();
    }
    let cm2_to_km2 = 1.0 / 1.0e10;

    let header = NavMeshHeader {
        magic: NAVMESH_MAGIC,
        version: NAVMESH_VERSION,
        origin_x,
        origin_y,
        world_size_x,
        world_size_y,
        ocean_height: ocean_z,
        cell_size_cm: cs,
        cell_height_cm: ch,
        tile_world_size_cm: tile_world,
        tiles_x: tiles_x as u32,
        tiles_y: tiles_y as u32,
        max_slope_deg: cfg.max_slope_deg,
        walkable_floor_z: cfg.walkable_floor_z,
        agent_radius_cm: cfg.agent_radius_cm,
        agent_height_cm: cfg.agent_height_cm,
        max_step_height_cm: cfg.max_step_height_cm,
        poly_count: polys.len() as u32,
        portal_count: portals.len() as u32,
        overview_w: ov_w as u32,
        overview_h: ov_h as u32,
        reserved: 0,
    };

    let stats = NavMeshStats {
        tiles_total: total_tiles as u32,
        tiles_non_empty,
        poly_count: polys.len() as u32,
        portal_count: portals.len() as u32,
        land_area_km2: area_cm2[1] * cm2_to_km2,
        shallow_water_area_km2: area_cm2[2] * cm2_to_km2,
        deep_water_area_km2: area_cm2[3] * cm2_to_km2,
        ocean_area_km2: area_cm2[4] * cm2_to_km2,
        build_seconds: t_start.elapsed().as_secs_f64(),
        config: cfg.clone(),
    };

    let navmesh = NavMesh {
        header,
        tiles: tile_indices,
        polys,
        portals,
        overview_area,
    };

    Ok((navmesh, stats))
}

#[inline]
fn tri_normal_z(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let nx = e1[1] * e2[2] - e1[2] * e2[1];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    let nz = e1[0] * e2[1] - e1[1] * e2[0];
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-8 { nz / len } else { 0.0 }
}

#[inline]
fn effective_min_nz(cfg: &NavMeshConfig, behavior: u8, angle_deg: f32) -> f32 {
    match behavior {
        1 => cfg.max_slope_deg.max(angle_deg.clamp(0.0, 89.9)).to_radians().cos(),
        2 => cfg.max_slope_deg.min(angle_deg.clamp(0.0, 89.9)).to_radians().cos(),
        3 => 2.0, // WalkableSlope_Unwalkable
        _ => cfg.walkable_floor_z,
    }
}

/// Synthetic tile builder used by unit tests to verify slope, step height, clearance, radius erosion,
/// and water routing behavior independently of the Gateway map data.
#[cfg(test)]
pub fn build_synthetic_navmesh(
    triangles: &[([f32; 3], [f32; 3], [f32; 3], u8, f32)],
    water_tris: &[([f32; 3], [f32; 3], [f32; 3], u8)],
    world_size_cm: f32,
    ocean_z: f32,
    cfg: &NavMeshConfig,
) -> NavMesh {
    build_synthetic_navmesh_with_solids(triangles, &[], water_tris, world_size_cm, ocean_z, cfg)
}

#[cfg(test)]
pub fn build_synthetic_navmesh_with_solids(
    terrain_tris: &[([f32; 3], [f32; 3], [f32; 3], u8, f32)],
    solid_objects: &[Vec<([f32; 3], [f32; 3], [f32; 3], u8, f32)>],
    water_tris: &[([f32; 3], [f32; 3], [f32; 3], u8)],
    world_size_cm: f32,
    ocean_z: f32,
    cfg: &NavMeshConfig,
) -> NavMesh {
    let tile_cells = cfg.tile_cells as usize;
    let border = cfg.border_cells as usize;
    let cs = cfg.cell_size_cm;
    let ch = cfg.cell_height_cm;
    let grid_n = tile_cells + 2 * border;
    let border_w = border as f32 * cs;
    let walkable_height = (cfg.agent_height_cm / ch).ceil() as i32;
    let walkable_climb = (cfg.max_step_height_cm / ch).floor().max(1.0) as i32;
    let max_ramp_rise = cs * cfg.max_slope_deg.to_radians().tan();
    let sloped_climb = ((max_ramp_rise.max(cfg.max_step_height_cm) / ch).ceil() as i32) + 1;
    let shallow_vox = (cfg.shallow_water_depth_cm / ch).round().max(1.0) as i32;

    let mut hf = Heightfield::new(grid_n, grid_n, -border_w, -border_w, cs, ch);
    for &(v0, v1, v2, sb, sang) in terrain_tris {
        let nz = tri_normal_z(v0, v1, v2);
        let min_nz = effective_min_nz(cfg, sb, sang);
        let af = if nz >= min_nz {
            let sloped = if nz < 0.94 { SPAN_FLAG_SLOPED } else { 0 };
            (NavArea::Land as u8) | sloped
        } else {
            0
        };
        hf.rasterize_triangle(v0, v1, v2, af, 4, None, walkable_climb);
    }
    let mut solid_buf = SolidVolumeBuffer::new(grid_n, grid_n);
    for obj in solid_objects {
        solid_buf.begin_instance();
        for &(v0, v1, v2, sb, sang) in obj {
            let nz = tri_normal_z(v0, v1, v2);
            let dir = if nz > 0.05 { 1 } else if nz < -0.05 { -1 } else { 0 };
            let min_nz = effective_min_nz(cfg, sb, sang);
            let af = if nz >= min_nz {
                let sloped = if nz < 0.94 { SPAN_FLAG_SLOPED } else { 0 };
                (NavArea::Land as u8) | sloped
            } else {
                0
            };
            hf.rasterize_triangle_to_solid_buf(&mut solid_buf, v0, v1, v2, dir, af);
        }
        solid_buf.flush_to_heightfield(&mut hf, walkable_climb);
    }
    hf.filter_low_hanging_walkable_obstacles(walkable_climb);
    hf.filter_ledge_spans(walkable_height, walkable_climb, sloped_climb);
    hf.filter_walkable_low_height_spans(walkable_height);

    let mut water = vec![WaterCell { z: ocean_z, kind: if ocean_z > -1e8 { 1 } else { 0 } }; grid_n * grid_n];
    for &(v0, v1, v2, wk) in water_tris {
        rasterize_water_triangle(&mut water, grid_n, grid_n, -border_w, -border_w, cs, v0, v1, v2, wk);
    }

    let mut chf = CompactHeightfield::build(&hf, &water, walkable_height, walkable_climb, sloped_climb, shallow_vox);
    chf.erode_walkable_area(cfg.agent_radius_cm, cs);
    let bt = build_tile_polygons(0, 0, &mut chf, 0.0, 0.0, cs, ch, tile_cells, border);

    let mut polys = bt.polys;
    let mut poly_portals: Vec<Vec<NavPortal>> = vec![Vec::new(); polys.len()];
    for (src, p) in bt.local_portals {
        poly_portals[src as usize].push(p);
    }
    let mut portals = Vec::new();
    for (pi, plist) in poly_portals.into_iter().enumerate() {
        polys[pi].portal_start = portals.len() as u32;
        polys[pi].portal_count = plist.len() as u16;
        portals.extend(plist);
    }

    let header = NavMeshHeader {
        magic: NAVMESH_MAGIC,
        version: NAVMESH_VERSION,
        origin_x: 0.0,
        origin_y: 0.0,
        world_size_x: world_size_cm,
        world_size_y: world_size_cm,
        ocean_height: ocean_z,
        cell_size_cm: cs,
        cell_height_cm: ch,
        tile_world_size_cm: tile_cells as f32 * cs,
        tiles_x: 1,
        tiles_y: 1,
        max_slope_deg: cfg.max_slope_deg,
        walkable_floor_z: cfg.walkable_floor_z,
        agent_radius_cm: cfg.agent_radius_cm,
        agent_height_cm: cfg.agent_height_cm,
        max_step_height_cm: cfg.max_step_height_cm,
        poly_count: polys.len() as u32,
        portal_count: portals.len() as u32,
        overview_w: 16,
        overview_h: 16,
        reserved: 0,
    };

    NavMesh {
        header,
        tiles: vec![NavTileIndex { poly_start: 0, poly_count: polys.len() as u32 }],
        polys,
        portals,
        overview_area: vec![0u8; 16 * 16],
    }
}
