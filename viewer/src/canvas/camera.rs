use crate::map_source::{Landmark, MapSource};

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    /// Center of viewport in leaf-level map pixels [0..total_width] x [0..total_height]
    pub cx: f64,
    pub cy: f64,
    /// Screen physical pixels per leaf map pixel (1.0 == native 1:1)
    pub zoom: f64,
    /// Smooth kinetic pan velocity (map px/sec)
    pub vel_x: f64,
    pub vel_y: f64,
    /// Optional smooth fly-to target (cx, cy, zoom)
    pub fly_target: Option<(f64, f64, f64)>,
}

impl Camera {
    pub fn fit_full(total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> Self {
        let zw = (win_w.max(1) as f64 * 0.92) / total_w.max(1) as f64;
        let zh = (win_h.max(1) as f64 * 0.90) / total_h.max(1) as f64;
        Self {
            cx: total_w as f64 * 0.5,
            cy: total_h as f64 * 0.5,
            zoom: zw.min(zh).max(1e-5),
            vel_x: 0.0,
            vel_y: 0.0,
            fly_target: None,
        }
    }

    pub(crate) fn fit_workspace(
        source: &MapSource,
        width: u32,
        height: u32,
        left: f32,
        top: f32,
        scale: f64,
    ) -> Self {
        let left = (left as f64 * scale).min(width.saturating_sub(1) as f64);
        let top = top as f64 * scale;
        let mut cam = Self::fit_full(
            source.total_width,
            source.total_height,
            width.saturating_sub(left as u32),
            height.saturating_sub(top as u32),
        );
        cam.cx -= left * 0.5 / cam.zoom;
        cam.cy -= top * 0.5 / cam.zoom;
        cam
    }

    pub fn min_zoom(&self, total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> f64 {
        let zw = (win_w.max(1) as f64 * 0.60) / total_w.max(1) as f64;
        let zh = (win_h.max(1) as f64 * 0.60) / total_h.max(1) as f64;
        zw.min(zh).max(1e-5)
    }

    pub fn screen_to_map(&self, sx: f64, sy: f64, win_w: f64, win_h: f64) -> (f64, f64) {
        let mx = self.cx + (sx - win_w * 0.5) / self.zoom;
        let my = self.cy + (sy - win_h * 0.5) / self.zoom;
        (mx, my)
    }

    pub fn map_to_screen(&self, mx: f64, my: f64, win_w: f64, win_h: f64) -> (f64, f64) {
        let sx = (mx - self.cx) * self.zoom + win_w * 0.5;
        let sy = (my - self.cy) * self.zoom + win_h * 0.5;
        (sx, sy)
    }

    pub fn clamp(&mut self, total_w: u32, total_h: u32, win_w: u32, win_h: u32) {
        let min_z = self.min_zoom(total_w, total_h, win_w, win_h);
        self.zoom = self.zoom.clamp(min_z, 4.0);
        let pad_x = total_w as f64 * 0.18;
        let pad_y = total_h as f64 * 0.18;
        self.cx = self.cx.clamp(-pad_x, total_w as f64 + pad_x);
        self.cy = self.cy.clamp(-pad_y, total_h as f64 + pad_y);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn zoom_at_cursor(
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

    pub fn fly_to_landmark(&mut self, lm: &Landmark, source: &MapSource, win_w: u32, win_h: u32) {
        let target_cx = lm.u * source.total_width as f64;
        let target_cy = lm.v * source.total_height as f64;
        let map_px_span = (lm.view_meters * 100.0) / source.cm_per_pixel.max(0.01) as f64;
        let win_min = (win_w.min(win_h).max(1)) as f64 * 0.90;
        let target_zoom = (win_min / map_px_span.max(1.0)).clamp(
            self.min_zoom(source.total_width, source.total_height, win_w, win_h),
            3.0,
        );
        self.vel_x = 0.0;
        self.vel_y = 0.0;
        self.fly_target = Some((target_cx, target_cy, target_zoom));
    }

    pub fn fly_to_tile_region(
        &mut self,
        tx0: u32,
        ty0: u32,
        tx1: u32,
        ty1: u32,
        grid: u32,
        source: &MapSource,
        win_w: u32,
        win_h: u32,
    ) {
        let g = grid.max(1) as f64;
        let u_mid = ((tx0 as f64 + tx1 as f64 + 1.0) * 0.5) / g;
        let v_mid = ((ty0 as f64 + ty1 as f64 + 1.0) * 0.5) / g;
        let span_u = ((tx1.saturating_sub(tx0) + 1) as f64 / g).max(1.0 / g);
        let span_v = ((ty1.saturating_sub(ty0) + 1) as f64 / g).max(1.0 / g);
        let map_w = (span_u * source.total_width as f64 * 2.1).max(source.tile_size as f64);
        let map_h = (span_v * source.total_height as f64 * 2.1).max(source.tile_size as f64);
        let zw = (win_w as f64 * 0.72) / map_w;
        let zh = (win_h as f64 * 0.72) / map_h;
        let target_zoom = zw.min(zh).clamp(
            self.min_zoom(source.total_width, source.total_height, win_w, win_h),
            2.5,
        );
        self.vel_x = 0.0;
        self.vel_y = 0.0;
        self.fly_target = Some((
            u_mid * source.total_width as f64,
            v_mid * source.total_height as f64,
            target_zoom,
        ));
    }

    /// Advances smooth fly-to and kinetic inertia. Returns true if camera moved.
    pub fn update(&mut self, dt: f64, total_w: u32, total_h: u32, win_w: u32, win_h: u32) -> bool {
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
