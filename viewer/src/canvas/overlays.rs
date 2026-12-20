use crate::Camera;
use crate::map_source::MapSource;
use crate::studio_ui::TOP_BAR_HEIGHT;

pub(crate) fn draw_coord_grid(
    painter: &egui::Painter,
    source: &MapSource,
    cam: &Camera,
    win_w: f64,
    win_h: f64,
    ppp: f64,
    left_inset: f32,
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

    let stroke = egui::Stroke::new(
        1.0,
        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 42),
    );
    let txt_col = egui::Color32::from_rgba_unmultiplied(220, 238, 255, 175);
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
        if lx >= left_inset + 6.0 {
            painter.text(
                egui::pos2(lx + 3.0, TOP_BAR_HEIGHT + 6.0),
                egui::Align2::LEFT_TOP,
                format!("{xm:+.0}m"),
                egui::FontId::monospace(10.0),
                txt_col,
            );
        }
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
        if ly >= TOP_BAR_HEIGHT + 16.0 {
            painter.text(
                egui::pos2(left_inset + 8.0, ly + 2.0),
                egui::Align2::LEFT_TOP,
                format!("{ym:+.0}m"),
                egui::FontId::monospace(10.0),
                txt_col,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_ruler(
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
        format!("{:.3} km  ({:.0} deg)", dist_m * 0.001, bearing)
    } else {
        format!("{:.1} m  ({:.0} deg)", dist_m, bearing)
    };
    let galley = painter.layout_no_wrap(
        label,
        egui::FontId::proportional(13.0),
        egui::Color32::from_rgb(255, 245, 200),
    );
    let bg = egui::Rect::from_center_size(mid, galley.size() + egui::vec2(12.0, 6.0));
    painter.rect_filled(
        bg,
        5.0,
        egui::Color32::from_rgba_unmultiplied(12, 18, 28, 220),
    );
    painter.galley(bg.min + egui::vec2(6.0, 3.0), galley, egui::Color32::WHITE);
}
