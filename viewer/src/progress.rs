//! Progress for long Studio tasks. Counts belong to the current stage only.
use crate::{
    live_spectacle::format_duration_mmss,
    studio_ui::{ACCENT, MUTED},
};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(crate) struct JobProgress {
    start: Option<Instant>,
    end: Option<Instant>,
    success: bool,
    action: &'static str,
    step: u8,
    pub stage: String,
    count: (u64, u64),
}

impl JobProgress {
    pub fn begin(&mut self, action: &'static str, stage: &str) {
        *self = Self {
            start: Some(Instant::now()),
            stage: stage.into(),
            action,
            step: 1,
            ..Default::default()
        };
    }

    pub fn update(&mut self, step: u8, stage: &str, done: u64, total: u64) {
        if self.end.is_some() || step < self.step {
            return;
        }
        // Parallel workers can report in a different order than they finished.
        if self.stage == stage && self.count.1 == total && self.count.0 > done {
            return;
        }
        self.step = step;
        self.stage = stage.into();
        self.count = (done, total);
    }

    pub fn finish(&mut self, success: bool) {
        self.end = Some(Instant::now());
        self.success = success;
    }

    pub fn running(&self) -> bool {
        self.start.is_some() && self.end.is_none()
    }

    pub fn show(&self, ui: &mut egui::Ui) {
        let Some(start) = self.start else { return };
        let running = self.end.is_none();
        if running {
            steps(ui, self.action, self.step);
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.strong(&self.stage);
            });
        }
        meter(
            ui,
            self.count,
            running,
            self.success,
            self.end
                .unwrap_or_else(Instant::now)
                .saturating_duration_since(start)
                .as_secs_f32(),
            None,
        );
    }
}

// Keep the whole workflow in view when the individual stage counter restarts.
pub(crate) fn steps(ui: &mut egui::Ui, action: &str, step: u8) {
    let width = (ui.available_width() - 8.) / 3.;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.;
        let labels = if action == "Extract all" {
            ["Scene", "Grass", "Collision"]
        } else {
            ["Prepare", action, "Finish"]
        };
        for (index, label) in labels.into_iter().enumerate() {
            let number = index as u8 + 1;
            let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 21.), egui::Sense::hover());
            let active = number == step;
            let tint = if number <= step { ACCENT } else { MUTED };
            ui.painter().rect_filled(
                rect,
                4.,
                tint.gamma_multiply(if active { 0.18 } else { 0.06 }),
            );
            let complete = number < step;
            let text = if complete {
                label.to_owned()
            } else {
                format!("{number}  {label}")
            };
            let bounds = ui.painter().text(
                rect.center() + egui::vec2(if complete { 7. } else { 0. }, 0.),
                egui::Align2::CENTER_CENTER,
                text,
                egui::FontId::proportional(13.),
                tint,
            );
            if complete {
                let p = bounds.left_center() - egui::vec2(15., 0.);
                ui.painter().add(egui::Shape::line(
                    vec![p, p + egui::vec2(3., 3.), p + egui::vec2(9., -4.)],
                    egui::Stroke::new(1.6, tint),
                ));
            }
        }
    });
}

pub(crate) fn meter(
    ui: &mut egui::Ui,
    (done, total): (u64, u64),
    running: bool,
    success: bool,
    elapsed: f32,
    detail: Option<String>,
) {
    let elapsed = format_duration_mmss(elapsed);
    let mut text = format!("{elapsed} elapsed");
    if running && total == 0 {
        let (r, _) =
            ui.allocate_exact_size(egui::vec2(ui.available_width(), 5.), egui::Sense::hover());
        ui.painter().rect_filled(r, 3., ACCENT.gamma_multiply(0.12));
        let x = ui.input(|i| (i.time * 2.8).sin() as f32 * 0.5 + 0.5);
        let pos = r.min + egui::vec2(x * r.width() * 0.72, 0.);
        ui.painter().rect_filled(
            egui::Rect::from_min_size(pos, egui::vec2(r.width() * 0.28, r.height())),
            3.,
            ACCENT,
        );
        ui.ctx().request_repaint_after(Duration::from_millis(50));
    } else if success || total != 0 {
        let portion = if success {
            1.
        } else {
            (done as f32 / total.max(1) as f32).min(0.99)
        };
        ui.add(
            egui::ProgressBar::new(portion)
                .desired_height(5.)
                .fill(if success || running { ACCENT } else { MUTED }),
        );
        if success {
            text = format!("100%   ·   {text}");
        } else if done < total {
            text = format!(
                "{done} / {total}   ·   {}%   ·   {text}",
                (portion * 100.) as u32
            );
        } else {
            text = format!("{total} / {total}   ·   {text}");
        }
    }
    if let Some(info) = detail {
        text.push_str("   ·   ");
        text.push_str(&info);
    }
    ui.small(text);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn late_progress_cannot_rewind_or_restart_a_finished_job() {
        let mut job = JobProgress::default();
        job.begin("Build", "Loading");
        job.update(2, "Processing", 9, 12);
        job.update(2, "Processing", 7, 12);
        assert_eq!(job.count, (9, 12));
        job.update(3, "Saving", 0, 0);
        assert_eq!(job.count, (0, 0));
        job.update(2, "Processing", 10, 12);
        assert_eq!(job.stage, "Saving");
        job.finish(false);
        job.update(2, "Processing", 12, 12);
        assert_eq!(job.stage, "Saving");
        job.begin("Build", "Next");
        assert!(job.end.is_none());
    }
}
