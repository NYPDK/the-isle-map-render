use super::*;

pub(super) fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(2.);
    ui.label(RichText::new(text).size(22.).strong().color(TEXT));
    ui.add_space(1.);
}

pub(super) fn section(ui: &mut Ui, title: &str) {
    ui.add_space(7.);
    ui.label(RichText::new(title).size(14.).strong().color(ACCENT));
}

pub(super) fn hint(ui: &mut Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).small().color(MUTED));
}

pub(super) fn primary(ui: &mut Ui, title: &str, enabled: bool, stop: bool) -> bool {
    ui.add_enabled_ui(enabled, |ui| {
        let button = Button::new(RichText::new(title).size(16.).strong().color(INK))
            .fill(if stop { ERROR } else { ACCENT })
            .corner_radius(8.);
        ui.add_sized([ui.available_width(), 40.], button).clicked()
    })
    .inner
}

pub(super) fn choices<T: Copy + PartialEq>(
    ui: &mut Ui,
    current: &mut T,
    options: &[(T, &str)],
) -> bool {
    let before = *current;
    let spacing = 4.;
    let width = (ui.available_width() + spacing) / options.len() as f32 - spacing;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = spacing;
        for &(value, name) in options {
            let active = *current == value;
            let text = RichText::new(name).color(if active { ACCENT } else { TEXT });
            if ui
                .add_sized(
                    [width, 33.],
                    Button::new(text)
                        .selected(active)
                        .corner_radius(6.)
                        .truncate(),
                )
                .clicked()
            {
                *current = value;
            }
        }
    });
    before != *current
}

pub(super) fn combo(
    ui: &mut Ui,
    label: &str,
    selected: impl Into<egui::WidgetText>,
    options: impl FnOnce(&mut Ui),
) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            vec2(78., 28.),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_width(78.);
                ui.add(egui::Label::new(RichText::new(label).color(MUTED)).truncate());
            },
        );
        egui::ComboBox::from_id_salt(label)
            .height(340.)
            .width(ui.available_width())
            .truncate()
            .selected_text(selected)
            .show_ui(ui, options);
    });
}

pub(super) fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

// Show missing inputs as actions. Output directories can be created by the job.
fn path_label(target: &BrowseTarget, path: &Path) -> String {
    use BrowseTarget::*;
    let prompt = match target {
        RenderSceneDir | NavSceneDir | ExtractorInputDir
            if !crate::discovery::is_render_scene(path) =>
        {
            "Choose scene"
        }
        NavCollisionDir | CollisionInput if !crate::discovery::is_collision_scene(path) => {
            "Choose collision data"
        }
        ExtractorConfig if !path.is_file() => "Choose setup file",
        RendererBin if !path.is_file() => "Choose renderer",
        NavSourceBin if !path.is_file() => "Choose mesh",
        _ if path.as_os_str().is_empty() => "Choose",
        _ => return file_name(path),
    };
    prompt.to_owned()
}

pub(super) fn path_row(
    ui: &mut Ui,
    label: &str,
    path: &Path,
    browser: &mut FileBrowserModal,
    target: BrowseTarget,
    mode: BrowseMode,
) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            vec2(78., 32.),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_width(78.);
                ui.add(egui::Label::new(RichText::new(label).color(MUTED)).truncate());
            },
        );
        let name = path_label(&target, path);
        let response = ui
            .add_sized(
                [ui.available_width(), 32.],
                Button::new("").sense(egui::Sense::click()),
            )
            .on_hover_text(path.display().to_string())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), &name)
        });
        let rect = response.rect.shrink2(vec2(10., 0.));
        let icon = rect.left_center();
        let painter = ui.painter();
        painter.rect_stroke(
            egui::Rect::from_min_size(icon + vec2(0., -4.), vec2(15., 10.)),
            2.,
            Stroke::new(1.3, ACCENT),
            egui::StrokeKind::Middle,
        );
        painter.add(egui::Shape::line(
            vec![
                icon + vec2(0., -3.),
                icon + vec2(0., -7.),
                icon + vec2(6., -7.),
                icon + vec2(9., -4.),
            ],
            Stroke::new(1.3, ACCENT),
        ));
        let text = painter.layout(name, egui::FontId::proportional(14.), TEXT, f32::INFINITY);
        let clip = rect.shrink2(vec2(23., 0.));
        painter.with_clip_rect(clip).galley(
            clip.left_center() - vec2(0., text.size().y * 0.5),
            text,
            TEXT,
        );
        painter.text(
            rect.right_center(),
            egui::Align2::RIGHT_CENTER,
            "…",
            egui::FontId::proportional(16.),
            MUTED,
        );
        if response.clicked() {
            browser.open_for(target, mode, label, path);
        }
    });
}

pub(super) fn draw_mark(ui: &mut Ui) {
    let (r, _) = ui.allocate_exact_size(vec2(31., 32.), egui::Sense::hover());
    let p = ui.painter();
    for i in 0..3 {
        let y = 8. + 7. * i as f32;
        let point = |x, y| r.min + vec2(x, y);
        let mut line = vec![point(1., y), point(15.5, y + 7.), point(30., y)];
        if i == 0 {
            line.extend([point(15.5, 1.), point(1., y)]);
        }
        p.add(egui::Shape::line(line, Stroke::new(2., ACCENT)));
    }
}
pub(super) fn bounds_field(ui: &mut Ui, bounds: &mut String, view: [f32; 4]) {
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(bounds)
                .desired_width(ui.available_width() - 114.)
                .hint_text("Whole map")
                .clip_text(true),
        );
        if ui.button("Use map view").clicked() {
            *bounds = format!(
                "{:.0},{:.0},{:.0},{:.0}",
                view[0], view[1], view[2], view[3]
            );
        }
    });
}

pub(super) fn job_status(
    ui: &mut Ui,
    status: &str,
    logs: &VecDeque<String>,
    progress: &crate::progress::JobProgress,
) {
    if !logs.is_empty() || status != "Idle" {
        ui.add_space(4.);
        if !progress.running() {
            ui.label(status);
            progress.show(ui);
        }
        ui.collapsing("Show log", |ui| {
            egui::ScrollArea::vertical()
                .max_height(160.)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in logs {
                        ui.label(RichText::new(line).monospace().size(12.));
                    }
                });
        });
    }
}

pub(super) fn destination(ui: &mut Ui, path: &Path) {
    let summary = if path.is_file() {
        "Choose a folder to save to.".into()
    } else {
        format!("Save to   ·   {}", file_name(path))
    };
    ui.add(egui::Label::new(RichText::new(summary).small().color(MUTED)).truncate())
        .on_hover_text(path.display().to_string());
}
