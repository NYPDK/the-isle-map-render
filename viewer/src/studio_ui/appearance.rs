use super::{ACCENT, ERROR, LightingPreset, MUTED, RenderConfig, RenderStyleMode, Ui, combo, hint};
use clap::ValueEnum;
use egui::{Align, Layout, RichText, Slider, vec2};

pub(super) fn controls(ui: &mut Ui, cfg: &mut RenderConfig) {
    let saved = cfg
        .styles
        .selected
        .as_ref()
        .and_then(|name| cfg.styles.entries.iter().find(|(n, _)| n == name));
    let label = match saved {
        Some((name, look)) if *look == cfg.look => name.clone(),
        Some((name, _)) => format!("{name} · edited"),
        None if cfg.look.grade != cfg.look.style.grade() => {
            format!("{} · edited", cfg.look.style.label())
        }
        None => cfg.look.style.label().to_owned(),
    };
    combo(ui, "Style", label, |ui| {
        if !cfg.styles.entries.is_empty() {
            ui.label(RichText::new("Saved styles").small().color(ACCENT));
            for (name, look) in &cfg.styles.entries {
                if ui
                    .selectable_label(cfg.styles.selected.as_ref() == Some(name), name)
                    .clicked()
                {
                    cfg.look = *look;
                    cfg.edit_light = false;
                    cfg.styles.selected = Some(name.clone());
                    cfg.styles.message = None;
                }
            }
            ui.separator();
        }
        for &style in RenderStyleMode::value_variants() {
            let selected = cfg.styles.selected.is_none() && cfg.look.style == style;
            if ui.selectable_label(selected, style.label()).clicked() {
                cfg.styles.selected = None;
                cfg.styles.message = None;
                if style == RenderStyleMode::Unlit {
                    cfg.look.light = LightingPreset::Reference.light();
                    cfg.edit_light = false;
                }
                cfg.look.style = style;
                cfg.look.grade = style.grade();
            }
        }
    });
    let lit = cfg.look.style != RenderStyleMode::Unlit;
    if lit {
        let base = cfg.look.light.base;
        let label = if cfg.look.light != base.light() {
            format!("Custom · {}", base.label())
        } else {
            base.label().into()
        };
        combo(ui, "Lighting", label, |ui| {
            for &preset in LightingPreset::value_variants() {
                if ui
                    .selectable_label(cfg.look.light == preset.light(), preset.label())
                    .clicked()
                {
                    cfg.look.light = preset.light();
                    cfg.edit_light = false;
                }
            }
            ui.separator();
            if ui.selectable_label(cfg.edit_light, "Custom").clicked() {
                cfg.edit_light = true;
            }
        });
    }
    if cfg.look.style.mode() == 0 && cfg.use_rt {
        quality(ui, cfg);
    }
    ui.horizontal(|ui| {
        ui.add_enabled(
            crate::discovery::is_render_scene(&cfg.scene_dir) && cfg.renderer_bin.is_file(),
            egui::Checkbox::new(&mut cfg.live_preview, "Live preview"),
        )
        .on_hover_text("Preview the center of the map while you adjust the style.");
        if lit {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.toggle_value(&mut cfg.edit_light, "Edit lighting");
            });
        }
    });
    if lit && cfg.edit_light {
        lighting(ui, &mut cfg.look.light);
    }
    egui::CollapsingHeader::new("Edit style & save")
        .id_salt("style_controls")
        .show(ui, |ui| style_editor(ui, cfg));
}

fn slider(
    ui: &mut Ui,
    name: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
    decimals: usize,
) {
    ui.horizontal(|ui| {
        ui.add_sized([82., 24.], egui::Label::new(name));
        ui.spacing_mut().slider_width = (ui.available_width() - 80.).max(52.);
        ui.add(
            Slider::new(value, range)
                .suffix(suffix)
                .fixed_decimals(decimals),
        );
    });
}

fn percent(ui: &mut Ui, name: &str, value: &mut f32, max: f32) {
    let original = *value * 100.;
    let mut display = original;
    slider(ui, name, &mut display, 0.0..=max, "%", 0);
    if display != original {
        *value = display / 100.;
    }
}

fn lighting(ui: &mut Ui, light: &mut crate::appearance::Light) {
    let directions = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"];
    let direction = directions[(light.azimuth / 45.).round() as usize % 8];
    slider(ui, "Light height", &mut light.elevation, 4.0..=90., "°", 0);
    slider(
        ui,
        "Light from",
        &mut light.azimuth,
        0.0..=360.,
        &format!("° {direction}"),
        0,
    );
    slider(ui, "Intensity", &mut light.power, 0.0..=3., "×", 2);
    slider(ui, "Brightness", &mut light.exposure, 0.06..=5., "×", 2);
    slider(ui, "Saturation", &mut light.saturation, 0.0..=2.5, "×", 2);
    slider(ui, "Softness", &mut light.softness, 0.1..=8., "°", 2);
    percent(ui, "Cloud cover", &mut light.clouds, 95.);
    percent(ui, "Mist", &mut light.mist, 60.);
    if ui
        .small_button(format!("Reset to {}", light.base.label()))
        .clicked()
    {
        *light = light.base.light();
    }
}

fn style_editor(ui: &mut Ui, cfg: &mut RenderConfig) {
    let grade = &mut cfg.look.grade;
    slider(ui, "Contrast", &mut grade.contrast, 0.4..=2., "×", 2);
    slider(ui, "Warmth", &mut grade.warmth, -1.0..=1., "", 2);
    percent(ui, "Palette mix", &mut grade.blend, 100.);
    ui.horizontal(|ui| {
        for (i, label) in ["Shadows", "Midtones", "Highlights"].iter().enumerate() {
            ui.vertical(|ui| {
                ui.label(RichText::new(*label).small().color(MUTED));
                ui.spacing_mut().interact_size = vec2(68., 23.);
                if ui.color_edit_button_srgb(&mut grade.palette[i]).changed() && grade.blend == 0. {
                    grade.blend = 1.;
                }
            });
        }
    });
    ui.horizontal(|ui| {
        let mut poster = grade.steps > 0;
        if ui.checkbox(&mut poster, "Posterize").changed() {
            grade.steps = if poster { 7 } else { 0 };
        }
        if poster {
            ui.spacing_mut().slider_width = (ui.available_width() - 60.).max(52.);
            ui.add(Slider::new(&mut grade.steps, 2..=16).suffix(" levels"));
        }
    });
    if ui.small_button("Reset colors").clicked() {
        *grade = cfg.look.style.grade();
    }
    ui.separator();
    hint(ui, "Save these colors and lighting together.");
    let library = &mut cfg.styles;
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 68.).max(70.);
        if ui
            .add(
                egui::TextEdit::singleline(&mut library.draft)
                    .hint_text("Style name")
                    .char_limit(40)
                    .desired_width(width),
            )
            .changed()
        {
            library.message = None;
        }
        if ui
            .add_enabled(!library.draft.trim().is_empty(), egui::Button::new("Save"))
            .clicked()
        {
            library.message = Some(library.save(cfg.look).map_err(|err| format!("{err:#}")));
        }
    });
    match &library.message {
        Some(Ok(text)) => {
            ui.colored_label(ACCENT, text);
        }
        Some(Err(text)) => {
            ui.colored_label(ERROR, text);
        }
        None => {}
    }
}

pub(super) fn quality(ui: &mut Ui, cfg: &mut RenderConfig) {
    const OPTIONS: [(&str, u32, u32); 3] = [("Fast", 4, 8), ("Balanced", 6, 12), ("Fine", 8, 16)];
    let current = (cfg.sun_samples, cfg.gi_samples);
    let name = OPTIONS
        .iter()
        .find(|(_, sun, sky)| (*sun, *sky) == current)
        .map_or("Custom", |opt| opt.0);
    combo(ui, "Quality", name, |ui| {
        for (label, sun, sky) in OPTIONS {
            if ui.selectable_label(current == (sun, sky), label).clicked() {
                (cfg.sun_samples, cfg.gi_samples) = (sun, sky);
            }
        }
    });
    if name == "Fast" {
        hint(
            ui,
            "Fewer rays at full resolution. Shadows may look grainier.",
        );
    }
}
