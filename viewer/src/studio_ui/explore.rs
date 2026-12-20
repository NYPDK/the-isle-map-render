use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Pan,
    Measure,
    Route,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_map(
    ui: &mut Ui,
    source: &MapSource,
    maps: &[PathBuf],
    nav: &mut NavOverlayState,
    grid: &mut bool,
    ruler: &mut bool,
    a: &mut Option<(f64, f64)>,
    b: &mut Option<(f64, f64)>,
    actions: &mut StudioUiActions,
) {
    heading(ui, "Explore");
    let current = source.single_file.as_ref().unwrap_or(&source.root);
    egui::ComboBox::from_id_salt("maps")
        .width(ui.available_width())
        .truncate()
        .selected_text(if source.is_live_blueprint {
            "Choose a map"
        } else {
            &source.map_name
        })
        .show_ui(ui, |ui| {
            if ui.button("Open map…").clicked() {
                actions.open_map = true;
                ui.close_menu();
            }
            for map in maps {
                let label = if map.is_file() {
                    format!(
                        "{} / {}",
                        file_name(map.parent().unwrap_or(map)),
                        file_name(map)
                    )
                } else {
                    file_name(map)
                };
                if ui
                    .selectable_label(current == map, label)
                    .on_hover_text(map.display().to_string())
                    .clicked()
                {
                    actions.load_map_path = Some(map.clone());
                    ui.close_menu();
                }
            }
            if ui.button("Rescan folders").clicked() {
                actions.refresh_discovery = true;
                ui.close_menu();
            }
        });
    if !source.is_live_blueprint {
        let details = format!(
            "{} × {} px   ·   {}",
            source.total_width,
            source.total_height,
            source.format.to_ascii_uppercase()
        );
        ui.label(RichText::new(details).small().color(MUTED))
            .on_hover_text(current.display().to_string());
    }
    section(ui, "Map tools");
    let mut tool = if *ruler || a.is_some() {
        Tool::Measure
    } else if nav.show_route_panel {
        Tool::Route
    } else {
        Tool::Pan
    };
    if choices(
        ui,
        &mut tool,
        &[
            (Tool::Pan, "Pan"),
            (Tool::Measure, "Measure"),
            (Tool::Route, "Route"),
        ],
    ) {
        *ruler = tool == Tool::Measure;
        *a = None;
        *b = None;
        nav.show_route_panel = tool == Tool::Route;
        nav.pick_slot =
            (nav.show_route_panel && nav.start_world.is_none()).then_some(RoutePickSlot::Start);
    }
    if nav.show_route_panel {
        if nav.navmesh.is_some() {
            nav.draw_route_section(ui);
        } else if !nav.loading && ui.link("Set up navigation").clicked() {
            actions.workspace = Some(StudioTab::NavMeshStudio);
        }
    } else if *ruler {
        hint(
            ui,
            if a.is_none() {
                "Click the starting point."
            } else {
                "Click the end point."
            },
        );
    } else if b.is_some() {
        hint(ui, "Choose Pan or press Esc to clear the line.");
    } else {
        hint(ui, "Drag to pan   ·   Scroll to zoom");
    }

    section(ui, "Jump to a landmark");
    for pair in GATEWAY_LANDMARKS.chunks(2) {
        ui.horizontal(|ui| {
            let w = (ui.available_width() - ui.spacing().item_spacing.x) / 2.;
            for lm in pair {
                if ui.add_sized([w, 32.], Button::new(lm.name)).clicked() {
                    actions.fly_landmark = Some(lm);
                }
            }
        });
    }
    section(ui, "Layers");
    ui.checkbox(grid, "Coordinate grid")
        .on_hover_text("Toggle grid (G)");
    nav.draw_navmesh_section(ui);
}
