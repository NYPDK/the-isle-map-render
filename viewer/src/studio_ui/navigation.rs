use super::*;

pub(super) fn draw_navigation(
    ui: &mut Ui,
    detected: &[PathBuf],
    cfg: &mut NavStudioConfig,
    runner: &NavStudioRunner,
    view: [f32; 4],
    browser: &mut FileBrowserModal,
) {
    heading(ui, "Navigation mesh");
    ui.add_enabled_ui(!runner.busy, |ui| {
        choices(
            ui,
            &mut cfg.export_mode,
            &[(false, "Build"), (true, "Export")],
        );
        if !cfg.export_mode {
            hint(
                ui,
                "Build a walkable layer for route planning. Studio will load it when finished.",
            );
            section(ui, "Files");
            path_row(
                ui,
                "Scene",
                &mut cfg.scene_dir,
                browser,
                BrowseTarget::NavSceneDir,
                BrowseMode::Directory,
            );
            path_row(
                ui,
                "Collision",
                &mut cfg.collision_dir,
                browser,
                BrowseTarget::NavCollisionDir,
                BrowseMode::Directory,
            );
            path_row(
                ui,
                "Save to",
                &mut cfg.build_out_dir,
                browser,
                BrowseTarget::NavBuildOutDir,
                BrowseMode::Directory,
            );
            ui.collapsing("Advanced settings", |ui| {
                ui.add(
                    egui::Slider::new(&mut cfg.cell_size_cm, 25.0..=150.0)
                        .suffix(" cm")
                        .text("Cell size"),
                );
                ui.checkbox(&mut cfg.export_obj_on_build, "Also save an OBJ file");
            });
        } else {
            hint(ui, "Save a navigation mesh for use in another app.");
            section(ui, "Files");
            if detected.len() > 1 {
                combo(
                    ui,
                    "Saved",
                    file_name(
                        cfg.export_source_bin
                            .parent()
                            .unwrap_or(&cfg.export_source_bin),
                    ),
                    |ui| {
                        for p in detected {
                            ui.selectable_value(
                                &mut cfg.export_source_bin,
                                p.clone(),
                                file_name(p.parent().unwrap_or(p)),
                            );
                        }
                    },
                );
            }
            path_row(
                ui,
                "Mesh",
                &mut cfg.export_source_bin,
                browser,
                BrowseTarget::NavSourceBin,
                BrowseMode::File,
            );
            combo(ui, "Format", cfg.export_format.label(), |ui| {
                for fmt in [
                    NavExportFormat::Glb,
                    NavExportFormat::Obj,
                    NavExportFormat::Geojson,
                    NavExportFormat::Json,
                ] {
                    if ui
                        .selectable_value(&mut cfg.export_format, fmt, fmt.label())
                        .changed()
                    {
                        cfg.export_out_file.set_extension(fmt.ext());
                    }
                }
            });
            path_row(
                ui,
                "Save as",
                &mut cfg.export_out_file,
                browser,
                BrowseTarget::NavExportOutFile,
                BrowseMode::Any,
            );
            ui.collapsing("Advanced settings", |ui| {
                combo(ui, "Axes", cfg.export_coords.label(), |ui| {
                    for c in [
                        NavCoordChoice::GltfMeters,
                        NavCoordChoice::UeMeters,
                        NavCoordChoice::UeCm,
                    ] {
                        ui.selectable_value(&mut cfg.export_coords, c, c.label());
                    }
                });
                ui.checkbox(&mut cfg.exclude_ocean, "Exclude ocean");
                ui.checkbox(&mut cfg.include_portals, "Include portals");
                hint(ui, "Export area");
                bounds_field(ui, &mut cfg.bounds, view);
            });
        }
    });
    job_status(ui, &runner.status, &runner.logs, &runner.progress);
}

pub(super) fn footer(
    ui: &mut Ui,
    cfg: &NavStudioConfig,
    busy: bool,
    actions: &mut StudioUiActions,
) {
    ui.separator();
    ui.add_enabled_ui(!busy, |ui| {
        if cfg.export_mode {
            let ready = cfg.export_source_bin.is_file() && !cfg.export_out_file.is_dir();
            hint(
                ui,
                if !ready {
                    "Choose a mesh and an export filename."
                } else if cfg.export_out_file.is_file() {
                    "Exporting replaces the existing file."
                } else {
                    "Save a copy in the selected format."
                },
            );
            actions.start_navmesh_export = primary(ui, "Export navigation mesh", ready, false);
        } else if !crate::discovery::is_render_scene(&cfg.scene_dir)
            || !crate::discovery::is_collision_scene(&cfg.collision_dir)
        {
            hint(ui, "Choose both folders above or extract them.");
            if primary(ui, "Go to Extract", true, false) {
                actions.extract_task = Some(ExtractorCommand::Extract);
            }
        } else {
            destination(ui, &cfg.build_out_dir);
            actions.start_navmesh_build = primary(
                ui,
                "Build navigation mesh",
                !cfg.build_out_dir.is_file(),
                false,
            );
        }
    });
}
