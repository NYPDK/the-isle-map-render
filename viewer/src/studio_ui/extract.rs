use super::*;

pub(super) fn draw_extract(
    ui: &mut Ui,
    tools: &DiscoveredTools,
    cfg: &mut ExtractorUiConfig,
    runner: &ExtractorRunner,
    view: [f32; 4],
    browser: &mut FileBrowserModal,
) {
    use ExtractorCommand::*;
    heading(ui, "Game files");
    ui.add_enabled_ui(!runner.running, |ui| {
        let mut task = cfg.command;
        let mut export = task != Extract;
        if choices(ui, &mut export, &[(false, "Extract"), (true, "Export")]) {
            task = if export { ExportOpen } else { Extract };
        }
        if export {
            combo(
                ui,
                "Source type",
                if task == ExportOpen {
                    "Scene"
                } else {
                    "Collision"
                },
                |ui| {
                    ui.selectable_value(&mut task, ExportOpen, "Scene");
                    ui.selectable_value(&mut task, ExportCollisionOpen, "Collision");
                },
            );
        }
        cfg.select_task(task, &tools.repo_root);
        hint(
            ui,
            match cfg.command {
                Extract => {
                    "One run prepares the scene, grass and collision data for rendering and routes."
                }
                ExportOpen => "Convert a scene into meshes, textures and instance data.",
                ExportCollisionOpen => "Convert collision geometry into a 3D file.",
            },
        );
        ui.add_space(6.);
        if cfg.command.needs_game_config() {
            path_row(
                ui,
                "Game setup",
                &mut cfg.config_path,
                browser,
                BrowseTarget::ExtractorConfig,
                BrowseMode::File,
            );
            if !cfg.has_game_setup(tools) {
                hint(
                    ui,
                    "Select keys_and_mappings.json from your game setup folder.",
                );
            }
        } else {
            path_row(
                ui,
                "Source",
                &mut cfg.input_dir,
                browser,
                if cfg.command == ExportCollisionOpen {
                    BrowseTarget::CollisionInput
                } else {
                    BrowseTarget::ExtractorInputDir
                },
                BrowseMode::Directory,
            );
            combo(ui, "Model", cfg.mesh_format.to_uppercase(), |ui| {
                ui.selectable_value(&mut cfg.mesh_format, "glb".into(), "GLB");
                ui.selectable_value(&mut cfg.mesh_format, "obj".into(), "OBJ");
            });
        }
        path_row(
            ui,
            "Save to",
            &mut cfg.out_dir,
            browser,
            match cfg.command {
                Extract => BrowseTarget::ExtractorOutDir,
                ExportOpen => BrowseTarget::OpenSceneOutDir,
                ExportCollisionOpen => BrowseTarget::OpenCollisionOutDir,
            },
            BrowseMode::Directory,
        );
        if cfg.command == Extract {
            let collision = crate::tools_runner::collision_folder(&cfg.out_dir);
            ui.add(
                egui::Label::new(
                    RichText::new(format!("Collision folder   ·   {}", file_name(&collision)))
                        .small()
                        .color(MUTED),
                )
                .truncate(),
            )
            .on_hover_text(collision.display().to_string());
            if crate::discovery::is_render_scene(&cfg.out_dir)
                || crate::discovery::is_collision_scene(&collision)
            {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    "Extracting again replaces data in these folders.",
                );
            }
        }
        if tools.extractor_bin.is_none() && tools.extractor_csproj.is_none() {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                "Extractor missing. Check the Studio installation.",
            );
        }
        ui.add_space(4.);
        ui.collapsing("Advanced settings", |ui| {
            if tools.extractor_bin.is_none() {
                path_row(
                    ui,
                    ".NET",
                    &mut cfg.dotnet_path,
                    browser,
                    BrowseTarget::DotnetExe,
                    BrowseMode::File,
                );
            }
            if cfg.command.needs_game_config() {
                hint(ui, "Map asset");
                ui.add(egui::TextEdit::singleline(&mut cfg.map_path).desired_width(f32::INFINITY));
                ui.add(egui::Slider::new(&mut cfg.max_tex_size, 256..=4096).text("Prop textures"));
                ui.add(
                    egui::Slider::new(&mut cfg.landscape_tex_size, 512..=4096)
                        .text("Terrain textures"),
                );
            } else {
                hint(ui, "Export area");
                bounds_field(ui, &mut cfg.bounds, view);
                combo(ui, "Instances", cfg.instance_format.to_uppercase(), |ui| {
                    ui.selectable_value(&mut cfg.instance_format, "csv".into(), "CSV");
                    ui.selectable_value(&mut cfg.instance_format, "jsonl".into(), "JSONL");
                });
                if cfg.command == ExportOpen {
                    ui.checkbox(&mut cfg.no_grass, "Exclude grass");
                    ui.checkbox(&mut cfg.scene_glb, "Combine into one GLB");
                    ui.checkbox(&mut cfg.embed_textures, "Embed textures");
                } else {
                    if ui
                        .checkbox(&mut cfg.solid_only, "Solid objects only")
                        .changed()
                        && cfg.solid_only
                    {
                        cfg.water_only = false;
                    }
                    if ui.checkbox(&mut cfg.water_only, "Water only").changed() && cfg.water_only {
                        cfg.solid_only = false;
                    }
                    ui.checkbox(&mut cfg.baked_collision, "Merge collision geometry");
                }
            }
        });
    });
    job_status(ui, &runner.status, &runner.logs, &runner.progress);
}

pub(super) fn footer(
    ui: &mut Ui,
    tools: &DiscoveredTools,
    cfg: &ExtractorUiConfig,
    runner: &ExtractorRunner,
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    use ExtractorCommand::*;
    ui.separator();
    if runner.running {
        hint(ui, "Stopping cancels the remaining work.");
        actions.stop_extractor = primary(
            ui,
            if cfg.command == Extract {
                "Stop extraction"
            } else {
                "Stop export"
            },
            true,
            true,
        );
        return;
    }
    if cfg.command.needs_game_config() && !cfg.has_game_setup(tools) {
        hint(ui, "Game setup is required for this task.");
        if primary(ui, "Choose game setup", true, false) {
            browser.open_for(
                BrowseTarget::ExtractorConfig,
                BrowseMode::File,
                "Choose game setup",
                &cfg.config_path,
            );
        }
        return;
    }
    let missing = match cfg.command {
        ExportOpen if !crate::discovery::is_render_scene(&cfg.input_dir) => Some((
            "Choose scene",
            BrowseTarget::ExtractorInputDir,
            &cfg.input_dir,
        )),
        ExportCollisionOpen if !crate::discovery::is_collision_scene(&cfg.input_dir) => Some((
            "Choose collision data",
            BrowseTarget::CollisionInput,
            &cfg.input_dir,
        )),
        _ => None,
    };
    if let Some((title, target, path)) = missing {
        hint(ui, "Select the source folder first.");
        if primary(ui, title, true, false) {
            browser.open_for(target, BrowseMode::Directory, title, path);
        }
        return;
    }
    let valid = !cfg.out_dir.is_file()
        && (tools.extractor_bin.is_some() || tools.extractor_csproj.is_some());
    if cfg.command == Extract && crate::discovery::is_render_scene(&cfg.out_dir) {
        let finished = runner.completed
            && runner.extracted_scene.as_ref() == Some(&tools.repo_root.join(&cfg.out_dir));
        ui.horizontal(|ui| {
            if finished {
                actions.start_extractor = ui
                    .add_enabled(valid, egui::Link::new("Extract again"))
                    .clicked();
            } else if ui.link("Use in Render").clicked() {
                actions.use_extraction = Some(StudioTab::RtRender);
            }
            if crate::discovery::is_collision_scene(&crate::tools_runner::collision_folder(
                &cfg.out_dir,
            )) && ui.link("Use in Navigation").clicked()
            {
                actions.use_extraction = Some(StudioTab::NavMeshStudio);
            }
        });
        if finished {
            if primary(ui, "Continue to Render", true, false) {
                actions.use_extraction = Some(StudioTab::RtRender);
            }
            return;
        }
    } else {
        destination(ui, &cfg.out_dir);
    }
    actions.start_extractor = primary(ui, cfg.command.label(), valid, false);
}
