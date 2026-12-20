use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_render(
    ui: &mut Ui,
    tools: &DiscoveredTools,
    scenes: &[PathBuf],
    cfg: &mut RenderConfig,
    devices: &[GpuDeviceInfo],
    error: Option<&str>,
    probing: bool,
    spectacle: &mut LiveSpectacleState,
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    heading(ui, "Render");
    if choices(
        ui,
        &mut cfg.product,
        &[
            (RenderProduct::Image, "4K image"),
            (RenderProduct::Tiles, "Map tiles"),
            (RenderProduct::Depth, "Depth map"),
        ],
    ) {
        spectacle.cancel_pick();
        spectacle.selected_subrange = if cfg.product == RenderProduct::Tiles {
            crate::parse_tile_range_str(&cfg.tile_range, cfg.grid)
        } else {
            None
        };
        cfg.sync_default_out_dir(&tools.repo_root);
    }
    let tiles = cfg.product == RenderProduct::Tiles;
    let depth = cfg.product == RenderProduct::Depth;
    hint(
        ui,
        match cfg.product {
            RenderProduct::Image => "One 4096 × 4096 PNG of the whole island.",
            RenderProduct::Tiles => "A zoomable map of the island or a selected area.",
            RenderProduct::Depth => "16-bit PNG. Higher surfaces appear brighter.",
        },
    );
    ui.add_space(4.);
    if scenes.len() > 1 || scenes.first().is_some_and(|p| p != &cfg.scene_dir) {
        combo(ui, "Scene", file_name(&cfg.scene_dir), |ui| {
            for sc in scenes {
                if ui
                    .selectable_value(&mut cfg.scene_dir, sc.clone(), file_name(sc))
                    .changed()
                {
                    cfg.sync_default_out_dir(&tools.repo_root);
                }
            }
            if ui.button("Choose another folder…").clicked() {
                browser.open_for(
                    BrowseTarget::RenderSceneDir,
                    BrowseMode::Directory,
                    "Choose an extracted scene",
                    &cfg.scene_dir,
                );
                ui.close_menu();
            }
        });
    } else {
        path_row(
            ui,
            "Scene",
            &cfg.scene_dir,
            browser,
            BrowseTarget::RenderSceneDir,
            BrowseMode::Directory,
        );
    }
    if !crate::discovery::is_render_scene(&cfg.scene_dir)
        && ui.link("Extract a scene from the game").clicked()
    {
        actions.extract_task = Some(ExtractorCommand::Extract);
    }
    path_row(
        ui,
        "Save to",
        &cfg.out_dir,
        browser,
        BrowseTarget::RenderOutDir,
        BrowseMode::Directory,
    );
    if cfg.out_dir_customized && ui.link("Use default folder").clicked() {
        cfg.out_dir_customized = false;
        cfg.sync_default_out_dir(&tools.repo_root);
    }
    if depth {
        section(ui, "Image size");
        choices(
            ui,
            &mut cfg.depth_size,
            &[
                (2048, "2K"),
                (4096, "4K"),
                (8192, "8K"),
                (16384, "16K"),
                (32768, "32K"),
            ],
        );
        let size = cfg.depth_size;
        hint(ui, format!("{size} × {size} px"));
        if size > 8192 {
            let space = if size == 16384 { 2 } else { 7 };
            hint(
                ui,
                format!("Allow {space} GiB free in the output folder. Studio shows a 4K preview."),
            );
        }
    } else {
        if tiles {
            tile_options(ui, tools, cfg, spectacle);
        }
        if !crate::discovery::is_render_scene(&cfg.scene_dir) {
            return;
        }
        section(ui, "Appearance");
        let before = cfg.tile_settings();
        appearance::controls(ui, cfg);
        if tiles && cfg.tile_settings() != before {
            cfg.sync_default_out_dir(&tools.repo_root);
        }
    }
    if tiles && cfg.out_dir.join("tiles").exists() {
        hint(
            ui,
            if cfg.resume {
                "Only tiles with matching settings can be reused."
            } else {
                "Rendering again replaces existing tiles in this folder."
            },
        );
    }
    ui.add_space(4.);
    ui.separator();
    let before_advanced = cfg.tile_settings();
    egui::CollapsingHeader::new("Advanced settings")
        .id_salt(("advanced", depth, tiles))
        .show(ui, |ui| {
            if !depth && cfg.look.style.mode() == 0 {
                ui.checkbox(&mut cfg.use_rt, "Ray-traced lighting");
                if cfg.use_rt {
                    ui.add(egui::Slider::new(&mut cfg.sun_samples, 4..=16).text("Sun samples"));
                    ui.add(egui::Slider::new(&mut cfg.gi_samples, 8..=32).text("Light samples"));
                }
            }
            ui.checkbox(&mut cfg.grass, "Include grass");
            if cfg.grass {
                ui.add(
                    egui::Slider::new(&mut cfg.grass_density, 0.25..=1.5)
                        .fixed_decimals(2)
                        .suffix("×")
                        .text("Density"),
                );
            }
            if tiles {
                section(ui, "Tile settings");
                if choices(
                    ui,
                    &mut cfg.tile_size,
                    &[(1024, "1024 px"), (2048, "2048 px"), (4096, "4096 px")],
                ) {
                    cfg.sync_default_out_dir(&tools.repo_root);
                }
                if cfg.output_format == OutputFormat::Jxl {
                    ui.add(
                        egui::Slider::new(&mut cfg.jxl_distance, 0.5..=2.5)
                            .fixed_decimals(2)
                            .text("JXL distance"),
                    );
                    ui.add(egui::Slider::new(&mut cfg.jxl_effort, 1..=9).text("JXL effort"));
                }
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut cfg.tile_range)
                            .hint_text("Tile range, e.g. 0,0..2,2")
                            .desired_width(f32::INFINITY),
                    )
                    .changed()
                {
                    spectacle.selected_subrange =
                        crate::parse_tile_range_str(&cfg.tile_range, cfg.grid);
                }
                ui.checkbox(&mut cfg.resume, "Reuse existing tiles");
                ui.checkbox(
                    &mut cfg.auto_build_pyramid,
                    "Build zoom levels automatically",
                );
                ui.checkbox(&mut spectacle.follow_active_tile, "Follow the current tile");
                if ui.button("Rebuild zoom levels").clicked() {
                    actions.build_pyramid = true;
                }
            }
            section(ui, "Renderer");
            path_row(
                ui,
                "Program",
                &mut cfg.renderer_bin,
                browser,
                BrowseTarget::RendererBin,
                BrowseMode::File,
            );
            let gpu = devices
                .iter()
                .find(|d| d.id == cfg.device_id)
                .map(|d| d.name.as_str())
                .unwrap_or("Automatic");
            combo(ui, "Graphics", gpu, |ui| {
                ui.selectable_value(&mut cfg.device_id, "auto".into(), "Automatic");
                for d in devices.iter().filter(|d| d.is_discrete) {
                    ui.selectable_value(&mut cfg.device_id, d.id.clone(), d.display_label());
                }
            });
            if ui
                .add_enabled(
                    !probing,
                    Button::new(if probing {
                        "Checking..."
                    } else {
                        "Refresh devices"
                    }),
                )
                .clicked()
            {
                actions.probe_gpu_devices = true;
            }
            if let Some(err) = error {
                hint(ui, err);
            }
        });
    if tiles && cfg.tile_settings() != before_advanced {
        cfg.sync_default_out_dir(&tools.repo_root);
    }
}

fn tile_options(
    ui: &mut Ui,
    tools: &DiscoveredTools,
    cfg: &mut RenderConfig,
    spectacle: &mut LiveSpectacleState,
) {
    section(ui, "Map detail");
    let old = (cfg.grid, cfg.output_format);
    combo(ui, "Size", cfg.grid_preset.label(), |ui| {
        for preset in [
            GridPreset::FastPreview4,
            GridPreset::Medium16,
            GridPreset::High38,
            GridPreset::Ultra75,
            GridPreset::Custom,
        ] {
            let label = match preset.grid_value() {
                Some(n) => format!("{}   ·   {} tiles", preset.label(), n * n),
                None => preset.label().into(),
            };
            if ui
                .selectable_value(&mut cfg.grid_preset, preset, label)
                .changed()
            {
                cfg.grid = preset.grid_value().unwrap_or(cfg.grid);
            }
        }
    });
    if cfg.grid_preset == GridPreset::Custom {
        ui.add(egui::Slider::new(&mut cfg.grid, 1..=128).text("Tiles per side"));
    }
    combo(ui, "Format", cfg.output_format.label(), |ui| {
        for fmt in [OutputFormat::Jxl, OutputFormat::Png] {
            ui.selectable_value(&mut cfg.output_format, fmt, fmt.label());
        }
    });
    if old.0 != cfg.grid {
        cfg.tile_range.clear();
        spectacle.selected_subrange = None;
        spectacle.cancel_pick();
    }
    if old != (cfg.grid, cfg.output_format) {
        cfg.sync_default_out_dir(&tools.repo_root);
    }
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(if spectacle.picking_subrange {
                "Cancel selection"
            } else {
                "Select area"
            })
            .clicked()
        {
            let start = !spectacle.picking_subrange;
            spectacle.cancel_pick();
            spectacle.picking_subrange = start;
        }
        if !cfg.tile_range.trim().is_empty() && ui.button("Use whole map").clicked() {
            cfg.tile_range.clear();
            spectacle.selected_subrange = None;
            spectacle.cancel_pick();
        }
    });
    if spectacle.picking_subrange {
        hint(ui, "Drag a rectangle on the map.");
    } else if !cfg.tile_range.trim().is_empty() {
        hint(ui, format!("Selected tiles   {}", cfg.tile_range));
    }
}

pub(super) fn render_footer(
    ui: &mut Ui,
    cfg: &RenderConfig,
    running: bool,
    spectacle: &LiveSpectacleState,
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    ui.separator();
    if !running && !spectacle.pyramid_busy {
        let missing = if !crate::discovery::is_render_scene(&cfg.scene_dir) {
            Some((
                "Select an extracted scene to continue.",
                "Choose scene",
                BrowseTarget::RenderSceneDir,
                BrowseMode::Directory,
                &cfg.scene_dir,
            ))
        } else if !cfg.renderer_bin.is_file() {
            Some((
                "Locate the isle-map-render program.",
                "Choose renderer",
                BrowseTarget::RendererBin,
                BrowseMode::File,
                &cfg.renderer_bin,
            ))
        } else if cfg.out_dir.as_os_str().is_empty() || cfg.out_dir.is_file() {
            Some((
                "Select an output folder.",
                "Choose folder",
                BrowseTarget::RenderOutDir,
                BrowseMode::Directory,
                &cfg.out_dir,
            ))
        } else {
            None
        };
        if let Some((message, title, target, mode, path)) = missing {
            hint(ui, message);
            if primary(ui, title, true, false) {
                browser.open_for(target, mode, title, path);
            }
            return;
        }
    }
    let mut enabled = !spectacle.pyramid_busy && !spectacle.picking_subrange;
    let tiles = cfg.product == RenderProduct::Tiles;
    let summary = if let Some(file) = cfg.image_filename() {
        let exists = cfg.out_dir.join(&file).exists();
        if exists {
            format!("Replaces {file}")
        } else {
            file
        }
    } else {
        let selected = crate::parse_tile_range_str(&cfg.tile_range, cfg.grid);
        if selected.is_none() && !cfg.tile_range.trim().is_empty() {
            enabled = false;
            "Invalid tile range. Select an area again.".into()
        } else {
            let (x0, y0, x1, y1) = selected.unwrap_or((0, 0, cfg.grid - 1, cfg.grid - 1));
            let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
            format!(
                "{} × {} px   ·   {} tiles",
                w * cfg.tile_size,
                h * cfg.tile_size,
                w * h
            )
        }
    };
    let path = cfg.out_dir.join(cfg.image_filename().unwrap_or_default());
    ui.add(egui::Label::new(RichText::new(summary).color(MUTED)).truncate())
        .on_hover_text(path.display().to_string());
    let label = match cfg.product {
        RenderProduct::Image => "Render 4K image",
        RenderProduct::Tiles => "Render map tiles",
        RenderProduct::Depth => "Export depth map",
    };
    if running {
        actions.stop_rt_render = primary(ui, "Stop render", true, true);
    } else if primary(
        ui,
        if spectacle.pyramid_busy {
            "Building zoom levels..."
        } else {
            label
        },
        enabled,
        false,
    ) {
        actions.start_rt_render = tiles;
        actions.render_image = !tiles;
    }
}
