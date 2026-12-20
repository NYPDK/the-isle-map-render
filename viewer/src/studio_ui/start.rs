use super::*;

// Rasterize the bundled illustration once per UI context, including on portable builds.
fn landscape(ui: &mut Ui) {
    let id = egui::Id::new("island_banner");
    let texture = ui
        .data(|data| data.get_temp::<egui::TextureHandle>(id))
        .unwrap_or_else(|| {
            let svg = resvg::usvg::Tree::from_data(
                include_bytes!("../../assets/island.svg"),
                &Default::default(),
            )
            .expect("bundled island artwork");
            let size = svg.size().to_int_size();
            let mut pixels = resvg::tiny_skia::Pixmap::new(size.width(), size.height()).unwrap();
            resvg::render(&svg, Default::default(), &mut pixels.as_mut());
            let image = egui::ColorImage::from_rgba_premultiplied(
                [size.width() as usize, size.height() as usize],
                pixels.data(),
            );
            let handle = ui
                .ctx()
                .load_texture("island", image, egui::TextureOptions::LINEAR);
            ui.data_mut(|data| data.insert_temp(id, handle.clone()));
            handle
        });
    let size = texture.size_vec2();
    ui.add(
        egui::Image::new(&texture)
            .fit_to_exact_size(size * (ui.available_width() / size.x))
            .corner_radius(12.),
    );
}

pub(crate) fn empty_canvas(
    ctx: &egui::Context,
    workspace: Option<StudioTab>,
    cfg: &RenderConfig,
    task: ExtractorCommand,
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    let available = ctx.available_rect();
    let ready = crate::discovery::is_render_scene(&cfg.scene_dir);
    let home = workspace.is_none() || workspace == Some(StudioTab::MapNav);
    let compact = available.height() < 440. || available.width() < 380.;
    egui::Area::new(egui::Id::new(("start", workspace, compact)))
        .fixed_pos(available.center())
        .pivot(egui::Align2::CENTER_CENTER)
        .movable(false)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_width((available.width() - 48.).min(410.));
            ui.vertical_centered(|ui| {
                if !compact {
                    landscape(ui);
                    ui.add_space(10.);
                }
                if !home {
                    let (title, detail) = match workspace {
                        Some(StudioTab::ExtractExport) if task != ExtractorCommand::Extract => (
                            "Export files",
                            "Convert extracted data without opening the game.",
                        ),
                        Some(StudioTab::ExtractExport) => (
                            "Prepare your files",
                            "Extract once to prepare a scene for maps and routes.",
                        ),
                        Some(StudioTab::NavMeshStudio) => (
                            "Plan routes",
                            "Build a navigation mesh, then open a map to explore it.",
                        ),
                        _ if !ready => (
                            "Choose a scene",
                            "Use an extracted folder or start with the game files.",
                        ),
                        _ if cfg.product == RenderProduct::Depth => (
                            "Surface depth",
                            "Higher surfaces appear brighter in the finished image.",
                        ),
                        _ => (
                            "Your map will appear here",
                            "Turn on Live preview to try lighting and colors.",
                        ),
                    };
                    heading(ui, title);
                    hint(ui, detail);
                    return;
                }
                heading(ui, "The Isle Map Studio");
                if !compact {
                    hint(ui, "Drop a map or scene here, or choose an option below.");
                    ui.add_space(10.);
                }
                if ready {
                    if primary(ui, "Render scene", true, false) {
                        actions.workspace = Some(StudioTab::RtRender);
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("Scene   ·   {}", file_name(&cfg.scene_dir)))
                                .small()
                                .color(MUTED),
                        )
                        .truncate(),
                    )
                    .on_hover_text(cfg.scene_dir.display().to_string());
                } else if primary(ui, "Create map from game files", true, false) {
                    actions.extract_task = Some(ExtractorCommand::Extract);
                }
                if ui
                    .add_sized([ui.available_width(), 38.], Button::new("Open saved map"))
                    .on_hover_text("Map folder, PNG or JPEG XL image (Ctrl+O)")
                    .clicked()
                {
                    actions.open_map = true;
                }
                if ready {
                    if ui.link("Extract a new scene").clicked() {
                        actions.extract_task = Some(ExtractorCommand::Extract);
                    }
                } else if ui.link("Use an extracted scene").clicked() {
                    browser.open_for(
                        BrowseTarget::RenderSceneDir,
                        BrowseMode::Directory,
                        "Choose an extracted scene",
                        &cfg.scene_dir,
                    );
                }
            });
        });
}
