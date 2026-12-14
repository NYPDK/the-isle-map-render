mod appearance;

use crate::discovery::DiscoveredTools;
use crate::encode::OutputFormat;
use crate::file_browser::{BrowseMode, BrowseTarget, FileBrowserModal};
use crate::live_spectacle::LiveSpectacleState;
use crate::map_source::{GATEWAY_LANDMARKS, Landmark, MapSource};
use crate::nav_overlay::{NavOverlayState, RoutePickSlot};
use crate::render_runner::{
    GpuDeviceInfo, GridPreset, LightingPreset, RenderConfig, RenderProduct, RenderStyleMode,
};
use crate::tools_runner::{
    ExtractorCommand, ExtractorRunner, ExtractorUiConfig, NavCoordChoice, NavExportFormat,
    NavStudioConfig, NavStudioRunner,
};
use egui::{Button, Color32, Frame, RichText, Stroke, Ui, vec2};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

pub const TOP_BAR_HEIGHT: f32 = 56.0;
pub const INSPECTOR_WIDTH: f32 = 362.0;
pub const ACCENT: Color32 = Color32::from_rgb(116, 224, 186);
pub const MUTED: Color32 = Color32::from_rgb(166, 183, 184);
pub const INK: Color32 = Color32::from_rgb(13, 26, 26);
pub const ERROR: Color32 = Color32::from_rgb(255, 148, 135);
const TEXT: Color32 = Color32::from_rgb(235, 241, 239);
const PANEL: Color32 = Color32::from_rgb(24, 32, 36);
const BAR: Color32 = Color32::from_rgb(17, 24, 28);
const FIELD: Color32 = Color32::from_rgb(36, 47, 52);
const EDGE: Color32 = Color32::from_rgb(54, 68, 72);
const SELECTED: Color32 = Color32::from_rgb(35, 77, 69);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StudioTab {
    MapNav,
    RtRender,
    ExtractExport,
    NavMeshStudio,
}

impl StudioTab {
    fn label(self) -> &'static str {
        match self {
            Self::MapNav => "Explore",
            Self::RtRender => "Render",
            Self::ExtractExport => "Extract",
            Self::NavMeshStudio => "Navigation",
        }
    }
}

#[derive(Default)]
pub struct StudioUiActions {
    pub fly_landmark: Option<&'static Landmark>,
    pub load_map_path: Option<PathBuf>,
    pub reload_tiles: bool,
    pub toggle_fullscreen: bool,
    pub take_snapshot: bool,
    pub probe_gpu_devices: bool,
    pub start_rt_render: bool,
    pub stop_rt_render: bool,
    pub build_pyramid: bool,
    pub render_image: bool,
    pub start_extractor: bool,
    pub stop_extractor: bool,
    pub start_navmesh_build: bool,
    pub start_navmesh_export: bool,
    pub refresh_discovery: bool,
}

pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.faint_bg_color = FIELD;
    v.extreme_bg_color = BAR;
    v.warn_fg_color = Color32::from_rgb(255, 202, 123);
    v.error_fg_color = ERROR;
    v.hyperlink_color = ACCENT;
    v.selection.bg_fill = SELECTED;
    v.selection.stroke = Stroke::new(1.5, ACCENT);
    v.window_corner_radius = egui::CornerRadius::same(12);
    v.window_stroke = Stroke::new(1.0, EDGE);
    for (widget, fill, edge, text) in [
        (&mut v.widgets.noninteractive, PANEL, EDGE, TEXT),
        (&mut v.widgets.inactive, FIELD, EDGE, TEXT),
        (
            &mut v.widgets.hovered,
            Color32::from_rgb(49, 66, 69),
            ACCENT,
            Color32::WHITE,
        ),
        (&mut v.widgets.active, SELECTED, ACCENT, Color32::WHITE),
        (&mut v.widgets.open, SELECTED, ACCENT, ACCENT),
    ] {
        widget.bg_fill = fill;
        widget.weak_bg_fill = fill;
        widget.bg_stroke = Stroke::new(1.0, edge);
        widget.fg_stroke = Stroke::new(1.4, text);
        widget.corner_radius = egui::CornerRadius::same(6);
        widget.expansion = 0.0;
    }
    style.visuals = v;
    style.spacing.item_spacing = vec2(8.0, 8.0);
    style.spacing.interact_size.y = 29.0;
    style.spacing.button_padding = vec2(9.0, 6.0);
    style.spacing.slider_width = 108.0;
    style.spacing.indent = 12.0;
    style.spacing.combo_height = 260.0;
    for (key, size) in [
        (egui::TextStyle::Body, 14.),
        (egui::TextStyle::Button, 14.),
        (egui::TextStyle::Small, 13.),
    ] {
        style
            .text_styles
            .insert(key, egui::FontId::proportional(size));
    }
    ctx.set_style(style);
}

pub fn glass_panel_frame(ctx: &egui::Context) -> Frame {
    Frame::window(&ctx.style())
        .fill(Color32::from_rgba_unmultiplied(17, 25, 29, 245))
        .stroke(Stroke::new(1., EDGE))
        .corner_radius(10)
        .inner_margin(egui::Margin::symmetric(11, 8))
}

fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(2.);
    ui.label(RichText::new(text).size(22.).strong().color(TEXT));
    ui.add_space(4.);
}

fn section(ui: &mut Ui, title: &str) {
    ui.add_space(5.);
    ui.separator();
    ui.add_space(3.);
    ui.label(RichText::new(title).size(14.).strong().color(ACCENT));
}

fn hint(ui: &mut Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).small().color(MUTED));
}

fn primary(ui: &mut Ui, title: &str, enabled: bool, stop: bool) -> bool {
    ui.add_enabled_ui(enabled, |ui| {
        let button = Button::new(RichText::new(title).size(16.).strong().color(INK))
            .fill(if stop { ERROR } else { ACCENT })
            .corner_radius(8.);
        ui.add_sized([ui.available_width(), 40.], button).clicked()
    })
    .inner
}

fn choices<T: Copy + PartialEq>(ui: &mut Ui, current: &mut T, options: &[(T, &str)]) -> bool {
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

fn combo(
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

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

// Both entry points use the same validation, including pasted paths.
fn path_row(
    ui: &mut Ui,
    label: &str,
    path: &Path,
    browser: &mut FileBrowserModal,
    target: BrowseTarget,
    mode: BrowseMode,
) {
    ui.horizontal(|ui| {
        ui.add_sized([78., 28.], egui::Label::new(RichText::new(label).color(MUTED)).truncate());
        let width = (ui.available_width() - 68. - ui.spacing().item_spacing.x).max(40.);
        let name = if path.as_os_str().is_empty() { "Choose…".into() } else { file_name(path) };
        let edit = ui.add_sized([width, 29.], Button::new(name).truncate())
            .on_hover_text(path.display().to_string()).clicked();
        if ui.add_sized([68., 29.], Button::new("Browse")).clicked() || edit {
            browser.open_for(target, mode, label, path);
        }
    });
}

fn draw_mark(ui: &mut Ui) {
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

pub fn empty_map_prompt(ctx: &egui::Context, browser: &mut FileBrowserModal, root: &Path) {
    let center = ctx.available_rect().center();
    egui::Area::new(egui::Id::new("empty_map"))
        .fixed_pos(center)
        .pivot(egui::Align2::CENTER_CENTER)
        .movable(false)
        .show(ctx, |ui| {
            glass_panel_frame(ctx).inner_margin(22.).show(ui, |ui| {
                ui.set_width(234.);
                ui.vertical_centered(|ui| {
                    draw_mark(ui);
                    heading(ui, "No map open");
                    hint(
                        ui,
                        "Open a saved map or use Render to create one from an extracted scene.",
                    );
                    ui.add_space(6.);
                    if ui
                        .add_sized([148., 34.], Button::new("Open map..."))
                        .clicked()
                    {
                        browser.open_for(
                            BrowseTarget::MapSource,
                            BrowseMode::Any,
                            "Open map folder or image",
                            &root.join("output"),
                        );
                    }
                });
            });
        });
}

#[allow(clippy::too_many_arguments)]
pub fn draw_top_bar(
    ctx: &egui::Context,
    active_tab: &mut StudioTab,
    source: &MapSource,
    target_z: u32,
    screen_cm_per_px: f64,
    cam_zoom: f64,
    fps: f32,
    cache_mb_used: u64,
    res_tiles: usize,
    inflight: usize,
    inspector_open: &mut bool,
    show_hud: &mut bool,
    show_grid: &mut bool,
    nav: &mut NavOverlayState,
    actions: &mut StudioUiActions,
) {
    egui::TopBottomPanel::top("studio_top_bar")
        .exact_height(TOP_BAR_HEIGHT)
        .frame(
            Frame::NONE
                .fill(BAR)
                .inner_margin(egui::Margin::symmetric(16, 0)),
        )
        .show(ctx, |ui| {
            let width = ui.available_width();
            ui.horizontal_centered(|ui| {
                if width >= 720. {
                    draw_mark(ui);
                    ui.label(RichText::new("The Isle").strong().size(18.));
                    if width >= 840. {
                        ui.label(RichText::new("Map Studio").size(17.).color(MUTED));
                    }
                    ui.add_space(16.);
                }
                let tabs = [
                    StudioTab::MapNav,
                    StudioTab::RtRender,
                    StudioTab::ExtractExport,
                    StudioTab::NavMeshStudio,
                ];
                let current = *active_tab;
                let open = *inspector_open;
                let mut select = |tab| {
                    *inspector_open = !*inspector_open || *active_tab != tab;
                    *active_tab = tab;
                };
                if width < 510. {
                    ui.menu_button("Workspace", |ui| {
                        for tab in tabs {
                            if ui.button(tab.label()).clicked() {
                                select(tab);
                                ui.close_menu();
                            }
                        }
                    });
                } else {
                    for tab in tabs {
                        ui.add_space(7.);
                        let selected = current == tab && open;
                        let label = RichText::new(tab.label()).size(15.).color(if selected {
                            ACCENT
                        } else {
                            TEXT
                        });
                        let response = ui
                            .add_sized(
                                [
                                    if tab == StudioTab::NavMeshStudio {
                                        94.
                                    } else {
                                        70.
                                    },
                                    38.,
                                ],
                                Button::new(label).frame(false),
                            )
                            .on_hover_text(if selected {
                                "Collapse panel (Tab)"
                            } else {
                                tab.label()
                            });
                        if response.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if selected || response.hovered() {
                            let y = ui.max_rect().bottom() - 2.;
                            ui.painter().hline(
                                response.rect.x_range(),
                                y,
                                Stroke::new(3., if selected { ACCENT } else { EDGE }),
                            );
                        }
                        if response.clicked() {
                            select(tab);
                        }
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.menu_button("View", |ui| {
                        ui.set_min_width(190.);
                        if width < 620. && ui.button("Fit map   R").clicked() {
                            actions.fly_landmark = Some(&GATEWAY_LANDMARKS[0]);
                            ui.close_menu();
                        }
                        ui.checkbox(inspector_open, "Side panel   Tab");
                        ui.checkbox(show_grid, "Grid   G");
                        ui.checkbox(&mut nav.show_navmesh, "Walkable areas   N");
                        ui.separator();
                        for (name, action) in [
                            ("Save snapshot   Ctrl+S", &mut actions.take_snapshot),
                            ("Reload tiles   F5", &mut actions.reload_tiles),
                            ("Rescan folders", &mut actions.refresh_discovery),
                            ("Fullscreen   F", &mut actions.toggle_fullscreen),
                        ] {
                            if ui.button(name).clicked() {
                                *action = true;
                                ui.close_menu();
                            }
                        }
                        if ui.button("Hide interface   H").clicked() {
                            *show_hud = false;
                            ui.close_menu();
                        }
                        ui.separator();
                        hint(ui, format!("{fps:.0} FPS   ·   {cache_mb_used} MB cached"));
                        hint(
                            ui,
                            format!(
                                "{res_tiles} tiles   ·   {inflight} loading   ·   z{target_z}/{}",
                                source.max_zoom
                            ),
                        );
                    });
                    if width >= 620.
                        && ui
                            .button("Fit map")
                            .on_hover_text("Show the entire island (R)")
                            .clicked()
                    {
                        actions.fly_landmark = Some(&GATEWAY_LANDMARKS[0]);
                    }
                    if width >= 1040.
                        && ui
                            .button("Snapshot")
                            .on_hover_text("Save the current view (Ctrl+S)")
                            .clicked()
                    {
                        actions.take_snapshot = true;
                    }
                    if width >= 1140. {
                        ui.label(
                            RichText::new(format!(
                                "{:.1}%  ·  {:.2} m/px",
                                cam_zoom * 100.,
                                screen_cm_per_px * 0.01
                            ))
                            .color(MUTED),
                        );
                    }
                });
            });
        });
}
#[allow(clippy::too_many_arguments)]
pub fn draw_left_inspector(
    ctx: &egui::Context,
    active_tab: &mut StudioTab,
    source: &MapSource,
    map_path_input: &mut String,
    discovered_maps: &[PathBuf],
    discovered_scenes: &[PathBuf],
    discovered_navmeshes: &[PathBuf],
    tools: &DiscoveredTools,
    nav: &mut NavOverlayState,
    render_cfg: &mut RenderConfig,
    gpu_devices: &[GpuDeviceInfo],
    gpu_probe_error: Option<&str>,
    probing_gpus: bool,
    render_running: bool,
    spectacle: &mut LiveSpectacleState,
    extractor_cfg: &mut ExtractorUiConfig,
    extractor_runner: &ExtractorRunner,
    nav_studio_cfg: &mut NavStudioConfig,
    nav_studio_runner: &NavStudioRunner,
    show_grid: &mut bool,
    ruler_mode: &mut bool,
    ruler_a: &mut Option<(f64, f64)>,
    ruler_b: &mut Option<(f64, f64)>,
    current_view_bounds_cm: [f32; 4],
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) -> f32 {
    let frame = Frame::NONE
        .fill(PANEL)
        .stroke(Stroke::new(1., EDGE))
        .inner_margin(egui::Margin::symmetric(16, 14));
    egui::SidePanel::left("studio_inspector_panel")
        .resizable(true)
        .default_width(INSPECTOR_WIDTH)
        .min_width(332.)
        .max_width(500.)
        .frame(frame)
        .show(ctx, |ui| {
            // Keep active jobs visible above the scroll area, even after a tab change.
            for progress in [&extractor_runner.progress, &nav_studio_runner.progress] {
                if progress.running() {
                    progress.show(ui);
                    ui.separator();
                }
            }
            let rendering = *active_tab == StudioTab::RtRender;
            let width = ui.available_width() - 10.;
            let height = (ui.available_height() - if rendering { 95. } else { 0. }).max(60.);
            egui::ScrollArea::vertical()
                .id_salt(*active_tab)
                .max_height(height)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(width);
                    ui.push_id(*active_tab, |ui| match *active_tab {
                        StudioTab::MapNav => draw_map(
                            ui,
                            source,
                            map_path_input,
                            discovered_maps,
                            nav,
                            show_grid,
                            ruler_mode,
                            ruler_a,
                            ruler_b,
                            browser,
                            actions,
                        ),
                        StudioTab::RtRender => {
                            ui.add_enabled_ui(!render_running && !spectacle.pyramid_busy, |ui| {
                                draw_render(
                                    ui,
                                    tools,
                                    discovered_scenes,
                                    render_cfg,
                                    gpu_devices,
                                    gpu_probe_error,
                                    probing_gpus,
                                    spectacle,
                                    browser,
                                    actions,
                                );
                            });
                        }
                        StudioTab::ExtractExport => draw_extract(
                            ui,
                            tools,
                            extractor_cfg,
                            extractor_runner,
                            current_view_bounds_cm,
                            browser,
                            actions,
                        ),
                        StudioTab::NavMeshStudio => draw_navigation(
                            ui,
                            discovered_navmeshes,
                            nav_studio_cfg,
                            nav_studio_runner,
                            current_view_bounds_cm,
                            browser,
                            actions,
                        ),
                    });
                });
            if rendering {
                render_footer(ui, render_cfg, render_running, spectacle, actions);
            }
        })
        .response
        .rect
        .width()
}

#[allow(clippy::too_many_arguments)]
fn draw_map(
    ui: &mut Ui,
    source: &MapSource,
    input: &mut String,
    maps: &[PathBuf],
    nav: &mut NavOverlayState,
    grid: &mut bool,
    ruler: &mut bool,
    a: &mut Option<(f64, f64)>,
    b: &mut Option<(f64, f64)>,
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    heading(ui, "Explore map");
    let current = source.single_file.as_ref().unwrap_or(&source.root);
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("maps")
            .width(ui.available_width() - 83.)
            .truncate()
            .selected_text(&source.map_name)
            .show_ui(ui, |ui| {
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
                    if ui.selectable_label(current == map, label).clicked() {
                        actions.load_map_path = Some(map.clone());
                    }
                }
                if ui.button("Rescan folders").clicked() {
                    actions.refresh_discovery = true;
                    ui.close_menu();
                }
            });
        if ui.add_sized([75., 29.], Button::new("Open...")).clicked() {
            browser.open_for(
                BrowseTarget::MapSource,
                BrowseMode::Any,
                "Open map folder or image",
                Path::new(input),
            );
        }
    });
    if source.is_live_blueprint {
        hint(ui, "Open a saved map or create one in Render.");
    } else {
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
    let measuring = *ruler || a.is_some();
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 2. * ui.spacing().item_spacing.x) / 3.;
        if ui
            .add_sized(
                [w, 32.],
                Button::new("Grid").selected(*grid).corner_radius(6.),
            )
            .on_hover_text("World grid (G)")
            .clicked()
        {
            *grid = !*grid;
        }
        if ui
            .add_sized(
                [w, 32.],
                Button::new("Measure").selected(measuring).corner_radius(6.),
            )
            .on_hover_text("Measure distance (M)")
            .clicked()
        {
            *ruler = !measuring;
            *a = None;
            *b = None;
            nav.pick_slot = None;
        }
        if ui
            .add_sized(
                [w, 32.],
                Button::new("Route")
                    .selected(nav.show_route_panel)
                    .corner_radius(6.),
            )
            .on_hover_text("Plan a route (P)")
            .clicked()
        {
            nav.show_route_panel = !nav.show_route_panel;
            nav.pick_slot =
                (nav.show_route_panel && nav.start_world.is_none()).then_some(RoutePickSlot::Start);
            *ruler = false;
        }
    });
    if *ruler {
        hint(ui, "Click two points on the map to measure distance.");
    }
    if nav.show_route_panel {
        nav.draw_route_section(ui);
    }
    nav.draw_navmesh_section(ui);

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
    ui.add_space(6.);
    hint(
        ui,
        "Drag to pan  ·  Scroll to zoom  ·  Tab hides this panel",
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_render(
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
    heading(ui, "Render map");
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
        cfg.sync_default_out_dir(&tools.repo_root);
    }
    let tiles = cfg.product == RenderProduct::Tiles;
    let depth = cfg.product == RenderProduct::Depth;
    hint(
        ui,
        match cfg.product {
            RenderProduct::Image => "A single PNG of the whole island at 4096 × 4096.",
            RenderProduct::Tiles => "A zoomable map for exploring fine detail in Studio.",
            RenderProduct::Depth => {
                "A 16-bit PNG of the top surface, including treetops, roofs and water."
            }
        },
    );
    if depth {
        ui.add_space(3.);
        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 9.), egui::Sense::hover());
        for i in 0..128 {
            let x = r.left() + i as f32 * r.width() / 128.;
            let rect = egui::Rect::from_min_size(
                egui::pos2(x, r.top()),
                vec2(r.width() / 128. + 0.5, r.height()),
            );
            ui.painter()
                .rect_filled(rect, 0., Color32::from_gray(i * 2));
        }
        ui.horizontal(|ui| {
            hint(ui, "Lower");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                hint(ui, "Higher")
            });
        });
        section(ui, "Image size");
        choices(
            ui,
            &mut cfg.depth_size,
            &[(2048, "2K"), (4096, "4K"), (8192, "8K"), (16384, "16K"), (32768, "32K")],
        );
        let size = cfg.depth_size;
        hint(ui, format!("{size} × {size} px"));
        if size > 8192 {
            let space = if size == 16384 { 2 } else { 7 };
            hint(ui, format!("Allow {space} GiB free in the output folder. Studio shows a 4K preview."));
        }
    } else {
        if tiles {
            tile_options(ui, tools, cfg, spectacle);
        }
        section(ui, "Appearance");
        let before = cfg.tile_settings();
        appearance::controls(ui, cfg);
        if cfg.look.style.mode() == 0 && cfg.use_rt {
            appearance::quality(ui, cfg);
        }
        if tiles && cfg.tile_settings() != before {
            cfg.sync_default_out_dir(&tools.repo_root);
        }
    }
    section(ui, "Files");
    if scenes.len() > 1 {
        combo(ui, "Scene", file_name(&cfg.scene_dir), |ui| {
            for sc in scenes {
                if ui
                    .selectable_value(&mut cfg.scene_dir, sc.clone(), file_name(sc))
                    .changed()
                {
                    cfg.sync_default_out_dir(&tools.repo_root);
                }
            }
        });
    }
    path_row(ui, if scenes.len() > 1 { "Source" } else { "Scene" }, &cfg.scene_dir,
        browser, BrowseTarget::RenderSceneDir, BrowseMode::Directory);
    path_row(ui, "Save to", &cfg.out_dir, browser, BrowseTarget::RenderOutDir, BrowseMode::Directory);
    if cfg.out_dir_customized && ui.link("Use default folder").clicked() {
        cfg.out_dir_customized = false;
        cfg.sync_default_out_dir(&tools.repo_root);
    }
    if !crate::discovery::is_render_scene(&cfg.scene_dir) {
        ui.colored_label(
            ui.visuals().warn_fg_color,
            "Choose an extracted scene or use Extract first.",
        );
    }
    if !cfg.renderer_bin.is_file() {
        ui.colored_label(
            ui.visuals().warn_fg_color,
            "Choose the renderer in Advanced settings.",
        );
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
                ui.add(
                    egui::TextEdit::singleline(&mut cfg.tile_range)
                        .hint_text("Tile range, e.g. 0,0..2,2")
                        .desired_width(f32::INFINITY),
                );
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

fn render_footer(
    ui: &mut Ui,
    cfg: &RenderConfig,
    running: bool,
    spectacle: &LiveSpectacleState,
    actions: &mut StudioUiActions,
) {
    ui.separator();
    let mut enabled = !spectacle.pyramid_busy
        && !spectacle.picking_subrange
        && cfg.renderer_bin.is_file()
        && crate::discovery::is_render_scene(&cfg.scene_dir)
        && !cfg.out_dir.as_os_str().is_empty();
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

fn bounds_field(ui: &mut Ui, bounds: &mut String, view: [f32; 4]) {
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

fn job_status(ui: &mut Ui, status: &str, logs: &VecDeque<String>, progress: &crate::progress::JobProgress) {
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

fn draw_extract(
    ui: &mut Ui,
    tools: &DiscoveredTools,
    cfg: &mut ExtractorUiConfig,
    runner: &ExtractorRunner,
    view: [f32; 4],
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    use ExtractorCommand::*;
    heading(ui, "Extract & export");
    ui.add_enabled_ui(!runner.running, |ui| {
        let previous = cfg.command;
        combo(ui, "Task", cfg.command.label(), |ui| {
            for cmd in [
                Extract,
                ExportGrassField,
                ExtractCollision,
                ExportOpen,
                ExportCollisionOpen,
            ] {
                ui.selectable_value(&mut cfg.command, cmd, cmd.label());
            }
        });
        if cfg.command != previous {
            let collision = matches!(cfg.command, ExtractCollision | ExportCollisionOpen);
            let name = if collision {
                "gateway_collision"
            } else {
                "gateway"
            };
            cfg.input_dir = crate::discovery::default_input(&tools.repo_root, &format!("extracted/{name}"));
            cfg.out_dir = if cfg.command.needs_game_config() {
                tools.repo_root.join("extracted").join(name)
            } else {
                tools
                    .repo_root
                    .join("exported")
                    .join(format!("{name}_open"))
            };
        }
        hint(
            ui,
            match cfg.command {
                Extract => "Prepare a scene from the installed game for rendering.",
                ExportGrassField => "Add grass density data to an extracted scene.",
                ExtractCollision => "Collect the surfaces used to build walking routes.",
                ExportOpen => "Convert a scene into meshes, textures and instance data.",
                ExportCollisionOpen => "Convert collision geometry into a 3D file.",
            },
        );
        section(ui, "Files");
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
                ui.colored_label(ui.visuals().warn_fg_color,
                    "Choose your keys_and_mappings.json file to extract game data.");
            }
        } else {
            path_row(
                ui,
                "Source",
                &mut cfg.input_dir,
                browser,
                if cfg.command == ExportCollisionOpen { BrowseTarget::CollisionInput } else { BrowseTarget::ExtractorInputDir },
                BrowseMode::Directory,
            );
            combo(ui, "Model", cfg.mesh_format.to_uppercase(), |ui| {
                ui.selectable_value(&mut cfg.mesh_format, "glb".into(), "GLB");
                ui.selectable_value(&mut cfg.mesh_format, "obj".into(), "OBJ");
            });
        }
        path_row(
            ui,
            if cfg.command == ExportGrassField { "Scene" } else { "Save to" },
            &mut cfg.out_dir,
            browser,
            match cfg.command {
                ExportGrassField => BrowseTarget::GrassScene,
                Extract => BrowseTarget::ExtractorOutDir,
                ExtractCollision => BrowseTarget::CollisionOutDir,
                ExportOpen => BrowseTarget::OpenSceneOutDir,
                ExportCollisionOpen => BrowseTarget::OpenCollisionOutDir,
            },
            BrowseMode::Directory,
        );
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
                if cfg.command == Extract {
                    ui.add(
                        egui::Slider::new(&mut cfg.max_tex_size, 256..=4096).text("Prop textures"),
                    );
                    ui.add(
                        egui::Slider::new(&mut cfg.landscape_tex_size, 512..=4096)
                            .text("Terrain textures"),
                    );
                    ui.checkbox(&mut cfg.no_grass, "Skip grass");
                }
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
    ui.separator();
    if runner.running {
        actions.stop_extractor = primary(ui, "Stop", true, true);
    } else {
        let valid_source = match cfg.command {
            ExportOpen => crate::discovery::is_render_scene(&cfg.input_dir),
            ExportCollisionOpen => crate::discovery::is_collision_scene(&cfg.input_dir),
            ExportGrassField => crate::discovery::is_render_scene(&cfg.out_dir),
            _ => true,
        };
        if !valid_source {
            hint(ui, if cfg.command == ExportCollisionOpen {
                "Select extracted collision data first."
            } else { "Select an extracted scene first." });
        }
        actions.start_extractor = primary(
            ui,
            cfg.command.label(),
            (tools.extractor_bin.is_some() || tools.extractor_csproj.is_some())
                && valid_source && !cfg.out_dir.is_file()
                && (!cfg.command.needs_game_config() || cfg.has_game_setup(tools)),
            false,
        );
    }
    job_status(ui, &runner.status, &runner.logs, &runner.progress);
}

fn draw_navigation(
    ui: &mut Ui,
    detected: &[PathBuf],
    cfg: &mut NavStudioConfig,
    runner: &NavStudioRunner,
    view: [f32; 4],
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    heading(ui, "Navigation mesh");
    let id = ui.make_persistent_id("export_navigation");
    let mut export = ui.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
    ui.add_enabled_ui(!runner.busy, |ui| {
        if choices(ui, &mut export, &[(false, "Build"), (true, "Export")]) {
            ui.data_mut(|d| d.insert_temp(id, export));
        }
        if !export {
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
            ui.separator();
            let scene = crate::discovery::is_render_scene(&cfg.scene_dir);
            let collision = crate::discovery::is_collision_scene(&cfg.collision_dir);
            if !scene { hint(ui, "Choose an extracted scene."); }
            if !collision { hint(ui, "Choose collision data or run Extract collision first."); }
            actions.start_navmesh_build = primary(ui, "Build navigation mesh",
                !runner.busy && scene && collision && !cfg.build_out_dir.is_file(), false);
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
            ui.separator();
            let ready = cfg.export_source_bin.is_file() && !cfg.export_out_file.is_dir();
            if !ready { hint(ui, "Choose a saved mesh and an export filename."); }
            if cfg.export_out_file.is_file() { hint(ui, "Exporting replaces the existing file."); }
            actions.start_navmesh_export =
                primary(ui, "Export navigation mesh", !runner.busy && ready, false);
        }
    });
    job_status(ui, &runner.status, &runner.logs, &runner.progress);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Pos2, Rect, Shape};
    use std::fs;

    #[test]
    fn compact_window_can_switch_from_area_selection_to_depth_and_export() {
        let ctx = egui::Context::default();
        apply_studio_theme(&ctx);
        let root = std::env::temp_dir().join(format!("studio_layout_{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let tools = DiscoveredTools {
            repo_root: root.clone(),
            renderer_bin: std::env::current_exe().ok(),
            dotnet: None,
            extractor_bin: None,
            extractor_csproj: None,
        };
        let mut cfg = RenderConfig::new(&root, tools.renderer_bin.clone());
        fs::create_dir_all(cfg.scene_dir.join("landscape")).unwrap();
        fs::write(cfg.scene_dir.join("manifest.json"), "{}").unwrap();
        fs::write(cfg.scene_dir.join("landscape/heightmap.u16"), []).unwrap();
        cfg.product = RenderProduct::Tiles;
        let mut live = LiveSpectacleState::new();
        live.picking_subrange = true;
        let mut nav = NavOverlayState::new(None);
        let mut browser = FileBrowserModal::new(root.clone());
        let mut extract = ExtractorUiConfig::new(&tools);
        let mut build = NavStudioConfig::new(&root);
        let source = MapSource::empty_gateway(root.clone());
        let mut tab = StudioTab::RtRender;
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(820., 540.));
        let mut frame = |events: Vec<Event>| {
            let mut actions = StudioUiActions::default();
            let output = ctx.run(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    draw_top_bar(
                        ctx,
                        &mut tab,
                        &source,
                        0,
                        100.,
                        1.,
                        60.,
                        0,
                        0,
                        0,
                        &mut true,
                        &mut true,
                        &mut false,
                        &mut nav,
                        &mut actions,
                    );
                    draw_left_inspector(
                        ctx,
                        &mut tab,
                        &source,
                        &mut String::new(),
                        &[],
                        &[],
                        &[],
                        &tools,
                        &mut nav,
                        &mut cfg,
                        &[],
                        None,
                        false,
                        false,
                        &mut live,
                        &mut extract,
                        &ExtractorRunner::new(),
                        &mut build,
                        &NavStudioRunner::new(),
                        &mut false,
                        &mut false,
                        &mut None,
                        &mut None,
                        [0.; 4],
                        &mut browser,
                        &mut actions,
                    );
                },
            );
            (output, actions)
        };
        let mut click = |label: &str| {
            let (output, _) = frame(vec![]);
            let pos = output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == label => {
                        let rect = t.galley.rect.translate(t.pos.to_vec2());
                        assert!(
                            screen.contains_rect(rect) && s.clip_rect.contains_rect(rect),
                            "{label} is clipped"
                        );
                        Some(rect.center())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing {label}"));
            let button = |pressed| Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            frame(vec![Event::PointerMoved(pos), button(true)]);
            frame(vec![button(false)]).1
        };
        click("Depth map");
        click("2K");
        click("16K");
        click("32K");
        let action = click("Export depth map");
        assert!(action.render_image && !action.start_rt_render);
        assert!(!live.picking_subrange);
        assert_eq!(cfg.image_filename().as_deref(), Some("depth_32768.png"));
        let args = cfg.build_image_args();
        assert!(args.windows(2).any(|a| a == ["--depth-map", "32768"]));
        for flag in [
            "--preview",
            "--tiles",
            "--pyramid",
            "--style",
            "--sun-samples",
        ] {
            assert!(!args.iter().any(|a| a == flag));
        }
        fs::remove_dir_all(&root).unwrap();
    }
}
