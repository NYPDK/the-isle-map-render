use crate::render_runner::{
    GpuDeviceInfo, GridPreset, LightingPreset, RenderConfig, RenderStyleMode,
};
use crate::discovery::DiscoveredTools;
use crate::encode::OutputFormat;
use crate::file_browser::{BrowseMode, BrowseTarget, FileBrowserModal};
use crate::live_spectacle::LiveSpectacleState;
use crate::map_source::{GATEWAY_LANDMARKS, Landmark, MapSource};
use crate::nav_overlay::{NavOverlayState, RoutePickSlot};
use crate::tools_runner::{
    ExtractorCommand, ExtractorRunner, ExtractorUiConfig, NavCoordChoice, NavExportFormat,
    NavStudioConfig, NavStudioRunner,
};
use std::path::{Path, PathBuf};

pub const TOP_BAR_HEIGHT: f32 = 38.0;
pub const INSPECTOR_WIDTH: f32 = 392.0;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StudioTab {
    MapNav,
    RtRender,
    ExtractExport,
    NavMeshStudio,
}

impl StudioTab {
    pub fn label(self) -> &'static str {
        match self {
            StudioTab::MapNav => "Map & Nav",
            StudioTab::RtRender => "RT Render",
            StudioTab::ExtractExport => "Extract",
            StudioTab::NavMeshStudio => "NavMesh",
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
    pub render_preview_png: bool,
    pub start_extractor: bool,
    pub stop_extractor: bool,
    pub start_navmesh_build: bool,
    pub start_navmesh_export: bool,
    pub refresh_discovery: bool,
}

pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    let mut v = egui::Visuals::dark();

    v.panel_fill = egui::Color32::from_rgba_unmultiplied(11, 17, 27, 228);
    v.window_fill = egui::Color32::from_rgba_unmultiplied(12, 18, 29, 236);
    v.faint_bg_color = egui::Color32::from_rgba_unmultiplied(20, 30, 46, 175);
    v.extreme_bg_color = egui::Color32::from_rgba_unmultiplied(7, 11, 18, 240);

    v.widgets.noninteractive.bg_fill = egui::Color32::from_rgba_unmultiplied(16, 24, 38, 190);
    v.widgets.noninteractive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(72, 118, 168, 65));
    v.widgets.noninteractive.fg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(206, 224, 242));

    v.widgets.inactive.bg_fill = egui::Color32::from_rgba_unmultiplied(24, 36, 56, 210);
    v.widgets.inactive.weak_bg_fill = egui::Color32::from_rgba_unmultiplied(22, 33, 50, 190);
    v.widgets.inactive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(84, 136, 190, 75));
    v.widgets.inactive.fg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(218, 234, 248));
    v.widgets.inactive.corner_radius = egui::CornerRadius::same(5);

    v.widgets.hovered.bg_fill = egui::Color32::from_rgba_unmultiplied(34, 54, 82, 230);
    v.widgets.hovered.weak_bg_fill = egui::Color32::from_rgba_unmultiplied(32, 50, 76, 220);
    v.widgets.hovered.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 189, 248));
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);
    v.widgets.hovered.corner_radius = egui::CornerRadius::same(5);

    v.widgets.active.bg_fill = egui::Color32::from_rgb(24, 128, 184);
    v.widgets.active.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(125, 224, 255));
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);
    v.widgets.active.corner_radius = egui::CornerRadius::same(5);

    v.selection.bg_fill = egui::Color32::from_rgba_unmultiplied(14, 132, 194, 195);
    v.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(125, 224, 255));
    v.window_corner_radius = egui::CornerRadius::same(8);
    v.window_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(84, 144, 204, 95));

    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    ctx.set_style(style);
}

pub fn glass_panel_frame(ctx: &egui::Context) -> egui::Frame {
    egui::Frame::window(&ctx.style())
        .fill(egui::Color32::from_rgba_unmultiplied(11, 17, 27, 222))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgba_unmultiplied(82, 138, 196, 85),
        ))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(10, 7))
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    let card_w = ui.max_rect().width().min(ui.available_width()).max(220.0);
    egui::Frame::NONE
        .fill(egui::Color32::from_rgba_unmultiplied(16, 24, 38, 206))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgba_unmultiplied(74, 124, 178, 72),
        ))
        .corner_radius(egui::CornerRadius::same(7))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            let inner_w = (card_w - 22.0).max(200.0);
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.label(
                egui::RichText::new(title)
                    .strong()
                    .size(12.5)
                    .color(egui::Color32::from_rgb(142, 212, 252)),
            );
            ui.add_space(4.0);
            add_contents(ui);
        });
    ui.add_space(6.0);
}

fn status_pill(ui: &mut egui::Ui, text: &str, ok: bool) {
    let (bg, fg) = if ok {
        (
            egui::Color32::from_rgba_unmultiplied(16, 128, 86, 120),
            egui::Color32::from_rgb(110, 242, 180),
        )
    } else {
        (
            egui::Color32::from_rgba_unmultiplied(165, 95, 18, 130),
            egui::Color32::from_rgb(252, 206, 108),
        )
    };
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).small().color(fg));
        });
}

fn truncated_combo(
    ui: &mut egui::Ui,
    id_salt: &str,
    width: f32,
    selected_text: impl Into<egui::WidgetText>,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let w = width.max(60.0);
    ui.allocate_ui_with_layout(
        egui::vec2(w, 20.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            ui.set_max_width(w);
            egui::ComboBox::from_id_salt(id_salt)
                .width(w)
                .truncate()
                .selected_text(selected_text)
                .show_ui(ui, add_contents);
        },
    );
}

fn path_row(
    ui: &mut egui::Ui,
    label: &str,
    path: &mut PathBuf,
    browse: &mut FileBrowserModal,
    target: BrowseTarget,
    mode: BrowseMode,
) -> bool {
    let mut edited = false;
    let row_w = ui.max_rect().width().min(ui.available_width());
    let spacing = ui.spacing().item_spacing.x;
    let label_w = 56.0;
    let browse_w = 58.0;
    let edit_w = (row_w - label_w - browse_w - spacing * 2.0 - 2.0).max(60.0);
    ui.horizontal(|ui| {
        ui.add_sized(
            egui::vec2(label_w, 20.0),
            egui::Label::new(egui::RichText::new(label).small()).truncate(),
        );
        let mut s = path.to_string_lossy().to_string();
        if ui
            .add_sized(
                egui::vec2(edit_w, 20.0),
                egui::TextEdit::singleline(&mut s).clip_text(true),
            )
            .changed()
        {
            *path = PathBuf::from(s);
            edited = true;
        }
        if ui
            .add_sized(egui::vec2(browse_w, 20.0), egui::Button::new("Browse").small())
            .clicked()
        {
            browse.open_for(target, mode, label, path);
        }
    });
    edited
}

#[allow(clippy::too_many_arguments)]
pub fn draw_top_bar(
    ctx: &egui::Context,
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
    ruler_mode: &mut bool,
    ruler_a: &mut Option<(f64, f64)>,
    ruler_b: &mut Option<(f64, f64)>,
    nav: &mut NavOverlayState,
    spectacle: &LiveSpectacleState,
    actions: &mut StudioUiActions,
) {
    let top_frame = egui::Frame::NONE
        .fill(egui::Color32::from_rgba_unmultiplied(9, 14, 23, 236))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgba_unmultiplied(72, 128, 186, 80),
        ))
        .inner_margin(egui::Margin::symmetric(10, 5));

    egui::TopBottomPanel::top("studio_top_bar")
        .exact_height(TOP_BAR_HEIGHT)
        .frame(top_frame)
        .show(ctx, |ui| {
            let bar_w = ui.available_width();
            ui.horizontal_centered(|ui| {
                // Studio brand + collapsible inspector toggle
                let insp_txt = if *inspector_open {
                    "Inspector [Tab]"
                } else {
                    "+ Studio [Tab]"
                };
                if ui.selectable_label(*inspector_open, insp_txt).clicked() {
                    *inspector_open = !*inspector_open;
                }
                ui.separator();
                let brand_txt = if bar_w >= 1060.0 {
                    "THE ISLE MAP STUDIO"
                } else {
                    "ISLE STUDIO"
                };
                ui.strong(
                    egui::RichText::new(brand_txt)
                        .size(12.5)
                        .color(egui::Color32::from_rgb(125, 220, 255)),
                );
                ui.label(
                    egui::RichText::new(format!("|  {}", source.map_name))
                        .size(12.0)
                        .color(egui::Color32::from_rgb(225, 238, 252)),
                );

                let res_txt = if screen_cm_per_px >= 100.0 {
                    format!("{:.2} m/px", screen_cm_per_px * 0.01)
                } else {
                    format!("{:.1} cm/px", screen_cm_per_px)
                };
                if bar_w >= 1220.0 {
                    ui.label(
                        egui::RichText::new(format!(
                            "{res_txt}  |  z{target_z}/{}  |  {:.0}%  |  {fps:.0} FPS  |  VRAM {cache_mb_used} MB ({res_tiles}t{})",
                            source.max_zoom,
                            cam_zoom * 100.0,
                            if inflight > 0 {
                                format!(" +{inflight}")
                            } else {
                                String::new()
                            }
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(154, 192, 224)),
                    );
                } else if bar_w >= 920.0 {
                    ui.label(
                        egui::RichText::new(format!("{res_txt} | z{target_z} | {fps:.0} FPS"))
                            .small()
                            .color(egui::Color32::from_rgb(154, 192, 224)),
                    );
                }

                if spectacle.active {
                    status_pill(ui, "RT LIVE", true);
                }

                // Right-aligned quick map tool toggles
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Hide [H]").clicked() {
                        *show_hud = false;
                    }
                    if ui.small_button("Full [F]").clicked() {
                        actions.toggle_fullscreen = true;
                    }
                    if ui.small_button("Snap").on_hover_text("Save viewport PNG (Ctrl+S)").clicked() {
                        actions.take_snapshot = true;
                    }
                    if ui.small_button("Reload").on_hover_text("Re-scan tile cache (F5)").clicked() {
                        actions.reload_tiles = true;
                    }
                    if ui.small_button("Reset [R]").clicked() {
                        actions.fly_landmark = Some(&GATEWAY_LANDMARKS[0]);
                    }
                    if ui
                        .selectable_label(
                            nav.show_route_panel || nav.has_route_or_pins(),
                            "Route [P]",
                        )
                        .clicked()
                    {
                        nav.show_route_panel = !nav.show_route_panel;
                        if nav.show_route_panel && nav.start_world.is_none() {
                            nav.pick_slot = Some(RoutePickSlot::Start);
                            *ruler_mode = false;
                        } else if !nav.show_route_panel {
                            nav.pick_slot = None;
                        }
                    }
                    let nav_lbl = if nav.loading { "Nav..." } else { "Nav [N]" };
                    if ui.selectable_label(nav.show_navmesh, nav_lbl).clicked() {
                        nav.show_navmesh = !nav.show_navmesh;
                    }
                    if ui
                        .selectable_label(*ruler_mode || ruler_a.is_some(), "Ruler [M]")
                        .clicked()
                    {
                        if ruler_a.is_some() {
                            *ruler_a = None;
                            *ruler_b = None;
                            *ruler_mode = false;
                        } else {
                            *ruler_mode = true;
                            nav.pick_slot = None;
                        }
                    }
                    if ui.selectable_label(*show_grid, "Grid [G]").clicked() {
                        *show_grid = !*show_grid;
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
    let side_frame = egui::Frame::NONE
        .fill(egui::Color32::from_rgba_unmultiplied(11, 17, 27, 232))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgba_unmultiplied(76, 132, 192, 82),
        ))
        .inner_margin(egui::Margin::symmetric(10, 8));

    let resp = egui::SidePanel::left("studio_inspector_panel")
        .resizable(true)
        .default_width(INSPECTOR_WIDTH)
        .min_width(340.0)
        .max_width(560.0)
        .frame(side_frame)
        .show(ctx, |ui| {
            // 4 crisp workspace tabs
            ui.horizontal(|ui| {
                for tab in [
                    StudioTab::MapNav,
                    StudioTab::RtRender,
                    StudioTab::ExtractExport,
                    StudioTab::NavMeshStudio,
                ] {
                    let selected = *active_tab == tab;
                    let text = egui::RichText::new(tab.label()).size(12.0).color(if selected {
                        egui::Color32::WHITE
                    } else {
                        egui::Color32::from_rgb(172, 198, 224)
                    });
                    if ui.selectable_label(selected, text).clicked() {
                        *active_tab = tab;
                    }
                }
            });
            ui.add_space(4.0);
            ui.separator();
            ui.add_space(4.0);

            // Lock inner content width strictly to the SidePanel's visible viewport (minus scrollbar reserve)
            // so no child widget can ever blow out ScrollArea width and clip cards on the right edge!
            let panel_inner_w = ui.available_width();
            let content_w = (panel_inner_w - 14.0).max(260.0);
            let rt_footer_reserve = if *active_tab == StudioTab::RtRender {
                96.0
            } else {
                0.0
            };
            let scroll_max_h = (ui.available_height() - rt_footer_reserve).max(140.0);

            egui::ScrollArea::vertical()
                .max_height(scroll_max_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_min_width(content_w);
                    ui.set_max_width(content_w);
                    match *active_tab {
                        StudioTab::MapNav => draw_map_nav_tab(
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
                        StudioTab::RtRender => draw_render_tab(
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
                        ),
                        StudioTab::ExtractExport => draw_extract_tab(
                            ui,
                            tools,
                            extractor_cfg,
                            extractor_runner,
                            current_view_bounds_cm,
                            browser,
                            actions,
                        ),
                        StudioTab::NavMeshStudio => draw_navmesh_studio_tab(
                            ui,
                            discovered_navmeshes,
                            nav_studio_cfg,
                            nav_studio_runner,
                            current_view_bounds_cm,
                            browser,
                            actions,
                        ),
                    }
                });

            // Always-visible pinned action footer on RT Render tab (never hidden below scroll fold!)
            if *active_tab == StudioTab::RtRender {
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(5.0);
                draw_render_action_footer(ui, panel_inner_w, render_running, spectacle, actions);
            }
        });
    resp.response.rect.width()
}

#[allow(clippy::too_many_arguments)]
fn draw_map_nav_tab(
    ui: &mut egui::Ui,
    source: &MapSource,
    map_path_input: &mut String,
    discovered_maps: &[PathBuf],
    nav: &mut NavOverlayState,
    show_grid: &mut bool,
    ruler_mode: &mut bool,
    ruler_a: &mut Option<(f64, f64)>,
    ruler_b: &mut Option<(f64, f64)>,
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    section_card(ui, "Map Source", |ui| {
        if !discovered_maps.is_empty() {
            let row_w = ui.max_rect().width().min(ui.available_width());
            let spacing = ui.spacing().item_spacing.x;
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(56.0, 20.0),
                    egui::Label::new(egui::RichText::new("Detected:").small()),
                );
                truncated_combo(
                    ui,
                    "detected_maps_combo",
                    row_w - 56.0 - spacing,
                    source.map_name.as_str(),
                    |ui| {
                        for p in discovered_maps {
                            let lbl = p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("map");
                            if ui.selectable_label(source.root == *p, lbl).clicked() {
                                *map_path_input = p.to_string_lossy().to_string();
                                actions.load_map_path = Some(p.clone());
                            }
                        }
                    },
                );
            });
        }
        {
            let row_w = ui.max_rect().width().min(ui.available_width());
            let spacing = ui.spacing().item_spacing.x;
            let edit_w = (row_w - 58.0 - 46.0 - spacing * 2.0 - 2.0).max(60.0);
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(edit_w, 20.0),
                    egui::TextEdit::singleline(map_path_input).clip_text(true),
                );
                if ui
                    .add_sized(egui::vec2(58.0, 20.0), egui::Button::new("Browse").small())
                    .clicked()
                {
                    browser.open_for(
                        BrowseTarget::MapSource,
                        BrowseMode::Any,
                        "Open Map Directory or Image",
                        Path::new(map_path_input.as_str()),
                    );
                }
                if ui
                    .add_sized(egui::vec2(46.0, 20.0), egui::Button::new("Open").small())
                    .clicked()
                {
                    actions.load_map_path = Some(PathBuf::from(map_path_input.trim()));
                }
            });
        }
        ui.label(
            egui::RichText::new(format!(
                "{}x{} px  |  {:.2} cm/px  |  grid {}x{} (z0..z{})  |  {}",
                source.total_width,
                source.total_height,
                source.cm_per_pixel,
                source.grid,
                source.grid,
                source.max_zoom,
                source.format.to_ascii_uppercase()
            ))
            .small()
            .color(egui::Color32::from_rgb(160, 198, 230)),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Reload Tiles [F5]").clicked() {
                actions.reload_tiles = true;
            }
            if ui.small_button("Rescan Folders").clicked() {
                actions.refresh_discovery = true;
            }
            if ui.small_button("Snapshot [Ctrl+S]").clicked() {
                actions.take_snapshot = true;
            }
        });
    });

    section_card(ui, "Gateway Landmarks", |ui| {
        ui.horizontal_wrapped(|ui| {
            for lm in GATEWAY_LANDMARKS {
                if ui.small_button(lm.name).clicked() {
                    actions.fly_landmark = Some(lm);
                }
            }
        });
    });

    section_card(ui, "NavMesh & Water-Aware Route", |ui| {
        nav.draw_navmesh_section(ui);
        ui.separator();
        nav.draw_route_section(ui);
    });

    section_card(ui, "Canvas Overlays", |ui| {
        ui.horizontal(|ui| {
            ui.checkbox(show_grid, "World Grid [G]");
            let ruler_active = *ruler_mode || ruler_a.is_some();
            if ui.selectable_label(ruler_active, "Distance Ruler [M]").clicked() {
                if ruler_a.is_some() {
                    *ruler_a = None;
                    *ruler_b = None;
                    *ruler_mode = false;
                } else {
                    *ruler_mode = true;
                    nav.pick_slot = None;
                }
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_render_tab(
    ui: &mut egui::Ui,
    tools: &DiscoveredTools,
    discovered_scenes: &[PathBuf],
    cfg: &mut RenderConfig,
    gpu_devices: &[GpuDeviceInfo],
    gpu_probe_error: Option<&str>,
    probing_gpus: bool,
    spectacle: &mut LiveSpectacleState,
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    // 1. Native Vulkan RT Renderer & GPU Device card
    section_card(ui, "Native Vulkan RT Engine", |ui| {
        let bin_ok = cfg.renderer_bin.is_file() || tools.renderer_bin.is_some();
        let has_rt_gpu = gpu_devices.iter().any(|d| d.is_discrete && d.has_hw_rt);
        ui.horizontal_wrapped(|ui| {
            status_pill(
                ui,
                if bin_ok { "Renderer Ready" } else { "Renderer Missing" },
                bin_ok,
            );
            if !gpu_devices.is_empty() {
                status_pill(
                    ui,
                    if has_rt_gpu { "Hardware RT" } else { "Raster Fallback" },
                    has_rt_gpu,
                );
            }
        });
        path_row(
            ui,
            "Renderer:",
            &mut cfg.renderer_bin,
            browser,
            BrowseTarget::RendererBin,
            BrowseMode::File,
        );

        let row_w = ui.max_rect().width().min(ui.available_width());
        let spacing = ui.spacing().item_spacing.x;
        let label_w = 56.0;
        let refresh_w = 58.0;
        ui.horizontal(|ui| {
            ui.add_sized(
                egui::vec2(label_w, 20.0),
                egui::Label::new(egui::RichText::new("GPU:").small()),
            );
            let selected_text = if cfg.device_id == "auto" {
                gpu_devices
                    .iter()
                    .find(|d| d.recommended)
                    .map(|d| format!("Auto: {}", d.name))
                    .unwrap_or_else(|| "Auto (Discrete RT GPU)".to_string())
            } else {
                gpu_devices
                    .iter()
                    .find(|d| d.id == cfg.device_id)
                    .map(|d| d.display_label())
                    .unwrap_or_else(|| cfg.device_id.clone())
            };
            let combo_w = (row_w - label_w - refresh_w - spacing * 2.0 - 2.0).max(80.0);
            truncated_combo(ui, "rt_gpu_combo", combo_w, selected_text, |ui| {
                ui.selectable_value(
                    &mut cfg.device_id,
                    "auto".to_string(),
                    "Auto (Discrete RT GPU Only)",
                );
                for d in gpu_devices {
                    let txt = if d.is_igpu {
                        egui::RichText::new(d.display_label())
                            .color(egui::Color32::from_rgb(252, 200, 90))
                    } else if d.is_discrete {
                        egui::RichText::new(d.display_label())
                            .color(egui::Color32::from_rgb(115, 240, 175))
                    } else {
                        egui::RichText::new(d.display_label())
                    };
                    ui.selectable_value(&mut cfg.device_id, d.id.clone(), txt);
                }
            });
            let refresh_lbl = if probing_gpus { "Probe..." } else { "Refresh" };
            if ui
                .add_enabled(
                    !probing_gpus,
                    egui::Button::new(refresh_lbl)
                        .small()
                        .min_size(egui::vec2(refresh_w, 20.0)),
                )
                .on_hover_text("Query available Vulkan/DX12/Metal GPUs (--list-devices)")
                .clicked()
            {
                actions.probe_gpu_devices = true;
            }
        });

        if let Some(sel) = gpu_devices.iter().find(|d| d.id == cfg.device_id) {
            if sel.is_igpu {
                ui.label(
                    egui::RichText::new(
                        "WARNING: Integrated GPU selected. Renderer enforces discrete GPUs; switch to Auto or your discrete card.",
                    )
                    .small()
                    .color(egui::Color32::from_rgb(255, 188, 72)),
                );
            }
        }
        if let Some(err) = gpu_probe_error {
            ui.label(
                egui::RichText::new(format!("GPU probe: {err}"))
                    .small()
                    .color(egui::Color32::from_rgb(252, 145, 130)),
            );
        }
    });

    // 2. Scene & Output paths
    section_card(ui, "Scene & Output", |ui| {
        if !discovered_scenes.is_empty() {
            let row_w = ui.max_rect().width().min(ui.available_width());
            let spacing = ui.spacing().item_spacing.x;
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(56.0, 20.0),
                    egui::Label::new(egui::RichText::new("Detected:").small()),
                );
                let sel_scene = cfg
                    .scene_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("scene")
                    .to_string();
                truncated_combo(
                    ui,
                    "detected_scene_combo",
                    row_w - 56.0 - spacing,
                    sel_scene,
                    |ui| {
                        for sc in discovered_scenes {
                            let lbl = sc.file_name().and_then(|s| s.to_str()).unwrap_or("scene");
                            if ui.selectable_value(&mut cfg.scene_dir, sc.clone(), lbl).clicked() {
                                cfg.sync_default_out_dir(&tools.repo_root);
                            }
                        }
                    },
                );
            });
        }
        if path_row(
            ui,
            "Scene:",
            &mut cfg.scene_dir,
            browser,
            BrowseTarget::RenderSceneDir,
            BrowseMode::Directory,
        ) {
            cfg.sync_default_out_dir(&tools.repo_root);
        }
        if path_row(
            ui,
            "Output:",
            &mut cfg.out_dir,
            browser,
            BrowseTarget::RenderOutDir,
            BrowseMode::Directory,
        ) {
            cfg.out_dir_customized = true;
        }
    });

    // 3. Resolution, Ray Tracing & Quality
    section_card(ui, "Grid, Resolution & Ray Tracing", |ui| {
        let row_w = ui.max_rect().width().min(ui.available_width());
        let spacing = ui.spacing().item_spacing.x;
        ui.horizontal(|ui| {
            ui.add_sized(
                egui::vec2(38.0, 20.0),
                egui::Label::new(egui::RichText::new("Grid:").small()),
            );
            truncated_combo(
                ui,
                "grid_preset_combo",
                row_w - 38.0 - spacing,
                cfg.grid_preset.label(),
                |ui| {
                    for preset in [
                        GridPreset::FastPreview4,
                        GridPreset::Medium16,
                        GridPreset::High38,
                        GridPreset::Ultra75,
                        GridPreset::Custom,
                    ] {
                        if ui
                            .selectable_label(cfg.grid_preset == preset, preset.label())
                            .clicked()
                        {
                            cfg.grid_preset = preset;
                            if let Some(g) = preset.grid_value() {
                                cfg.grid = g;
                                cfg.sync_default_out_dir(&tools.repo_root);
                            }
                        }
                    }
                },
            );
        });

        if cfg.grid_preset == GridPreset::Custom {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Custom Grid N x N:").small());
                if ui.add(egui::DragValue::new(&mut cfg.grid).range(1..=128)).changed() {
                    cfg.sync_default_out_dir(&tools.repo_root);
                }
            });
        }

        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Tile px:").small());
            for sz in [1024u32, 2048, 4096] {
                if ui.selectable_value(&mut cfg.tile_size, sz, format!("{sz}")).clicked() {
                    cfg.sync_default_out_dir(&tools.repo_root);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Style:").small());
            for st in [
                RenderStyleMode::Realistic,
                RenderStyleMode::Topographic,
                RenderStyleMode::Unlit,
            ] {
                ui.selectable_value(&mut cfg.style_mode, st, st.label());
            }
        });

        ui.checkbox(&mut cfg.use_rt, "Hardware RT (Shadows + GI + Water)");
        if cfg.use_rt {
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(68.0, 18.0),
                    egui::Label::new(egui::RichText::new("Sun Rays:").small()),
                );
                ui.add(egui::Slider::new(&mut cfg.sun_samples, 4..=16));
            });
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(68.0, 18.0),
                    egui::Label::new(egui::RichText::new("GI Bounces:").small()),
                );
                ui.add(egui::Slider::new(&mut cfg.gi_samples, 8..=32));
            });
        }

        let total_px = (cfg.grid as u64) * (cfg.tile_size as u64);
        let gp = (total_px as f64 * total_px as f64) / 1e9;
        let cm_px = 1_219_200.0 / total_px.max(1) as f64;
        ui.label(
            egui::RichText::new(format!(
                "Full Map: {total_px}x{total_px} px ({gp:.2} GP)  |  {cm_px:.1} cm/px  |  {} tiles",
                cfg.grid * cfg.grid
            ))
            .small()
            .color(egui::Color32::from_rgb(154, 198, 232)),
        );
    });

    // 4. Lighting Preset & Controls
    section_card(ui, "Lighting & Atmosphere", |ui| {
        ui.horizontal_wrapped(|ui| {
            for p in [
                LightingPreset::Reference,
                LightingPreset::GoldenHour,
                LightingPreset::Dramatic,
                LightingPreset::Overcast,
                LightingPreset::Custom,
            ] {
                if ui
                    .selectable_label(cfg.lighting_preset == p, p.label())
                    .clicked()
                {
                    cfg.lighting_preset = p;
                    if p != LightingPreset::Custom {
                        let (e, a, x, s) = p.defaults();
                        cfg.sun_elevation = e;
                        cfg.sun_azimuth = a;
                        cfg.exposure = x;
                        cfg.saturation = s;
                    }
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Sun Elev:").small());
            if ui
                .add(egui::Slider::new(&mut cfg.sun_elevation, 8.0..=85.0).suffix(" deg"))
                .changed()
            {
                cfg.lighting_preset = LightingPreset::Custom;
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Sun Azim:").small());
            if ui
                .add(egui::Slider::new(&mut cfg.sun_azimuth, 0.0..=360.0).suffix(" deg"))
                .changed()
            {
                cfg.lighting_preset = LightingPreset::Custom;
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Exposure:").small());
            if ui
                .add(egui::Slider::new(&mut cfg.exposure, 0.80..=3.20).fixed_decimals(2))
                .changed()
            {
                cfg.lighting_preset = LightingPreset::Custom;
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Saturation:").small());
            if ui
                .add(egui::Slider::new(&mut cfg.saturation, 0.60..=1.50).fixed_decimals(2))
                .changed()
            {
                cfg.lighting_preset = LightingPreset::Custom;
            }
        });
    });

    // 5. Output Format, Sub-Range & Streaming Options
    section_card(ui, "Format, Foliage & Live Streaming", |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Format:").small());
            for fmt in [OutputFormat::Jxl, OutputFormat::Png] {
                ui.selectable_value(&mut cfg.output_format, fmt, fmt.label());
            }
        });
        if cfg.output_format == OutputFormat::Jxl {
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(56.0, 18.0),
                    egui::Label::new(egui::RichText::new("JXL Dist:").small()),
                );
                ui.add(egui::Slider::new(&mut cfg.jxl_distance, 0.5..=2.5).fixed_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(56.0, 18.0),
                    egui::Label::new(egui::RichText::new("Effort:").small()),
                );
                ui.add(egui::Slider::new(&mut cfg.jxl_effort, 1..=9));
            });
        }

        {
            let row_w = ui.max_rect().width().min(ui.available_width());
            let spacing = ui.spacing().item_spacing.x;
            let label_w = 38.0;
            let pick_w = 68.0;
            let all_w = if cfg.tile_range.is_empty() { 0.0 } else { 32.0 + spacing };
            let edit_w = (row_w - label_w - pick_w - all_w - spacing * 2.0 - 2.0).max(60.0);
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(label_w, 20.0),
                    egui::Label::new(egui::RichText::new("Tiles:").small()),
                );
                ui.add_sized(
                    egui::vec2(edit_w, 20.0),
                    egui::TextEdit::singleline(&mut cfg.tile_range)
                        .hint_text("all (or x0,y0..x1,y1)")
                        .clip_text(true),
                );
                let pick_lbl = if spectacle.picking_subrange {
                    "Drag..."
                } else {
                    "Pick Map"
                };
                if ui
                    .add_sized(
                        egui::vec2(pick_w, 20.0),
                        egui::Button::new(pick_lbl)
                            .small()
                            .selected(spectacle.picking_subrange),
                    )
                    .on_hover_text("Click and drag on the map canvas to select a tile sub-region")
                    .clicked()
                {
                    spectacle.picking_subrange = !spectacle.picking_subrange;
                    spectacle.subrange_drag_a = None;
                    spectacle.subrange_drag_b = None;
                }
                if !cfg.tile_range.is_empty()
                    && ui
                        .add_sized(egui::vec2(32.0, 20.0), egui::Button::new("All").small())
                        .clicked()
                {
                    cfg.tile_range.clear();
                    spectacle.selected_subrange = None;
                }
            });
        }

        ui.horizontal(|ui| {
            ui.checkbox(&mut cfg.grass, "UE5 Grass");
            if cfg.grass {
                ui.add(
                    egui::Slider::new(&mut cfg.grass_density, 0.25..=1.50)
                        .fixed_decimals(2)
                        .suffix("x"),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut cfg.resume, "Resume");
            ui.checkbox(&mut cfg.auto_build_pyramid, "Auto-Build Pyramid");
            ui.checkbox(&mut spectacle.follow_active_tile, "Follow Tile");
        });
    });
}

fn draw_render_action_footer(
    ui: &mut egui::Ui,
    panel_inner_w: f32,
    render_running: bool,
    spectacle: &LiveSpectacleState,
    actions: &mut StudioUiActions,
) {
    let btn_w = panel_inner_w.max(200.0);
    if render_running {
        if ui
            .add_sized(
                egui::vec2(btn_w, 34.0),
                egui::Button::new(
                    egui::RichText::new("STOP RT RENDER")
                        .strong()
                        .color(egui::Color32::WHITE),
                )
                .fill(egui::Color32::from_rgb(190, 44, 54)),
            )
            .clicked()
        {
            actions.stop_rt_render = true;
        }
    } else if ui
        .add_sized(
            egui::vec2(btn_w, 34.0),
            egui::Button::new(
                egui::RichText::new("START VULKAN RT RENDER")
                    .strong()
                    .color(egui::Color32::from_rgb(8, 16, 26)),
            )
            .fill(egui::Color32::from_rgb(56, 189, 248)),
        )
        .clicked()
    {
        actions.start_rt_render = true;
    }

    ui.add_space(5.0);
    ui.horizontal(|ui| {
        let spacing = ui.spacing().item_spacing.x;
        let half = ((btn_w - spacing) * 0.5).max(80.0);
        if ui
            .add_enabled(
                !spectacle.pyramid_busy && !render_running,
                egui::Button::new(if spectacle.pyramid_busy {
                    "Building..."
                } else {
                    "Build Pyramid"
                })
                .min_size(egui::vec2(half, 28.0)),
            )
            .on_hover_text("Generate z{max-1}..z0 mip pyramid + overview.png in native Rust")
            .clicked()
        {
            actions.build_pyramid = true;
        }
        if ui
            .add_enabled(
                !render_running,
                egui::Button::new("4K Preview PNG").min_size(egui::vec2(half, 28.0)),
            )
            .on_hover_text("Render a fast whole-island 4096x4096 preview PNG and open it")
            .clicked()
        {
            actions.render_preview_png = true;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_extract_tab(
    ui: &mut egui::Ui,
    tools: &DiscoveredTools,
    cfg: &mut ExtractorUiConfig,
    runner: &ExtractorRunner,
    current_view_bounds_cm: [f32; 4],
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    section_card(ui, "UE5 Pak Extractor Toolchain", |ui| {
        let has_bin = tools.extractor_bin.is_some();
        let has_dotnet = cfg.dotnet_path.is_file() || tools.dotnet.is_some();
        ui.horizontal(|ui| {
            if has_bin {
                status_pill(ui, "Bundled Binary Ready", true);
            } else {
                status_pill(
                    ui,
                    if has_dotnet { ".NET SDK Ready" } else { ".NET Missing" },
                    has_dotnet,
                );
            }
            status_pill(
                ui,
                if tools.extractor_csproj.is_some() {
                    "Project Found"
                } else {
                    "No .csproj"
                },
                tools.extractor_csproj.is_some(),
            );
        });
        if !has_bin {
            path_row(
                ui,
                "dotnet:",
                &mut cfg.dotnet_path,
                browser,
                BrowseTarget::DotnetExe,
                BrowseMode::File,
            );
        }
    });

    section_card(ui, "Command & Options", |ui| {
        ui.horizontal_wrapped(|ui| {
            for cmd in [
                ExtractorCommand::Extract,
                ExtractorCommand::ExportGrassField,
                ExtractorCommand::ExtractCollision,
                ExtractorCommand::ExportOpen,
                ExtractorCommand::ExportCollisionOpen,
            ] {
                if ui.selectable_label(cfg.command == cmd, cmd.label()).clicked() {
                    cfg.command = cmd;
                    // Sensible default out dir per mode
                    match cmd {
                        ExtractorCommand::Extract | ExtractorCommand::ExportGrassField => {
                            cfg.out_dir = tools.repo_root.join("extracted").join("gateway");
                        }
                        ExtractorCommand::ExtractCollision => {
                            cfg.out_dir =
                                tools.repo_root.join("extracted").join("gateway_collision");
                        }
                        ExtractorCommand::ExportOpen => {
                            cfg.input_dir = tools.repo_root.join("extracted").join("gateway");
                            cfg.out_dir = tools.repo_root.join("exported").join("gateway_open");
                        }
                        ExtractorCommand::ExportCollisionOpen => {
                            cfg.input_dir =
                                tools.repo_root.join("extracted").join("gateway_collision");
                            cfg.out_dir = tools
                                .repo_root
                                .join("exported")
                                .join("gateway_collision_open");
                        }
                    }
                }
            }
        });
        ui.add_space(4.0);

        if cfg.command.needs_game_config() {
            path_row(
                ui,
                "Config:",
                &mut cfg.config_path,
                browser,
                BrowseTarget::ExtractorConfig,
                BrowseMode::File,
            );
            {
                let row_w = ui.max_rect().width().min(ui.available_width());
                let spacing = ui.spacing().item_spacing.x;
                let edit_w = (row_w - 56.0 - spacing - 2.0).max(80.0);
                ui.horizontal(|ui| {
                    ui.add_sized(
                        egui::vec2(56.0, 20.0),
                        egui::Label::new(egui::RichText::new("Map:").small()),
                    );
                    ui.add_sized(
                        egui::vec2(edit_w, 20.0),
                        egui::TextEdit::singleline(&mut cfg.map_path).clip_text(true),
                    );
                });
            }
            path_row(
                ui,
                "Out Dir:",
                &mut cfg.out_dir,
                browser,
                BrowseTarget::ExtractorOutDir,
                BrowseMode::Directory,
            );
            if cfg.command == ExtractorCommand::Extract {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Prop Tex:").small());
                    ui.add(egui::DragValue::new(&mut cfg.max_tex_size).range(256..=4096));
                    ui.label(egui::RichText::new("Terrain Tex:").small());
                    ui.add(egui::DragValue::new(&mut cfg.landscape_tex_size).range(512..=4096));
                });
                ui.checkbox(&mut cfg.no_grass, "Skip grass scatter (--no-grass)");
            }
        } else {
            path_row(
                ui,
                "Input:",
                &mut cfg.input_dir,
                browser,
                BrowseTarget::ExtractorInputDir,
                BrowseMode::Directory,
            );
            path_row(
                ui,
                "Output:",
                &mut cfg.out_dir,
                browser,
                BrowseTarget::ExtractorOutDir,
                BrowseMode::Directory,
            );
            {
                let row_w = ui.max_rect().width().min(ui.available_width());
                let spacing = ui.spacing().item_spacing.x;
                let edit_w = (row_w - 56.0 - 68.0 - spacing * 2.0 - 2.0).max(60.0);
                ui.horizontal(|ui| {
                    ui.add_sized(
                        egui::vec2(56.0, 20.0),
                        egui::Label::new(egui::RichText::new("Bounds:").small()),
                    );
                    ui.add_sized(
                        egui::vec2(edit_w, 20.0),
                        egui::TextEdit::singleline(&mut cfg.bounds)
                            .hint_text("min_x,min_y,max_x,max_y")
                            .clip_text(true),
                    );
                    if ui
                        .add_sized(egui::vec2(68.0, 20.0), egui::Button::new("Map View").small())
                        .clicked()
                    {
                        cfg.bounds = format!(
                            "{:.0},{:.0},{:.0},{:.0}",
                            current_view_bounds_cm[0],
                            current_view_bounds_cm[1],
                            current_view_bounds_cm[2],
                            current_view_bounds_cm[3]
                        );
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Mesh:").small());
                ui.selectable_value(&mut cfg.mesh_format, "glb".into(), "GLB");
                ui.selectable_value(&mut cfg.mesh_format, "obj".into(), "OBJ");
                ui.separator();
                ui.label(egui::RichText::new("Inst:").small());
                ui.selectable_value(&mut cfg.instance_format, "csv".into(), "CSV");
                ui.selectable_value(&mut cfg.instance_format, "jsonl".into(), "JSONL");
            });
            if cfg.command == ExtractorCommand::ExportOpen {
                ui.checkbox(&mut cfg.no_grass, "Exclude grass (--no-grass)");
                ui.checkbox(&mut cfg.scene_glb, "Assemble scene.glb (--scene-glb)");
                ui.checkbox(&mut cfg.embed_textures, "Embed textures (--embed-textures)");
            } else {
                ui.checkbox(&mut cfg.solid_only, "Solid only (--solid-only)");
                ui.checkbox(&mut cfg.water_only, "Water only (--water-only)");
                ui.checkbox(&mut cfg.baked_collision, "Baked scene (--baked)");
            }
        }

        ui.add_space(6.0);
        if runner.running {
            if ui
                .add_sized(
                    egui::vec2(ui.available_width(), 30.0),
                    egui::Button::new(egui::RichText::new("Stop Extractor").color(egui::Color32::WHITE))
                        .fill(egui::Color32::from_rgb(185, 44, 54)),
                )
                .clicked()
            {
                actions.stop_extractor = true;
            }
        } else if ui
            .add_sized(
                egui::vec2(ui.available_width(), 30.0),
                egui::Button::new(
                    egui::RichText::new(format!("Run {}", cfg.command.label()))
                        .strong()
                        .color(egui::Color32::from_rgb(8, 16, 26)),
                )
                .fill(egui::Color32::from_rgb(56, 189, 248)),
            )
            .clicked()
        {
            actions.start_extractor = true;
        }
    });

    section_card(ui, "Extractor Log", |ui| {
        ui.label(
            egui::RichText::new(&runner.status)
                .small()
                .color(egui::Color32::from_rgb(155, 224, 190)),
        );
        egui::ScrollArea::vertical()
            .id_salt("extractor_log_scroll")
            .max_height(150.0)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &runner.logs {
                    ui.label(egui::RichText::new(line).monospace().size(10.5));
                }
            });
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_navmesh_studio_tab(
    ui: &mut egui::Ui,
    discovered_navmeshes: &[PathBuf],
    cfg: &mut NavStudioConfig,
    runner: &NavStudioRunner,
    current_view_bounds_cm: [f32; 4],
    browser: &mut FileBrowserModal,
    actions: &mut StudioUiActions,
) {
    section_card(ui, "Build NavMesh (In-Process Rust)", |ui| {
        path_row(
            ui,
            "Scene:",
            &mut cfg.scene_dir,
            browser,
            BrowseTarget::NavSceneDir,
            BrowseMode::Directory,
        );
        path_row(
            ui,
            "Collision:",
            &mut cfg.collision_dir,
            browser,
            BrowseTarget::NavCollisionDir,
            BrowseMode::Directory,
        );
        path_row(
            ui,
            "Out Dir:",
            &mut cfg.build_out_dir,
            browser,
            BrowseTarget::NavBuildOutDir,
            BrowseMode::Directory,
        );
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Cell Size:").small());
            ui.add(egui::Slider::new(&mut cfg.cell_size_cm, 25.0..=150.0).suffix(" cm"));
        });
        ui.checkbox(&mut cfg.export_obj_on_build, "Also export navmesh.obj");
        if ui
            .add_enabled(
                !runner.busy,
                egui::Button::new(
                    egui::RichText::new(if runner.busy {
                        "Working..."
                    } else {
                        "Build NavMesh & Reload Live"
                    })
                    .strong()
                    .color(egui::Color32::from_rgb(8, 16, 26)),
                )
                .fill(egui::Color32::from_rgb(52, 211, 153))
                .min_size(egui::vec2(ui.available_width() - 2.0, 30.0)),
            )
            .clicked()
        {
            actions.start_navmesh_build = true;
        }
    });

    section_card(ui, "Export Open Format", |ui| {
        if !discovered_navmeshes.is_empty() {
            let row_w = ui.max_rect().width().min(ui.available_width());
            let spacing = ui.spacing().item_spacing.x;
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(56.0, 20.0),
                    egui::Label::new(egui::RichText::new("Detected:").small()),
                );
                let sel_nav = cfg
                    .export_source_bin
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("navmesh.bin")
                    .to_string();
                truncated_combo(ui, "nav_bin_combo", row_w - 56.0 - spacing, sel_nav, |ui| {
                    for p in discovered_navmeshes {
                        let lbl = p.to_string_lossy().to_string();
                        ui.selectable_value(&mut cfg.export_source_bin, p.clone(), lbl);
                    }
                });
            });
        }
        path_row(
            ui,
            "NavMesh:",
            &mut cfg.export_source_bin,
            browser,
            BrowseTarget::NavSourceBin,
            BrowseMode::File,
        );
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Format:").small());
            for fmt in [
                NavExportFormat::Glb,
                NavExportFormat::Obj,
                NavExportFormat::Geojson,
                NavExportFormat::Json,
            ] {
                if ui
                    .selectable_label(cfg.export_format == fmt, fmt.ext().to_ascii_uppercase())
                    .clicked()
                {
                    cfg.export_format = fmt;
                    cfg.export_out_file.set_extension(fmt.ext());
                }
            }
        });
        {
            let row_w = ui.max_rect().width().min(ui.available_width());
            let spacing = ui.spacing().item_spacing.x;
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(56.0, 20.0),
                    egui::Label::new(egui::RichText::new("Coords:").small()),
                );
                truncated_combo(
                    ui,
                    "nav_coords_combo",
                    row_w - 56.0 - spacing,
                    cfg.export_coords.label(),
                    |ui| {
                        for c in [
                            NavCoordChoice::GltfMeters,
                            NavCoordChoice::UeMeters,
                            NavCoordChoice::UeCm,
                        ] {
                            ui.selectable_value(&mut cfg.export_coords, c, c.label());
                        }
                    },
                );
            });
        }
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut cfg.exclude_ocean, "No Ocean (--no-ocean)");
            ui.checkbox(&mut cfg.include_portals, "Portals");
        });
        {
            let row_w = ui.max_rect().width().min(ui.available_width());
            let spacing = ui.spacing().item_spacing.x;
            let edit_w = (row_w - 56.0 - 68.0 - spacing * 2.0 - 2.0).max(60.0);
            ui.horizontal(|ui| {
                ui.add_sized(
                    egui::vec2(56.0, 20.0),
                    egui::Label::new(egui::RichText::new("Bounds:").small()),
                );
                ui.add_sized(
                    egui::vec2(edit_w, 20.0),
                    egui::TextEdit::singleline(&mut cfg.bounds)
                        .hint_text("min_x,min_y,max_x,max_y")
                        .clip_text(true),
                );
                if ui
                    .add_sized(egui::vec2(68.0, 20.0), egui::Button::new("Map View").small())
                    .clicked()
                {
                    cfg.bounds = format!(
                        "{:.0},{:.0},{:.0},{:.0}",
                        current_view_bounds_cm[0],
                        current_view_bounds_cm[1],
                        current_view_bounds_cm[2],
                        current_view_bounds_cm[3]
                    );
                }
            });
        }
        path_row(
            ui,
            "Out File:",
            &mut cfg.export_out_file,
            browser,
            BrowseTarget::NavExportOutFile,
            BrowseMode::Any,
        );
        if ui
            .add_enabled(
                !runner.busy,
                egui::Button::new("Export Open Format")
                    .min_size(egui::vec2(ui.available_width() - 2.0, 28.0)),
            )
            .clicked()
        {
            actions.start_navmesh_export = true;
        }
    });

    section_card(ui, "NavMesh Studio Status", |ui| {
        ui.label(
            egui::RichText::new(&runner.status)
                .small()
                .color(egui::Color32::from_rgb(155, 224, 190)),
        );
        egui::ScrollArea::vertical()
            .id_salt("nav_studio_log_scroll")
            .max_height(120.0)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &runner.logs {
                    ui.label(egui::RichText::new(line).monospace().size(10.5));
                }
            });
    });
}
