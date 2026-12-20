mod appearance;
mod explore;
mod extract;
mod navigation;
mod render;
mod start;
#[cfg(test)]
mod tests;
mod widgets;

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
use explore::draw_map;
use extract::draw_extract;
use navigation::draw_navigation;
use render::{draw_render, render_footer};
pub(crate) use start::empty_canvas;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use widgets::*;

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
    pub open_map: bool,
    pub workspace: Option<StudioTab>,
    pub use_extraction: Option<StudioTab>,
    pub extract_task: Option<ExtractorCommand>,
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
                if width >= 790. {
                    draw_mark(ui);
                    ui.label(RichText::new("The Isle").strong().size(18.));
                    if width >= 925. {
                        ui.label(RichText::new("Map Studio").size(17.).color(MUTED));
                    }
                    ui.add_space(16.);
                }
                let tabs = [
                    StudioTab::MapNav,
                    StudioTab::ExtractExport,
                    StudioTab::RtRender,
                    StudioTab::NavMeshStudio,
                ];
                let current = *active_tab;
                let open = *inspector_open;
                let mut select = |tab| {
                    *inspector_open = !*inspector_open || *active_tab != tab;
                    *active_tab = tab;
                };
                if width < 570. {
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
                        if width < 700. && ui.button("Fit map   R").clicked() {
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
                    if ui
                        .button("Open map")
                        .on_hover_text("Open a folder or image (Ctrl+O)")
                        .clicked()
                    {
                        actions.open_map = true;
                    }
                    if width >= 700.
                        && !source.is_live_blueprint
                        && ui
                            .button("Fit map")
                            .on_hover_text("Show the entire island (R)")
                            .clicked()
                    {
                        actions.fly_landmark = Some(&GATEWAY_LANDMARKS[0]);
                    }
                    if width >= 1110.
                        && !source.is_live_blueprint
                        && ui
                            .button("Snapshot")
                            .on_hover_text("Save the current view (Ctrl+S)")
                            .clicked()
                    {
                        actions.take_snapshot = true;
                    }
                    if width >= 1250. && !source.is_live_blueprint {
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

            let has_footer = *active_tab != StudioTab::MapNav;
            let width = ui.available_width() - 10.;
            let height = (ui.available_height() - if has_footer { 95. } else { 0. }).max(60.);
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
                            discovered_maps,
                            nav,
                            show_grid,
                            ruler_mode,
                            ruler_a,
                            ruler_b,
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
                        ),
                        StudioTab::NavMeshStudio => draw_navigation(
                            ui,
                            discovered_navmeshes,
                            nav_studio_cfg,
                            nav_studio_runner,
                            current_view_bounds_cm,
                            browser,
                        ),
                    });
                });
            match *active_tab {
                StudioTab::MapNav => {}
                StudioTab::RtRender => {
                    render_footer(ui, render_cfg, render_running, spectacle, browser, actions)
                }
                StudioTab::ExtractExport => {
                    extract::footer(ui, tools, extractor_cfg, extractor_runner, browser, actions)
                }
                StudioTab::NavMeshStudio => {
                    navigation::footer(ui, nav_studio_cfg, nav_studio_runner.busy, actions);
                }
            }
        })
        .response
        .rect
        .width()
}
