use super::StudioApp;
use crate::discovery::{scan_map_sources, scan_navmesh_files, scan_scene_dirs};
use crate::file_browser::BrowseTarget;
use crate::live_spectacle::LiveSpectacleAction;
use crate::map_source::{MapSource, read_scene_world_bounds};
use crate::parse_tile_range_str;
use crate::pyramid_builder::{
    PyramidBuildConfig, PyramidProgress, build_pyramid_and_overview, max_zoom_for_grid,
};
use crate::render_runner::{RenderMsg, RenderProduct};
use crate::tile_cache::TileKey;
use crate::tools_runner;
use crossbeam_channel::unbounded;
use std::path::PathBuf;
use std::time::Instant;

impl StudioApp {
    pub(super) fn start_rt_render(&mut self) {
        self.render_cfg.live_preview = false;
        self.lighting.reset();
        let (wmin, wmax, map_name) =
            read_scene_world_bounds(&self.render_cfg.scene_dir).unwrap_or((
                [-609_600.0, -609_600.0],
                [609_600.0, 609_600.0],
                "Gateway".to_string(),
            ));
        let clean_name = map_name
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("Gateway")
            .trim_end_matches(".umap")
            .to_string();
        let grid = self.render_cfg.grid.max(1);
        let tile_size = self.render_cfg.tile_size.max(512);
        let max_zoom = max_zoom_for_grid(grid);
        let subrange = parse_tile_range_str(&self.render_cfg.tile_range, grid);
        let total_tiles = if let Some((x0, y0, x1, y1)) = subrange {
            (x1 - x0 + 1) * (y1 - y0 + 1)
        } else {
            grid * grid
        };
        let gpu_label = if self.render_cfg.device_id == "auto" {
            self.gpu_devices
                .iter()
                .find(|d| d.recommended)
                .map(|d| format!("{} ({})", d.name, d.backend))
                .unwrap_or_else(|| "Auto Discrete RT GPU".to_string())
        } else {
            self.gpu_devices
                .iter()
                .find(|d| d.id == self.render_cfg.device_id)
                .map(|d| format!("{} ({})", d.name, d.backend))
                .unwrap_or_else(|| self.render_cfg.device_id.clone())
        };

        if let Err(e) = self.render_runner.start_render(&self.render_cfg) {
            self.spectacle.begin_image("Could not start render");
            self.spectacle.active = false;
            self.spectacle.finished_at = Some(Instant::now());
            self.set_toast(format!("Render failed to start: {e}"));
            self.spectacle.push_log(format!("[ERROR] {e:#}"));
            self.spectacle.last_error = Some(format!("{e}"));
            self.spectacle.visible_pill = true;
            return;
        }

        // Attach the GPU canvas live to the render output directory!
        let live_src = MapSource::blueprint_live(
            self.render_cfg.out_dir.clone(),
            format!("{clean_name} (live)"),
            grid,
            tile_size,
            self.render_cfg.output_format.ext(),
            wmin,
            wmax,
        );
        self.switch_map_source(live_src, subrange.is_none());
        self.spectacle.begin_session(
            self.render_cfg.out_dir.clone(),
            grid,
            tile_size,
            max_zoom,
            total_tiles,
            gpu_label,
        );
        self.spectacle.selected_subrange = subrange;

        if let (Some((x0, y0, x1, y1)), Some(gpu)) = (subrange, self.gpu.as_ref()) {
            self.cam.fly_to_tile_region(
                x0,
                y0,
                x1,
                y1,
                grid,
                &self.source,
                gpu.config.width,
                gpu.config.height,
            );
        }
        self.set_toast("Rendering map tiles");
    }

    pub(super) fn start_image(&mut self) {
        self.render_cfg.live_preview = false;
        self.lighting.reset();
        let title = if self.render_cfg.product == RenderProduct::Depth {
            "Exporting depth map"
        } else {
            "Rendering 4K image"
        };
        self.spectacle.begin_image(title);
        if let Err(e) = self.render_runner.start_image(&self.render_cfg) {
            self.spectacle.active = false;
            self.spectacle.finished_at = Some(Instant::now());
            self.spectacle.phase = "Could not start render".into();
            self.spectacle.last_error = Some(e.to_string());
            self.spectacle.push_log(format!("[ERROR] {e:#}"));
            self.set_toast(e.to_string());
        }
    }

    pub(super) fn start_pyramid_build(&mut self, out_dir: PathBuf) {
        if self.spectacle.pyramid_busy {
            return;
        }
        let (tx, rx) = unbounded::<PyramidProgress>();
        self.pyramid_rx = Some(rx);
        self.spectacle.pyramid_busy = true;
        self.spectacle.pyramid_progress = None;
        self.spectacle.started_at = Some(Instant::now());
        self.spectacle.finished_at = None;
        self.spectacle.last_error = None;
        self.spectacle.succeeded = false;
        self.spectacle.total_count = 0;
        self.spectacle.stage_counts = Some((0, 0));
        self.spectacle.visible_pill = true;
        self.spectacle.push_log(format!(
            "[Pyramid] Building mip levels & overview.png in {}...",
            out_dir.display()
        ));

        let (wmin, wmax, map_path) =
            read_scene_world_bounds(&self.render_cfg.scene_dir).unwrap_or((
                self.source.world_min,
                self.source.world_max,
                self.source.map_name.clone(),
            ));

        let cfg = PyramidBuildConfig {
            out_dir,
            encode_opts: self.render_cfg.encode_options(),
            transcode_leaves: false,
            overwrite_upper: true,
            skip_empty_parents: !self.render_cfg.tile_range.trim().is_empty(),
            fallback_grid: self.render_cfg.grid.max(1),
            fallback_tile_size: self.render_cfg.tile_size.max(64),
            fallback_world_min: wmin,
            fallback_world_max: wmax,
            fallback_map_path: map_path,
        };

        std::thread::Builder::new()
            .name("pyramid-builder".into())
            .spawn(move || {
                let result = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .map_err(anyhow::Error::from)
                    .and_then(|pool| pool.install(|| build_pyramid_and_overview(&cfg, Some(&tx))));
                if let Err(e) = result {
                    let _ = tx.send(PyramidProgress {
                        stage: format!("Pyramid build error: {e}"),
                        current_zoom: 0,
                        completed: 0,
                        total: 1,
                        done: true,
                        error: Some(format!("{e:#}")),
                        output_dir: cfg.out_dir,
                        overview_path: None,
                        total_bytes: 0,
                    });
                }
            })
            .ok();
    }

    pub(super) fn poll_background_jobs(&mut self, now: Instant) -> bool {
        let mut changed = false;

        // 1. Poll GPU device probe
        if let Some(res) = self.render_runner.poll_probe() {
            changed = true;
            match res {
                Ok(devs) => {
                    self.gpu_probe_error = None;
                    if let Some(rec) = devs.iter().find(|d| d.recommended) {
                        self.spectacle.active_gpu = format!("{} ({})", rec.name, rec.backend);
                    }
                    self.gpu_devices = devs;
                }
                Err(e) => {
                    self.gpu_probe_error = Some(e);
                }
            }
        }

        // 2. Poll live Vulkan RT renderer events & preview completions
        let msgs = self.render_runner.drain_messages();
        let mut reload_completed_pyramid = false;
        let mut open_image_path: Option<PathBuf> = None;
        for msg in msgs {
            changed = true;
            match msg {
                RenderMsg::Event(ev) => {
                    let act = self.spectacle.apply_event(&ev, now);
                    match act {
                        LiveSpectacleAction::ReloadTile { z, tx, ty, .. } => {
                            if let Some(gpu) = self.gpu.as_mut()
                                && self.source.is_live_blueprint
                                && self.source.root == self.spectacle.out_dir
                            {
                                gpu.cache.invalidate(TileKey { z, x: tx, y: ty });
                            }
                        }
                        LiveSpectacleAction::RenderFinished { .. } => {}
                        LiveSpectacleAction::None => {}
                    }
                }
                RenderMsg::LogLine(line) => {
                    self.spectacle.push_log(line);
                }
                RenderMsg::ProcessExited {
                    image_path,
                    success,
                    code,
                    cancelled,
                } => {
                    self.spectacle.mark_exited(success, cancelled, code, now);
                    if success && !cancelled {
                        reload_completed_pyramid = image_path.is_none();
                        open_image_path = image_path;
                    }
                }
            }
        }
        if let Some(path) = open_image_path {
            self.discovered_maps = scan_map_sources(&self.tools.repo_root);
            match MapSource::open(&path) {
                Ok(opened) => {
                    self.spectacle.phase = format!("Saved {}", opened.map_name);
                    self.spectacle.push_log(format!("Saved {}", path.display()));
                    self.switch_map_source(opened, true);
                }
                Err(e) => {
                    self.spectacle.succeeded = false;
                    self.spectacle.phase = "Could not open image".into();
                    self.spectacle.last_error = Some(e.to_string());
                    self.spectacle.push_log(format!("[ERROR] {e:#}"));
                    self.set_toast(format!("Could not open image: {e}"));
                }
            }
        } else if reload_completed_pyramid {
            if self.render_cfg.auto_build_pyramid {
                if let Ok(opened) = MapSource::open(&self.render_cfg.out_dir) {
                    self.switch_map_source(opened, false);
                }
            }
            self.discovered_maps = scan_map_sources(&self.tools.repo_root);
            self.set_toast("Map tiles ready");
        }

        // 3. Poll native Rust pyramid builder
        let mut pyr_finished: Option<PyramidProgress> = None;
        if let Some(rx) = &self.pyramid_rx {
            while let Ok(p) = rx.try_recv() {
                changed = true;
                if p.done {
                    pyr_finished = Some(p);
                } else {
                    self.spectacle.pyramid_progress = Some(p);
                }
            }
        }
        if let Some(p) = pyr_finished {
            self.pyramid_rx = None;
            self.spectacle.pyramid_busy = false;
            self.spectacle.finished_at = Some(now);
            self.spectacle.succeeded = p.error.is_none();
            self.spectacle.phase = p.error.clone().unwrap_or_else(|| p.stage.clone());
            self.spectacle.last_error.clone_from(&p.error);
            if let Some(err) = &p.error {
                self.spectacle.push_log(format!("[Pyramid ERROR] {err}"));
                self.set_toast(format!("Pyramid error: {err}"));
            } else {
                self.spectacle.push_log(format!("[Pyramid] {}", p.stage));
                if let Ok(opened) = MapSource::open(&p.output_dir) {
                    self.switch_map_source(opened, false);
                }
                self.discovered_maps = scan_map_sources(&self.tools.repo_root);
                self.set_toast("Pyramid & overview.png ready!");
            }
            self.spectacle.pyramid_progress = Some(p);
        }

        // 4. Poll Extractor & NavMesh Studio runners
        let was_extracting = self.extractor_runner.running;
        if self.extractor_runner.poll() {
            changed = true;
            if was_extracting && !self.extractor_runner.running {
                self.discovered_scenes = scan_scene_dirs(&self.tools.repo_root);
                if let Some(output) = self.extractor_runner.extracted_scene.clone() {
                    if !self.nav_studio_runner.busy {
                        self.nav_studio_cfg.scene_dir = output.clone();
                        self.nav_studio_cfg.collision_dir = tools_runner::collision_folder(&output);
                    }
                    if !self.render_runner.running && !self.spectacle.pyramid_busy {
                        self.render_cfg.scene_dir = output;
                        self.render_cfg.sync_default_out_dir(&self.tools.repo_root);
                    }
                }
            }
        }
        let (nav_studio_changed, built_nav_path) = self.nav_studio_runner.poll();
        if nav_studio_changed {
            changed = true;
        }
        if let Some(new_nav_bin) = built_nav_path {
            self.nav_studio_cfg.export_source_bin = new_nav_bin.clone();
            self.nav.reload_navmesh(new_nav_bin);
            self.nav.show_navmesh = true;
            self.discovered_navmeshes = scan_navmesh_files(&self.tools.repo_root);
            self.set_toast("NavMesh built and live-reloaded into map overlay!");
        }

        changed
    }

    pub(super) fn apply_browser_selection(&mut self, target: BrowseTarget, path: PathBuf) {
        match target {
            BrowseTarget::MapSource => match MapSource::open(&path) {
                Ok(src) => {
                    self.active_tab = crate::studio_ui::StudioTab::MapNav;
                    self.inspector_open = true;
                    self.switch_map_source(src, true);
                    self.set_toast(format!("Opened {}", self.source.map_name));
                }
                Err(e) => self.set_toast(format!("Open failed: {e}")),
            },
            BrowseTarget::RendererBin => {
                self.render_cfg.renderer_bin = path;
                self.render_runner.probe_devices(&self.render_cfg);
            }
            BrowseTarget::RenderSceneDir => {
                self.active_tab = crate::studio_ui::StudioTab::RtRender;
                self.inspector_open = true;
                self.render_cfg.scene_dir = path;
                self.render_cfg.sync_default_out_dir(&self.tools.repo_root);
            }
            BrowseTarget::RenderOutDir => {
                self.render_cfg.out_dir = path;
                self.render_cfg.out_dir_customized = true;
            }
            BrowseTarget::DotnetExe => self.extractor_cfg.dotnet_path = path,
            BrowseTarget::ExtractorConfig => self.extractor_cfg.config_path = path,
            BrowseTarget::ExtractorInputDir | BrowseTarget::CollisionInput => {
                self.extractor_cfg.input_dir = path
            }
            BrowseTarget::ExtractorOutDir
            | BrowseTarget::OpenSceneOutDir
            | BrowseTarget::OpenCollisionOutDir => self.extractor_cfg.out_dir = path,
            BrowseTarget::NavSceneDir => self.nav_studio_cfg.scene_dir = path,
            BrowseTarget::NavCollisionDir => self.nav_studio_cfg.collision_dir = path,
            BrowseTarget::NavBuildOutDir => self.nav_studio_cfg.build_out_dir = path,
            BrowseTarget::NavSourceBin => {
                self.nav_studio_cfg.export_source_bin = path.clone();
                if path.is_file() {
                    self.nav.reload_navmesh(path);
                }
            }
            BrowseTarget::NavExportOutFile => self.nav_studio_cfg.export_out_file = path,
        }
    }
}
