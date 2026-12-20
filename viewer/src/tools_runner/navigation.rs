use crate::discovery::default_input;
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, unbounded};
use isle_navmesh::{
    CollisionScene, ExportCoordSpace, ExportOptions, NavArea, NavMesh, NavMeshConfig,
    builder::build_navmesh_with_progress, export_geojson, export_glb, export_graph_json,
    export_obj_with_options,
};
use std::collections::VecDeque;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NavExportFormat {
    Glb,
    Obj,
    Geojson,
    Json,
}

impl NavExportFormat {
    pub fn label(self) -> &'static str {
        match self {
            NavExportFormat::Glb => "glTF 2.0 (.glb)",
            NavExportFormat::Obj => "Wavefront OBJ (.obj)",
            NavExportFormat::Geojson => "GeoJSON (.geojson)",
            NavExportFormat::Json => "Graph JSON (.json)",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            NavExportFormat::Glb => "glb",
            NavExportFormat::Obj => "obj",
            NavExportFormat::Geojson => "geojson",
            NavExportFormat::Json => "json",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NavCoordChoice {
    GltfMeters,
    UeMeters,
    UeCm,
}

impl NavCoordChoice {
    pub fn label(self) -> &'static str {
        match self {
            NavCoordChoice::GltfMeters => "glTF Y-up (m)",
            NavCoordChoice::UeMeters => "UE Z-up (m)",
            NavCoordChoice::UeCm => "UE Z-up (cm)",
        }
    }

    pub fn to_export_space(self) -> ExportCoordSpace {
        match self {
            NavCoordChoice::GltfMeters => ExportCoordSpace::GltfYUpMeters,
            NavCoordChoice::UeMeters => ExportCoordSpace::UeZUpMeters,
            NavCoordChoice::UeCm => ExportCoordSpace::UeZUpCm,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NavStudioConfig {
    pub export_mode: bool,
    pub scene_dir: PathBuf,
    pub collision_dir: PathBuf,
    pub build_out_dir: PathBuf,
    pub cell_size_cm: f32,
    pub export_obj_on_build: bool,

    pub export_source_bin: PathBuf,
    pub export_format: NavExportFormat,
    pub export_coords: NavCoordChoice,
    pub export_out_file: PathBuf,
    pub exclude_ocean: bool,
    pub include_portals: bool,
    pub bounds: String,
}

impl NavStudioConfig {
    pub fn new(repo_root: &Path) -> Self {
        let nav_dir = repo_root.join("output").join("gateway_navmesh");
        Self {
            export_mode: false,
            scene_dir: default_input(repo_root, "extracted/gateway"),
            collision_dir: default_input(repo_root, "extracted/gateway_collision"),
            build_out_dir: nav_dir.clone(),
            cell_size_cm: 50.0,
            export_obj_on_build: false,
            export_source_bin: nav_dir.join("navmesh.bin"),
            export_format: NavExportFormat::Glb,
            export_coords: NavCoordChoice::GltfMeters,
            export_out_file: nav_dir.join("gateway_navmesh.glb"),
            exclude_ocean: true,
            include_portals: true,
            bounds: String::new(),
        }
    }
}

pub enum NavStudioEvent {
    Progress(u8, &'static str, usize, usize),
    Log(String),
    BuildDone(Result<PathBuf, String>),
    ExportDone(Result<String, String>),
}

pub struct NavStudioRunner {
    rx: Option<Receiver<NavStudioEvent>>,
    pub busy: bool,
    pub status: String,
    pub(crate) progress: crate::progress::JobProgress,
    pub logs: VecDeque<String>,
}

impl Default for NavStudioRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl NavStudioRunner {
    pub fn new() -> Self {
        Self {
            rx: None,
            busy: false,
            status: "Idle".to_string(),
            progress: Default::default(),
            logs: VecDeque::new(),
        }
    }

    pub fn push_log(&mut self, line: String) {
        if self.logs.len() >= 200 {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    pub fn start_build(&mut self, cfg: &NavStudioConfig) -> Result<()> {
        if self.busy {
            bail!("NavMesh Studio is currently busy");
        }
        let scene = cfg.scene_dir.clone();
        let collision = cfg.collision_dir.clone();
        let out_dir = cfg.build_out_dir.clone();
        let cell_size = cfg.cell_size_cm.clamp(25.0, 200.0);
        let also_obj = cfg.export_obj_on_build;

        let (tx, rx) = unbounded::<NavStudioEvent>();
        self.rx = Some(rx);
        self.busy = true;
        self.logs.clear();
        self.progress.begin("Build", "Loading navigation data");
        self.status = "Building NavMesh in-process...".to_string();
        self.push_log(format!(
            "[NavMesh] Building from {} + {} (cell {:.0} cm)...",
            scene.display(),
            collision.display(),
            cell_size
        ));

        thread::Builder::new()
            .name("navmesh-studio-build".into())
            .spawn(move || {
                let run = || -> Result<PathBuf> {
                    std::fs::create_dir_all(&out_dir)?;
                    let _ = tx.send(NavStudioEvent::Log(
                        "Loading landscape + UE5 collision...".into(),
                    ));
                    let cs = CollisionScene::load(&scene, &collision)?;
                    let _ = tx.send(NavStudioEvent::Log(format!(
                        "Loaded {} collision meshes and {} instances. Voxelizing...",
                        cs.meshes.len(),
                        cs.instances().len()
                    )));
                    let nav_cfg = NavMeshConfig {
                        cell_size_cm: cell_size,
                        ..NavMeshConfig::default()
                    };
                    let report = |step, name, done, total| {
                        let _ = tx.send(NavStudioEvent::Progress(step, name, done, total));
                    };
                    let (nav, stats) = build_navmesh_with_progress(&cs, &nav_cfg, report)?;
                    report(3, "Saving navigation mesh", 0, 0);
                    let bin_path = out_dir.join("navmesh.bin");
                    nav.save(&bin_path)?;
                    let stats_path = out_dir.join("stats.json");
                    std::fs::write(&stats_path, serde_json::to_string_pretty(&stats)?)?;
                    report(3, "Drawing navigation preview", 0, 0);
                    let preview_path = out_dir.join("navmesh_preview.png");
                    write_navmesh_preview_png(&nav, &preview_path)?;
                    if also_obj {
                        let _ = tx.send(NavStudioEvent::Log("Exporting navmesh.obj...".into()));
                        report(3, "Saving navigation OBJ", 0, 0);
                        nav.export_obj(&out_dir.join("navmesh.obj"))?;
                    }
                    let _ = tx.send(NavStudioEvent::Log(format!(
                        "Done in {:.1}s: {} polys, {} portals, {:.2} km^2 land -> {}",
                        stats.build_seconds,
                        stats.poly_count,
                        stats.portal_count,
                        stats.land_area_km2,
                        bin_path.display()
                    )));
                    Ok(bin_path)
                };
                match run() {
                    Ok(path) => {
                        let _ = tx.send(NavStudioEvent::BuildDone(Ok(path)));
                    }
                    Err(e) => {
                        let _ = tx.send(NavStudioEvent::BuildDone(Err(format!("{e:#}"))));
                    }
                }
            })
            .ok();

        Ok(())
    }

    pub fn start_export(&mut self, cfg: &NavStudioConfig) -> Result<()> {
        if self.busy {
            bail!("NavMesh Studio is currently busy");
        }
        let bin_path = cfg.export_source_bin.clone();
        let out_path = cfg.export_out_file.clone();
        let fmt = cfg.export_format;
        let bounds = parse_bounds_opt(&cfg.bounds)?;
        let opts = ExportOptions {
            include_ocean: !cfg.exclude_ocean,
            bounds_xy_cm: bounds,
            coords: cfg.export_coords.to_export_space(),
            include_portals: cfg.include_portals,
        };

        let (tx, rx) = unbounded::<NavStudioEvent>();
        self.rx = Some(rx);
        self.busy = true;
        self.logs.clear();
        self.progress.begin("Export", "Loading navigation data");
        self.status = format!("Exporting {}...", fmt.label());
        self.push_log(format!(
            "[NavExport] Exporting {} -> {}",
            bin_path.display(),
            out_path.display()
        ));

        thread::Builder::new()
            .name("navmesh-studio-export".into())
            .spawn(move || {
                let run = || -> Result<String> {
                    let t0 = Instant::now();
                    if let Some(parent) = out_path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    let nav = NavMesh::load(&bin_path)?;
                    let _ = tx.send(NavStudioEvent::Progress(2, "Writing export", 0, 0));
                    let sum = match fmt {
                        NavExportFormat::Glb => export_glb(&nav, &out_path, &opts)?,
                        NavExportFormat::Obj => export_obj_with_options(&nav, &out_path, &opts)?,
                        NavExportFormat::Geojson => export_geojson(&nav, &out_path, &opts)?,
                        NavExportFormat::Json => export_graph_json(&nav, &out_path, &opts)?,
                    };
                    let msg = format!(
                        "Wrote {} ({:.2} MB) in {:.2}s | {} polys | {} tris",
                        out_path.display(),
                        sum.bytes_written as f64 / (1024.0 * 1024.0),
                        t0.elapsed().as_secs_f64(),
                        sum.poly_count,
                        sum.triangle_count
                    );
                    let _ = tx.send(NavStudioEvent::Log(msg.clone()));
                    Ok(msg)
                };
                match run() {
                    Ok(msg) => {
                        let _ = tx.send(NavStudioEvent::ExportDone(Ok(msg)));
                    }
                    Err(e) => {
                        let _ = tx.send(NavStudioEvent::ExportDone(Err(format!("{e:#}"))));
                    }
                }
            })
            .ok();

        Ok(())
    }

    /// Polls background NavMesh Studio jobs. Returns `(changed, newly_built_navmesh_path)`.
    pub fn poll(&mut self) -> (bool, Option<PathBuf>) {
        let mut changed = false;
        let mut reload_path = None;
        let mut events = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
        for ev in events {
            changed = true;
            match ev {
                NavStudioEvent::Progress(step, name, done, total) => {
                    self.progress.update(step, name, done as u64, total as u64)
                }
                NavStudioEvent::Log(l) => self.push_log(l),
                NavStudioEvent::BuildDone(res) => {
                    self.busy = false;
                    self.progress.finish(res.is_ok());
                    match res {
                        Ok(path) => {
                            self.status = format!("Built & reloaded {}", path.display());
                            reload_path = Some(path);
                        }
                        Err(e) => {
                            self.status = format!("Build error: {e}");
                            self.push_log(format!("[ERROR] {e}"));
                        }
                    }
                }
                NavStudioEvent::ExportDone(res) => {
                    self.busy = false;
                    self.progress.finish(res.is_ok());
                    match res {
                        Ok(msg) => self.status = msg,
                        Err(e) => {
                            self.status = format!("Export error: {e}");
                            self.push_log(format!("[ERROR] {e}"));
                        }
                    }
                }
            }
        }
        (changed, reload_path)
    }
}

pub fn parse_bounds_opt(s: &str) -> Result<Option<[f32; 4]>> {
    let t = s.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let parts: Vec<&str> = t.split(',').collect();
    if parts.len() != 4 {
        bail!("Expected bounds 'min_x,min_y,max_x,max_y', got '{t}'");
    }
    let x0: f32 = parts[0].trim().parse().context("Invalid min_x")?;
    let y0: f32 = parts[1].trim().parse().context("Invalid min_y")?;
    let x1: f32 = parts[2].trim().parse().context("Invalid max_x")?;
    let y1: f32 = parts[3].trim().parse().context("Invalid max_y")?;
    Ok(Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]))
}

fn write_navmesh_preview_png(nav: &NavMesh, out_path: &Path) -> Result<()> {
    let w = nav.header.overview_w as usize;
    let h = nav.header.overview_h as usize;
    let mut rgb = vec![0u8; w * h * 3];
    for i in 0..(w * h) {
        let col: [u8; 3] = match NavArea::from_u8(nav.overview_area[i]) {
            NavArea::Unwalkable => [28, 22, 26],
            NavArea::Land => [74, 186, 98],
            NavArea::WaterShallow => [72, 212, 218],
            NavArea::WaterDeep => [48, 134, 232],
            NavArea::Ocean => [26, 72, 132],
        };
        rgb[i * 3..i * 3 + 3].copy_from_slice(&col);
    }
    let f = File::create(out_path)?;
    let mut enc = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(&rgb)?;
    Ok(())
}
