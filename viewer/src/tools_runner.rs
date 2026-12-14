use crate::discovery::{DiscoveredTools, default_input};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, unbounded};
use isle_navmesh::{
    CollisionScene, ExportCoordSpace, ExportOptions, NavArea, NavMesh, NavMeshConfig,
    builder::build_navmesh_with_progress, export_geojson, export_glb, export_graph_json, export_obj_with_options,
};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

// ---------------------------------------------------------------------------
// 1. Extract & Export Runner (spawns IsleMapExtractor binary or `dotnet run`)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExtractorCommand {
    Extract,
    ExportGrassField,
    ExtractCollision,
    ExportOpen,
    ExportCollisionOpen,
}

impl ExtractorCommand {
    pub fn label(self) -> &'static str {
        match self {
            ExtractorCommand::Extract => "Extract scene",
            ExtractorCommand::ExportGrassField => "Export grass data",
            ExtractorCommand::ExtractCollision => "Extract collision",
            ExtractorCommand::ExportOpen => "Export scene",
            ExtractorCommand::ExportCollisionOpen => "Export collision",
        }
    }

    pub fn cli_subcommand(self) -> &'static str {
        match self {
            ExtractorCommand::Extract => "extract",
            ExtractorCommand::ExportGrassField => "export-grass-field",
            ExtractorCommand::ExtractCollision => "extract-collision",
            ExtractorCommand::ExportOpen => "export-open",
            ExtractorCommand::ExportCollisionOpen => "export-collision-open",
        }
    }

    pub fn needs_game_config(self) -> bool {
        matches!(
            self,
            ExtractorCommand::Extract
                | ExtractorCommand::ExportGrassField
                | ExtractorCommand::ExtractCollision
        )
    }
}

#[derive(Clone, Debug)]
pub struct ExtractorUiConfig {
    pub command: ExtractorCommand,
    pub dotnet_path: PathBuf,
    pub config_path: PathBuf,
    pub map_path: String,
    pub input_dir: PathBuf,
    pub out_dir: PathBuf,
    pub bounds: String,
    pub mesh_format: String,
    pub instance_format: String,
    pub coords: String,
    pub max_tex_size: u32,
    pub landscape_tex_size: u32,
    pub no_grass: bool,
    pub scene_glb: bool,
    pub embed_textures: bool,
    pub solid_only: bool,
    pub water_only: bool,
    pub baked_collision: bool,
}

impl ExtractorUiConfig {
    pub fn new(tools: &DiscoveredTools) -> Self {
        Self {
            command: ExtractorCommand::Extract,
            dotnet_path: tools
                .dotnet
                .clone()
                .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "dotnet.exe" } else { "dotnet" })),
            config_path: default_input(&tools.repo_root, "MapAES/keys_and_mappings.json"),
            map_path: "TheIsle/Content/TheIsle/Maps/Game/Gateway/Gateway.umap".to_string(),
            input_dir: default_input(&tools.repo_root, "extracted/gateway"),
            out_dir: tools.repo_root.join("extracted").join("gateway"),
            bounds: String::new(),
            mesh_format: "glb".to_string(),
            instance_format: "csv".to_string(),
            coords: "gltf-meters".to_string(),
            max_tex_size: 1024,
            landscape_tex_size: 2048,
            no_grass: false,
            scene_glb: false,
            embed_textures: false,
            solid_only: false,
            water_only: false,
            baked_collision: false,
        }
    }

    pub fn has_game_setup(&self, tools: &DiscoveredTools) -> bool {
        tools.repo_root.join(&self.config_path).is_file()
    }

    pub fn build_cli_args(&self) -> Vec<String> {
        let mut args = vec![self.command.cli_subcommand().to_string()];
        match self.command {
            ExtractorCommand::Extract => {
                args.extend([
                    "--config".into(),
                    self.config_path.to_string_lossy().into(),
                    "--map".into(),
                    self.map_path.clone(),
                    "--out".into(),
                    self.out_dir.to_string_lossy().into(),
                    "--max-tex-size".into(),
                    self.max_tex_size.to_string(),
                    "--landscape-tex-size".into(),
                    self.landscape_tex_size.to_string(),
                ]);
                if self.no_grass {
                    args.push("--no-grass".into());
                }
            }
            ExtractorCommand::ExportGrassField | ExtractorCommand::ExtractCollision => {
                args.extend([
                    "--config".into(),
                    self.config_path.to_string_lossy().into(),
                    "--map".into(),
                    self.map_path.clone(),
                    "--out".into(),
                    self.out_dir.to_string_lossy().into(),
                ]);
            }
            ExtractorCommand::ExportOpen => {
                args.extend([
                    "--in".into(),
                    self.input_dir.to_string_lossy().into(),
                    "--out".into(),
                    self.out_dir.to_string_lossy().into(),
                    "--mesh-format".into(),
                    self.mesh_format.clone(),
                    "--instance-format".into(),
                    self.instance_format.clone(),
                    "--coords".into(),
                    self.coords.clone(),
                ]);
                if !self.bounds.trim().is_empty() {
                    args.extend(["--bounds".into(), self.bounds.trim().into()]);
                }
                if self.no_grass {
                    args.push("--no-grass".into());
                }
                if self.scene_glb {
                    args.push("--scene-glb".into());
                }
                if self.embed_textures {
                    args.push("--embed-textures".into());
                }
            }
            ExtractorCommand::ExportCollisionOpen => {
                args.extend([
                    "--in".into(),
                    self.input_dir.to_string_lossy().into(),
                    "--out".into(),
                    self.out_dir.to_string_lossy().into(),
                    "--mesh-format".into(),
                    self.mesh_format.clone(),
                    "--instance-format".into(),
                    self.instance_format.clone(),
                    "--coords".into(),
                    self.coords.clone(),
                ]);
                if !self.bounds.trim().is_empty() {
                    args.extend(["--bounds".into(), self.bounds.trim().into()]);
                }
                if self.solid_only {
                    args.push("--solid-only".into());
                }
                if self.water_only {
                    args.push("--water-only".into());
                }
                if self.baked_collision {
                    args.push("--baked".into());
                }
            }
        }
        args
    }
}

pub enum ExtractorMsg {
    Log(String),
    Exited { success: bool, code: Option<i32> },
}

pub struct ExtractorRunner {
    child: Arc<Mutex<Option<Child>>>,
    rx: Option<Receiver<ExtractorMsg>>,
    pub running: bool,
    pub completed: bool,
    pub status: String,
    pub(crate) progress: crate::progress::JobProgress,
    pub logs: VecDeque<String>,
}

impl Default for ExtractorRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtractorRunner {
    pub fn new() -> Self {
        Self {
            child: Arc::new(Mutex::new(None)),
            rx: None,
            running: false,
            completed: false,
            status: "Idle".to_string(),
            progress: Default::default(),
            logs: VecDeque::new(),
        }
    }

    pub fn push_log(&mut self, line: String) {
        if self.logs.len() >= 300 {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    pub fn start(&mut self, cfg: &ExtractorUiConfig, tools: &DiscoveredTools) -> Result<()> {
        if self.running {
            bail!("Extractor task is already running");
        }
        if cfg.command.needs_game_config() && !cfg.has_game_setup(tools) {
            bail!("Choose your keys_and_mappings.json file under Game setup.");
        }
        let app_args = cfg.build_cli_args();
        let mut cmd = if let Some(bin) = &tools.extractor_bin {
            let mut c = Command::new(bin);
            c.args(&app_args);
            if std::env::var_os("DOTNET_ROOT").is_none() {
                if let Some(dotnet_root) =
                    resolve_dotnet_root_env(&cfg.dotnet_path, tools.dotnet.as_deref())
                {
                    c.env("DOTNET_ROOT", dotnet_root);
                }
            }
            c
        } else if let Some(csproj) = &tools.extractor_csproj {
            let mut c = Command::new(&cfg.dotnet_path);
            c.args([
                "run",
                "--project",
                &csproj.to_string_lossy(),
                "-c",
                "Release",
                "--",
            ])
            .args(&app_args);
            c
        } else {
            bail!("Neither IsleMapExtractor binary nor extractor/IsleMapExtractor.csproj was found");
        };

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08004000);
        }
        cmd.env("ISLE_STUDIO_PROGRESS", "1").current_dir(&tools.repo_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .context("Failed to start extractor process")?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        *self.child.lock().unwrap() = Some(child);

        let (tx, rx) = unbounded::<ExtractorMsg>();
        self.rx = Some(rx);
        let action = match cfg.command {
            ExtractorCommand::Extract | ExtractorCommand::ExtractCollision => "Extract",
            _ => "Export",
        };
        self.progress.begin(action, "Starting extractor");
        self.running = true;
        self.completed = false;
        self.status = format!("Running {}...", cfg.command.label());
        self.logs.clear();
        self.push_log(cfg.command.label().to_string());

        if let Some(out) = stdout {
            let tx_c = tx.clone();
            thread::Builder::new()
                .name("extractor-stdout".into())
                .spawn(move || {
                    for line in BufReader::new(out).lines().map_while(Result::ok) {
                        let _ = tx_c.send(ExtractorMsg::Log(line));
                    }
                })
                .ok();
        }
        if let Some(err) = stderr {
            let tx_c = tx.clone();
            thread::Builder::new()
                .name("extractor-stderr".into())
                .spawn(move || {
                    for line in BufReader::new(err).lines().map_while(Result::ok) {
                        let _ = tx_c.send(ExtractorMsg::Log(format!("[stderr] {line}")));
                    }
                })
                .ok();
        }

        let child_arc = Arc::clone(&self.child);
        thread::Builder::new()
            .name("extractor-wait".into())
            .spawn(move || loop {
                let done = {
                    let mut g = child_arc.lock().unwrap();
                    if let Some(c) = g.as_mut() {
                        match c.try_wait() {
                            Ok(Some(st)) => {
                                *g = None;
                                Some((st.success(), st.code()))
                            }
                            Ok(None) => None,
                            Err(_) => {
                                *g = None;
                                Some((false, None))
                            }
                        }
                    } else {
                        break;
                    }
                };
                if let Some((success, code)) = done {
                    let _ = tx.send(ExtractorMsg::Exited { success, code });
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(80));
            })
            .ok();

        Ok(())
    }

    pub fn stop(&mut self) {
        if let Ok(mut g) = self.child.lock() {
            if let Some(c) = g.as_mut() {
                let _ = c.kill();
                let _ = c.wait();
            }
            *g = None;
        }
        self.running = false;
        self.progress.finish(false);
        self.rx = None;
        self.status = "Stopped".to_string();
    }

    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        let mut msgs = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(m) = rx.try_recv() {
                msgs.push(m);
            }
        }
        for m in msgs {
            changed = true;
            match m {
                ExtractorMsg::Log(line) => {
                    if let Some(data) = line.strip_prefix("@@ISLE_PROGRESS@@ ")
                        && let Ok(value) = serde_json::from_str::<serde_json::Value>(data)
                        && let Some(name) = value["name"].as_str()
                    {
                        self.progress.update(
                            value["step"].as_u64().unwrap_or(2).clamp(1, 3) as u8,
                            name,
                            value["completed"].as_u64().unwrap_or(0),
                            value["total"].as_u64().unwrap_or(0),
                        );
                    } else {
                        self.push_log(line);
                    }
                }
                ExtractorMsg::Exited { success, code } => {
                    self.running = false;
                    self.progress.finish(success);
                    self.completed = success;
                    self.status = if success {
                        "Completed successfully".to_string()
                    } else {
                        match code {
                            Some(2) => "Check Game setup and the log below.".into(),
                            Some(n) => format!("Task failed (exit code {n}). See log."),
                            None => "Extractor stopped unexpectedly. See log.".into(),
                        }
                    };
                    self.push_log(format!("[Extractor] {}", self.status));
                }
            }
        }
        changed
    }
}

impl Drop for ExtractorRunner {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// 2. In-Process NavMesh Studio Runner (directly calls `isle_navmesh` crate!)
// ---------------------------------------------------------------------------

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
                    let _ = tx.send(NavStudioEvent::Log("Loading landscape + UE5 collision...".into()));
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
                NavStudioEvent::Progress(step, name, done, total) => self.progress.update(step, name, done as u64, total as u64),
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

pub fn resolve_dotnet_root_env(
    cfg_dotnet_path: &Path,
    discovered_dotnet: Option<&Path>,
) -> Option<PathBuf> {
    if cfg_dotnet_path.is_file() {
        if let Some(parent) = cfg_dotnet_path.parent() {
            if !parent.as_os_str().is_empty() {
                return Some(parent.to_path_buf());
            }
        }
    }
    if let Some(d) = discovered_dotnet {
        if let Some(parent) = d.parent() {
            if !parent.as_os_str().is_empty() {
                return Some(parent.to_path_buf());
            }
        }
    }
    None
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
