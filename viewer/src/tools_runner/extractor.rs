use crate::discovery::{self, DiscoveredTools, default_input};
use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::{Receiver, TryRecvError, unbounded};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExtractorCommand {
    Extract,
    ExportOpen,
    ExportCollisionOpen,
}

impl ExtractorCommand {
    pub fn label(self) -> &'static str {
        match self {
            ExtractorCommand::Extract => "Extract all",
            ExtractorCommand::ExportOpen => "Export scene",
            ExtractorCommand::ExportCollisionOpen => "Export collision",
        }
    }

    pub fn cli_subcommand(self) -> &'static str {
        match self {
            ExtractorCommand::Extract => "extract",
            ExtractorCommand::ExportOpen => "export-open",
            ExtractorCommand::ExportCollisionOpen => "export-collision-open",
        }
    }

    pub fn needs_game_config(self) -> bool {
        self == Self::Extract
    }
}

#[derive(Clone, Debug)]
pub struct ExtractorUiConfig {
    pub command: ExtractorCommand,
    pub dotnet_path: PathBuf,
    pub config_path: PathBuf,
    pub map_path: String,
    pub input_dir: PathBuf,
    scene_dir: PathBuf,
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
            dotnet_path: tools.dotnet.clone().unwrap_or_else(|| {
                PathBuf::from(if cfg!(windows) {
                    "dotnet.exe"
                } else {
                    "dotnet"
                })
            }),
            config_path: default_input(&tools.repo_root, "MapAES/keys_and_mappings.json"),
            map_path: "TheIsle/Content/TheIsle/Maps/Game/Gateway/Gateway.umap".to_string(),
            scene_dir: tools.repo_root.join("extracted/gateway"),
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

    pub(crate) fn select_task(&mut self, task: ExtractorCommand, root: &Path) {
        if task == self.command {
            return;
        }
        if self.command == ExtractorCommand::Extract {
            self.scene_dir.clone_from(&self.out_dir);
        }
        self.command = task;
        if task == ExtractorCommand::Extract {
            self.out_dir.clone_from(&self.scene_dir);
            return;
        }
        let collision = task == ExtractorCommand::ExportCollisionOpen;
        let name = if collision {
            "gateway_collision"
        } else {
            "gateway"
        };
        let previous = if collision {
            collision_folder(&self.scene_dir)
        } else {
            self.scene_dir.clone()
        };
        self.input_dir = if previous.is_dir() {
            previous
        } else {
            default_input(root, &format!("extracted/{name}"))
        };
        self.out_dir = root.join("exported").join(format!("{name}_open"));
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
            }
            ExtractorCommand::ExportOpen | ExtractorCommand::ExportCollisionOpen => {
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
                if self.command == ExtractorCommand::ExportOpen {
                    if self.no_grass {
                        args.push("--no-grass".into());
                    }
                    if self.scene_glb {
                        args.push("--scene-glb".into());
                    }
                    if self.embed_textures {
                        args.push("--embed-textures".into());
                    }
                } else {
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
        }
        args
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

fn command(cfg: &ExtractorUiConfig, tools: &DiscoveredTools, args: Vec<String>) -> Result<Command> {
    let mut cmd = if let Some(bin) = &tools.extractor_bin {
        let mut c = Command::new(bin);
        c.args(&args);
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
        .args(&args);
        c
    } else {
        bail!("Neither IsleMapExtractor binary nor extractor/IsleMapExtractor.csproj was found");
    };

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08004000);
    }
    cmd.env("ISLE_STUDIO_PROGRESS", "1")
        .current_dir(&tools.repo_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    Ok(cmd)
}

// Keep the existing sibling layout so previous scenes and navigation projects still open.
pub(crate) fn collision_folder(scene: &Path) -> PathBuf {
    let mut name = scene.file_name().unwrap_or_default().to_owned();
    name.push("_collision");
    scene.with_file_name(name)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Scene,
    Grass,
    Collision,
    Export,
}

impl Stage {
    fn label(self) -> &'static str {
        match self {
            Self::Scene => "Scene",
            Self::Grass => "Grass",
            Self::Collision => "Collision",
            Self::Export => "Export",
        }
    }

    fn number(self) -> u8 {
        match self {
            Self::Scene => 1,
            Self::Grass => 2,
            Self::Collision => 3,
            Self::Export => 0,
        }
    }

    fn check(self, dir: &Path) -> bool {
        match self {
            Self::Scene => discovery::is_render_scene(dir),
            Self::Grass => dir.join("grass_field.bin").is_file(),
            Self::Collision => discovery::is_collision_scene(dir),
            Self::Export => true,
        }
    }
}

struct Step {
    stage: Stage,
    command: Command,
    output: PathBuf,
}

fn plan(cfg: &ExtractorUiConfig, tools: &DiscoveredTools) -> Result<VecDeque<Step>> {
    let output = tools.repo_root.join(&cfg.out_dir);
    let mut steps = VecDeque::new();
    let extract = cfg.command == ExtractorCommand::Extract;
    steps.push_back(Step {
        stage: if extract { Stage::Scene } else { Stage::Export },
        command: command(cfg, tools, cfg.build_cli_args())?,
        output: output.clone(),
    });
    if extract {
        ensure!(cfg.has_game_setup(tools), "Choose a game setup file first.");
        ensure!(
            output.file_name().is_some() && !output.is_file(),
            "Choose a scene folder."
        );
        let collision = collision_folder(&output);
        ensure!(
            !collision.is_file(),
            "The collision destination is an existing file."
        );
        if let (Ok(scene), Ok(other)) = (output.canonicalize(), collision.canonicalize()) {
            ensure!(
                scene != other,
                "Scene and collision folders must be different."
            );
        }
        // Each process releases its game data before the next one opens it.
        for (stage, verb, dir) in [
            (Stage::Grass, "export-grass-field", output),
            (Stage::Collision, "extract-collision", collision),
        ] {
            let args = vec![
                verb.into(),
                "--config".into(),
                cfg.config_path.to_string_lossy().into_owned(),
                "--map".into(),
                cfg.map_path.clone(),
                "--out".into(),
                dir.to_string_lossy().into_owned(),
            ];
            steps.push_back(Step {
                stage,
                command: command(cfg, tools, args)?,
                output: dir,
            });
        }
    }
    Ok(steps)
}

pub struct ExtractorRunner {
    steps: VecDeque<Step>,
    child: Option<Child>,
    rx: Option<Receiver<String>>,
    pub running: bool,
    pub completed: bool,
    pub(crate) extracted_scene: Option<PathBuf>,
    pub status: String,
    pub(crate) progress: crate::progress::JobProgress,
    pub logs: VecDeque<String>,
}

impl Default for ExtractorRunner {
    fn default() -> Self {
        Self {
            steps: VecDeque::new(),
            child: None,
            rx: None,
            running: false,
            completed: false,
            extracted_scene: None,
            status: "Idle".into(),
            progress: Default::default(),
            logs: VecDeque::new(),
        }
    }
}

impl ExtractorRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_log(&mut self, line: String) {
        if self.logs.len() >= 300 {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    pub fn start(&mut self, cfg: &ExtractorUiConfig, tools: &DiscoveredTools) -> Result<()> {
        ensure!(!self.running, "Extractor task is already running");
        self.completed = false;
        self.extracted_scene = None;
        self.logs.clear();
        self.progress = Default::default();
        self.steps = plan(cfg, tools).inspect_err(|err| {
            self.status = err.to_string();
        })?;
        self.progress.begin(
            if cfg.command.needs_game_config() {
                "Extract all"
            } else {
                "Export"
            },
            "Starting extractor",
        );
        if let Err(err) = self.start_step() {
            self.finish(false, format!("Could not start extractor. {err}"));
            return Err(err);
        }
        Ok(())
    }

    fn start_step(&mut self) -> Result<()> {
        let step = self.steps.front_mut().context("Missing extractor step")?;
        let stage = step.stage;
        let mut child = step
            .command
            .spawn()
            .context("Failed to start the extractor")?;
        let (tx, rx) = unbounded();
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let errors = tx.clone();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if errors.send(format!("[stderr] {line}")).is_err() {
                    break;
                }
            }
        });
        self.rx = Some(rx);
        self.child = Some(child);
        self.running = true;
        self.status = format!("Starting {}", stage.label().to_lowercase());
        self.progress
            .update(stage.number().max(1), &self.status, 0, 0);
        self.push_log(self.status.clone());
        Ok(())
    }

    fn finish(&mut self, success: bool, status: String) {
        self.running = false;
        self.completed = success;
        self.status = status;
        if !success {
            self.extracted_scene = None;
        }
        self.push_log(self.status.clone());
        self.progress.finish(success);
        self.steps.clear();
        self.rx = None;
        self.child = None;
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
            self.finish(false, "Stopped".into());
        }
    }

    pub fn poll(&mut self) -> bool {
        let Some(stage) = self.steps.front().map(|s| s.stage) else {
            return false;
        };
        let mut changed = false;
        // Drain both pipes before advancing so late messages never reach the next step.
        while let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(line) => {
                    changed = true;
                    if let Some(data) = line.strip_prefix("@@ISLE_PROGRESS@@ ")
                        && let Ok(value) = serde_json::from_str::<serde_json::Value>(data)
                        && let Some(name) = value["name"].as_str()
                    {
                        let number = if stage == Stage::Export {
                            value["step"].as_u64().unwrap_or(2).clamp(1, 3) as u8
                        } else {
                            stage.number()
                        };
                        self.progress.update(
                            number,
                            name,
                            value["completed"].as_u64().unwrap_or(0),
                            value["total"].as_u64().unwrap_or(0),
                        );
                    } else {
                        self.push_log(line);
                    }
                }
                Err(TryRecvError::Empty) => return changed,
                Err(TryRecvError::Disconnected) => self.rx = None,
            }
        }
        let Some(child) = self.child.as_mut() else {
            return changed;
        };
        match child.try_wait() {
            Ok(None) => return changed,
            Err(e) => {
                self.stop();
                self.status = format!("Could not check extractor progress. {e}");
            }
            Ok(Some(status)) if !status.success() => {
                let reason = if status.code() == Some(2) {
                    "Check Game setup and the log."
                } else {
                    "See the log for details."
                };
                self.finish(false, format!("{} failed. {reason}", stage.label()));
            }
            Ok(Some(_)) => {
                let step = self.steps.pop_front().unwrap();
                if !stage.check(&step.output) {
                    self.finish(
                        false,
                        format!("{} output is missing. Check the log.", stage.label()),
                    );
                } else if let Some(next) = self.steps.front().map(|s| s.stage) {
                    if stage == Stage::Scene {
                        self.extracted_scene = Some(step.output);
                    }
                    if let Err(err) = self.start_step() {
                        self.finish(false, format!("Could not start {}. {err}", next.label()));
                    }
                } else {
                    self.finish(
                        true,
                        if stage == Stage::Export {
                            "Export complete"
                        } else {
                            "Scene, grass and collision ready"
                        }
                        .into(),
                    );
                }
            }
        }
        true
    }
}

impl Drop for ExtractorRunner {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests;
