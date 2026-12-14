use crate::discovery::is_likely_igpu;
use crate::encode::{EncodeOptions, OutputFormat};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, unbounded};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

pub const EVENT_PREFIX: &str = "@@ISLE_EVENT@@";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RenderProduct {
    Image,
    Tiles,
    Depth,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GridPreset {
    FastPreview4,
    Medium16,
    High38,
    Ultra75,
    Custom,
}

impl GridPreset {
    pub fn label(self) -> &'static str {
        match self {
            GridPreset::FastPreview4 => "Small",
            GridPreset::Medium16 => "Medium",
            GridPreset::High38 => "Large",
            GridPreset::Ultra75 => "Ultra",
            GridPreset::Custom => "Custom",
        }
    }

    pub fn grid_value(self) -> Option<u32> {
        match self {
            GridPreset::FastPreview4 => Some(4),
            GridPreset::Medium16 => Some(16),
            GridPreset::High38 => Some(38),
            GridPreset::Ultra75 => Some(75),
            GridPreset::Custom => None,
        }
    }
}

pub use crate::appearance::{LightingPreset, RenderStyle as RenderStyleMode};
use crate::appearance::{Appearance, RENDER_REVISION};
use crate::styles::StyleLibrary;
use clap::ValueEnum;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub is_discrete: bool,
    pub is_igpu: bool,
    pub has_hw_rt: bool,
    pub recommended: bool,
}

impl GpuDeviceInfo {
    pub fn display_label(&self) -> String {
        let rt_tag = if self.has_hw_rt { " RT" } else { "" };
        let tag = if self.is_igpu {
            " [iGPU]"
        } else if self.is_discrete {
            " [Discrete]"
        } else {
            ""
        };
        format!("{} ({}{rt_tag}){}", self.name, self.backend, tag)
    }
}

#[derive(Clone, Debug)]
pub struct RenderConfig {
    pub renderer_bin: PathBuf,
    pub scene_dir: PathBuf,
    pub out_dir: PathBuf,
    pub product: RenderProduct,
    pub depth_size: u32,
    pub grid_preset: GridPreset,
    pub grid: u32,
    pub tile_size: u32,
    pub look: Appearance,
    pub styles: StyleLibrary,
    pub edit_light: bool,
    pub use_rt: bool,
    pub sun_samples: u32,
    pub gi_samples: u32,
    pub live_preview: bool,
    pub preview_rt: bool,
    pub output_format: OutputFormat,
    pub jxl_distance: f32,
    pub jxl_effort: u8,
    pub tile_range: String,
    pub grass: bool,
    pub grass_density: f32,
    pub resume: bool,
    pub device_id: String,
    pub auto_build_pyramid: bool,
    /// True once the user manually edits or browses a custom Output folder path
    pub out_dir_customized: bool,
}

fn current_render(dir: &Path) -> bool {
    std::fs::read(dir.join("pyramid_manifest.json"))
        .ok()
        .and_then(|data| serde_json::from_slice::<serde_json::Value>(&data).ok())
        .and_then(|manifest| manifest["render_revision"].as_u64())
        == Some(u64::from(RENDER_REVISION))
}

impl RenderConfig {
    pub fn new(repo_root: &Path, renderer_bin: Option<PathBuf>) -> Self {
        let grid_preset = GridPreset::High38;
        let default_exe = if cfg!(windows) {
            "isle-map-render.exe"
        } else {
            "isle-map-render"
        };
        let mut cfg = Self {
            renderer_bin: renderer_bin.unwrap_or_else(|| {
                repo_root
                    .join("renderer")
                    .join("target")
                    .join("release")
                    .join(default_exe)
            }),
            scene_dir: crate::discovery::default_input(repo_root, "extracted/gateway"),
            out_dir: PathBuf::new(),
            product: RenderProduct::Image,
            depth_size: 4096,
            grid_preset,
            grid: grid_preset.grid_value().expect("Default tile size must have a grid"),
            tile_size: 2048,
            look: Appearance::default(),
            styles: StyleLibrary::load(repo_root),
            edit_light: false,
            use_rt: true,
            sun_samples: 8,
            gi_samples: 16,
            live_preview: false,
            preview_rt: false,
            output_format: OutputFormat::Jxl,
            jxl_distance: 1.0,
            jxl_effort: 5,
            tile_range: String::new(),
            grass: true,
            grass_density: 1.0,
            resume: true,
            device_id: "auto".to_string(),
            auto_build_pyramid: true,
            out_dir_customized: false,
        };
        cfg.sync_default_out_dir(repo_root);
        cfg
    }

    pub fn tile_settings(&self) -> crate::appearance::TileSettings {
        crate::appearance::TileSettings {
            look: self.look,
            rays: (self.look.style.mode() == 0 && self.use_rt)
                .then_some([self.sun_samples, self.gi_samples]),
            grass: self.grass.then_some(self.grass_density),
        }
    }

    /// Updates `out_dir` automatically when the user changes Scene, Grid, or Tile size
    /// (unless they explicitly typed or browsed a custom output directory), preventing
    /// incompatible grid/tile_size renders from clobbering `output/gateway_z7`.
    pub fn sync_default_out_dir(&mut self, repo_root: &Path) {
        if self.out_dir_customized {
            return;
        }
        let scene_slug = self
            .scene_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("gateway");
        // Keep the existing image and depth destinations independent of tile size.
        let folder = if self.product != RenderProduct::Tiles || (self.grid == 75 && self.tile_size == 2048) {
            format!("{scene_slug}_z7")
        } else {
            format!("{scene_slug}_{}x{}_{}", self.grid, self.grid, self.tile_size)
        };
        let folder = if self.output_format == OutputFormat::Png {
            format!("{folder}_png")
        } else {
            folder
        };
        let folder = if self.product == RenderProduct::Tiles {
            format!("{folder}{}", self.tile_settings().suffix())
        } else {
            folder
        };
        let base = repo_root.join("output").join(&folder);
        // Keep different versions of the ocean and shadows out of the same map.
        self.out_dir = if base.join("tiles").is_dir() && !current_render(&base) {
            repo_root.join("output").join(format!("{folder}_v{RENDER_REVISION}"))
        } else {
            base
        };
    }

    pub fn encode_options(&self) -> EncodeOptions {
        EncodeOptions {
            format: self.output_format,
            jxl_distance: self.jxl_distance,
            jxl_effort: self.jxl_effort,
        }
    }

    /// Scene and device options shared by depth, color images and tiles.
    fn scene_args(&self) -> Vec<String> {
        let mut args = self.input_args();
        args.extend(["--out".into(), self.out_dir.to_string_lossy().into_owned()]);
        args
    }

    fn input_args(&self) -> Vec<String> {
        let mut args = vec![
            "--scene".to_string(),
            self.scene_dir.to_string_lossy().to_string(),
            "--grass-density".to_string(),
            self.grass_density.clamp(0.0, 2.0).to_string(),
            "--device".to_string(),
            if self.device_id.trim().is_empty() {
                "auto".to_string()
            } else {
                self.device_id.trim().to_string()
            },
        ];

        if !self.grass {
            args.push("--no-grass".to_string());
        }
        args
    }

    fn color_args(&self) -> Vec<String> {
        let mut args = self.scene_args();
        let style = self.look.style;
        let preset = self.look.light.base;
        args.extend([
            "--style".into(), style.to_possible_value().unwrap().get_name().into(),
            "--preset".into(), preset.to_possible_value().unwrap().get_name().into(),
            "--sun-samples".into(), self.sun_samples.clamp(1, 32).to_string(),
            "--gi-samples".into(), self.gi_samples.clamp(1, 32).to_string(),
        ]);
        if self.look != Appearance::new(style, preset) {
            args.extend(["--look".into(), serde_json::to_string(&self.look).unwrap()]);
        }
        if !self.use_rt || style.mode() != 0 {
            args.push("--no-rt".to_string());
        }
        args
    }

    pub(crate) fn lighting_args(&self) -> Vec<String> {
        let mut args = self.input_args();
        args.extend([
            "--lighting-preview".into(), "--interactive".into(),
            "--style".into(), match self.look.style.mode() {
                1 => "unlit", 2 => "topographic", _ => "realistic",
            }.into(),
            "--sun-samples".into(), self.sun_samples.clamp(1, 32).to_string(),
            "--gi-samples".into(), self.gi_samples.clamp(1, 32).to_string(),
        ]);
        if !self.preview_rt || !self.use_rt || self.look.style.mode() != 0 {
            args.push("--no-rt".into());
        }
        args
    }

    pub fn build_render_args(&self) -> Vec<String> {
        let mut args = self.color_args();
        args.extend([
            "--grid".to_string(),
            self.grid.max(1).to_string(),
            "--tile-size".to_string(),
            self.tile_size.max(512).to_string(),
            "--pyramid".to_string(),
            "--format".to_string(),
            self.output_format.ext().to_string(),
            "--jxl-distance".to_string(),
            format!("{:.2}", self.jxl_distance.clamp(0.25, 4.0)),
            "--jxl-effort".to_string(),
            self.jxl_effort.clamp(1, 9).to_string(),
        ]);
        if self.resume {
            args.push("--resume".to_string());
        }
        if !self.auto_build_pyramid {
            args.push("--skip-pyramid-build".to_string());
        }

        let range_trimmed = self.tile_range.trim();
        if !range_trimmed.is_empty() {
            args.push("--tiles".to_string());
            args.push(range_trimmed.to_string());
        }

        args.push("--events-jsonl".to_string());
        args
    }

    pub fn build_list_devices_args(&self) -> Vec<String> {
        vec!["--list-devices".to_string()]
    }

    pub fn image_filename(&self) -> Option<String> {
        match self.product {
            RenderProduct::Image => Some("preview_4096.png".into()),
            RenderProduct::Depth => Some(format!("depth_{}.png", self.depth_size)),
            RenderProduct::Tiles => None,
        }
    }

    pub fn build_image_args(&self) -> Vec<String> {
        if self.product == RenderProduct::Depth {
            let mut args = self.scene_args();
            args.extend(["--depth-map".into(), self.depth_size.to_string(), "--events-jsonl".into()]);
            args
        } else {
            let mut args = self.color_args();
            args.extend(["--preview".into(), "4096".into(), "--events-jsonl".into()]);
            args
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum RenderEvent {
    Stage { step: u8, name: String, completed: u32, total: u32 },
    DepthProgress {
        completed: u32,
        total: u32,
        saving: bool,
    },
    Devices {
        devices: Vec<GpuDeviceInfo>,
    },
    Init {
        grid: Option<u32>,
        tile_size: Option<u32>,
        max_zoom: Option<u32>,
        total_tiles: Option<u32>,
        world_min: Option<[f32; 2]>,
        world_max: Option<[f32; 2]>,
        device_name: Option<String>,
        format: Option<String>,
    },
    BlockLoading {
        bx: u32,
        by: u32,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        message: Option<String>,
    },
    TileStart {
        tx: u32,
        ty: u32,
        zoom: u32,
    },
    TileDone {
        tx: u32,
        ty: u32,
        zoom: u32,
        path: String,
        elapsed_s: f32,
        eta_s: Option<f32>,
        completed: u32,
        total: u32,
        skipped: bool,
    },
    TileSkipped {
        tx: u32,
        ty: u32,
        zoom: u32,
        path: Option<String>,
        completed: Option<u32>,
        total: Option<u32>,
    },
    Error {
        message: String,
        fatal: bool,
    },
    Finished {
        completed: u32,
        skipped: u32,
        total: u32,
        elapsed_s: f32,
        output_dir: Option<String>,
    },
}

fn parse_device_value(val: &serde_json::Value, idx: usize) -> Option<GpuDeviceInfo> {
    let obj = val.as_object()?;
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("Unknown GPU")
        .to_string();
    let backend = obj
        .get("backend")
        .or_else(|| obj.get("type"))
        .or_else(|| obj.get("device_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("Vulkan")
        .to_string();
    let id = obj
        .get("id")
        .and_then(|v| {
            v.as_str()
                .map(|s| s.to_string())
                .or_else(|| v.as_u64().map(|n| n.to_string()))
        })
        .unwrap_or_else(|| format!("{backend}:{idx}"));
    let explicit_igpu = obj
        .get("is_igpu")
        .or_else(|| obj.get("is_integrated"))
        .or_else(|| obj.get("integrated"))
        .or_else(|| obj.get("igpu"))
        .and_then(|v| v.as_bool());
    let is_igpu = explicit_igpu.unwrap_or_else(|| is_likely_igpu(&name, &backend));
    let is_discrete = obj
        .get("is_discrete")
        .or_else(|| obj.get("discrete"))
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| !is_igpu && !backend.eq_ignore_ascii_case("CPU"));
    let has_hw_rt = obj
        .get("has_hw_rt")
        .and_then(|v| v.as_bool())
        .unwrap_or(is_discrete);
    let recommended = obj
        .get("recommended")
        .or_else(|| obj.get("selected"))
        .or_else(|| obj.get("use"))
        .or_else(|| obj.get("enabled"))
        .and_then(|v| v.as_bool())
        .unwrap_or(is_discrete);

    Some(GpuDeviceInfo {
        id,
        name,
        backend,
        is_discrete,
        is_igpu,
        has_hw_rt,
        recommended,
    })
}

pub fn parse_devices_array(raw_json: &str) -> Option<Vec<GpuDeviceInfo>> {
    let val: serde_json::Value = serde_json::from_str(raw_json.trim()).ok()?;
    if let Some(arr) = val.as_array() {
        let devs: Vec<GpuDeviceInfo> = arr
            .iter()
            .enumerate()
            .filter_map(|(i, v)| parse_device_value(v, i))
            .collect();
        if !devs.is_empty() {
            return Some(devs);
        }
    }
    if let Some(arr) = val.get("devices").and_then(|v| v.as_array()) {
        let devs: Vec<GpuDeviceInfo> = arr
            .iter()
            .enumerate()
            .filter_map(|(i, v)| parse_device_value(v, i))
            .collect();
        if !devs.is_empty() {
            return Some(devs);
        }
    }
    None
}

/// Parses a single stdout line from `isle-map-render` for `@@ISLE_EVENT@@ {json}`.
pub fn parse_event_line(line: &str) -> Option<RenderEvent> {
    let trimmed = line.trim();
    let json_str = trimmed.strip_prefix(EVENT_PREFIX)?.trim();
    let val: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let ev = val.get("event")?.as_str()?;

    let get_u32 = |keys: &[&str]| -> Option<u32> {
        for k in keys {
            if let Some(n) = val.get(*k).and_then(|v| v.as_u64()) {
                return Some(n as u32);
            }
        }
        None
    };
    let get_f32 = |keys: &[&str]| -> Option<f32> {
        for k in keys {
            if let Some(n) = val.get(*k).and_then(|v| v.as_f64()) {
                return Some(n as f32);
            }
        }
        None
    };
    let get_str = |keys: &[&str]| -> Option<String> {
        for k in keys {
            if let Some(s) = val.get(*k).and_then(|v| v.as_str()) {
                return Some(s.to_string());
            }
        }
        None
    };
    let get_vec2 = |key: &str| -> Option<[f32; 2]> {
        let arr = val.get(key)?.as_array()?;
        if arr.len() < 2 {
            return None;
        }
        Some([arr[0].as_f64()? as f32, arr[1].as_f64()? as f32])
    };

    match ev {
        "devices" => {
            let arr = val.get("devices").and_then(|v| v.as_array())?;
            let devices = arr
                .iter()
                .enumerate()
                .filter_map(|(i, v)| parse_device_value(v, i))
                .collect();
            Some(RenderEvent::Devices { devices })
        }
        "stage" => Some(RenderEvent::Stage {
            step: get_u32(&["step"]).unwrap_or(2).clamp(1, 3) as u8,
            name: get_str(&["name"])?,
            completed: get_u32(&["completed"]).unwrap_or(0),
            total: get_u32(&["total"]).unwrap_or(0),
        }),
        "depth_progress" => Some(RenderEvent::DepthProgress {
            completed: get_u32(&["completed"])?,
            total: get_u32(&["total"])?,
            saving: val.get("saving").and_then(|v| v.as_bool()).unwrap_or(false),
        }),
        "init" => Some(RenderEvent::Init {
            grid: get_u32(&["grid"]),
            tile_size: get_u32(&["tile_size"]),
            max_zoom: get_u32(&["max_zoom", "zoom"]),
            total_tiles: get_u32(&["total", "total_tiles"]),
            world_min: get_vec2("world_min"),
            world_max: get_vec2("world_max"),
            device_name: get_str(&["device_name", "device", "gpu"]),
            format: get_str(&["format"]),
        }),
        "block_loading" => {
            let bx = get_u32(&["bx", "block_x"]).unwrap_or(0);
            let by = get_u32(&["by", "block_y"]).unwrap_or(0);
            let bs = get_u32(&["block_size"]).unwrap_or(8);
            let x0 = get_u32(&["x0", "tx0", "tile_x0"]).unwrap_or(bx * bs);
            let y0 = get_u32(&["y0", "ty0", "tile_y0"]).unwrap_or(by * bs);
            let x1 = get_u32(&["x1", "tx1", "tile_x1"]).unwrap_or(x0 + bs.saturating_sub(1));
            let y1 = get_u32(&["y1", "ty1", "tile_y1"]).unwrap_or(y0 + bs.saturating_sub(1));
            Some(RenderEvent::BlockLoading {
                bx,
                by,
                x0,
                y0,
                x1,
                y1,
                message: get_str(&["message", "msg"]),
            })
        }
        "tile_start" => Some(RenderEvent::TileStart {
            tx: get_u32(&["tx", "x"])?,
            ty: get_u32(&["ty", "y"])?,
            zoom: get_u32(&["zoom", "z"]).unwrap_or(0),
        }),
        "tile_done" => Some(RenderEvent::TileDone {
            tx: get_u32(&["tx", "x"])?,
            ty: get_u32(&["ty", "y"])?,
            zoom: get_u32(&["zoom", "z"]).unwrap_or(0),
            path: get_str(&["path"]).unwrap_or_default(),
            elapsed_s: get_f32(&["secs", "elapsed_s", "seconds", "duration_s"]).unwrap_or(0.0),
            eta_s: get_f32(&["eta_s"]).filter(|t| t.is_finite() && *t >= 0.),
            completed: get_u32(&["completed", "done"]).unwrap_or(0),
            total: get_u32(&["total"]).unwrap_or(0),
            skipped: val
                .get("skipped")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        }),
        "tile_skipped" => Some(RenderEvent::TileSkipped {
            tx: get_u32(&["tx", "x"])?,
            ty: get_u32(&["ty", "y"])?,
            zoom: get_u32(&["zoom", "z"]).unwrap_or(0),
            path: get_str(&["path"]),
            completed: get_u32(&["completed", "done"]),
            total: get_u32(&["total"]),
        }),
        "error" => Some(RenderEvent::Error {
            message: get_str(&["message", "error", "msg"])
                .unwrap_or_else(|| "Unknown renderer error".to_string()),
            fatal: val.get("fatal").and_then(|v| v.as_bool()).unwrap_or(false),
        }),
        "finished" => Some(RenderEvent::Finished {
            completed: get_u32(&["completed", "rendered"]).unwrap_or(0),
            skipped: get_u32(&["skipped"]).unwrap_or(0),
            total: get_u32(&["total"]).unwrap_or(0),
            elapsed_s: get_f32(&["elapsed_s", "seconds", "secs"]).unwrap_or(0.0),
            output_dir: get_str(&["output_dir", "out"]),
        }),
        _ => None,
    }
}

pub enum RenderMsg {
    Event(RenderEvent),
    LogLine(String),
    ProcessExited {
        image_path: Option<PathBuf>,
        success: bool,
        code: Option<i32>,
        cancelled: bool,
    },
}

pub enum ProbeMsg {
    Devices(Result<Vec<GpuDeviceInfo>, String>),
}

pub struct RenderRunner {
    child: Arc<Mutex<Option<Child>>>,
    msg_rx: Option<Receiver<RenderMsg>>,
    probe_rx: Option<Receiver<ProbeMsg>>,
    pub running: bool,
    pub probing: bool,
    pub cancelled: Arc<std::sync::atomic::AtomicBool>,
}

pub(crate) fn renderer_command(bin: &Path) -> Command {
    // Only lower the child process priority. Keep the foreground viewer responsive.
    #[cfg(target_os = "linux")]
    let mut cmd = if Path::new("/usr/bin/nice").is_file() {
        let mut c = Command::new("/usr/bin/nice");
        c.args(["-n", "10"]).arg(bin);
        c
    } else {
        Command::new(bin)
    };
    #[cfg(not(target_os = "linux"))]
    let mut cmd = Command::new(bin);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08004000); // No console, below normal priority
    }
    let cores = thread::available_parallelism().map(usize::from).unwrap_or(2);
    let workers = (cores / 3).clamp(1, 4);
    cmd.env("RAYON_NUM_THREADS", workers.to_string());
    cmd
}

impl Default for RenderRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderRunner {
    pub fn new() -> Self {
        Self {
            child: Arc::new(Mutex::new(None)),
            msg_rx: None,
            probe_rx: None,
            running: false,
            probing: false,
            cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    pub fn probe_devices(&mut self, cfg: &RenderConfig) {
        if self.probing {
            return;
        }
        let bin = cfg.renderer_bin.clone();
        let args = cfg.build_list_devices_args();
        let (tx, rx) = unbounded();
        self.probe_rx = Some(rx);
        self.probing = true;

        thread::Builder::new()
            .name("gpu-device-probe".into())
            .spawn(move || {
                if !bin.is_file() {
                    let _ = tx.send(ProbeMsg::Devices(Err(format!(
                        "Renderer binary not found: {}",
                        bin.display()
                    ))));
                    return;
                }
                let output = renderer_command(&bin)
                    .args(&args)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .output();
                match output {
                    Ok(out) => {
                        let stdout = String::from_utf8_lossy(&out.stdout);
                        let mut found: Option<Vec<GpuDeviceInfo>> = None;
                        for line in stdout.lines() {
                            if let Some(RenderEvent::Devices { devices }) = parse_event_line(line) {
                                found = Some(devices);
                                break;
                            }
                        }
                        if found.is_none() {
                            found = parse_devices_array(&stdout);
                        }
                        if let Some(devs) = found {
                            let _ = tx.send(ProbeMsg::Devices(Ok(devs)));
                        } else {
                            let stderr = String::from_utf8_lossy(&out.stderr);
                            let snippet = stderr
                                .lines()
                                .rev()
                                .take(4)
                                .collect::<Vec<_>>()
                                .into_iter()
                                .rev()
                                .collect::<Vec<_>>()
                                .join(" | ");
                            let _ = tx.send(ProbeMsg::Devices(Err(format!(
                                "No GPU devices parsed (exit {:?}): {snippet}",
                                out.status.code()
                            ))));
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(ProbeMsg::Devices(Err(format!(
                            "Failed to launch renderer ({}): {e}",
                            bin.display()
                        ))));
                    }
                }
            })
            .ok();
    }

    pub fn start_render(&mut self, cfg: &RenderConfig) -> Result<()> {
        if cfg.out_dir.join("tiles").exists() && (cfg.resume || !cfg.tile_range.trim().is_empty()) {
            let manifest = std::fs::read(cfg.out_dir.join("pyramid_manifest.json")).ok()
                .and_then(|b| serde_json::from_slice::<crate::map_source::PyramidManifest>(&b).ok());
            let compatible = manifest.is_some_and(|m| {
                let Some(previous) = m.tile_settings else { return false };
                let mut requested = cfg.tile_settings();
                // The chosen GPU may fall back to raster. The renderer checks
                // the actual backend again before writing any files.
                if previous.rays.is_none() {
                    requested.rays = None;
                }
                m.render_revision == RENDER_REVISION && previous == requested
                    && m.grid == cfg.grid && m.tile_size == cfg.tile_size
                    && m.format == cfg.output_format.ext()
            });
            if !compatible {
                bail!("These tiles have different settings. Choose an empty folder or render the whole map with tile reuse off.");
            }
        }
        let args = cfg.build_render_args();
        self.spawn_process(&cfg.renderer_bin, &cfg.scene_dir, &cfg.out_dir, &args, None)
    }

    pub fn start_image(&mut self, cfg: &RenderConfig) -> Result<()> {
        let args = cfg.build_image_args();
        let image_path = cfg.out_dir.join(cfg.image_filename().context("Choose an image output")?);
        self.spawn_process(
            &cfg.renderer_bin,
            &cfg.scene_dir,
            &cfg.out_dir,
            &args,
            Some(image_path),
        )
    }

    fn spawn_process(
        &mut self,
        bin: &Path,
        scene_dir: &Path,
        out_dir: &Path,
        args: &[String],
        image_path: Option<PathBuf>,
    ) -> Result<()> {
        if self.running {
            bail!("A render is already running");
        }
        if !bin.is_file() {
            bail!(
                "Native renderer binary not found at {} (build renderer/ first)",
                bin.display()
            );
        }
        if !scene_dir.is_dir() {
            bail!(
                "Extracted scene directory not found at {}",
                scene_dir.display()
            );
        }
        std::fs::create_dir_all(out_dir).with_context(|| {
            format!("Failed to create output directory {}", out_dir.display())
        })?;

        let mut cmd = renderer_command(bin);
        let cores = thread::available_parallelism().map(usize::from).unwrap_or(2);
        cmd
            .args(args)
            .args(["--interactive", "--encode-threads", if cores >= 8 { "2" } else { "1" }])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!("Failed to spawn isle-map-render at {}", bin.display())
        })?;

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        self.cancelled
            .store(false, std::sync::atomic::Ordering::SeqCst);
        {
            let mut slot = self.child.lock().unwrap();
            *slot = Some(child);
        }

        let (tx, rx) = unbounded::<RenderMsg>();
        self.msg_rx = Some(rx);
        self.running = true;

        let stdout_handle = stdout.and_then(|out| {
            let tx_out = tx.clone();
            thread::Builder::new()
                .name("rt-render-stdout".into())
                .spawn(move || {
                    let reader = BufReader::new(out);
                    for line in reader.lines().map_while(Result::ok) {
                        if let Some(ev) = parse_event_line(&line) {
                            let _ = tx_out.send(RenderMsg::Event(ev));
                        } else if !line.trim().is_empty() {
                            let _ = tx_out.send(RenderMsg::LogLine(line));
                        }
                    }
                })
                .ok()
        });

        let stderr_handle = stderr.and_then(|err| {
            let tx_err = tx.clone();
            thread::Builder::new()
                .name("rt-render-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(err);
                    for line in reader.lines().map_while(Result::ok) {
                        if !line.trim().is_empty() {
                            let _ = tx_err.send(RenderMsg::LogLine(format!("[stderr] {line}")));
                        }
                    }
                })
                .ok()
        });

        let child_arc = Arc::clone(&self.child);
        let cancelled_arc = Arc::clone(&self.cancelled);
        thread::Builder::new()
            .name("rt-render-wait".into())
            .spawn(move || {
                let mut exit_result: Option<(bool, Option<i32>)> = None;
                loop {
                    let status = {
                        let mut guard = child_arc.lock().unwrap();
                        if let Some(c) = guard.as_mut() {
                            match c.try_wait() {
                                Ok(Some(st)) => {
                                    *guard = None;
                                    Some(Ok(st))
                                }
                                Ok(None) => None,
                                Err(e) => {
                                    *guard = None;
                                    Some(Err(e))
                                }
                            }
                        } else {
                            break;
                        }
                    };
                    if let Some(res) = status {
                        exit_result = Some(match res {
                            Ok(st) => (st.success(), st.code()),
                            Err(_) => (false, None),
                        });
                        break;
                    }
                    thread::sleep(std::time::Duration::from_millis(60));
                }

                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }

                let was_cancelled =
                    cancelled_arc.load(std::sync::atomic::Ordering::SeqCst);
                let (success, code) = exit_result.unwrap_or((false, None));
                let _ = tx.send(RenderMsg::ProcessExited {
                    image_path,
                    success,
                    code,
                    cancelled: was_cancelled,
                });
            })
            .ok();

        Ok(())
    }

    pub fn stop(&mut self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if let Ok(mut guard) = self.child.lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
            *guard = None;
        }
        self.running = false;
    }

    pub fn poll_probe(&mut self) -> Option<Result<Vec<GpuDeviceInfo>, String>> {
        let rx = self.probe_rx.as_ref()?;
        match rx.try_recv() {
            Ok(ProbeMsg::Devices(res)) => {
                self.probing = false;
                self.probe_rx = None;
                Some(res)
            }
            Err(_) => None,
        }
    }

    pub fn drain_messages(&mut self) -> Vec<RenderMsg> {
        let mut out = Vec::new();
        if let Some(rx) = &self.msg_rx {
            while let Ok(m) = rx.try_recv() {
                if matches!(m, RenderMsg::ProcessExited { .. }) {
                    self.running = false;
                }
                out.push(m);
            }
        }
        out
    }
}

impl Drop for RenderRunner {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn resolve_event_tile_path(out_root: &Path, event_path: &str) -> PathBuf {
    let p = PathBuf::from(event_path);
    if p.is_absolute() {
        p
    } else {
        out_root.join(p)
    }
}
