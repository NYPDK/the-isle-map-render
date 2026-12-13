use crate::discovery::is_likely_igpu;
use crate::encode::{EncodeOptions, OutputFormat, transcode_png_to_jxl};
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
            GridPreset::FastPreview4 => "4x4 Fast Preview",
            GridPreset::Medium16 => "16x16 Medium",
            GridPreset::High38 => "38x38 High",
            GridPreset::Ultra75 => "75x75 Ultra (23.6 GP)",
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LightingPreset {
    Reference,
    GoldenHour,
    Dramatic,
    Overcast,
    Custom,
}

impl LightingPreset {
    pub fn label(self) -> &'static str {
        match self {
            LightingPreset::Reference => "Reference",
            LightingPreset::GoldenHour => "Golden Hour",
            LightingPreset::Dramatic => "Dramatic",
            LightingPreset::Overcast => "Overcast",
            LightingPreset::Custom => "Custom",
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            LightingPreset::Reference | LightingPreset::Custom => "reference",
            LightingPreset::GoldenHour => "golden_hour",
            LightingPreset::Dramatic => "dramatic",
            LightingPreset::Overcast => "overcast",
        }
    }

    /// Default (sun_elevation_deg, sun_azimuth_deg, exposure_ev) calibrated to blender_renderer/presets.json
    pub fn defaults(self) -> (f32, f32, f32) {
        match self {
            LightingPreset::Reference | LightingPreset::Custom => (47.0, 225.0, -1.22),
            LightingPreset::GoldenHour => (19.0, 240.0, -0.58),
            LightingPreset::Dramatic => (28.0, 215.0, -1.00),
            LightingPreset::Overcast => (56.0, 225.0, -0.88),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub is_discrete: bool,
    pub is_igpu: bool,
    pub recommended: bool,
}

impl GpuDeviceInfo {
    pub fn display_label(&self) -> String {
        let tag = if self.is_igpu {
            " [iGPU WARNING]"
        } else if self.is_discrete {
            " [Discrete]"
        } else if self.backend.eq_ignore_ascii_case("CPU") {
            " [CPU]"
        } else {
            ""
        };
        format!("{} ({}){}", self.name, self.backend, tag)
    }
}

#[derive(Clone, Debug)]
pub struct CyclesRenderConfig {
    pub blender_path: PathBuf,
    pub render_script: PathBuf,
    pub build_project_script: Option<PathBuf>,
    pub scene_dir: PathBuf,
    pub out_dir: PathBuf,
    pub grid_preset: GridPreset,
    pub grid: u32,
    pub tile_size: u32,
    pub samples: u32,
    pub lighting_preset: LightingPreset,
    pub sun_elevation: f32,
    pub sun_azimuth: f32,
    pub exposure: f32,
    pub output_format: OutputFormat,
    pub jxl_distance: f32,
    pub jxl_effort: u8,
    pub tile_range: String,
    pub block_size: u32,
    pub grass: bool,
    pub resume: bool,
    pub device_id: String,
    pub save_blend: Option<PathBuf>,
    pub auto_build_pyramid: bool,
}

impl CyclesRenderConfig {
    pub fn new(repo_root: &Path, blender: Option<PathBuf>, render_script: Option<PathBuf>, build_script: Option<PathBuf>) -> Self {
        let (elev, azim, exp) = LightingPreset::Reference.defaults();
        Self {
            blender_path: blender.unwrap_or_else(|| {
                if cfg!(windows) {
                    PathBuf::from("blender.exe")
                } else {
                    PathBuf::from("blender")
                }
            }),
            render_script: render_script
                .unwrap_or_else(|| repo_root.join("blender_renderer").join("render_tiles.py")),
            build_project_script: build_script.or_else(|| {
                Some(repo_root.join("blender_renderer").join("build_project.py"))
            }),
            scene_dir: repo_root.join("extracted").join("gateway"),
            out_dir: repo_root.join("output").join("gateway_cycles"),
            grid_preset: GridPreset::Medium16,
            grid: 16,
            tile_size: 1024,
            samples: 64,
            lighting_preset: LightingPreset::Reference,
            sun_elevation: elev,
            sun_azimuth: azim,
            exposure: exp,
            output_format: OutputFormat::Png,
            jxl_distance: 1.25,
            jxl_effort: 6,
            tile_range: String::new(),
            block_size: 4,
            grass: true,
            resume: true,
            device_id: "auto".to_string(),
            save_blend: None,
            auto_build_pyramid: true,
        }
    }

    pub fn encode_options(&self) -> EncodeOptions {
        EncodeOptions {
            format: self.output_format,
            jxl_distance: self.jxl_distance,
            jxl_effort: self.jxl_effort,
        }
    }

    /// Builds exact frozen CLI argument list for Blender Cycles orthographic renderer.
    /// Strictly NEVER passes `--cycles-device HIP` (discrete GPU selection happens safely inside Python).
    pub fn build_render_args(&self) -> Vec<String> {
        let mut args = vec![
            "-b".to_string(),
            "--factory-startup".to_string(),
            "--python-exit-code".to_string(),
            "1".to_string(),
            "--python".to_string(),
            self.render_script.to_string_lossy().to_string(),
            "--".to_string(),
            "--scene".to_string(),
            self.scene_dir.to_string_lossy().to_string(),
            "--out".to_string(),
            self.out_dir.to_string_lossy().to_string(),
            "--grid".to_string(),
            self.grid.max(1).to_string(),
            "--tile-size".to_string(),
            self.tile_size.max(64).to_string(),
            "--samples".to_string(),
            self.samples.clamp(4, 1024).to_string(),
            "--preset".to_string(),
            self.lighting_preset.cli_name().to_string(),
            "--block-size".to_string(),
            self.block_size.clamp(1, 16).to_string(),
            "--device".to_string(),
            if self.device_id.trim().is_empty() {
                "auto".to_string()
            } else {
                self.device_id.trim().to_string()
            },
        ];

        if self.lighting_preset == LightingPreset::Custom {
            args.push("--sun-elevation".to_string());
            args.push(format!("{:.2}", self.sun_elevation));
            args.push("--sun-azimuth".to_string());
            args.push(format!("{:.2}", self.sun_azimuth));
            args.push("--exposure".to_string());
            args.push(format!("{:.2}", self.exposure));
        } else {
            let (def_e, def_a, def_x) = self.lighting_preset.defaults();
            if (self.sun_elevation - def_e).abs() > 0.05 {
                args.push("--sun-elevation".to_string());
                args.push(format!("{:.2}", self.sun_elevation));
            }
            if (self.sun_azimuth - def_a).abs() > 0.05 {
                args.push("--sun-azimuth".to_string());
                args.push(format!("{:.2}", self.sun_azimuth));
            }
            if (self.exposure - def_x).abs() > 0.01 {
                args.push("--exposure".to_string());
                args.push(format!("{:.2}", self.exposure));
            }
        }

        let range_trimmed = self.tile_range.trim();
        if !range_trimmed.is_empty() {
            args.push("--tiles".to_string());
            args.push(range_trimmed.to_string());
        }

        if self.resume {
            args.push("--resume".to_string());
        }
        if self.grass {
            args.push("--grass".to_string());
        } else {
            args.push("--no-grass".to_string());
        }
        if let Some(blend_path) = &self.save_blend {
            args.push("--save-blend".to_string());
            args.push(blend_path.to_string_lossy().to_string());
        }

        args.push("--events-jsonl".to_string());
        args
    }

    pub fn build_list_devices_args(&self) -> Vec<String> {
        vec![
            "-b".to_string(),
            "--factory-startup".to_string(),
            "--python-exit-code".to_string(),
            "1".to_string(),
            "--python".to_string(),
            self.render_script.to_string_lossy().to_string(),
            "--".to_string(),
            "--list-devices".to_string(),
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CyclesEvent {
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
        .unwrap_or("Unknown Device")
        .to_string();
    let backend = obj
        .get("backend")
        .or_else(|| obj.get("type"))
        .or_else(|| obj.get("device_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("CPU")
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

/// Parses a single stdout line from `blender_renderer/render_tiles.py` for `@@ISLE_EVENT@@ {json}`.
pub fn parse_event_line(line: &str) -> Option<CyclesEvent> {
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
            Some(CyclesEvent::Devices { devices })
        }
        "init" => Some(CyclesEvent::Init {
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
            let bs = get_u32(&["block_size"]).unwrap_or(4);
            let x0 = get_u32(&["x0", "tx0", "tile_x0"]).unwrap_or(bx * bs);
            let y0 = get_u32(&["y0", "ty0", "tile_y0"]).unwrap_or(by * bs);
            let x1 = get_u32(&["x1", "tx1", "tile_x1"]).unwrap_or(x0 + bs.saturating_sub(1));
            let y1 = get_u32(&["y1", "ty1", "tile_y1"]).unwrap_or(y0 + bs.saturating_sub(1));
            Some(CyclesEvent::BlockLoading {
                bx,
                by,
                x0,
                y0,
                x1,
                y1,
                message: get_str(&["message", "msg"]),
            })
        }
        "tile_start" => Some(CyclesEvent::TileStart {
            tx: get_u32(&["tx", "x"])?,
            ty: get_u32(&["ty", "y"])?,
            zoom: get_u32(&["zoom", "z"]).unwrap_or(0),
        }),
        "tile_done" => Some(CyclesEvent::TileDone {
            tx: get_u32(&["tx", "x"])?,
            ty: get_u32(&["ty", "y"])?,
            zoom: get_u32(&["zoom", "z"]).unwrap_or(0),
            path: get_str(&["path"]).unwrap_or_default(),
            elapsed_s: get_f32(&["elapsed_s", "seconds", "duration_s"]).unwrap_or(0.0),
            completed: get_u32(&["completed", "done"]).unwrap_or(0),
            total: get_u32(&["total"]).unwrap_or(0),
            skipped: val
                .get("skipped")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        }),
        "tile_skipped" => Some(CyclesEvent::TileSkipped {
            tx: get_u32(&["tx", "x"])?,
            ty: get_u32(&["ty", "y"])?,
            zoom: get_u32(&["zoom", "z"]).unwrap_or(0),
            path: get_str(&["path"]),
            completed: get_u32(&["completed", "done"]),
            total: get_u32(&["total"]),
        }),
        "error" => Some(CyclesEvent::Error {
            message: get_str(&["message", "error", "msg"])
                .unwrap_or_else(|| "Unknown Cycles error".to_string()),
            fatal: val.get("fatal").and_then(|v| v.as_bool()).unwrap_or(false),
        }),
        "finished" => Some(CyclesEvent::Finished {
            completed: get_u32(&["completed", "rendered"]).unwrap_or(0),
            skipped: get_u32(&["skipped"]).unwrap_or(0),
            total: get_u32(&["total"]).unwrap_or(0),
            elapsed_s: get_f32(&["elapsed_s", "seconds"]).unwrap_or(0.0),
            output_dir: get_str(&["output_dir", "out"]),
        }),
        _ => None,
    }
}

pub enum CyclesMsg {
    Event(CyclesEvent),
    LogLine(String),
    JxlEncoded {
        tx: u32,
        ty: u32,
        zoom: u32,
        jxl_path: PathBuf,
    },
    ProcessExited {
        success: bool,
        code: Option<i32>,
        cancelled: bool,
    },
}

pub enum ProbeMsg {
    Devices(Result<Vec<GpuDeviceInfo>, String>),
}

pub struct CyclesRunner {
    child: Arc<Mutex<Option<Child>>>,
    msg_rx: Option<Receiver<CyclesMsg>>,
    probe_rx: Option<Receiver<ProbeMsg>>,
    pub running: bool,
    pub probing: bool,
    pub cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl Default for CyclesRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl CyclesRunner {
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

    pub fn probe_devices(&mut self, cfg: &CyclesRenderConfig) {
        if self.probing {
            return;
        }
        let blender = cfg.blender_path.clone();
        let script = cfg.render_script.clone();
        let args = cfg.build_list_devices_args();
        let (tx, rx) = unbounded();
        self.probe_rx = Some(rx);
        self.probing = true;

        thread::Builder::new()
            .name("blender-device-probe".into())
            .spawn(move || {
                if !script.is_file() {
                    let _ = tx.send(ProbeMsg::Devices(Err(format!(
                        "Render script not found: {}",
                        script.display()
                    ))));
                    return;
                }
                let output = Command::new(&blender)
                    .args(&args)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .output();
                match output {
                    Ok(out) => {
                        let stdout = String::from_utf8_lossy(&out.stdout);
                        let mut found: Option<Vec<GpuDeviceInfo>> = None;
                        for line in stdout.lines() {
                            if let Some(CyclesEvent::Devices { devices }) = parse_event_line(line) {
                                found = Some(devices);
                                break;
                            }
                        }
                        if found.is_none() {
                            // Try parsing raw JSON array or object from stdout lines
                            for line in stdout.lines() {
                                let t = line.trim();
                                if t.starts_with('[') || t.starts_with('{') {
                                    if let Some(devs) = parse_devices_array(t) {
                                        found = Some(devs);
                                        break;
                                    }
                                }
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
                                "No devices parsed (exit {:?}): {snippet}",
                                out.status.code()
                            ))));
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(ProbeMsg::Devices(Err(format!(
                            "Failed to launch Blender ({}): {e}",
                            blender.display()
                        ))));
                    }
                }
            })
            .ok();
    }

    pub fn start_render(&mut self, cfg: &CyclesRenderConfig) -> Result<()> {
        if self.running {
            bail!("A Cycles render is already running");
        }
        if !cfg.render_script.is_file() {
            bail!(
                "Blender render script not found at {}",
                cfg.render_script.display()
            );
        }
        if !cfg.scene_dir.is_dir() {
            bail!(
                "Extracted scene directory not found at {}",
                cfg.scene_dir.display()
            );
        }
        std::fs::create_dir_all(&cfg.out_dir).with_context(|| {
            format!("Failed to create output directory {}", cfg.out_dir.display())
        })?;

        let args = cfg.build_render_args();
        let mut cmd = Command::new(&cfg.blender_path);
        cmd.args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to spawn Blender at {}",
                cfg.blender_path.display()
            )
        })?;

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        self.cancelled
            .store(false, std::sync::atomic::Ordering::SeqCst);
        {
            let mut slot = self.child.lock().unwrap();
            *slot = Some(child);
        }

        let (tx, rx) = unbounded::<CyclesMsg>();
        self.msg_rx = Some(rx);
        self.running = true;

        // Optional background pure-Rust JXL transcode workers if user chose JXL output.
        // The sole sender lives inside `cycles-stdout` so stdout EOF closes the channel cleanly,
        // and `cycles-wait` joins stdout + stderr + all JXL workers BEFORE sending ProcessExited!
        let mut jxl_handles: Vec<thread::JoinHandle<()>> = Vec::new();
        let jxl_sender = if cfg.output_format == OutputFormat::Jxl {
            let (jtx, jrx) = unbounded::<(u32, u32, u32, PathBuf)>();
            let enc_opts = cfg.encode_options();
            for wid in 0..2 {
                let jrx_c = jrx.clone();
                let msg_tx_c = tx.clone();
                if let Ok(h) = thread::Builder::new()
                    .name(format!("live-jxl-enc-{wid}"))
                    .spawn(move || {
                        while let Ok((tile_x, tile_y, zoom, png_path)) = jrx_c.recv() {
                            match transcode_png_to_jxl(&png_path, enc_opts, true) {
                                Ok(jxl_path) => {
                                    let _ = msg_tx_c.send(CyclesMsg::JxlEncoded {
                                        tx: tile_x,
                                        ty: tile_y,
                                        zoom,
                                        jxl_path,
                                    });
                                }
                                Err(e) => {
                                    let _ = msg_tx_c.send(CyclesMsg::LogLine(format!(
                                        "[JXL] Encode warning for ({tile_x},{tile_y}): {e}"
                                    )));
                                }
                            }
                        }
                    })
                {
                    jxl_handles.push(h);
                }
            }
            Some(jtx)
        } else {
            None
        };

        let out_root = cfg.out_dir.clone();
        let stdout_handle = if let Some(out) = stdout {
            let tx_out = tx.clone();
            let jxl_tx_out = jxl_sender;
            thread::Builder::new()
                .name("cycles-stdout".into())
                .spawn(move || {
                    let reader = BufReader::new(out);
                    for line in reader.lines().map_while(Result::ok) {
                        if let Some(ev) = parse_event_line(&line) {
                            if let CyclesEvent::TileDone {
                                tx: tile_x,
                                ty: tile_y,
                                zoom,
                                ref path,
                                skipped,
                                ..
                            } = ev
                            {
                                if !skipped {
                                    if let Some(jtx) = &jxl_tx_out {
                                        let full = resolve_event_tile_path(&out_root, path);
                                        if full.extension().and_then(|e| e.to_str()) == Some("png")
                                            && full.is_file()
                                        {
                                            let _ = jtx.send((tile_x, tile_y, zoom, full));
                                        }
                                    }
                                }
                            }
                            let _ = tx_out.send(CyclesMsg::Event(ev));
                        } else if !line.trim().is_empty() {
                            let _ = tx_out.send(CyclesMsg::LogLine(line));
                        }
                    }
                    // jxl_tx_out drops here on EOF, signaling all JXL workers to drain and exit
                })
                .ok()
        } else {
            drop(jxl_sender);
            None
        };

        let stderr_handle = if let Some(err) = stderr {
            let tx_err = tx.clone();
            thread::Builder::new()
                .name("cycles-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(err);
                    for line in reader.lines().map_while(Result::ok) {
                        if !line.trim().is_empty() {
                            let _ = tx_err.send(CyclesMsg::LogLine(format!("[stderr] {line}")));
                        }
                    }
                })
                .ok()
        } else {
            None
        };

        // Waiter thread joins stdout, stderr, and all JXL workers AFTER child exit before emitting ProcessExited
        let child_arc = Arc::clone(&self.child);
        let cancelled_arc = Arc::clone(&self.cancelled);
        thread::Builder::new()
            .name("cycles-wait".into())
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
                    thread::sleep(std::time::Duration::from_millis(80));
                }

                // Drain stdout/stderr and all background JXL encodes before firing ProcessExited
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                for h in jxl_handles {
                    let _ = h.join();
                }

                let was_cancelled =
                    cancelled_arc.load(std::sync::atomic::Ordering::SeqCst);
                let (success, code) = exit_result.unwrap_or((false, None));
                let _ = tx.send(CyclesMsg::ProcessExited {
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

    pub fn drain_messages(&mut self) -> Vec<CyclesMsg> {
        let mut out = Vec::new();
        if let Some(rx) = &self.msg_rx {
            while let Ok(m) = rx.try_recv() {
                if matches!(m, CyclesMsg::ProcessExited { .. }) {
                    self.running = false;
                }
                out.push(m);
            }
        }
        out
    }
}

impl Drop for CyclesRunner {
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

/// Builds (if needed) and opens the orthographic `.blend` project file in Blender GUI.
pub fn open_project_in_blender(cfg: &CyclesRenderConfig) -> Result<PathBuf> {
    let blend_path = cfg
        .save_blend
        .clone()
        .unwrap_or_else(|| cfg.out_dir.join("gateway_ortho.blend"));
    if let Some(parent) = blend_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let blender = cfg.blender_path.clone();
    let scene = cfg.scene_dir.clone();
    let build_script = cfg.build_project_script.clone();
    let render_script = cfg.render_script.clone();
    let preset = cfg.lighting_preset.cli_name().to_string();
    let sun_elevation = cfg.sun_elevation;
    let sun_azimuth = cfg.sun_azimuth;
    let exposure = cfg.exposure;
    let samples = cfg.samples.clamp(4, 1024);
    let tile_size = cfg.tile_size.max(64);
    let device_id = if cfg.device_id.trim().is_empty() {
        "auto".to_string()
    } else {
        cfg.device_id.trim().to_string()
    };
    let grass = cfg.grass;
    let out_blend = blend_path.clone();

    thread::Builder::new()
        .name("open-blend-project".into())
        .spawn(move || {
            if !out_blend.is_file() {
                if let Some(bs) = build_script.filter(|p| p.is_file()) {
                    let mut args = vec![
                        "-b".to_string(),
                        "--factory-startup".to_string(),
                        "--python-exit-code".to_string(),
                        "1".to_string(),
                        "--python".to_string(),
                        bs.to_string_lossy().to_string(),
                        "--".to_string(),
                        "--scene".to_string(),
                        scene.to_string_lossy().to_string(),
                        "--out".to_string(),
                        out_blend.to_string_lossy().to_string(),
                        "--preset".to_string(),
                        preset.clone(),
                        "--sun-elevation".to_string(),
                        format!("{sun_elevation:.2}"),
                        "--sun-azimuth".to_string(),
                        format!("{sun_azimuth:.2}"),
                        "--exposure".to_string(),
                        format!("{exposure:.2}"),
                        "--samples".to_string(),
                        samples.to_string(),
                        "--tile-size".to_string(),
                        tile_size.to_string(),
                        "--device".to_string(),
                        device_id.clone(),
                    ];
                    args.push(if grass {
                        "--grass".to_string()
                    } else {
                        "--no-grass".to_string()
                    });
                    let _ = Command::new(&blender).args(&args).status();
                } else if render_script.is_file() {
                    let _ = Command::new(&blender)
                        .args([
                            "-b",
                            "--factory-startup",
                            "--python-exit-code",
                            "1",
                            "--python",
                            &render_script.to_string_lossy(),
                            "--",
                            "--scene",
                            &scene.to_string_lossy(),
                            "--out",
                            &out_blend
                                .parent()
                                .unwrap_or(Path::new("."))
                                .to_string_lossy(),
                            "--grid",
                            "1",
                            "--tile-size",
                            "256",
                            "--samples",
                            "4",
                            "--preset",
                            &preset,
                            "--device",
                            &device_id,
                            "--save-blend",
                            &out_blend.to_string_lossy(),
                        ])
                        .status();
                }
            }
            if out_blend.is_file() {
                let _ = Command::new(&blender).arg(&out_blend).spawn();
            } else {
                let _ = Command::new(&blender).spawn();
            }
        })
        .ok();

    Ok(blend_path)
}
