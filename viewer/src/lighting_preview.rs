use crate::render_runner::{
    RenderConfig, RenderProduct, renderer_command,
};
use crate::studio_ui::{TOP_BAR_HEIGHT, glass_panel_frame};
use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::Receiver;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

const SIDE: usize = 512;

const STALL: Duration = Duration::from_secs(90);

enum Message {
    Stage(String),
    Frame(Result<Vec<u8>>),
}

fn read_frame(reader: &mut impl BufRead, mut stage: impl FnMut(&str)) -> Result<Vec<u8>> {
    let mut line = String::new();
    loop {
        line.clear();
        ensure!(
            reader.read_line(&mut line)? > 0,
            "Preview stopped. Check the scene and graphics device."
        );
        if let Some(message) = line.strip_prefix("@@LIGHT_STAGE@@ ") {
            stage(message.trim());
        }
        if let Some(reason) = line.strip_prefix("@@LIGHT_ERROR@@ ") {
            bail!("{}", reason.trim());
        }
        if line.trim() == "@@LIGHT_RGB@@ 512" {
            let mut bytes = vec![0; SIDE * SIDE * 3];
            reader.read_exact(&mut bytes)?;
            return Ok(bytes);
        }
    }
}

struct Worker {
    child: Child,
    frames: Receiver<Message>,
    stage: String,
    last_activity: Instant,
    busy: bool,
}

impl Worker {
    fn start(cfg: &RenderConfig) -> Result<Self> {
        let mut child = renderer_command(&cfg.renderer_bin)
            .args(cfg.lighting_args())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("Cannot start the preview renderer")?;
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let (tx, frames) = crossbeam_channel::bounded(16);
        let worker = Self {
            child,
            frames,
            stage: "Opening scene".into(),
            last_activity: Instant::now(),
            busy: false,
        };
        std::thread::Builder::new()
            .name("lighting-preview".into())
            .spawn(move || {
                loop {
                    let frame = read_frame(&mut reader, |message| {
                        let _ = tx.send(Message::Stage(message.into()));
                    });
                    let failed = frame.is_err();
                    if tx.send(Message::Frame(frame)).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(worker)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
pub(crate) struct LightingPreview {
    worker: Option<Worker>,
    pending: bool,
    key: Option<(PathBuf, Vec<String>)>,
    last_submit: Option<Instant>,
    sent: Option<([f32; 2], crate::appearance::Appearance)>,
    texture: Option<egui::TextureHandle>,
    error: Option<String>,
}

impl LightingPreview {
    pub fn pending(&self) -> bool {
        self.pending
    }

    pub fn visible(&self) -> bool {
        self.key.is_some()
    }

    pub fn reset(&mut self) {
        if self.key.is_some() {
            *self = Self::default();
        }
    }

    fn tick(&mut self, ctx: &egui::Context, cfg: &RenderConfig, uv: [f32; 2]) -> Result<bool> {
        let now = Instant::now();
        let coordinate = |v: f32| (v.clamp(0., 1.) * 2000.).round() / 2000.;
        let request = ([coordinate(uv[0]), coordinate(uv[1])], cfg.look);
        if let Some(worker) = &mut self.worker {
            loop {
                match worker.frames.try_recv() {
                    Ok(Message::Stage(stage)) => {
                        worker.stage = stage;
                        worker.last_activity = now;
                    }
                    Ok(Message::Frame(result)) => {
                        worker.busy = false;
                        let image = egui::ColorImage::from_rgb([SIDE, SIDE], &result?);
                        if let Some(t) = &mut self.texture {
                            t.set(image, egui::TextureOptions::LINEAR);
                        } else {
                            self.texture = Some(ctx.load_texture(
                                "lighting",
                                image,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    }
                    Err(crossbeam_channel::TryRecvError::Disconnected) => {
                        bail!("Preview renderer closed.")
                    }
                    Err(crossbeam_channel::TryRecvError::Empty) => break,
                }
            }
            if worker.busy {
                ensure!(
                    now.saturating_duration_since(worker.last_activity) < STALL,
                    "No response for 90 seconds during {}. Check the scene folder and try again.",
                    worker.stage.to_lowercase()
                );
                return Ok(true);
            }
        }
        if self.sent == Some(request) {
            return Ok(false);
        }
        // Limit submissions while dragging without waiting for the slider to stop.
        // A busy renderer always takes the newest request when it becomes free.
        if self
            .last_submit
            .is_some_and(|t| now.duration_since(t) < Duration::from_millis(180))
        {
            return Ok(true);
        }
        if self.worker.is_none() {
            ensure!(
                crate::discovery::is_render_scene(&cfg.scene_dir),
                "Select an extracted scene under Files."
            );
            self.worker = Some(Worker::start(cfg)?);
        }
        let worker = self.worker.as_mut().unwrap();
        let input = worker.child.stdin.as_mut().unwrap();
        writeln!(input, "{}", serde_json::to_string(&request)?)?;
        input.flush()?;
        if self.sent.is_some() {
            worker.stage = "Updating lighting".into();
        }
        worker.last_activity = now;
        worker.busy = true;
        self.sent = Some(request);
        self.last_submit = Some(now);
        Ok(true)
    }

    pub fn show(&mut self, ctx: &egui::Context, cfg: &mut RenderConfig, uv: [f32; 2], left: f32) {
        if !cfg.live_preview || cfg.product == RenderProduct::Depth {
            self.reset();
            return;
        }
        let key = (cfg.renderer_bin.clone(), cfg.lighting_args());
        if self.key.as_ref() != Some(&key) {
            self.reset();
            self.key = Some(key);
        }
        let mut busy = false;
        if self.error.is_none() {
            match self.tick(ctx, cfg, uv) {
                Ok(progress) => busy = progress,
                Err(e) => {
                    self.worker = None;
                    self.error = Some(format!("{e:#}"));
                }
            }
        }
        self.pending = busy;
        if busy {
            ctx.request_repaint_after(Duration::from_millis(40));
        }
        let side = (ctx.screen_rect().width() - left - 48.)
            .clamp(160., 288.)
            .min((ctx.screen_rect().height() - 180.).max(140.));
        let elapsed = self.last_submit.map_or(0, |t| t.elapsed().as_secs());
        let mut restart = false;
        egui::Window::new("Lighting preview")
            .default_pos(egui::pos2(left + 14., TOP_BAR_HEIGHT + 14.))
            .frame(glass_panel_frame(ctx))
            .resizable(false)
            .collapsible(false)
            .open(&mut cfg.live_preview)
            .show(ctx, |ui| {
                ui.set_width(side);
                if cfg.use_rt && cfg.look.style.mode() == 0 {
                    restart |= ui.checkbox(&mut cfg.preview_rt, "Ray trace this preview")
                        .on_hover_text("Slower to load. Your final render uses the settings in Advanced settings.")
                        .changed();
                }
                if let Some(error) = &self.error {
                    ui.colored_label(crate::studio_ui::ERROR, error);
                    if ui.button("Try again").clicked() {
                        restart = true;
                    }
                    return;
                }
                if let Some(texture) = &self.texture {
                    ui.image((texture.id(), egui::vec2(side, side)));
                } else {
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
                    ui.painter().rect_filled(rect, 6., crate::studio_ui::INK);
                    ui.put(rect, egui::Spinner::new().size(22.));
                }
                ui.horizontal_wrapped(|ui| {
                    if busy {
                        if self.texture.is_some() { ui.spinner(); }
                        let stage = self.worker.as_ref().map_or("Starting", |w| w.stage.as_str());
                        ui.label(format!("{stage}  ·  {elapsed}s"));
                        if elapsed >= 10 && ui.small_button("Restart").clicked() {
                            restart = true;
                        }
                    } else {
                        ui.small("Pan the map to preview another area.");
                    }
                });
            });
        if restart || !cfg.live_preview {
            self.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliders_reuse_the_worker_but_scene_changes_do_not() {
        let mut config = RenderConfig::new(std::path::Path::new("."), None);
        let worker = config.lighting_args();
        let export = config.build_image_args();
        config.look.light.elevation = 22.;
        config.look.light.azimuth = 90.;
        config.look.light.exposure = 1.5;
        config.look.light.saturation = 1.;
        config.look.grade.warmth = -0.7;
        config.look.light.mist = 0.19;
        config.look.style = crate::appearance::RenderStyle::Cyanotype;
        let args = config.build_image_args();
        let json = &args[args.iter().position(|a| a == "--look").unwrap() + 1];
        assert_eq!(crate::appearance::Appearance::parse(json).unwrap(), config.look);
        assert!(config.build_render_args().contains(json));
        assert_eq!(config.lighting_args(), worker);
        assert_ne!(config.build_image_args(), export);
        config.out_dir.push("elsewhere");
        assert_eq!(config.lighting_args(), worker);
        assert!(worker.iter().any(|arg| arg == "--no-rt"));
        config.preview_rt = true;
        assert_ne!(config.lighting_args(), worker);
        config.preview_rt = false;
        config.scene_dir.push("another");
        assert_ne!(config.lighting_args(), worker);
    }

    #[test]
    fn frames_remain_aligned_and_truncated_data_fails() {
        let mut stream = Vec::new();
        for byte in [10, 255] {
            stream.extend_from_slice(
                b"Log line\n@@LIGHT_STAGE@@ Rendering preview\n@@LIGHT_RGB@@ 512\n",
            );
            stream.resize(stream.len() + SIDE * SIDE * 3, byte);
        }
        let mut input = stream.as_slice();
        for byte in [10, 255] {
            let mut status = String::new();
            let frame = read_frame(&mut input, |s| status = s.into()).unwrap();
            assert!(frame.iter().all(|&b| b == byte));
            assert_eq!(status, "Rendering preview");
        }
        assert!(read_frame(&mut &b"@@LIGHT_RGB@@ 512\na"[..], |_| {}).is_err());
        assert!(
            read_frame(&mut &b"@@LIGHT_ERROR@@ No device\n"[..], |_| {})
                .unwrap_err()
                .to_string()
                .contains("No device")
        );
    }
}
