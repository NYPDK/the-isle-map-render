//! A scan belongs to one open picker. Dropping it cancels the walk and
//! disconnects its results before another folder or task can receive them.
use super::{BrowseTarget, DirEntryRow};
use crossbeam_channel::{Receiver, Sender, bounded};
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

const LIMIT: usize = 500;

#[derive(Default, Clone, Copy)]
struct Counts {
    folders: usize,
    skipped: usize,
}

enum Update {
    Match(PathBuf, bool, Option<SystemTime>),
    Counts(Counts),
}

pub(super) struct Scan {
    pub root: PathBuf,
    pub rows: Vec<DirEntryRow>,
    pub previous: String,
    rx: Receiver<Update>,
    stop: Arc<AtomicBool>,
    counts: Counts,
    pub running: bool,
}

impl Drop for Scan {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Scan {
    pub fn start(
        root: PathBuf,
        target: BrowseTarget,
        ext: String,
        previous: String,
    ) -> io::Result<Self> {
        let (tx, rx) = bounded(64);
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = stop.clone();
        let folder = root.clone();
        std::thread::Builder::new()
            .name("file-scan".into())
            .spawn(move || {
                walk(folder, &target, &ext, &cancel, tx);
            })?;
        Ok(Self {
            root,
            previous,
            rx,
            stop,
            counts: Counts::default(),
            running: true,
            rows: vec![],
        })
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    pub fn poll(&mut self) {
        for _ in 0..64 {
            match self.rx.try_recv() {
                Ok(Update::Match(path, is_dir, modified)) => {
                    let relative = path.strip_prefix(&self.root).unwrap_or(&path);
                    let name = if relative.as_os_str().is_empty() {
                        path.file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned()
                    } else {
                        relative.to_string_lossy().into_owned()
                    };
                    self.rows.push(DirEntryRow {
                        path,
                        name,
                        is_dir,
                        modified,
                    });
                }
                Ok(Update::Counts(c)) => self.counts = c,
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    self.running = false;
                    break;
                }
            }
        }
    }

    pub fn result_row(
        &self,
        ui: &mut egui::Ui,
        row: &DirEntryRow,
        selected: bool,
    ) -> egui::Response {
        use crate::studio_ui::{ACCENT, MUTED};
        use egui::{Align2, FontId, Stroke, vec2};
        let name = row.path.file_name().unwrap_or_default().to_string_lossy();
        let parent = row
            .path
            .strip_prefix(&self.root)
            .ok()
            .and_then(Path::parent);
        let location = match parent {
            Some(path) if path.as_os_str().is_empty() => "In scan folder".into(),
            Some(path) => path.display().to_string(),
            None => "Scan folder".into(),
        };
        let response = ui
            .add_sized(
                [ui.available_width(), 48.],
                egui::Button::new("").selected(selected),
            )
            .on_hover_text(row.path.display().to_string());
        let rect = response.rect;
        let dot = rect.left_center() + vec2(16., 0.);
        let color = if selected { ACCENT } else { MUTED };
        ui.painter().circle_stroke(dot, 6., Stroke::new(1.3, color));
        if selected {
            ui.painter().circle_filled(dot, 3.5, ACCENT);
        }
        let mut content = rect.shrink2(vec2(10., 0.));
        content.min.x += 22.;
        let mut title = content;
        if content.width() > 260.
            && let Some(age) = row.modified.and_then(|time| time.elapsed().ok())
        {
            let mins = age.as_secs() / 60;
            let age = match mins {
                0 => "just now".to_owned(),
                1..60 => format!("{mins} min ago"),
                60..1440 => format!("{} h ago", mins / 60),
                _ => format!("{} d ago", mins / 1440),
            };
            let bounds = ui.painter().text(
                content.right_top() + vec2(0., 5.),
                Align2::RIGHT_TOP,
                format!("Modified {age}"),
                FontId::proportional(12.),
                MUTED,
            );
            title.max.x = bounds.left() - 8.;
        }
        ui.painter().with_clip_rect(title).text(
            title.left_top() + vec2(0., 4.),
            Align2::LEFT_TOP,
            name,
            FontId::proportional(15.),
            if selected {
                ACCENT
            } else {
                ui.visuals().text_color()
            },
        );
        ui.painter().with_clip_rect(content).text(
            content.left_top() + vec2(0., 25.),
            Align2::LEFT_TOP,
            location,
            FontId::proportional(13.),
            MUTED,
        );
        response
    }

    pub fn status(&self, visible: usize) -> String {
        let n = self.rows.len();
        let mut status = if n == LIMIT {
            format!("First {LIMIT} matches. Scan a smaller folder to narrow the results.")
        } else {
            let prefix = if self.stop.load(Ordering::Relaxed) {
                "Stopped · "
            } else {
                ""
            };
            let suffix = if n == 1 { "match" } else { "matches" };
            format!(
                "{prefix}{n} {suffix} · {} folders checked",
                self.counts.folders
            )
        };
        if visible != n {
            status.push_str(&format!(" · {visible} shown"));
        }
        if visible > 1 {
            status.push_str(" · Choose one");
        }
        if self.counts.skipped != 0 {
            status.push_str(&format!(" · {} unreadable", self.counts.skipped));
        }
        status
    }
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

fn walk(root: PathBuf, target: &BrowseTarget, ext: &str, stop: &AtomicBool, tx: Sender<Update>) {
    let mut pending = vec![root];
    let mut counts = Counts::default();
    let mut found = 0;
    let mut last = Instant::now();
    'search: while let Some(dir) = pending.pop() {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            counts.skipped += 1;
            continue;
        };
        counts.folders += 1;
        if target.matches_folder(&dir) {
            if tx
                .send(Update::Match(dir.clone(), true, modified(&dir)))
                .is_err()
            {
                return;
            }
            found += 1;
            if found == LIMIT {
                break;
            }
        }
        // A pyramid is one map. Its thousands of individual tiles are not search results.
        let map = dir.join("pyramid_manifest.json").is_file()
            || dir.join("render_manifest.json").is_file();
        let scene = crate::discovery::is_render_scene(&dir);
        for entry in entries {
            if stop.load(Ordering::Relaxed) {
                break 'search;
            }
            if last.elapsed() >= Duration::from_millis(100) {
                if tx.send(Update::Counts(counts)).is_err() {
                    return;
                }
                last = Instant::now();
            }
            let Ok(entry) = entry else {
                counts.skipped += 1;
                continue;
            };
            let Ok(kind) = entry.file_type() else {
                counts.skipped += 1;
                continue;
            };
            if kind.is_symlink() {
                continue;
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                // Junctions can point to another drive or an ancestor.
                if entry
                    .metadata()
                    .map_or(true, |m| m.file_attributes() & 0x400 != 0)
                {
                    continue;
                }
            }
            if kind.is_dir() {
                let name = entry.file_name();
                if name == ".git"
                    || (map && name == "tiles")
                    || (scene
                        && ["meshes", "splines", "textures", "landscape"]
                            .iter()
                            .any(|folder| name == *folder))
                {
                    continue;
                }
                pending.push(entry.path());
            } else if kind.is_file() && target.matches_file(&entry.path(), ext) {
                if tx
                    .send(Update::Match(entry.path(), false, modified(&entry.path())))
                    .is_err()
                {
                    return;
                }
                found += 1;
                if found == LIMIT {
                    break 'search;
                }
            }
        }
    }
    let _ = tx.send(Update::Counts(counts));
}

impl BrowseTarget {
    fn matches_folder(&self, dir: &Path) -> bool {
        use BrowseTarget::*;
        match self {
            RenderSceneDir | NavSceneDir | ExtractorInputDir | GrassScene | ExtractorOutDir => {
                crate::discovery::is_render_scene(dir)
            }
            NavCollisionDir | CollisionInput | CollisionOutDir => {
                crate::discovery::is_collision_scene(dir)
            }
            MapSource | RenderOutDir => super::map_folder(dir),
            NavBuildOutDir => NavSourceBin.verify(&dir.join("navmesh.bin")).is_ok(),
            OpenSceneOutDir => dir.join("open_export.json").is_file(),
            OpenCollisionOutDir => {
                dir.join("meshes.json").is_file()
                    && !dir.join("open_export.json").is_file()
                    && (dir.join("instances.csv").is_file()
                        || dir.join("instances.jsonl").is_file())
            }
            _ => false,
        }
    }

    fn matches_file(&self, path: &Path, ext: &str) -> bool {
        use BrowseTarget::*;
        if !self.accepts_file(path, ext) {
            return false;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        match self {
            RendererBin | DotnetExe => {
                let stem = if *self == RendererBin {
                    "isle-map-render"
                } else {
                    "dotnet"
                };
                name.eq_ignore_ascii_case(&format!("{stem}{}", std::env::consts::EXE_SUFFIX))
                    && self.verify(path).is_ok()
            }
            ExtractorConfig => {
                path.metadata().is_ok_and(|m| m.len() <= 1024 * 1024) && self.verify(path).is_ok()
            }
            NavSourceBin => self.verify(path).is_ok(),
            NavExportOutFile => super::writable_destination(path, true).is_ok(),
            MapSource if !name.ends_with(".json") && name != "overview.png" => {
                let mut header = [0; 12];
                if fs::File::open(path)
                    .and_then(|mut f| f.read_exact(&mut header))
                    .is_err()
                {
                    return false;
                }
                header.starts_with(b"\x89PNG\r\n\x1a\n")
                    || header.starts_with(&[0xff, 0x0a])
                    || header == *b"\0\0\0\x0cJXL \r\n\x87\n"
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BrowseTarget::*;

    fn results(dir: &Path, target: BrowseTarget) -> Vec<String> {
        let mut scan = Scan::start(dir.to_owned(), target, "glb".into(), String::new()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(4);
        while scan.running {
            scan.poll();
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut names: Vec<_> = scan
            .rows
            .iter()
            .map(|r| r.name.replace('\\', "/"))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn scans_only_the_selected_tree_and_returns_task_specific_results() -> io::Result<()> {
        let root = std::env::temp_dir().join(format!("studio-scan-{}", std::process::id()));
        fs::create_dir(&root)?;
        let dir = root.join("chosen");
        for path in [
            "nested/world/landscape",
            "collision",
            "coast/tiles/z1",
            "nav",
        ] {
            fs::create_dir_all(dir.join(path))?;
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(&root, dir.join("loop"))?;
        for name in [
            "nested/world/manifest.json",
            "nested/world/landscape/heightmap.u16",
            "collision/instances.bin",
            "collision/meshes.bin",
            "collision/manifest.json",
            "coast/pyramid_manifest.json",
            "nav/bad.bin",
            "wrong.json",
        ] {
            fs::write(dir.join(name), b"{}")?;
        }
        let magic = [
            isle_navmesh::NAVMESH_MAGIC.to_le_bytes(),
            isle_navmesh::NAVMESH_VERSION.to_le_bytes(),
        ]
        .concat();
        fs::write(dir.join("nav/navmesh.bin"), &magic)?;
        fs::write(root.join("outside.bin"), &magic)?;
        for file in ["setup.json", "setup.example.json"] {
            fs::write(
                dir.join(file),
                br#"{"gameDir":"dummy","aesKey":{"hex":"test"},"usmap":{"file":"test"}}"#,
            )?;
        }
        for file in ["coast/tiles/z1/0.png", "region.png"] {
            fs::write(dir.join(file), b"\x89PNG\r\n\x1a\nIHDR")?;
        }
        fs::write(dir.join("region.glb"), [])?;
        assert_eq!(results(&dir, RenderSceneDir), ["nested/world"]);
        assert_eq!(results(&dir, NavCollisionDir), ["collision"]);
        assert_eq!(results(&dir, NavSourceBin), ["nav/navmesh.bin"]);
        assert_eq!(results(&dir, NavBuildOutDir), ["nav"]);
        assert_eq!(results(&dir, ExtractorConfig), ["setup.json"]);
        assert_eq!(results(&dir, MapSource), ["coast", "region.png"]);
        assert_eq!(results(&dir, RenderOutDir), ["coast"]);
        assert_eq!(results(&dir, NavExportOutFile), ["region.glb"]);
        fs::remove_dir_all(root)
    }

    #[test]
    fn duplicate_names_keep_separate_paths_and_complete_folder_sets() -> io::Result<()> {
        let root = std::env::temp_dir().join(format!("studio-duplicates-{}", std::process::id()));
        fs::create_dir(&root)?;
        for parent in ["current", "backup", "partial"] {
            let folder = root.join(parent).join("gateway");
            fs::create_dir_all(folder.join("landscape"))?;
            fs::write(folder.join("manifest.json"), "{}")?;
            if parent != "partial" {
                fs::write(folder.join("landscape/heightmap.u16"), [])?;
            }
            fs::write(folder.join("route.glb"), [])?;
        }
        assert_eq!(
            results(&root, RenderSceneDir),
            ["backup/gateway", "current/gateway"]
        );
        assert_eq!(
            results(&root, NavExportOutFile),
            [
                "backup/gateway/route.glb",
                "current/gateway/route.glb",
                "partial/gateway/route.glb"
            ]
        );
        fs::remove_dir_all(root)
    }

    #[test]
    fn cancelled_walk_never_searches_another_directory() {
        let (tx, rx) = bounded(2);
        walk(
            std::env::temp_dir().join("absent"),
            &MapSource,
            "",
            &AtomicBool::new(true),
            tx,
        );
        let Update::Counts(counts) = rx.recv().unwrap() else {
            panic!("unexpected scan result")
        };
        assert_eq!((counts.folders, counts.skipped), (0, 0));
    }
}
