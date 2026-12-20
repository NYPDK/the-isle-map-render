mod scan;

use crate::discovery::user_home_dir;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrowseTarget {
    MapSource,
    RendererBin,
    RenderSceneDir,
    RenderOutDir,
    DotnetExe,
    ExtractorConfig,
    ExtractorInputDir,
    CollisionInput,
    ExtractorOutDir,
    OpenSceneOutDir,
    OpenCollisionOutDir,
    NavSceneDir,
    NavCollisionDir,
    NavBuildOutDir,
    NavSourceBin,
    NavExportOutFile,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrowseMode {
    Directory,
    File,
    Any,
}

#[derive(Clone, Debug)]
struct DirEntryRow {
    name: String,
    path: PathBuf,
    is_dir: bool,
    modified: Option<std::time::SystemTime>,
}

pub struct FileBrowserModal {
    pub open: bool,
    pub target: Option<BrowseTarget>,
    pub mode: BrowseMode,
    pub title: String,
    pub current_dir: PathBuf,
    pub selected_path: String,
    pub filter_text: String,
    entries: Vec<DirEntryRow>,
    scan: Option<scan::Scan>,
    repo_root: PathBuf,
    save_ext: String,
    listing_error: Option<String>,
    replace: Option<PathBuf>,
    new_folder: Option<String>,
}

impl FileBrowserModal {
    pub fn new(repo_root: PathBuf) -> Self {
        Self {
            open: false,
            target: None,
            mode: BrowseMode::Directory,
            title: "Select Path".to_string(),
            current_dir: repo_root.clone(),
            selected_path: String::new(),
            filter_text: String::new(),
            entries: Vec::new(),
            scan: None,
            repo_root,
            save_ext: String::new(),
            listing_error: None,
            replace: None,
            new_folder: None,
        }
    }

    pub(crate) fn open_map(&mut self, source: &crate::map_source::MapSource) {
        let initial = if source.is_live_blueprint {
            self.repo_root.join("output")
        } else {
            source.single_file.as_ref().unwrap_or(&source.root).clone()
        };
        self.open_for(
            BrowseTarget::MapSource,
            BrowseMode::Any,
            "Open map folder or image",
            &initial,
        );
    }

    pub fn open_for(
        &mut self,
        target: BrowseTarget,
        mode: BrowseMode,
        title: &str,
        initial: &Path,
    ) {
        self.scan = None;
        self.replace = None;
        self.new_folder = None;
        self.save_ext = initial
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("glb")
            .to_ascii_lowercase();
        self.target = Some(target);
        self.mode = mode;
        self.title = title.to_string();
        self.filter_text.clear();

        let initial = self.repo_root.join(initial);
        self.current_dir = initial
            .ancestors()
            .find(|d| d.is_dir())
            .unwrap_or(&self.repo_root)
            .to_path_buf();
        self.selected_path = initial.to_string_lossy().into_owned();
        self.refresh_entries();
        self.open = true;
    }

    fn refresh_entries(&mut self) {
        self.entries.clear();
        self.listing_error = None;
        let rd = match std::fs::read_dir(&self.current_dir) {
            Ok(entries) => entries,
            Err(e) => {
                self.listing_error = Some(format!("Cannot open this folder ({e})."));
                return;
            }
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            let is_dir = path.is_dir();
            if !is_dir
                && self
                    .target
                    .as_ref()
                    .is_some_and(|target| !target.accepts_file(&path, &self.save_ext))
            {
                continue;
            }
            self.entries.push(DirEntryRow {
                name,
                path,
                is_dir,
                modified: None,
            });
        }
        self.entries.sort_by(|a, b| {
            b.is_dir.cmp(&a.is_dir).then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
        });
    }

    fn path(&self) -> PathBuf {
        let text = self.selected_path.trim().trim_matches('"');
        if text.is_empty() {
            return PathBuf::new();
        }
        if let Some(rest) = text.strip_prefix("~/")
            && let Some(home) = user_home_dir()
        {
            return home.join(rest);
        }
        self.current_dir.join(text)
    }

    fn selection(&self) -> Result<PathBuf, &'static str> {
        let target = self.target.as_ref().ok_or("Choose a location.")?;
        target.validate(self.path(), &self.mode, &self.save_ext)
    }

    pub(crate) fn dropped_source(path: PathBuf) -> Option<(BrowseTarget, PathBuf)> {
        for (target, mode) in [
            (BrowseTarget::MapSource, BrowseMode::Any),
            (BrowseTarget::RenderSceneDir, BrowseMode::Directory),
        ] {
            if let Ok(path) = target.validate(path.clone(), &mode, "") {
                return Some((target, path));
            }
        }
        None
    }

    pub fn scanning(&self) -> bool {
        self.open && self.scan.as_ref().is_some_and(|scan| scan.running)
    }

    pub fn show(&mut self, ctx: &egui::Context) -> Option<(BrowseTarget, PathBuf)> {
        if !self.open {
            self.scan = None;
            return None;
        }
        let target = self.target.clone()?;
        let save = target == BrowseTarget::NavExportOutFile;
        let output = matches!(
            target,
            BrowseTarget::NavBuildOutDir
                | BrowseTarget::RenderOutDir
                | BrowseTarget::ExtractorOutDir
                | BrowseTarget::OpenSceneOutDir
                | BrowseTarget::OpenCollisionOutDir
        ) || save;
        let mut nav = None;
        let mut confirm = false;
        let mut cancel = false;
        let mut chosen = None;
        let dialog = egui::Modal::new(egui::Id::new("file_browser"))
            .frame(egui::Frame::window(&ctx.style()).inner_margin(16.))
            .show(ctx, |ui| {
                let screen = ctx.screen_rect();
                ui.set_width((screen.width() - 64.).clamp(260., 620.));
                ui.heading(&self.title);
                ui.small(target.guidance());
                ui.horizontal_wrapped(|ui| {
                    if let Some(p) = self.current_dir.parent()
                        && ui.button("Up").clicked()
                    {
                        nav = Some(p.to_owned());
                    }
                    for (name, dir) in [
                        ("Home", user_home_dir()),
                        ("Project", Some(self.repo_root.clone())),
                        ("Maps", Some(self.repo_root.join("output"))),
                        ("Scenes", Some(self.repo_root.join("extracted"))),
                        ("Setup", Some(self.repo_root.join("MapAES"))),
                    ] {
                        if let Some(p) = dir
                            && p.is_dir()
                            && ui.button(name).clicked()
                        {
                            nav = Some(p);
                        }
                    }
                    #[cfg(windows)]
                    ui.menu_button("Drives", |ui| {
                        for letter in 'A'..='Z' {
                            let drive = format!("{letter}:\\");
                            if Path::new(&drive).is_dir() && ui.button(&drive).clicked() {
                                nav = Some(drive.into());
                                ui.close_menu();
                            }
                        }
                    });
                    #[cfg(not(windows))]
                    if ui.button("/").clicked() {
                        nav = Some("/".into());
                    }
                    if output && self.scan.is_none() && ui.button("New folder").clicked() {
                        self.new_folder = Some(String::new());
                    }
                });
                let location = self
                    .scan
                    .as_ref()
                    .map_or(&self.current_dir, |s| &s.root)
                    .display()
                    .to_string();
                ui.add(egui::Label::new(&location).truncate())
                    .on_hover_text(location);
                if let Some(name) = &mut self.new_folder {
                    let mut close = false;
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(name).hint_text("Folder name"));
                        let candidate = Path::new(name.trim());
                        let valid = candidate
                            .file_name()
                            .is_some_and(|n| n == candidate.as_os_str());
                        if ui.add_enabled(valid, egui::Button::new("Create")).clicked() {
                            let dir = self.current_dir.join(candidate);
                            match std::fs::create_dir(&dir) {
                                Ok(()) => nav = Some(dir),
                                Err(e) => {
                                    self.listing_error =
                                        Some(format!("Cannot create folder ({e})."))
                                }
                            }
                        }
                        close = ui.button("Cancel").clicked();
                    });
                    if close {
                        self.new_folder = None;
                    }
                }
                let mut back = false;
                let mut filter_changed = false;
                ui.horizontal(|ui| {
                    if let Some(scan) = &mut self.scan {
                        scan.poll();
                        back = ui.button("Back to folders").clicked();
                        if scan.running {
                            ui.spinner();
                            if ui.button("Stop").clicked() {
                                scan.stop();
                            }
                            ctx.request_repaint_after(std::time::Duration::from_millis(60));
                        }
                    } else {
                        let selected = self.path();
                        let root = if selected.is_dir() {
                            selected
                        } else {
                            self.current_dir.clone()
                        };
                        let caption = if root == self.current_dir {
                            "Scan folder"
                        } else {
                            "Scan selected folder"
                        };
                        if ui
                            .button(caption)
                            .on_hover_text(format!(
                                "Search this folder and its subfolders for compatible {}.\n{}",
                                if output { "previous outputs" } else { "inputs" },
                                root.display()
                            ))
                            .clicked()
                        {
                            match scan::Scan::start(
                                root,
                                target.clone(),
                                self.save_ext.clone(),
                                self.selected_path.clone(),
                            ) {
                                Ok(scan) => {
                                    self.scan = Some(scan);
                                    self.selected_path.clear();
                                    self.filter_text.clear();
                                    self.new_folder = None;
                                    self.replace = None;
                                    self.listing_error = None;
                                    ctx.request_repaint();
                                }
                                Err(e) => {
                                    self.listing_error = Some(format!("Cannot start scan ({e})."))
                                }
                            }
                        }
                    }
                    filter_changed = ui
                        .add(
                            egui::TextEdit::singleline(&mut self.filter_text)
                                .hint_text("Filter by name")
                                .desired_width(ui.available_width()),
                        )
                        .changed();
                });
                if back && let Some(scan) = self.scan.take() {
                    self.selected_path.clone_from(&scan.previous);
                    self.filter_text.clear();
                    self.replace = None;
                    self.listing_error = None;
                }
                let scanning = self.scan.is_some();
                let entries = if let Some(scan) = &self.scan {
                    &scan.rows
                } else {
                    &self.entries
                };
                let filter = self.filter_text.trim().to_lowercase();
                let rows: Vec<_> = entries
                    .iter()
                    .filter(|e| filter.is_empty() || e.name.to_lowercase().contains(&filter))
                    .collect();
                if let Some(scan) = &self.scan {
                    ui.small(scan.status(rows.len()));
                    // An old selection hidden by a filter must not be confirmed by accident.
                    if filter_changed
                        && !filter.is_empty()
                        && !rows
                            .iter()
                            .any(|r| r.path.to_string_lossy() == self.selected_path)
                    {
                        self.selected_path.clear();
                        self.replace = None;
                    }
                }
                if let Some(err) = &self.listing_error {
                    ui.colored_label(crate::studio_ui::ERROR, err);
                } else if rows.is_empty() && !self.scan.as_ref().is_some_and(|s| s.running) {
                    ui.small(if scanning {
                        "No compatible results. Try another folder or clear the filter."
                    } else {
                        "No matching items in this folder."
                    });
                }
                let h = (screen.height() - if scanning { 400. } else { 352. }).clamp(55., 280.);
                egui::ScrollArea::vertical()
                    .id_salt((&self.current_dir, &filter, scanning))
                    .max_height(h)
                    .auto_shrink([false, false])
                    .show_rows(
                        ui,
                        if scanning { 48. } else { 25. },
                        rows.len(),
                        |ui, range| {
                            for row in &rows[range] {
                                if let Some(scan) = &self.scan {
                                    let selected = self.selected_path == row.path.to_string_lossy();
                                    if scan.result_row(ui, row, selected).clicked() {
                                        self.listing_error = None;
                                        self.selected_path =
                                            row.path.to_string_lossy().into_owned();
                                        self.replace = None;
                                    }
                                    continue;
                                }
                                ui.horizontal(|ui| {
                                    let label = if row.is_dir {
                                        egui::RichText::new(format!("{} /", row.name))
                                            .color(crate::studio_ui::ACCENT)
                                    } else {
                                        egui::RichText::new(&row.name)
                                    };
                                    let selected = self.selected_path == row.path.to_string_lossy();
                                    let width =
                                        ui.available_width() - if row.is_dir { 62. } else { 0. };
                                    let button = ui
                                        .add_sized(
                                            [width, 25.],
                                            egui::Button::new(label).selected(selected).truncate(),
                                        )
                                        .on_hover_text(row.path.display().to_string());
                                    if button.clicked() && !(save && row.is_dir) {
                                        self.listing_error = None;
                                        self.selected_path =
                                            row.path.to_string_lossy().into_owned();
                                        self.replace = None;
                                    }
                                    if row.is_dir {
                                        if ui.small_button("Open").clicked()
                                            || button.double_clicked()
                                            || (save && button.clicked())
                                        {
                                            nav = Some(row.path.clone());
                                        }
                                    } else if button.double_clicked() {
                                        confirm = true;
                                    }
                                });
                            }
                        },
                    );
                ui.separator();
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.selected_path)
                        .desired_width(f32::INFINITY)
                        .hint_text("Paste a path or enter a name here"),
                );
                if !self.selected_path.is_empty() {
                    edit.clone().on_hover_text(&self.selected_path);
                }
                if edit.changed() {
                    self.listing_error = None;
                    self.replace = None;
                }
                let path = self.path();
                let result = self.selection();
                let replacing = save && result.as_ref().is_ok_and(|p| p.is_file());
                let armed = replacing && self.replace.as_ref() == result.as_ref().ok();
                let label = if armed {
                    "Confirm replacement"
                } else if scanning {
                    "Use selection"
                } else if save {
                    "Use filename"
                } else if target == BrowseTarget::MapSource {
                    "Open map"
                } else if self.mode == BrowseMode::Directory {
                    "Choose folder"
                } else {
                    "Select"
                };
                if replacing {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        "This file exists. Exporting will replace it.",
                    );
                } else if let Err(reason) = result.as_ref() {
                    if !self.selected_path.is_empty()
                        && path != self.current_dir
                        && (!path.is_dir() || self.mode != BrowseMode::File)
                    {
                        ui.colored_label(ui.visuals().warn_fg_color, *reason);
                    }
                } else if output && !save && !path.exists() {
                    ui.small("Studio will create this folder when the job starts.");
                } else if save {
                    ui.small(format!("Export format  .{}", self.save_ext));
                }
                ui.horizontal_wrapped(|ui| {
                    let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let folder = path.is_dir() && path != self.current_dir;
                    if folder && ui.button("Go to folder").clicked() {
                        nav = Some(path.clone());
                    }
                    if enter && folder && result.is_err() {
                        nav = Some(path);
                    }
                    let button = if result.is_ok() {
                        egui::Button::new(egui::RichText::new(label).color(crate::studio_ui::INK))
                            .fill(crate::studio_ui::ACCENT)
                    } else {
                        egui::Button::new(label)
                    };
                    confirm |= ui.add_enabled(result.is_ok(), button).clicked() || enter;
                    cancel = ui.button("Cancel").clicked();
                    if confirm
                        && nav.is_none()
                        && let Ok(p) = result
                    {
                        if replacing && !armed {
                            self.replace = Some(p);
                        } else if let Err(reason) = target.verify(&p) {
                            self.listing_error = Some(reason.into());
                        } else {
                            chosen = Some((target.clone(), p));
                        }
                    }
                });
            });
        if let Some(dir) = nav {
            self.navigate(dir);
        }
        self.open = chosen.is_none() && !cancel && !dialog.should_close();
        if !self.open {
            self.scan = None;
        }
        chosen
    }

    fn navigate(&mut self, dir: PathBuf) {
        let selected = if self.target == Some(BrowseTarget::NavExportOutFile) {
            Path::new(&self.selected_path)
                .file_name()
                .map(|name| dir.join(name))
        } else if self.mode == BrowseMode::File {
            None
        } else {
            Some(dir.clone())
        };
        self.selected_path = selected.unwrap_or_default().to_string_lossy().into_owned();
        self.current_dir = dir;
        self.filter_text.clear();
        self.scan = None;
        self.replace = None;
        self.new_folder = None;
        self.refresh_entries();
    }
}

fn map_folder(p: &Path) -> bool {
    [
        "pyramid_manifest.json",
        "render_manifest.json",
        "overview.png",
        "preview_2048.png",
        "preview_4096.png",
    ]
    .into_iter()
    .chain(crate::map_source::DEPTH_FILES)
    .any(|f| p.join(f).is_file())
}

fn writable_destination(p: &Path, file: bool) -> Result<PathBuf, &'static str> {
    if p.exists() && !(if file { p.is_file() } else { p.is_dir() }) {
        return Err("Choose a different destination.");
    }
    let parent = if file { p.parent().unwrap_or(p) } else { p };
    let Some(existing) = parent.ancestors().find(|dir| dir.exists()) else {
        return Err("Choose an existing drive.");
    };
    // A Windows directory's read-only attribute controls Explorer customizations.
    if !existing.is_dir()
        || (cfg!(unix)
            && existing
                .metadata()
                .map_or(true, |m| m.permissions().readonly()))
        || (file && p.metadata().is_ok_and(|m| m.permissions().readonly()))
    {
        return Err("Choose a writable destination.");
    }
    Ok(p.to_path_buf())
}

impl BrowseTarget {
    fn validate(
        &self,
        mut p: PathBuf,
        mode: &BrowseMode,
        save_ext: &str,
    ) -> Result<PathBuf, &'static str> {
        use BrowseTarget::*;
        let target = self;
        if p.as_os_str().is_empty() {
            return Err(target.guidance());
        }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if p.is_file()
            && (matches!(target, MapSource)
                && matches!(name, "render_manifest.json" | "pyramid_manifest.json")
                || *mode == BrowseMode::Directory && name == "manifest.json")
        {
            p.pop();
        }
        let valid = match target {
            RenderSceneDir | NavSceneDir | ExtractorInputDir => {
                crate::discovery::is_render_scene(&p)
            }
            NavCollisionDir | CollisionInput => crate::discovery::is_collision_scene(&p),
            MapSource if p.is_dir() => map_folder(&p),
            NavExportOutFile => {
                if p.is_dir() || p.file_name().is_none() {
                    return Err(target.guidance());
                }
                if p.extension().is_none() {
                    p.set_extension(save_ext);
                }
                if !target.accepts_file(&p, save_ext) {
                    return Err("Use the extension shown for the selected format.");
                }
                return writable_destination(&p, true);
            }
            NavBuildOutDir | RenderOutDir | ExtractorOutDir | OpenSceneOutDir
            | OpenCollisionOutDir => {
                return writable_destination(&p, false);
            }
            _ => p.is_file() && target.accepts_file(&p, save_ext),
        };
        if !valid {
            return Err(target.guidance());
        }
        Ok(p)
    }

    fn accepts_file(&self, p: &Path, save_ext: &str) -> bool {
        use BrowseTarget::*;
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        match self {
            MapSource => {
                matches!(ext.as_str(), "png" | "jxl")
                    || matches!(name, "pyramid_manifest.json" | "render_manifest.json")
            }
            ExtractorConfig => ext == "json" && !name.ends_with(".example.json"),
            NavSourceBin => ext == "bin",
            NavExportOutFile => ext == save_ext,
            RendererBin | DotnetExe => {
                if cfg!(windows) {
                    ext == "exe"
                } else {
                    ext.is_empty() || ext == "bin"
                }
            }
            RenderSceneDir | ExtractorInputDir | NavSceneDir | NavCollisionDir | CollisionInput => {
                name == "manifest.json"
            }
            _ => false,
        }
    }
    fn guidance(&self) -> &'static str {
        use BrowseTarget::*;
        match self {
            MapSource => "Choose a rendered map folder, its manifest, or a PNG or JPEG XL image.",
            ExtractorConfig => "Choose your configured JSON file, usually keys_and_mappings.json.",
            NavSourceBin => "Choose a navigation mesh (.bin).",
            NavExportOutFile => "Enter a filename. The selected format sets the extension.",
            RendererBin => "Choose the isle-map-render program.",
            DotnetExe => "Choose the dotnet program.",
            NavCollisionDir | CollisionInput => {
                "Choose extracted collision data with meshes.bin and instances.bin."
            }
            RenderSceneDir | ExtractorInputDir | NavSceneDir => {
                "Choose an extracted scene with a manifest and terrain heightmap."
            }
            _ => "Choose a destination folder or enter a new folder path.",
        }
    }
    fn verify(&self, p: &Path) -> Result<(), &'static str> {
        use std::io::Read;
        match self {
            Self::ExtractorConfig => {
                let data: serde_json::Value = std::fs::File::open(p)
                    .ok()
                    .and_then(|f| serde_json::from_reader(f.take(1024 * 1024)).ok())
                    .ok_or("Cannot read this setup JSON.")?;
                if !["/gameDir", "/aesKey/hex", "/usmap/file"]
                    .iter()
                    .all(|key| {
                        data.pointer(key)
                            .and_then(|v| v.as_str())
                            .is_some_and(|s| !s.trim().is_empty())
                    })
                {
                    return Err("The setup needs a game folder, key and mappings file.");
                }
            }
            Self::NavSourceBin => {
                let mut head = [0; 8];
                std::fs::File::open(p)
                    .and_then(|mut f| f.read_exact(&mut head))
                    .map_err(|_| "Cannot read this mesh.")?;
                if head[..4] != isle_navmesh::NAVMESH_MAGIC.to_le_bytes()
                    || head[4..] != isle_navmesh::NAVMESH_VERSION.to_le_bytes()
                {
                    return Err("This is not a compatible navigation mesh.");
                }
            }
            #[cfg(unix)]
            Self::RendererBin | Self::DotnetExe => {
                use std::os::unix::fs::PermissionsExt;
                if !p
                    .metadata()
                    .is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
                {
                    return Err("This file is not executable.");
                }
            }
            _ => (),
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_checked_against_the_job_and_the_export_format() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("studio_chooser_{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let scene = root.join("island scene");
        fs::create_dir_all(scene.join("landscape")).unwrap();
        fs::write(scene.join("manifest.json"), "{}").unwrap();
        fs::write(scene.join("landscape/heightmap.u16"), []).unwrap();
        let mut picker = FileBrowserModal::new(root.clone());
        picker.open_for(
            BrowseTarget::RenderSceneDir,
            BrowseMode::Directory,
            "",
            &root,
        );
        picker.selected_path = "\"island scene/manifest.json\"".into();
        assert_eq!(picker.selection().unwrap(), scene);
        picker.target = Some(BrowseTarget::NavCollisionDir);
        assert!(picker.selection().is_err());
        for name in ["meshes.bin", "instances.bin"] {
            fs::write(root.join(name), []).unwrap();
        }
        picker.selected_path = root.display().to_string();
        assert_eq!(picker.selection().unwrap(), root);
        assert!(
            BrowseTarget::NavSourceBin
                .verify(&root.join("meshes.bin"))
                .is_err()
        );
        assert!(
            BrowseTarget::ExtractorConfig
                .verify(&scene.join("manifest.json"))
                .is_err()
        );
        picker.open_for(
            BrowseTarget::NavExportOutFile,
            BrowseMode::Any,
            "",
            &root.join("nav.obj"),
        );
        picker.selected_path = "my export".into();
        assert_eq!(picker.selection().unwrap(), root.join("my export.obj"));
        picker.selected_path = "my export.glb".into();
        assert!(picker.selection().is_err());
        picker.target = Some(BrowseTarget::MapSource);
        picker.selected_path = "pyramid_manifest.json".into();
        fs::write(root.join("pyramid_manifest.json"), "{}").unwrap();
        assert_eq!(picker.selection().unwrap(), root);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn changing_folders_updates_the_selection() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let src = root.join("src");
        let mut dialog = FileBrowserModal::new(root.clone());
        dialog.open_for(
            BrowseTarget::RenderOutDir,
            BrowseMode::Directory,
            "Save to",
            &root,
        );
        dialog.navigate(src.clone());
        assert_eq!(Path::new(&dialog.selected_path), src);
        dialog.open_for(
            BrowseTarget::RendererBin,
            BrowseMode::File,
            "Program",
            &root.join("binary"),
        );
        dialog.navigate(src.clone());
        assert!(dialog.selected_path.is_empty());
        dialog.open_for(
            BrowseTarget::NavExportOutFile,
            BrowseMode::Any,
            "Export",
            &src.join("nav.glb"),
        );
        dialog.navigate(root.clone());
        assert_eq!(Path::new(&dialog.selected_path), root.join("nav.glb"));
    }
}
