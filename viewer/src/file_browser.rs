use crate::discovery::user_home_dir;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrowseTarget {
    MapSource,
    BlenderExe,
    CyclesSceneDir,
    CyclesOutDir,
    CyclesBlendFile,
    DotnetExe,
    ExtractorConfig,
    ExtractorInputDir,
    ExtractorOutDir,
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
    repo_root: PathBuf,
}

impl FileBrowserModal {
    pub fn new(repo_root: PathBuf) -> Self {
        let mut s = Self {
            open: false,
            target: None,
            mode: BrowseMode::Directory,
            title: "Select Path".to_string(),
            current_dir: repo_root.clone(),
            selected_path: String::new(),
            filter_text: String::new(),
            entries: Vec::new(),
            repo_root,
        };
        s.refresh_entries();
        s
    }

    pub fn open_for(&mut self, target: BrowseTarget, mode: BrowseMode, title: &str, initial: &Path) {
        self.target = Some(target);
        self.mode = mode;
        self.title = title.to_string();
        self.filter_text.clear();

        let start_dir = if initial.is_dir() {
            initial.to_path_buf()
        } else if let Some(parent) = initial.parent() {
            if parent.is_dir() {
                parent.to_path_buf()
            } else {
                self.repo_root.clone()
            }
        } else {
            self.repo_root.clone()
        };

        self.current_dir = start_dir;
        self.selected_path = initial.to_string_lossy().to_string();
        self.refresh_entries();
        self.open = true;
    }

    fn refresh_entries(&mut self) {
        self.entries.clear();
        let Ok(rd) = std::fs::read_dir(&self.current_dir) else {
            return;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            let is_dir = path.is_dir();
            self.entries.push(DirEntryRow { name, path, is_dir });
        }
        self.entries.sort_by(|a, b| {
            b.is_dir
                .cmp(&a.is_dir)
                .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
        });
    }

    /// Shows the modal window. Returns `Some((target, chosen_path))` when confirmed.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<(BrowseTarget, PathBuf)> {
        if !self.open {
            return None;
        }
        let mut confirmed: Option<(BrowseTarget, PathBuf)> = None;
        let mut keep_open = self.open;
        let mut cancel_clicked = false;
        let mut nav_dir: Option<PathBuf> = None;

        egui::Window::new(&self.title)
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(true)
            .default_size(egui::vec2(620.0, 440.0))
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                // Quick bookmarks row (cross-platform Linux + Windows)
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Repo").clicked() {
                        nav_dir = Some(self.repo_root.clone());
                    }
                    let out_d = self.repo_root.join("output");
                    if out_d.is_dir() && ui.small_button("output/").clicked() {
                        nav_dir = Some(out_d);
                    }
                    let ext_d = self.repo_root.join("extracted");
                    if ext_d.is_dir() && ui.small_button("extracted/").clicked() {
                        nav_dir = Some(ext_d);
                    }
                    if let Some(home) = user_home_dir() {
                        if ui.small_button("Home").clicked() {
                            nav_dir = Some(home);
                        }
                    }
                    if cfg!(windows) {
                        for letter in ['C', 'D', 'E', 'F'] {
                            let p = PathBuf::from(format!("{letter}:\\"));
                            if p.is_dir() && ui.small_button(format!("{letter}:\\")).clicked() {
                                nav_dir = Some(p);
                            }
                        }
                    } else if ui.small_button("/").clicked() {
                        nav_dir = Some(PathBuf::from("/"));
                    }
                    if let Some(parent) = self.current_dir.parent() {
                        if ui.small_button("Up ..").clicked() {
                            nav_dir = Some(parent.to_path_buf());
                        }
                    }
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Dir:");
                    ui.label(
                        egui::RichText::new(self.current_dir.to_string_lossy())
                            .monospace()
                            .color(egui::Color32::from_rgb(145, 205, 245)),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Filter:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.filter_text)
                            .hint_text("type to filter...")
                            .desired_width(240.0),
                    );
                });
                ui.separator();

                let filter_lc = self.filter_text.to_ascii_lowercase();
                egui::ScrollArea::vertical()
                    .max_height(250.0)
                    .show(ui, |ui| {
                        for row in &self.entries {
                            if !filter_lc.is_empty()
                                && !row.name.to_ascii_lowercase().contains(&filter_lc)
                            {
                                continue;
                            }
                            if self.mode == BrowseMode::Directory && !row.is_dir {
                                continue;
                            }
                            let icon = if row.is_dir { "[DIR] " } else { "      " };
                            let label = format!("{icon}{}", row.name);
                            let is_sel = self.selected_path == row.path.to_string_lossy();
                            let resp = ui.selectable_label(is_sel, label);
                            if resp.clicked() {
                                self.selected_path = row.path.to_string_lossy().to_string();
                            }
                            if resp.double_clicked() {
                                if row.is_dir {
                                    nav_dir = Some(row.path.clone());
                                    self.selected_path = row.path.to_string_lossy().to_string();
                                } else if self.mode != BrowseMode::Directory {
                                    if let Some(t) = self.target.clone() {
                                        confirmed = Some((t, row.path.clone()));
                                    }
                                }
                            }
                        }
                    });

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Path:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.selected_path)
                            .desired_width(ui.available_width() - 150.0),
                    );
                    if ui.button("Select").clicked() {
                        let chosen = if self.selected_path.trim().is_empty() {
                            self.current_dir.clone()
                        } else {
                            PathBuf::from(self.selected_path.trim())
                        };
                        if let Some(t) = self.target.clone() {
                            confirmed = Some((t, chosen));
                        }
                    }
                    if ui.button("Cancel").clicked() {
                        cancel_clicked = true;
                    }
                });
            });

        if let Some(d) = nav_dir {
            self.current_dir = d;
            self.refresh_entries();
        }
        if confirmed.is_some() {
            self.open = false;
        } else {
            self.open = keep_open && !cancel_clicked;
        }
        confirmed
    }
}
