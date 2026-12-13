use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct DiscoveredTools {
    pub repo_root: PathBuf,
    pub blender: Option<PathBuf>,
    pub dotnet: Option<PathBuf>,
    pub extractor_bin: Option<PathBuf>,
    pub extractor_csproj: Option<PathBuf>,
    pub render_script: Option<PathBuf>,
    pub build_project_script: Option<PathBuf>,
}

impl DiscoveredTools {
    pub fn discover() -> Self {
        let repo_root = detect_repo_root();
        let blender = detect_blender();
        let dotnet = detect_dotnet();
        let extractor_bin = detect_extractor_bin(&repo_root);
        let extractor_csproj = find_existing(&[
            repo_root.join("extractor").join("IsleMapExtractor.csproj"),
            PathBuf::from("extractor").join("IsleMapExtractor.csproj"),
        ]);
        let render_script = find_existing(&[
            repo_root.join("blender_renderer").join("render_tiles.py"),
            PathBuf::from("blender_renderer").join("render_tiles.py"),
        ]);
        let build_project_script = find_existing(&[
            repo_root.join("blender_renderer").join("build_project.py"),
            PathBuf::from("blender_renderer").join("build_project.py"),
        ]);
        Self {
            repo_root,
            blender,
            dotnet,
            extractor_bin,
            extractor_csproj,
            render_script,
            build_project_script,
        }
    }

    pub fn refresh_scripts(&mut self) {
        self.render_script = find_existing(&[
            self.repo_root.join("blender_renderer").join("render_tiles.py"),
            PathBuf::from("blender_renderer").join("render_tiles.py"),
        ]);
        self.build_project_script = find_existing(&[
            self.repo_root.join("blender_renderer").join("build_project.py"),
            PathBuf::from("blender_renderer").join("build_project.py"),
        ]);
    }
}

fn find_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.is_file()).cloned()
}

pub fn user_home_dir() -> Option<PathBuf> {
    if let Ok(h) = std::env::var("HOME") {
        if !h.is_empty() {
            return Some(PathBuf::from(h));
        }
    }
    if let Ok(h) = std::env::var("USERPROFILE") {
        if !h.is_empty() {
            return Some(PathBuf::from(h));
        }
    }
    if let (Ok(drive), Ok(path)) = (std::env::var("HOMEDRIVE"), std::env::var("HOMEPATH")) {
        if !drive.is_empty() && !path.is_empty() {
            return Some(PathBuf::from(format!("{drive}{path}")));
        }
    }
    None
}

/// Locates the project root containing `blender_renderer/`, `extractor/`, `output/`, or `extracted/`.
pub fn detect_repo_root() -> PathBuf {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        let mut cur = cwd.as_path();
        for _ in 0..4 {
            if let Some(p) = cur.parent() {
                roots.push(p.to_path_buf());
                cur = p;
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.as_path();
        for _ in 0..5 {
            if let Some(p) = cur.parent() {
                roots.push(p.to_path_buf());
                cur = p;
            }
        }
    }

    for candidate in &roots {
        let has_blender = candidate.join("blender_renderer").is_dir();
        let has_extractor = candidate.join("extractor").is_dir();
        let has_output = candidate.join("output").is_dir();
        let has_extracted = candidate.join("extracted").is_dir();
        if has_blender || (has_extractor && (has_output || has_extracted)) || has_extractor {
            return candidate.clone();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Searches PATH for an executable name (appending `.exe` automatically on Windows).
pub fn find_in_path(exe_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let mut names = vec![exe_name.to_string()];
    if cfg!(windows) && !exe_name.to_ascii_lowercase().ends_with(".exe") {
        names.insert(0, format!("{exe_name}.exe"));
    }
    for dir in std::env::split_paths(&path_var) {
        for name in &names {
            let full = dir.join(name);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

/// Cross-platform Blender auto-detection (Linux + Windows + macOS).
pub fn detect_blender() -> Option<PathBuf> {
    if let Some(p) = find_in_path("blender") {
        return Some(p);
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(home) = user_home_dir() {
        candidates.push(home.join(".local").join("bin").join("blender"));
        if cfg!(windows) {
            candidates.push(home.join(".local").join("bin").join("blender.exe"));
        }
    }

    if cfg!(windows) {
        // Scan Program Files\Blender Foundation\Blender *\blender.exe (newest version first)
        let mut bases = vec![PathBuf::from(r"C:\Program Files\Blender Foundation")];
        if let Ok(pf) = std::env::var("ProgramFiles") {
            bases.push(PathBuf::from(pf).join("Blender Foundation"));
        }
        if let Ok(la) = std::env::var("LOCALAPPDATA") {
            bases.push(PathBuf::from(la).join("Programs").join("Blender Foundation"));
        }
        let mut found_win: Vec<PathBuf> = Vec::new();
        for base in bases {
            if let Ok(entries) = std::fs::read_dir(&base) {
                for entry in entries.flatten() {
                    let exe = entry.path().join("blender.exe");
                    if exe.is_file() {
                        found_win.push(exe);
                    }
                }
            }
        }
        found_win.sort_by(|a, b| b.cmp(a));
        candidates.extend(found_win);
    } else if cfg!(target_os = "macos") {
        candidates.push(PathBuf::from("/Applications/Blender.app/Contents/MacOS/Blender"));
    } else {
        candidates.push(PathBuf::from("/usr/bin/blender"));
        candidates.push(PathBuf::from("/usr/local/bin/blender"));
        candidates.push(PathBuf::from("/snap/bin/blender"));
    }

    candidates.into_iter().find(|p| p.is_file())
}

/// Cross-platform .NET SDK / runtime auto-detection (Linux + Windows).
pub fn detect_dotnet() -> Option<PathBuf> {
    if let Some(p) = find_in_path("dotnet") {
        return Some(p);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    let exe_name = if cfg!(windows) { "dotnet.exe" } else { "dotnet" };
    if let Some(home) = user_home_dir() {
        candidates.push(home.join(".dotnet").join(exe_name));
    }
    if cfg!(windows) {
        if let Ok(pf) = std::env::var("ProgramFiles") {
            candidates.push(PathBuf::from(pf).join("dotnet").join("dotnet.exe"));
        }
        candidates.push(PathBuf::from(r"C:\Program Files\dotnet\dotnet.exe"));
    } else {
        candidates.push(PathBuf::from("/usr/bin/dotnet"));
        candidates.push(PathBuf::from("/usr/local/bin/dotnet"));
        candidates.push(PathBuf::from("/usr/share/dotnet/dotnet"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Finds a prebuilt or bundled `IsleMapExtractor` executable if present.
pub fn detect_extractor_bin(repo_root: &Path) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "IsleMapExtractor.exe"
    } else {
        "IsleMapExtractor"
    };
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(exe_name));
            candidates.push(dir.join("extractor").join(exe_name));
        }
    }
    for tfm in ["net10.0", "net9.0", "net8.0"] {
        candidates.push(
            repo_root
                .join("extractor")
                .join("bin")
                .join("Release")
                .join(tfm)
                .join(exe_name),
        );
        candidates.push(
            repo_root
                .join("extractor")
                .join("bin")
                .join("Debug")
                .join(tfm)
                .join(exe_name),
        );
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Scans `output/` (and parent `../output/` if inside a subfolder) for loadable map directories.
pub fn scan_map_sources(repo_root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let search_dirs = [repo_root.join("output"), PathBuf::from("output")];
    for base in search_dirs {
        let Ok(entries) = std::fs::read_dir(&base) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.join("pyramid_manifest.json").is_file()
                    || p.join("render_manifest.json").is_file()
                    || p.join("overview.png").is_file()
                {
                    if !found.contains(&p) {
                        found.push(p);
                    }
                }
            }
        }
    }
    found.sort();
    found
}

/// Scans `extracted/` for scene directories containing `manifest.json`.
pub fn scan_scene_dirs(repo_root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let base = repo_root.join("extracted");
    if let Ok(entries) = std::fs::read_dir(&base) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("manifest.json").is_file() {
                found.push(p);
            }
        }
    }
    found.sort();
    found
}

/// Scans `output/` for `navmesh.bin` files.
pub fn scan_navmesh_files(repo_root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let base = repo_root.join("output");
    if let Ok(entries) = std::fs::read_dir(&base) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let nb = p.join("navmesh.bin");
                if nb.is_file() {
                    found.push(nb);
                }
            }
        }
    }
    found.sort();
    found
}

/// Pure-logic helper to classify whether a Cycles GPU device name represents an integrated GPU.
pub fn is_likely_igpu(name: &str, backend: &str) -> bool {
    if backend.eq_ignore_ascii_case("CPU") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    // Discrete Radeon RX / RTX / GTX / Arc cards are not iGPUs
    if lower.contains("radeon rx")
        || lower.contains("rtx ")
        || lower.contains("gtx ")
        || lower.contains("quadro")
        || lower.contains("radeon pro w")
        || lower.contains("arc a")
        || lower.contains("arc b")
    {
        return false;
    }
    lower.contains("ryzen")
        || lower.contains("radeon graphics")
        || lower.contains("radeon(tm) graphics")
        || lower.contains("raphael")
        || lower.contains("phoenix")
        || lower.contains("vega")
        || lower.contains("uhd graphics")
        || lower.contains("iris")
        || lower.contains("integrated")
}
