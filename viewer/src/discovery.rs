use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct DiscoveredTools {
    pub repo_root: PathBuf,
    pub renderer_bin: Option<PathBuf>,
    pub dotnet: Option<PathBuf>,
    pub extractor_bin: Option<PathBuf>,
    pub extractor_csproj: Option<PathBuf>,
}

impl DiscoveredTools {
    pub fn discover() -> Self {
        let repo_root = detect_repo_root();
        let renderer_bin = detect_renderer_bin(&repo_root);
        let dotnet = detect_dotnet();
        let extractor_bin = detect_extractor_bin(&repo_root);
        let extractor_csproj = find_existing(&[
            repo_root.join("extractor").join("IsleMapExtractor.csproj"),
            PathBuf::from("extractor").join("IsleMapExtractor.csproj"),
        ]);
        Self {
            repo_root,
            renderer_bin,
            dotnet,
            extractor_bin,
            extractor_csproj,
        }
    }

    pub fn refresh_tools(&mut self) {
        self.renderer_bin = detect_renderer_bin(&self.repo_root);
        self.dotnet = detect_dotnet();
        self.extractor_bin = detect_extractor_bin(&self.repo_root);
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

/// Locates the project root containing `renderer/`, `extractor/`, `output/`, or `extracted/`.
pub fn detect_repo_root() -> PathBuf {
    if let Some(portable) = crate::portable::data_root() {
        return portable;
    }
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
        let has_renderer = candidate.join("renderer").is_dir();
        let has_extractor = candidate.join("extractor").is_dir();
        let has_output = candidate.join("output").is_dir();
        let has_extracted = candidate.join("extracted").is_dir();
        if has_renderer || (has_extractor && (has_output || has_extracted)) || has_extractor {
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

/// Finds the native `isle-map-render` executable (sibling in bundle, release build, debug build, or PATH).
pub fn detect_renderer_bin(repo_root: &Path) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "isle-map-render.exe"
    } else {
        "isle-map-render"
    };
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(exe_name));
        }
    }
    candidates.push(
        repo_root
            .join("renderer")
            .join("target")
            .join("release")
            .join(exe_name),
    );
    candidates.push(
        repo_root
            .join("renderer")
            .join("target")
            .join("debug")
            .join(exe_name),
    );
    candidates.push(repo_root.join("target").join("release").join(exe_name));
    if let Some(p) = find_existing(&candidates) {
        return Some(p);
    }
    find_in_path("isle-map-render")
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

/// Scans `output/` for loadable map directories.
pub fn scan_map_sources(repo_root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut search_dirs = vec![repo_root.join("output")];
    if crate::portable::data_root().is_none() {
        search_dirs.push(std::env::current_dir().unwrap_or_default().join("output"));
    }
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
                        found.push(p.clone());
                    }
                }
                for name in ["preview_4096.png"].into_iter().chain(crate::map_source::DEPTH_FILES) {
                    let image = p.join(name);
                    if image.is_file() && !found.contains(&image) {
                        found.push(image);
                    }
                }
            }
        }
    }
    found.sort();
    found
}

// A bundle in this checkout can use project inputs without redirecting its output
// or copying private setup files into the portable folder.
fn bundle_project(root: &Path) -> Option<&Path> {
    let dist = root.parent().filter(|dir| dir.ends_with("dist"))?;
    let project = dist.parent()?;
    (project.join("viewer/Cargo.toml").is_file()
        && project.join("extractor/IsleMapExtractor.csproj").is_file())
        .then_some(project)
}

pub fn default_input(root: &Path, relative: &str) -> PathBuf {
    let local = root.join(relative);
    if local.exists() {
        return local;
    }
    bundle_project(root).map(|p| p.join(relative)).filter(|p| p.exists()).unwrap_or(local)
}

// Collision exports also have a manifest, but they cannot be rendered.
pub fn is_render_scene(dir: &Path) -> bool {
    dir.join("manifest.json").is_file() && dir.join("landscape/heightmap.u16").is_file()
}

/// Scans `extracted/` for renderable scene directories.
pub fn scan_scene_dirs(repo_root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for root in std::iter::once(repo_root).chain(bundle_project(repo_root)) {
        if let Ok(entries) = std::fs::read_dir(root.join("extracted")) {
            for entry in entries.flatten() {
                let p = entry.path();
                if is_render_scene(&p) && !found.iter().any(|f: &PathBuf| f.file_name() == p.file_name()) {
                    found.push(p);
                }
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

/// Pure-logic helper to classify whether a GPU device name represents an integrated GPU.
pub fn is_likely_igpu(name: &str, backend: &str) -> bool {
    if backend.eq_ignore_ascii_case("CPU") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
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

pub fn is_collision_scene(dir: &Path) -> bool {
    dir.join("meshes.bin").is_file() && dir.join("instances.bin").is_file()
}
