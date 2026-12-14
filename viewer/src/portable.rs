//! The executable directory can be a read-only mount or a temporary Windows folder.
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub fn data_root() -> Option<PathBuf> {
    std::env::var_os("ISLE_STUDIO_DATA")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
}

pub fn prepare() -> Result<()> {
    let Some(root) = data_root() else {
        return Ok(());
    };
    for sub in ["MapAES", "output", "extracted", "exported"] {
        fs::create_dir_all(root.join(sub)).context("Place Studio in a writable folder")?;
    }
    let example = root.join("MapAES/keys_and_mappings.example.json");
    if !example.exists() {
        let mut file = fs::File::create_new(example)?;
        std::io::Write::write_all(
            &mut file,
            include_bytes!("../../MapAES/keys_and_mappings.example.json"),
        )?;
    }
    Ok(())
}

pub fn check() -> Result<()> {
    let exe = std::env::current_exe()?;
    let bin = exe.parent().context("Cannot locate package")?;
    for name in [
        "isle-map-render",
        "isle-navmesh",
        "extractor/IsleMapExtractor",
    ] {
        let path = bin.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        ensure!(path.is_file(), "Missing {name}");
        let status = crate::render_runner::renderer_command(&path)
            .arg("--help")
            .output()
            .with_context(|| format!("Cannot start {name}"))?;
        ensure!(
            status.status.success(),
            "{name} failed its startup check ({})",
            status.status
        );
        println!("OK  {name}");
    }
    let runtime = if cfg!(windows) {
        "coreclr.dll"
    } else {
        "libcoreclr.so"
    };
    ensure!(
        bin.join(Path::new("extractor")).join(runtime).is_file(),
        "Missing embedded .NET runtime"
    );
    Ok(())
}
