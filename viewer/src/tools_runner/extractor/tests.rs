use super::*;
use std::fs;

struct Fixture(DiscoveredTools);

impl Fixture {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("studio-{name}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("MapAES")).unwrap();
        fs::write(root.join("MapAES/keys_and_mappings.json"), "{}").unwrap();
        Self(DiscoveredTools {
            extractor_bin: Some(root.join("mock-extractor")),
            repo_root: root,
            dotnet: None,
            extractor_csproj: None,
            renderer_bin: None,
        })
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0.repo_root).unwrap();
    }
}

#[test]
fn export_options_stay_separate_from_extraction() {
    let fixture = Fixture::new("export");
    let tools = &fixture.0;
    let mut cfg = ExtractorUiConfig::new(tools);
    let scene = tools.repo_root.join("custom scene");
    cfg.out_dir = scene.clone();
    cfg.select_task(ExtractorCommand::ExportOpen, &tools.repo_root);
    cfg.no_grass = true;
    assert!(cfg.build_cli_args().contains(&"--no-grass".to_string()));
    cfg.select_task(ExtractorCommand::ExportCollisionOpen, &tools.repo_root);
    assert_eq!(cfg.build_cli_args()[0], "export-collision-open");
    assert_eq!(plan(&cfg, tools).unwrap().len(), 1);
    cfg.select_task(ExtractorCommand::Extract, &tools.repo_root);
    assert_eq!(cfg.out_dir, scene);
    assert!(!cfg.build_cli_args().contains(&"--no-grass".to_string()));
    let steps = plan(&cfg, tools).unwrap();
    assert_eq!(steps.len(), 3);
    assert_eq!(steps[0].output, scene);
    assert_eq!(steps[1].output, scene);
    assert_eq!(
        steps[2].output,
        tools.repo_root.join("custom scene_collision")
    );
    cfg.config_path = tools.repo_root.join("missing");
    assert!(plan(&cfg, tools).is_err());
}

#[cfg(unix)]
#[test]
fn runs_in_order_and_stops_on_failure_missing_output_or_cancel() {
    use std::os::unix::fs::PermissionsExt;
    use std::time::{Duration, Instant};
    for mode in ["success", "fail", "missing", "cancel"] {
        let fixture = Fixture::new(mode);
        let tools = &fixture.0;
        let exe = tools.extractor_bin.as_ref().unwrap();
        let mut cfg = ExtractorUiConfig::new(tools);
        cfg.out_dir = tools.repo_root.join("my scene");
        cfg.map_path = mode.to_owned();
        fs::write(
            exe,
            r#"#!/bin/sh
set -eu
test "$2" = --config && test -f "$3" || exit 2
test "$4" = --map && test "$6" = --out || exit 3
echo "$1" >> calls
echo '@@ISLE_PROGRESS@@ {"name":"Saving","step":3}'
case "$1" in
    extract)
        mkdir -p "$7/landscape"
        touch "$7/manifest.json" "$7/landscape/heightmap.u16"
        ;;
    export-grass-field)
        test -f "$7/manifest.json"
        case "$5" in
            fail) exit 9 ;;
            missing) exit 0 ;;
            cancel) exec sleep 10 ;;
        esac
        touch "$7/grass_field.bin"
        ;;
    extract-collision)
        test -f "my scene/grass_field.bin"
        mkdir -p "$7"
        touch "$7/meshes.bin" "$7/instances.bin"
        ;;
    *) exit 4 ;;
esac
"#,
        )
        .unwrap();
        fs::set_permissions(exe, fs::Permissions::from_mode(0o700)).unwrap();
        let mut runner = ExtractorRunner::new();
        runner.start(&cfg, tools).unwrap();
        assert!(runner.start(&cfg, tools).is_err());
        let start = Instant::now();
        let calls = tools.repo_root.join("calls");
        while runner.running {
            runner.poll();
            if mode == "cancel"
                && fs::read_to_string(&calls).is_ok_and(|s| s.contains("export-grass-field"))
            {
                runner.stop();
            }
            assert!(start.elapsed().as_secs() < 5);
            thread::sleep(Duration::from_millis(5));
        }
        assert!(!runner.progress.running());
        assert_eq!(runner.completed, mode == "success", "{}", runner.status);
        assert_eq!(
            runner.extracted_scene.as_deref(),
            (mode == "success").then_some(cfg.out_dir.as_path())
        );
        let log = fs::read_to_string(calls).unwrap();
        if mode == "success" {
            assert_eq!(log, "extract\nexport-grass-field\nextract-collision\n");
            assert!(discovery::is_collision_scene(
                &tools.repo_root.join("my scene_collision")
            ));
        } else {
            assert_eq!(log, "extract\nexport-grass-field\n");
            assert!(
                runner
                    .status
                    .contains(if mode == "cancel" { "Stopped" } else { "Grass" })
            );
        }
    }
}
