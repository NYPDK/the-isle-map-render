use super::*;
use egui::{Event, Pos2, Rect, Shape};
use std::fs;

#[test]
fn compact_window_can_switch_from_area_selection_to_depth_and_export() {
    let ctx = egui::Context::default();
    apply_studio_theme(&ctx);
    let root = std::env::temp_dir().join(format!("studio_layout_{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let tools = DiscoveredTools {
        repo_root: root.clone(),
        renderer_bin: std::env::current_exe().ok(),
        dotnet: None,
        extractor_bin: std::env::current_exe().ok(),
        extractor_csproj: None,
    };
    let mut cfg = RenderConfig::new(&root, tools.renderer_bin.clone());
    fs::create_dir_all(cfg.scene_dir.join("landscape")).unwrap();
    fs::write(cfg.scene_dir.join("manifest.json"), "{}").unwrap();
    fs::write(cfg.scene_dir.join("landscape/heightmap.u16"), []).unwrap();
    cfg.product = RenderProduct::Tiles;
    let mut live = LiveSpectacleState::new();
    live.picking_subrange = true;
    let mut nav = NavOverlayState::new(None);
    let mut browser = FileBrowserModal::new(root.clone());
    let mut extract = ExtractorUiConfig::new(&tools);
    let mut build = NavStudioConfig::new(&root);
    let source = MapSource::empty_gateway(root.clone());
    let mut tab = StudioTab::RtRender;
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(820., 540.));
    let mut frame = |events: Vec<Event>| {
        let mut actions = StudioUiActions::default();
        let output = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ctx| {
                draw_top_bar(
                    ctx,
                    &mut tab,
                    &source,
                    0,
                    100.,
                    1.,
                    60.,
                    0,
                    0,
                    0,
                    &mut true,
                    &mut true,
                    &mut false,
                    &mut nav,
                    &mut actions,
                );
                draw_left_inspector(
                    ctx,
                    &mut tab,
                    &source,
                    &[],
                    &[],
                    &[],
                    &tools,
                    &mut nav,
                    &mut cfg,
                    &[],
                    None,
                    false,
                    false,
                    &mut live,
                    &mut extract,
                    &ExtractorRunner::new(),
                    &mut build,
                    &NavStudioRunner::new(),
                    &mut false,
                    &mut false,
                    &mut None,
                    &mut None,
                    [0.; 4],
                    &mut browser,
                    &mut actions,
                );
            },
        );
        (output, actions)
    };
    let mut click = |label: &str| {
        let (output, _) = frame(vec![]);
        let pos = output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == label => {
                    let rect = t.galley.rect.translate(t.pos.to_vec2());
                    assert!(
                        screen.contains_rect(rect) && s.clip_rect.contains_rect(rect),
                        "{label} is clipped"
                    );
                    Some(rect.center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {label}"));
        let button = |pressed| Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        frame(vec![Event::PointerMoved(pos), button(true)]);
        frame(vec![button(false)]).1
    };
    click("Extract");
    fs::create_dir(root.join("MapAES")).unwrap();
    fs::write(root.join("MapAES/keys_and_mappings.json"), "{}").unwrap();
    assert!(click("Extract all").start_extractor);
    click("Navigation");
    assert_eq!(
        click("Go to Extract").extract_task,
        Some(ExtractorCommand::Extract)
    );
    click("Render");
    click("Depth map");
    click("2K");
    click("16K");
    click("32K");
    let action = click("Export depth map");
    assert!(action.render_image && !action.start_rt_render);
    assert!(!live.picking_subrange);
    assert_eq!(cfg.image_filename().as_deref(), Some("depth_32768.png"));
    let args = cfg.build_image_args();
    assert!(args.windows(2).any(|a| a == ["--depth-map", "32768"]));
    for flag in [
        "--preview",
        "--tiles",
        "--pyramid",
        "--style",
        "--sun-samples",
    ] {
        assert!(!args.iter().any(|a| a == flag));
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn dropped_inputs_use_picker_rules() {
    let root = std::env::temp_dir().join(format!("studio-drop-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let manifest = root.join("manifest.json");
    fs::write(&manifest, "{}").unwrap();
    assert!(FileBrowserModal::dropped_source(manifest.clone()).is_none());
    fs::create_dir(root.join("landscape")).unwrap();
    fs::write(root.join("landscape/heightmap.u16"), []).unwrap();
    for path in [root.clone(), manifest] {
        assert_eq!(
            FileBrowserModal::dropped_source(path),
            Some((BrowseTarget::RenderSceneDir, root.clone()))
        );
    }
    let map = root.join("preview_4096.png");
    fs::write(&map, []).unwrap();
    assert_eq!(
        FileBrowserModal::dropped_source(map.clone()),
        Some((BrowseTarget::MapSource, map))
    );
    let other = root.join("unrelated.txt");
    fs::write(&other, []).unwrap();
    assert!(FileBrowserModal::dropped_source(other).is_none());
    fs::remove_dir_all(root).unwrap();
}
