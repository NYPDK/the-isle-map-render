use super::*;
use crate::discovery::is_likely_igpu;
use crate::encode::{
    EncodeOptions, OutputFormat, blit_downsample_2x2_quadrant, load_tile_rgb8, save_rgb8,
    save_rgb8_atomic,
};
use crate::live_spectacle::{LiveSpectacleAction, LiveSpectacleState};
use crate::map_source::{MapLayout, decode_rgba8};
use crate::pyramid_builder::max_zoom_for_grid;
use crate::pyramid_builder::{PyramidBuildConfig, build_pyramid_and_overview, pyramid_tile_path};
use crate::render_runner::{RenderConfig, RenderProduct};
use crate::render_runner::{RenderEvent, parse_devices_array, parse_event_line};
use std::path::Path;
use std::time::Instant;

#[test]
fn parses_all_rt_jsonl_events_and_devices() {
    let dev_line = r#"@@ISLE_EVENT@@ {"event":"devices","devices":[{"id":"Vulkan:1002:7550:RX9070XT","name":"AMD Radeon RX 9070 XT","backend":"Vulkan","is_discrete":true,"is_igpu":false,"has_hw_rt":true,"recommended":true},{"id":"Vulkan:1002:164e:iGPU","name":"AMD Ryzen 7 7800X3D","backend":"Vulkan","is_discrete":false,"is_igpu":true,"has_hw_rt":true}]}"#;
    match parse_event_line(dev_line).expect("devices event") {
        RenderEvent::Devices { devices } => {
            assert_eq!(devices.len(), 2);
            assert!(
                devices[0].is_discrete
                    && !devices[0].is_igpu
                    && devices[0].has_hw_rt
                    && devices[0].recommended
            );
            assert!(devices[1].is_igpu);
        }
        other => panic!("unexpected: {other:?}"),
    }

    // Verify LightingPreset defaults match renderer/src/main.rs exactly
    assert_eq!(
        render_runner::LightingPreset::Reference.defaults(),
        (47.0, 225.0, 1.82, 1.06)
    );
    assert_eq!(
        render_runner::LightingPreset::GoldenHour.defaults(),
        (19.0, 240.0, 2.08, 1.12)
    );
    assert_eq!(
        render_runner::LightingPreset::Dramatic.defaults(),
        (28.0, 215.0, 1.94, 1.08)
    );
    assert_eq!(
        render_runner::LightingPreset::Overcast.defaults(),
        (56.0, 225.0, 1.98, 0.96)
    );

    let raw_arr = r#"[{"id":"Vulkan:0","name":"NVIDIA GeForce RTX 4090","backend":"Vulkan","is_discrete":true,"has_hw_rt":true,"recommended":true}]"#;
    let devs = parse_devices_array(raw_arr).expect("plain array parse");
    assert_eq!(devs.len(), 1);
    assert_eq!(devs[0].backend, "Vulkan");
    assert!(devs[0].is_discrete && devs[0].has_hw_rt && devs[0].recommended);

    let init_line = r#"@@ISLE_EVENT@@ {"event":"init","grid":75,"tile_size":2048,"max_zoom":7,"total_tiles":5625,"device_name":"AMD Radeon RX 9070 XT (Vulkan)"}"#;
    assert!(matches!(
        parse_event_line(init_line),
        Some(RenderEvent::Init {
            grid: Some(75),
            tile_size: Some(2048),
            max_zoom: Some(7),
            total_tiles: Some(5625),
            ..
        })
    ));

    let blk_line = r#"@@ISLE_EVENT@@ {"event":"block_loading","bx":2,"by":3,"block_size":8,"tx0":16,"ty0":24,"tx1":23,"ty1":31}"#;
    assert!(matches!(
        parse_event_line(blk_line),
        Some(RenderEvent::BlockLoading {
            x0: 16,
            y0: 24,
            x1: 23,
            y1: 31,
            ..
        })
    ));

    let start_line = r#"@@ISLE_EVENT@@ {"event":"tile_start","tx":10,"ty":13,"zoom":7}"#;
    assert_eq!(
        parse_event_line(start_line),
        Some(RenderEvent::TileStart {
            tx: 10,
            ty: 13,
            zoom: 7
        })
    );

    let done_line = r#"@@ISLE_EVENT@@ {"event":"tile_done","tx":10,"ty":13,"zoom":7,"path":"tiles/z7/013/010.jxl","secs":0.42,"eta_s":84.5,"bytes":451234}"#;
    match parse_event_line(done_line).expect("tile_done") {
        RenderEvent::TileDone {
            tx,
            ty,
            zoom,
            path,
            elapsed_s,
            eta_s,
            skipped,
            ..
        } => {
            assert_eq!((tx, ty, zoom), (10, 13, 7));
            assert_eq!(path, "tiles/z7/013/010.jxl");
            assert!((elapsed_s - 0.42).abs() < 1e-3);
            assert_eq!(eta_s, Some(84.5));
            assert!(!skipped);
        }
        other => panic!("unexpected: {other:?}"),
    }

    let skip_line = r#"@@ISLE_EVENT@@ {"event":"tile_skipped","tx":11,"ty":13,"zoom":7,"path":"tiles/z7/013/011.jxl"}"#;
    assert!(matches!(
        parse_event_line(skip_line),
        Some(RenderEvent::TileSkipped { tx: 11, ty: 13, .. })
    ));

    let err_line = r#"@@ISLE_EVENT@@ {"event":"error","message":"Out of VRAM","fatal":true}"#;
    assert!(matches!(
        parse_event_line(err_line),
        Some(RenderEvent::Error { fatal: true, .. })
    ));

    let fin_line =
        r#"@@ISLE_EVENT@@ {"event":"finished","rendered":256,"skipped":12,"elapsed_s":112.5}"#;
    assert!(matches!(
        parse_event_line(fin_line),
        Some(RenderEvent::Finished {
            completed: 256,
            skipped: 12,
            ..
        })
    ));

    assert!(parse_event_line("Regular renderer log line without prefix").is_none());
}

#[test]
fn zoom_work_outlives_the_last_tile_and_survives_out_of_order_events() {
    let mut live = LiveSpectacleState::new();
    live.begin_session(PathBuf::new(), 4, 2048, 2, 16, "Auto".into());
    live.completed_count = 16;
    for count in [0, 3, 2] {
        let line = format!(
            r#"@@ISLE_EVENT@@ {{"event":"stage","step":3,"name":"Building zoom levels","completed":{count},"total":5}}"#
        );
        live.apply_event(&parse_event_line(&line).unwrap(), Instant::now());
    }
    assert_eq!(live.stage_counts, Some((3, 5)));
    assert!(live.active && !live.succeeded);
    live.mark_exited(false, false, Some(1), Instant::now());
    assert!(!live.active && !live.succeeded);
}

#[test]
fn image_progress_does_not_reuse_tile_counts_or_area_selection() {
    let mut live = LiveSpectacleState::new();
    live.begin_session(PathBuf::new(), 4, 2048, 2, 16, "Auto".into());
    live.completed_tiles.insert((1, 1));
    live.picking_subrange = true;
    live.begin_image("Exporting depth map");
    assert!(live.active && live.visible_pill && !live.picking_subrange);
    assert!(live.completed_tiles.is_empty() && live.total_count == 0);
    let event =
        parse_event_line(r#"@@ISLE_EVENT@@ {"event":"depth_progress","completed":2,"total":4}"#)
            .unwrap();
    live.apply_event(&event, Instant::now());
    assert_eq!(live.stage_counts, Some((2, 4)));
    let event = parse_event_line(
        r#"@@ISLE_EVENT@@ {"event":"depth_progress","saving":true,"completed":8192,"total":32768}"#,
    )
    .unwrap();
    live.apply_event(&event, Instant::now());
    assert!(live.phase.contains("Saving"));
    assert_eq!(live.stage_counts, Some((8192, 32768)));
    live.mark_exited(false, true, None, Instant::now());
    assert!(!live.active && live.last_error.is_none());

    let mut cfg = RenderConfig::new(Path::new("."), None);
    assert_eq!(cfg.image_filename().as_deref(), Some("preview_4096.png"));
    assert!(
        cfg.build_image_args()
            .windows(2)
            .any(|a| a == ["--preview", "4096"])
    );
    cfg.product = RenderProduct::Depth;
    assert_eq!(cfg.image_filename().as_deref(), Some("depth_4096.png"));
    for size in [2048, 4096, 8192, 16384, 32768] {
        cfg.depth_size = size;
        let file = cfg.image_filename().unwrap();
        assert!(crate::map_source::DEPTH_FILES.contains(&file.as_str()));
        assert!(
            cfg.build_image_args()
                .windows(2)
                .any(|a| a[0] == "--depth-map" && a[1] == size.to_string())
        );
    }
    cfg.grass = false;
    assert!(cfg.build_image_args().iter().any(|a| a == "--no-grass"));
    cfg.output_format = OutputFormat::Png;
    cfg.sync_default_out_dir(Path::new("."));
    assert!(cfg.out_dir.ends_with("gateway_z7_png"));
}

#[test]
fn live_spectacle_tracks_tiles_eta_and_subrange() {
    let mut st = LiveSpectacleState::new();
    let now = Instant::now();
    st.begin_session(
        PathBuf::from("output/test_rt"),
        8,
        2048,
        3,
        64,
        "RX 9070 XT".into(),
    );
    st.apply_event(
        &RenderEvent::BlockLoading {
            bx: 0,
            by: 0,
            x0: 0,
            y0: 0,
            x1: 7,
            y1: 7,
            message: None,
        },
        now,
    );
    assert!(st.active_block.is_some());

    st.apply_event(
        &RenderEvent::TileStart {
            tx: 2,
            ty: 1,
            zoom: 3,
        },
        now,
    );
    assert_eq!(st.active_tile.as_ref().map(|t| (t.tx, t.ty)), Some((2, 1)));

    let act = st.apply_event(
        &RenderEvent::TileDone {
            tx: 2,
            ty: 1,
            zoom: 3,
            path: "tiles/z3/001/002.jxl".into(),
            elapsed_s: 0.5,
            eta_s: Some(24.),
            completed: 1,
            total: 64,
            skipped: false,
        },
        now,
    );
    assert!(matches!(
        act,
        LiveSpectacleAction::ReloadTile {
            z: 3,
            tx: 2,
            ty: 1,
            ..
        }
    ));
    assert!(st.active_tile.is_none());
    assert!(st.completed_tiles.contains(&(2, 1)));
    assert!(st.recent_arrivals.contains_key(&(3, 2, 1)));
    assert!((st.avg_sec_per_tile().unwrap() - 0.5).abs() < 1e-4);
    assert_eq!(st.eta_seconds(now), Some(24.));
    assert_eq!(
        st.eta_seconds(now + std::time::Duration::from_secs(3)),
        Some(21.)
    );

    assert_eq!(
        parse_tile_range_str("34,43..35,44", 75),
        Some((34, 43, 35, 44))
    );
    assert_eq!(parse_tile_range_str("10,12", 75), Some((10, 12, 10, 12)));
    assert_eq!(parse_tile_range_str("99,99", 75), None);

    let cfg = RenderConfig::new(Path::new("."), None);
    let args = cfg.build_render_args();
    assert!(args.contains(&"--pyramid".to_string()));
    assert!(args.contains(&"--events-jsonl".to_string()));
    assert!(args.contains(&"--preset".to_string()));
}

#[test]
fn cross_platform_discovery_and_igpu_classifier_work() {
    assert!(!is_likely_igpu("AMD Radeon RX 9070 XT", "HIP"));
    assert!(!is_likely_igpu("NVIDIA GeForce RTX 4080", "OPTIX"));
    assert!(!is_likely_igpu("AMD Ryzen 7 7800X3D 8-Core", "CPU"));
    assert!(is_likely_igpu("AMD Radeon(TM) Graphics", "HIP"));
    assert!(is_likely_igpu("AMD Ryzen 7 7800X3D Radeon Graphics", "HIP"));
    assert!(is_likely_igpu("Intel UHD Graphics 770", "ONEAPI"));

    let tools = DiscoveredTools::discover();
    assert!(tools.repo_root.exists());
}

#[test]
fn builds_png_and_jxl_pyramids_and_overviews_in_pure_rust() {
    let tmp = std::env::temp_dir().join(format!("isle_studio_pyramid_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Create a synthetic 4x4 leaf grid (max_zoom = 2, tile_size = 64) in PNG
    let dim = 64u32;
    let grid = 4u32;
    let max_z = max_zoom_for_grid(grid);
    assert_eq!(max_z, 2);

    for ty in 0..grid {
        for tx in 0..grid {
            let mut rgb = vec![0u8; (dim * dim * 3) as usize];
            for y in 0..dim {
                for x in 0..dim {
                    let o = ((y * dim + x) * 3) as usize;
                    rgb[o] = ((tx * 60 + x / 2) % 256) as u8;
                    rgb[o + 1] = ((ty * 60 + y / 2) % 256) as u8;
                    rgb[o + 2] = 140;
                }
            }
            let p = pyramid_tile_path(&tmp, max_z, tx, ty, "png");
            save_rgb8(
                &p,
                &rgb,
                dim,
                dim,
                EncodeOptions {
                    format: OutputFormat::Png,
                    ..Default::default()
                },
            )
            .unwrap();
        }
    }

    // Build full pyramid + overview in JXL format (also exercises PNG->JXL pure-Rust encoder & jxl-oxide decoder!)
    let build_cfg = PyramidBuildConfig {
        out_dir: tmp.clone(),
        encode_opts: EncodeOptions {
            format: OutputFormat::Jxl,
            jxl_distance: 1.5,
            jxl_effort: 5,
        },
        transcode_leaves: true,
        overwrite_upper: true,
        skip_empty_parents: false,
        fallback_grid: grid,
        fallback_tile_size: dim,
        fallback_world_min: [-609_600.0, -609_600.0],
        fallback_world_max: [609_600.0, 609_600.0],
        fallback_map_path: "Gateway.umap".to_string(),
    };
    let manifest = build_pyramid_and_overview(&build_cfg, None).expect("pyramid build failed");
    assert_eq!(manifest.format, "jxl");
    assert_eq!(manifest.max_zoom, 2);
    assert_eq!(manifest.levels.len(), 3);
    assert!(tmp.join("overview.png").is_file());
    assert!(tmp.join("pyramid_manifest.json").is_file());
    assert!(pyramid_tile_path(&tmp, 0, 0, 0, "jxl").is_file());
    assert!(pyramid_tile_path(&tmp, 1, 1, 1, "jxl").is_file());
    assert!(pyramid_tile_path(&tmp, 2, 3, 3, "jxl").is_file());

    // Verify MapSource opens the generated pyramid and decodes z0 + overview cleanly!
    let src = MapSource::open(&tmp).expect("MapSource::open generated JXL pyramid");
    assert_eq!(src.layout, MapLayout::Pyramid);
    assert_eq!(src.format, "jxl");
    let (zw, zh, zrgb) = load_tile_rgb8(&src.tile_path(0, 0, 0)).unwrap();
    assert_eq!((zw, zh), (dim, dim));
    assert_eq!(zrgb.len(), (dim * dim * 3) as usize);

    let (ow, oh, orgba) = decode_rgba8(&tmp.join("overview.png")).unwrap();
    assert_eq!((ow, oh), (dim * 2, dim * 2));
    assert_eq!(orgba.len(), (ow * oh * 4) as usize);

    // Verify linear-space 2x2 downsampler and atomic save helper
    let mut parent = vec![0u8; (dim * dim * 3) as usize];
    blit_downsample_2x2_quadrant(&zrgb, &mut parent, dim as usize, 1, 1);
    let atomic_path = tmp.join("atomic_test.png");
    save_rgb8_atomic(&atomic_path, &parent, dim, dim, EncodeOptions::default()).unwrap();
    assert!(atomic_path.is_file());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn opens_and_decodes_gateway_z7_pyramid_if_present() {
    let dir = std::path::Path::new("../output/gateway_z7");
    if !dir.join("pyramid_manifest.json").exists() {
        return;
    }
    let src = MapSource::open(dir).expect("MapSource::open failed");
    assert_eq!(src.layout, MapLayout::Pyramid);
    assert!(src.grid >= 1);
    assert!(src.tile_size >= 512);
    assert_eq!(src.total_width, src.grid * src.tile_size);
    assert_eq!(src.total_height, src.grid * src.tile_size);

    let z0 = src.tile_path(0, 0, 0);
    if z0.is_file() {
        let (w, h, rgba) = decode_rgba8(&z0).expect("decode z0 failed");
        assert!(w > 0 && h > 0);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
    }

    let (wx, wy) = src.map_px_to_world_cm(
        src.total_width as f64 * 0.48,
        src.total_height as f64 * 0.59,
    );
    let (px, py) = src.world_cm_to_map_px(wx, wy);
    assert!((px - src.total_width as f64 * 0.48).abs() < 1e-6);
    assert!((py - src.total_height as f64 * 0.59).abs() < 1e-6);
}

#[test]
fn bundled_inputs_and_render_revisions() {
    let project = std::env::temp_dir().join(format!("studio-inputs-{}", std::process::id()));
    std::fs::create_dir(&project).unwrap();
    let root = project.join("dist/linux");
    for file in [
        "viewer/Cargo.toml",
        "extractor/IsleMapExtractor.csproj",
        "setup.json",
        "extracted/gateway/manifest.json",
        "extracted/gateway/landscape/heightmap.u16",
    ] {
        let path = project.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"").unwrap();
    }
    let old = root.join("output/gateway_z7");
    std::fs::create_dir_all(old.join("tiles")).unwrap();
    assert_eq!(
        discovery::default_input(&root, "setup.json"),
        project.join("setup.json")
    );
    std::fs::write(root.join("setup.json"), b"").unwrap();
    assert_eq!(
        discovery::default_input(&root, "setup.json"),
        root.join("setup.json")
    );
    let mut cfg = RenderConfig::new(&root, None);
    assert_eq!(cfg.scene_dir, project.join("extracted/gateway"));
    assert_eq!(cfg.out_dir, root.join("output/gateway_z7_v4"));
    std::fs::write(
        old.join("pyramid_manifest.json"),
        br#"{"render_revision":2}"#,
    )
    .unwrap();
    cfg.sync_default_out_dir(&root);
    assert_eq!(cfg.out_dir, root.join("output/gateway_z7_v4"));
    std::fs::write(
        old.join("pyramid_manifest.json"),
        br#"{"render_revision":4}"#,
    )
    .unwrap();
    cfg.sync_default_out_dir(&root);
    assert_eq!(cfg.out_dir, old);
    std::fs::remove_dir_all(project).unwrap();
}

#[test]
fn render_config_auto_separates_output_dirs_per_grid_and_tile_size() {
    let root = std::path::Path::new("/tmp/isle_test_repo");
    let mut cfg = render_runner::RenderConfig::new(root, None);
    assert_eq!(cfg.out_dir, root.join("output/gateway_z7"));

    cfg.product = RenderProduct::Tiles;
    cfg.sync_default_out_dir(root);
    assert_eq!(cfg.grid_preset.label(), "Large");
    assert_eq!(cfg.grid, 38);
    assert!(
        cfg.build_render_args()
            .windows(2)
            .any(|a| a == ["--grid", "38"])
    );
    assert_eq!(cfg.out_dir, root.join("output/gateway_38x38_2048"));

    cfg.grid = 16;
    cfg.tile_size = 4096;
    cfg.sync_default_out_dir(root);
    assert_eq!(cfg.out_dir, root.join("output/gateway_16x16_4096"));

    cfg.grid_preset = render_runner::GridPreset::Ultra75;
    cfg.grid = cfg.grid_preset.grid_value().unwrap();
    cfg.tile_size = 2048;
    cfg.sync_default_out_dir(root);
    assert!(
        cfg.build_render_args()
            .windows(2)
            .any(|a| a == ["--grid", "75"])
    );
    assert_eq!(cfg.out_dir, root.join("output/gateway_z7"));

    let day = cfg.out_dir.clone();
    cfg.look.light = render_runner::LightingPreset::Moonlight.light();
    cfg.sync_default_out_dir(root);
    let night = cfg.out_dir.clone();
    assert_ne!(day, night);
    cfg.sun_samples = 4;
    cfg.sync_default_out_dir(root);
    assert_ne!(night, cfg.out_dir);
    cfg.sun_samples = 8;
    cfg.sync_default_out_dir(root);
    assert_eq!(night, cfg.out_dir);

    // Manual custom directory must never be overwritten by preset changes
    cfg.out_dir = root.join("output/my_custom_render");
    cfg.out_dir_customized = true;
    cfg.grid = 4;
    cfg.sync_default_out_dir(root);
    assert_eq!(cfg.out_dir, root.join("output/my_custom_render"));
}

#[test]
fn auto_detects_and_routes_gateway_navmesh_if_present() {
    let map_dir = std::path::Path::new("../output/gateway_z7");
    let nav_path = NavOverlayState::auto_detect_navmesh(map_dir, None);
    let Some(p) = nav_path else {
        return;
    };
    let nav = isle_navmesh::NavMesh::load(&p).expect("NavMesh::load failed");
    assert!(nav.polys.len() > 100_000);
    let start = [347_472.0f32, -168_249.0];
    let goal = [-359_664.0f32, 298_704.0];
    let mut scratch = isle_navmesh::PathfinderScratch::new(nav.polys.len());
    let avoid = nav
        .find_route_with_scratch(
            start,
            goal,
            isle_navmesh::WaterMode::AvoidWater,
            &mut scratch,
        )
        .expect("AvoidWater route failed");
    let normal = nav
        .find_route_with_scratch(start, goal, isle_navmesh::WaterMode::Normal, &mut scratch)
        .expect("Normal route failed");
    let follow = nav
        .find_route_with_scratch(
            start,
            goal,
            isle_navmesh::WaterMode::FollowWater,
            &mut scratch,
        )
        .expect("FollowWater route failed");
    assert!(avoid.water_fraction() <= normal.water_fraction() + 0.01);
    assert!(follow.water_fraction() > 0.70);
}

#[test]
fn concurrent_atomic_saves_and_dotnet_root_and_skipped_tiles() {
    use crate::tools_runner::resolve_dotnet_root_env;
    use rayon::prelude::*;

    let tmp = std::env::temp_dir().join(format!(
        "isle_studio_concurrent_atomic_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let dim = 32u32;
    let rgb = vec![120u8; (dim * dim * 3) as usize];
    // 8 parallel threads saving to distinct subdirs that all share the same filename stem ("000.png")
    (0..8u32).into_par_iter().for_each(|i| {
        let p = tmp.join(format!("row_{i}")).join("000.png");
        save_rgb8_atomic(&p, &rgb, dim, dim, EncodeOptions::default()).unwrap();
        assert!(p.is_file());
    });
    // And 4 parallel threads saving to the exact same path simultaneously
    let shared = tmp.join("shared_tile.png");
    (0..4u32).into_par_iter().for_each(|_| {
        save_rgb8_atomic(&shared, &rgb, dim, dim, EncodeOptions::default()).unwrap();
    });
    assert!(shared.is_file());

    // Verify DOTNET_ROOT resolution helper
    let fake_dotnet_dir = tmp.join("fake_dotnet");
    std::fs::create_dir_all(&fake_dotnet_dir).unwrap();
    let fake_dotnet = fake_dotnet_dir.join("dotnet");
    std::fs::write(&fake_dotnet, b"").unwrap();
    assert_eq!(
        resolve_dotnet_root_env(&fake_dotnet, None),
        Some(fake_dotnet_dir.clone())
    );
    assert_eq!(
        resolve_dotnet_root_env(Path::new("nonexistent_dotnet"), Some(&fake_dotnet)),
        Some(fake_dotnet_dir)
    );

    // Verify skipped_tiles tracking for --resume live zoom-out rendering
    let mut st = LiveSpectacleState::new();
    let now = Instant::now();
    st.begin_session(tmp.clone(), 4, 512, 2, 16, "RX 9070 XT".into());
    let act = st.apply_event(
        &RenderEvent::TileSkipped {
            tx: 1,
            ty: 2,
            zoom: 2,
            path: Some("tiles/z2/002/001.png".into()),
            completed: Some(1),
            total: Some(16),
        },
        now,
    );
    assert!(matches!(
        act,
        LiveSpectacleAction::ReloadTile {
            z: 2,
            tx: 1,
            ty: 2,
            ..
        }
    ));
    assert!(st.skipped_tiles.contains(&(1, 2)));

    let _ = std::fs::remove_dir_all(&tmp);
}
