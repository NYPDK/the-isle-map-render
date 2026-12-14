use super::*;
use crate::scene::{
    FLAG_IS_FOLIAGE, FLAG_IS_WATER, INVALID_ID, InstanceRecordBin, MESH_MAGIC, MeshVertexBin,
    TEX_MAGIC,
};
use clap::Parser;
use std::fs;

#[test]
fn cli_accepts_whole_image_sizes_only() {
    let parse = |args: &[&str]| {
        crate::Cli::try_parse_from(
            ["render", "--depth-map"]
                .into_iter()
                .chain(args.iter().copied()),
        )
    };
    assert_eq!(parse(&[]).unwrap().depth_map, Some(4096));
    for n in ["2048", "4096", "8192", "16384", "32768"] {
        assert_eq!(parse(&[n]).unwrap().depth_map, Some(n.parse().unwrap()));
    }
    for args in [
        &["0"][..],
        &["65536"],
        &["999999"],
        &["--pyramid"],
        &["--preview", "4096"],
        &["--tiles", "0,0"],
        &["--build-pyramid"],
    ] {
        assert!(parse(args).is_err());
    }
}

#[test]
fn linear_grayscale_preserves_precision_and_reserves_zero() -> Result<()> {
    let encode = |depth: &[f32]| -> Result<Vec<u16>> {
        let mut bytes = Vec::new();
        let mut rows = DepthRows::new(Path::new("depth.png"), 2)?;
        rows.append(depth)?;
        rows.write_png(&mut bytes, 2, [0., 0., 2., 2.], [-100., 100.], false)?;
        let mut reader = png::Decoder::new(&bytes[..]).read_info()?;
        assert_eq!(
            reader.info().uncompressed_latin1_text[0].keyword,
            "SurfaceDepth"
        );
        let mut data = [0; 8];
        let info = reader.next_frame(&mut data)?;
        assert_eq!(info.color_type, png::ColorType::Grayscale);
        assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
        Ok(data
            .chunks_exact(2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
            .collect())
    };
    assert_eq!(encode(&[1., 0.75, 0.50, 0.25])?, [0, 1, 32768, 65535]);
    assert_eq!(encode(&[0.4; 4])?, [65535; 4]);
    assert!(encode(&[1.; 4]).is_err());
    assert!(encode(&[f32::NAN; 4]).is_err());
    assert!(encode(&[0.25; 3]).is_err());
    Ok(())
}

#[test]
fn large_exports_use_scratch_and_one_scale_for_all_strips() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("depth-strips-{}", std::process::id()));
    fs::create_dir(&dir)?;
    for size in [16384, 32768] {
        let path = dir.join(format!("depth_{size}.png"));
        // Exercise both disk-backed sizes with only two tiny rows of data.
        let mut rows = DepthRows::new(&path, size)?;
        assert!(matches!(rows.storage, Storage::Scratch(_)));
        rows.append(&[0.75, 0.5])?;
        rows.append(&[0.25, 1.0])?;
        let mut bytes = Vec::new();
        rows.write_png(&mut bytes, 2, [0., 0., 2., 2.], [-100., 100.], false)?;
        let mut reader = png::Decoder::new(&bytes[..]).read_info()?;
        let meta: serde_json::Value =
            serde_json::from_str(&reader.info().uncompressed_latin1_text[0].text)?;
        assert_eq!(meta["min_z_cm"], -50.);
        assert_eq!(meta["max_z_cm"], 50.);
        let mut data = [0; 8];
        reader.next_frame(&mut data)?;
        assert_eq!(data, [0, 1, 128, 0, 255, 255, 0, 0]);
        assert!(dir.read_dir()?.next().is_none());
        drop(DepthRows::new(&path, size)?);
        assert!(dir.read_dir()?.next().is_none());
    }
    fs::remove_dir(dir)?;
    Ok(())
}

// A two-by-two block render with a roof across both seams, a fully transparent
// leaf card above it, and a separate water surface. No game assets required.
#[test]
#[ignore = "requires a software Vulkan adapter"]
fn visible_surfaces_with_software_vulkan() -> Result<()> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        force_fallback_adapter: true,
        ..Default::default()
    }))?;
    assert_eq!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
    let dir = std::env::temp_dir().join(format!("depth-test-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let scene = fixture(&dir)?;
        let mut pass = DepthPass::new(&device, &queue, 64);
        let mut pixels = Vec::new();
        pass.render(
            &scene,
            1.,
            [0., 0., 128., 128.],
            [0., 100.],
            128,
            false,
            |strip| {
                assert_eq!(strip.len(), 64 * 128);
                pixels.extend_from_slice(strip);
                Ok(())
            },
        )?;
        assert_eq!(pixels.len(), 128 * 128);
        for y in 0..128 {
            for x in 0..128 {
                let expected = if (32..96).contains(&x) && (32..96).contains(&y) {
                    0.3
                } else if x < 64 && y < 64 {
                    0.6
                } else {
                    0.9
                };
                assert!(
                    (pixels[y * 128 + x] - expected).abs() < 0.0001,
                    "at {x},{y}"
                );
            }
        }
        Ok(())
    })();
    fs::remove_dir_all(dir)?;
    result
}

fn fixture(dir: &Path) -> Result<Scene> {
    for folder in ["landscape", "meshes", "textures"] {
        fs::create_dir(dir.join(folder))?;
    }
    fs::write(
        dir.join("manifest.json"),
        r#"{
        "FormatVersion":1,"MapPath":"Test","WorldMin":[0,0,0],"WorldMax":[128,128,100],
        "LandMin":[0,0,0],"LandMax":[128,128,100],"StaticMeshCount":1,"SplineMeshCount":0,
        "MaterialCount":1,"TextureCount":1,"InstanceCount":3,"MaterialOverrideCount":1,
        "Landscape":{"GridWidth":3,"GridHeight":3,"OriginX":0,"OriginY":0,"OriginZ":10,
        "ScaleX":64,"ScaleY":64,"ScaleZ":128,"OceanHeight":40,"OceanWetnessBlend":0,
        "MacroVariationTex":0,"DetailAlbedoTex":0,"DetailNormalTex":0,"CliffAlbedoTex":0,
        "CliffNormalTex":0,"CliffTint":[1,1,1],"CliffTilingCm":1,"CliffRoughness":1,"Layers":[]}}"#,
    )?;
    fs::write(
        dir.join("materials.json"),
        r#"[{"Id":0,"Path":"leaf","BaseColor":[1,1,1,1],
        "Roughness":1,"Metallic":0,"AlphaCutoff":0.5,"BlendMode":1,"DoubleSided":true,
        "IsFoliage":true,"WaterKind":0,"OrmLayout":0,"UvScale":1,"BaseColorTex":0,
        "NormalTex":4294967295,"OrmTex":4294967295,"OpacityTex":4294967295,"EmissiveTex":4294967295,
        "BaseColorHasAlpha":true,"UseOpacity":true}]"#,
    )?;
    fs::write(
        dir.join("landscape/heightmap.u16"),
        bytemuck::cast_slice(&[32768u16; 9]),
    )?;
    for name in [
        "normals.rg8",
        "holes.u8",
        "weights_0.rgba8",
        "weights_1.rgba8",
        "weights_2.r8",
    ] {
        fs::write(dir.join("landscape").join(name), [0; 36])?;
    }
    fs::write(
        dir.join("textures/t_000000.tex"),
        bytemuck::cast_slice(&[TEX_MAGIC, 1, 1, 1, 1, 0, 0]),
    )?;
    fs::write(dir.join("material_overrides.u32"), 0u32.to_le_bytes())?;
    let quad = |offset, z, flags, masked: bool| InstanceRecordBin {
        mesh_id: 0,
        override_offset: 0,
        override_count: u16::from(masked),
        flags,
        row0: [1., 0., 0., offset],
        row1: [0., 1., 0., offset],
        row2: [0., 0., 1., z],
    };
    fs::write(
        dir.join("instances.bin"),
        bytemuck::cast_slice(&[
            quad(32., 70., 0, false),
            quad(16., 90., FLAG_IS_FOLIAGE, true),
            quad(0., 40., FLAG_IS_WATER, false),
        ]),
    )?;
    let mut mesh = Vec::new();
    mesh.extend_from_slice(bytemuck::cast_slice(&[MESH_MAGIC, 1]));
    mesh.extend_from_slice(bytemuck::cast_slice(&[0f32, 0., 0., 64., 64., 0.]));
    mesh.extend_from_slice(bytemuck::cast_slice(&[4, 6, 1, 1, INVALID_ID, 0, 0, 6, 0]));
    for (x, y) in [(0., 0.), (64., 0.), (0., 64.), (64., 64.)] {
        let v = MeshVertexBin {
            pos: [x, y, 0.],
            ..MeshVertexBin::zeroed()
        };
        mesh.extend_from_slice(bytemuck::bytes_of(&v));
    }
    mesh.extend_from_slice(bytemuck::cast_slice(&[0u32, 1, 2, 2, 1, 3]));
    fs::write(dir.join("meshes/m_000000.bin"), mesh)?;
    Scene::load(dir, false)
}

#[test]
#[ignore = "requires a software Vulkan adapter"]
fn lighting_crop_changes_on_the_same_software_renderer() -> Result<()> {
    use crate::renderer::MapRenderer;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        force_fallback_adapter: true,
        ..Default::default()
    }))?;
    assert_eq!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
    let mut cli = crate::Cli::try_parse_from(["render", "--lighting-preview", "--no-rt"])?;
    let mut settings = crate::render_settings(&cli);
    assert_eq!(settings.tile_dim, 512);
    cli.lighting_preview = false;
    assert_eq!(crate::render_settings(&cli).tile_dim, 2048);
    settings.tile_dim = 128;
    let dir = std::env::temp_dir().join(format!("light-test-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let scene = fixture(&dir)?;
        let mut renderer = MapRenderer::with_adapter(&scene, &settings, adapter)?;
        let mut render = |settings: &crate::renderer::RenderSettings| {
            renderer.render_tile_rgb8(&scene, settings, 0., 0., 128., 128., 128, false)
        };
        let first = render(&settings)?;
        assert_eq!(first.len(), 128 * 128 * 3);
        settings.exposure = 0.8;
        let next = render(&settings)?;
        assert!(first.iter().zip(&next).any(|(a, b)| a != b));
        cli.preset = crate::LightingPreset::Moonlight;
        settings = crate::render_settings(&cli);
        settings.tile_dim = 128;
        let night = render(&settings)?;
        let sum = |rgb: &[u8]| rgb.iter().map(|&v| u64::from(v)).sum::<u64>();
        assert!(sum(&night) < sum(&first));
        settings.look.grade = crate::RenderStyle::Cyanotype.grade();
        let ink = render(&settings)?;
        assert_ne!(night, ink);
        assert!(ink.chunks_exact(3).all(|px| px[2] >= px[0]));

        // Exercise a new color pyramid, safe resume and an incompatible change
        // on the same small CPU-only device.
        cli.out = dir.join("tiles-test");
        fs::create_dir(&cli.out)?;
        cli.grid = 2;
        cli.tile_size = 128;
        cli.format = crate::OutputFormat::Png;
        cli.resume = true;
        cli.interactive = true;
        settings.interactive = true;
        let mut pyramid = |settings: &crate::renderer::RenderSettings| {
            crate::run_pyramid_render(
                &cli,
                &scene,
                &mut renderer,
                settings,
                crate::EncodeOptions {
                    format: cli.format,
                    jxl_distance: 1.,
                    jxl_effort: 5,
                    avif_quality: 80.,
                    avif_speed: 8,
                },
                (0., 0., 128., 128.),
                (0, 0, 1, 1),
                std::time::Instant::now(),
            )
        };
        pyramid(&settings)?;
        assert!(cli.out.join("overview.png").is_file());
        let parent = crate::pyramid_tile_path(&cli.out, 0, 0, 0, "png");
        let bytes = fs::read(&parent)?;
        pyramid(&settings)?;
        settings.look.light.power = 0.5;
        assert!(
            pyramid(&settings)
                .unwrap_err()
                .to_string()
                .contains("different settings")
        );
        assert_eq!(fs::read(parent)?, bytes);
        Ok(())
    })();
    fs::remove_dir_all(dir)?;
    result
}
