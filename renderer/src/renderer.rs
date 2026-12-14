mod coast;
pub mod depth;

use crate::gpu_cache::{GpuCache, create_1x1_tex, upload_rgba_with_mips};
use crate::rt_pipeline::{
    CompositeUniformsGpu, DenoiseUniformsGpu, GUARD_PX, PtUniformsGpu, RtPipelineBundle,
};
use crate::scene::{
    INVALID_ID, InstanceRecordBin, LandscapePatch, LandscapeVertex, MeshVertexBin,
    Scene,
};
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

pub const SUBTILE_DIM: u32 = 2048;

pub fn landscape_step(pixel_cm: f32) -> usize {
    if pixel_cm > 250.0 {
        4
    } else if pixel_cm > 120.0 {
        2
    } else {
        1
    }
}

// Split only between complete 8-pixel workgroups. Each strip writes into
// the same padded targets before denoising the entire image.
fn trace_strips(groups: u32, interactive: bool) -> impl Iterator<Item = (u32, u32)> {
    let rows = if interactive { 6 } else { groups.max(1) };
    (0..groups).step_by(rows as usize).map(move |start| (start, rows.min(groups - start)))
}

pub const SHADOW_DIM: u32 = 4096;
pub const AO_DIM: u32 = 2048;
pub const MSAA_SAMPLES: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub light_view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub sky_color: [f32; 4],
    pub ground_color: [f32; 4],
    pub landscape_bounds: [f32; 4],
    pub water_params: [f32; 4],
    pub ao_bounds: [f32; 4],   // x=ao_x0, y=ao_y0, z=inv_ao_w, w=inv_ao_h
    pub ao_z_params: [f32; 4], // x=z_max, y=z_range, z=px_cm, w=ao_enabled
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuInstance {
    pub row0: [f32; 4],
    pub row1: [f32; 4],
    pub row2: [f32; 4],
    pub flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LandscapeLayerGpu {
    pub tint_bright: [f32; 4],
    pub desat_rough_tile: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LandscapeUniforms {
    pub layers: [LandscapeLayerGpu; 9],
    pub cliff_tint_rough: [f32; 4],
    pub cliff_tile_wet: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct RenderSettings {
    pub look: crate::Appearance,
    pub tile_dim: u32,
    pub interactive: bool,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub exposure: f32,
    pub saturation: f32,
    pub style_mode: u32, // 0=realistic, 1=unlit, 2=topographic
    pub use_rt: bool,
    pub sun_samples: u32,
    pub gi_samples: u32,
    pub grass_density: f32,
    pub sun_half_angle_deg: f32,
    pub sun_color: [f32; 3],
    pub overcast_factor: f32,
    pub device_filter: Option<String>,
}

impl RenderSettings {
    fn sun_direction(&self) -> [f32; 3] {
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elevation_deg.to_radians();
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    }

    // Mirrors ToneParams in map.wgsl. Palette swatches are stored in sRGB.
    fn tone_uniforms(&self) -> [[f32; 4]; 5] {
        let grade = self.look.grade;
        let tint = self.look.light.sky_tint();
        let rgb = grade.palette.map(|c| c.map(|v| f32::from(v) / 255.));
        [
            [self.exposure, self.saturation, grade.contrast, grade.warmth],
            [tint[0], tint[1], tint[2], self.look.light.mist],
            [rgb[0][0], rgb[0][1], rgb[0][2], grade.blend],
            [rgb[1][0], rgb[1][1], rgb[1][2], f32::from(grade.steps)],
            [rgb[2][0], rgb[2][1], rgb[2][2], 0.],
        ]
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct GpuDeviceInfo {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub driver: String,
    pub is_discrete: bool,
    pub is_igpu: bool,
    pub has_hw_rt: bool,
    pub recommended: bool,
}

fn gpu_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL
}

fn adapter_id(info: &wgpu::AdapterInfo) -> String {
    format!("{:?}:{:04x}:{:04x}:{}", info.backend, info.vendor, info.device, info.name)
}

fn adapter_score(a: &wgpu::Adapter) -> i32 {
    let info = a.get_info();
    let feats = a.features();
    let has_rt = feats.contains(
        wgpu::Features::EXPERIMENTAL_RAY_QUERY
            | wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
    );
    let mut score = 0i32;
    if info.device_type == wgpu::DeviceType::DiscreteGpu {
        score += 1000;
    } else if info.device_type == wgpu::DeviceType::IntegratedGpu {
        score -= 500;
    } else {
        score -= 1000;
    }
    if has_rt {
        score += 300;
    }
    if info.backend == wgpu::Backend::Vulkan {
        score += 80;
    } else if info.backend == wgpu::Backend::Dx12 {
        score += 40;
    }
    score
}

pub fn probe_gpu_devices() -> Vec<GpuDeviceInfo> {
    let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    inst_desc.backends = gpu_backends();
    let instance = wgpu::Instance::new(inst_desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(gpu_backends()));

    let best_id = adapters
        .iter()
        .filter(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
        .max_by_key(|a| adapter_score(a))
        .map(|a| adapter_id(&a.get_info()));

    let mut out: Vec<GpuDeviceInfo> = adapters
        .iter()
        .map(|a| {
            let info = a.get_info();
            let id = adapter_id(&info);
            let is_discrete = info.device_type == wgpu::DeviceType::DiscreteGpu;
            let is_igpu = info.device_type == wgpu::DeviceType::IntegratedGpu;
            let has_hw_rt = a.features().contains(
                wgpu::Features::EXPERIMENTAL_RAY_QUERY
                    | wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
            );
            let recommended = best_id.as_deref() == Some(id.as_str());
            GpuDeviceInfo {
                id,
                name: info.name,
                backend: format!("{:?}", info.backend),
                driver: info.driver_info,
                is_discrete,
                is_igpu,
                has_hw_rt,
                recommended,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.recommended
            .cmp(&a.recommended)
            .then(b.is_discrete.cmp(&a.is_discrete))
            .then(b.has_hw_rt.cmp(&a.has_hw_rt))
            .then(a.name.cmp(&b.name))
    });
    out
}

pub struct MapRenderer {
    tile_dim: u32,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,

    // Shared group 0 (camera + shadow map + global heightmap + AO height buffer) and depth-pass-only group 0s
    cam_buf: wgpu::Buffer,
    ao_cam_buf: wgpu::Buffer,
    cam_bgl: wgpu::BindGroupLayout,
    cam_bg: wgpu::BindGroup,
    shadow_cam_bg: wgpu::BindGroup,
    ao_cam_bg: wgpu::BindGroup,

    // Pipelines
    shadow_mesh_opaque_pipe: wgpu::RenderPipeline,
    shadow_mesh_masked_pipe: wgpu::RenderPipeline,
    shadow_ls_pipe: wgpu::RenderPipeline,
    main_ls_pipe: wgpu::RenderPipeline,
    main_mesh_opaque_pipe: wgpu::RenderPipeline,
    main_mesh_masked_pipe: wgpu::RenderPipeline,
    water_pipe: wgpu::RenderPipeline,
    tonemap_pipe: wgpu::RenderPipeline,

    // Owned static GPU textures (kept alive for clean Vulkan teardown without leaks!)
    _owned_textures: Vec<wgpu::Texture>,

    // Landscape static GPU assets (9-layer 2D array + cliff + macro + detail)
    ls_bgl: wgpu::BindGroupLayout,
    ls_uni_buf: wgpu::Buffer,
    ls_albedo_arr_view: wgpu::TextureView,
    ls_normal_arr_view: wgpu::TextureView,
    ls_macro_view: wgpu::TextureView,
    ls_cliff_albedo_view: wgpu::TextureView,
    ls_cliff_normal_view: wgpu::TextureView,
    ls_detail_albedo_view: wgpu::TextureView,
    ls_detail_normal_view: wgpu::TextureView,
    ls_repeat_sampler: wgpu::Sampler,

    // Fixed render targets for SUBTILE_DIM x SUBTILE_DIM passes
    shadow_view: wgpu::TextureView,
    ao_depth_view: wgpu::TextureView,
    msaa_color_view: wgpu::TextureView,
    msaa_depth_view: wgpu::TextureView,
    opaque_resolve_tex: wgpu::Texture,
    opaque_resolve_view: wgpu::TextureView,
    water_input_tex: wgpu::Texture,
    water_input_bg: wgpu::BindGroup,
    water_depth_view: wgpu::TextureView,
    tonemap_out_tex: wgpu::Texture,
    tonemap_out_view: wgpu::TextureView,
    tonemap_buf: wgpu::Buffer,
    tonemap_bg: wgpu::BindGroup,
    readback_bufs: [wgpu::Buffer; 2],
    readback_bytes_per_row: u32,

    pub cache: GpuCache,
    pub rt: Option<RtPipelineBundle>,
}

pub struct RawBatchSpan {
    pub mesh_id: u32,
    pub override_offset: u32,
    pub override_count: u16,
    pub first_inst: u32,
    pub inst_count: u32,
}

pub struct RawBatchArena {
    pub instances: Vec<GpuInstance>,
    pub spans: Vec<RawBatchSpan>,
}

struct BatchArenaGpu {
    inst_buf: Option<wgpu::Buffer>,
    spans: Vec<RawBatchSpan>,
}

pub struct PreparedTileCpu {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub px0: f32,
    pub py0: f32,
    pub px1: f32,
    pub py1: f32,
    pub px_cm: f32,
    pub ls_zmin: f32,
    pub ls_zmax: f32,
    pub is_pure_ocean: bool,
    pub local_grass: Vec<InstanceRecordBin>,
    pub ls_patch: Option<LandscapePatch>,
    pub view_arena: RawBatchArena,
    pub water_arena: RawBatchArena,
}

pub struct InFlightTile {
    slot: usize,
    submission_idx: wgpu::SubmissionIndex,
    rx: std::sync::mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    temp_bufs: Vec<wgpu::Buffer>,
    temp_texs: Vec<wgpu::Texture>,
}

fn build_raw_batch_arena(
    scene: &Scene,
    inst_ids: &[u32],
    extra_insts: &[InstanceRecordBin],
) -> RawBatchArena {
    let insts = scene.instances();
    let mut groups: HashMap<(u32, u32, u16), Vec<GpuInstance>> = HashMap::new();
    for &idx in inst_ids {
        let rec: &InstanceRecordBin = &insts[idx as usize];
        groups
            .entry((rec.mesh_id, rec.override_offset, rec.override_count))
            .or_default()
            .push(GpuInstance {
                row0: rec.row0,
                row1: rec.row1,
                row2: rec.row2,
                flags: rec.flags as u32,
            });
    }
    for rec in extra_insts {
        groups
            .entry((rec.mesh_id, rec.override_offset, rec.override_count))
            .or_default()
            .push(GpuInstance {
                row0: rec.row0,
                row1: rec.row1,
                row2: rec.row2,
                flags: rec.flags as u32,
            });
    }

    let total_insts: usize = groups.values().map(|v| v.len()).sum();
    let mut instances = Vec::with_capacity(total_insts);
    let mut spans = Vec::with_capacity(groups.len());
    for ((mesh_id, override_offset, override_count), list) in groups {
        let first_inst = instances.len() as u32;
        let inst_count = list.len() as u32;
        instances.extend_from_slice(&list);
        spans.push(RawBatchSpan {
            mesh_id,
            override_offset,
            override_count,
            first_inst,
            inst_count,
        });
    }
    RawBatchArena { instances, spans }
}

/// Pure CPU tile preparation (spatial query + Rayon parallel UE5 grass + landscape patch + batch packing).
/// Runs completely off the GPU thread so the RX 9070 XT never waits on CPU work!
pub fn prepare_tile_cpu(
    scene: &Scene,
    settings: &RenderSettings,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    ls_step: usize,
) -> PreparedTileCpu {
    let px_cm = (x1 - x0) / settings.tile_dim as f32;
    let guard_cm = GUARD_PX as f32 * px_cm;
    let px0 = x0 - guard_cm;
    let py0 = y0 - guard_cm;
    let px1 = x1 + guard_cm;
    let py1 = y1 + guard_cm;

    let ls = &scene.manifest.landscape;
    let view_inst_ids =
        scene.query_instances(px0 - 500.0, py0 - 500.0, px1 + 500.0, py1 + 500.0, false);
    let water_inst_ids =
        scene.query_instances(x0 - 500.0, y0 - 500.0, x1 + 500.0, y1 + 500.0, true);
    let (ls_zmin, ls_zmax) = scene.landscape_z_range(px0, py0, px1, py1);

    // Open water can receive shadows from a pier or cliff outside the tile.
    let is_pure_ocean = view_inst_ids.is_empty()
        && ls_zmax < ls.ocean_height - 800.
        && (x1 - x0) < 100_000.
        && {
            let [a, b, c, d] = crate::rt_scene::shadow_bounds(x0, y0, x1, y1, settings.sun_direction(), false);
            scene.instance_density(a, b, c, d) == 0.
                && scene.landscape_z_range(a, b, c, d).1 < ls.ocean_height
        };

    if is_pure_ocean {
        let water_arena = build_raw_batch_arena(scene, &water_inst_ids, &[]);
        return PreparedTileCpu {
            x0,
            y0,
            x1,
            y1,
            px0,
            py0,
            px1,
            py1,
            px_cm,
            ls_zmin,
            ls_zmax,
            is_pure_ocean: true,
            local_grass: Vec::new(),
            ls_patch: None,
            view_arena: RawBatchArena {
                instances: Vec::new(),
                spans: Vec::new(),
            },
            water_arena,
        };
    }

    let is_wide_preview = (x1 - x0) > 100_000.0;
    let local_grass: Vec<InstanceRecordBin> = if let Some(ref gf) = scene.grass_field {
        let g_pad = if is_wide_preview { 0.0 } else { 300.0 };
        let max_g = if is_wide_preview { 220_000 } else { 0 };
        gf.generate_rect(
            scene,
            px0 - g_pad,
            py0 - g_pad,
            px1 + g_pad,
            py1 + g_pad,
            settings.grass_density,
            px_cm,
            max_g,
        )
    } else {
        Vec::new()
    };

    let ls_patch = scene.build_landscape_patch(px0, py0, px1, py1, ls_step);
    let view_arena = build_raw_batch_arena(scene, &view_inst_ids, &local_grass);
    let water_arena = build_raw_batch_arena(scene, &water_inst_ids, &[]);

    PreparedTileCpu {
        x0,
        y0,
        x1,
        y1,
        px0,
        py0,
        px1,
        py1,
        px_cm,
        ls_zmin,
        ls_zmax,
        is_pure_ocean: false,
        local_grass,
        ls_patch,
        view_arena,
        water_arena,
    }
}

impl MapRenderer {
    fn mesh_layouts() -> (wgpu::VertexBufferLayout<'static>, wgpu::VertexBufferLayout<'static>) {
        let mesh_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertexBin>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 24, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 40, shader_location: 3 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 48, shader_location: 4 },
            ],
        };
        let inst_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 5 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 6 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 7 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 48, shader_location: 8 },
            ],
        };
        (mesh_vbuf_layout, inst_vbuf_layout)
    }

    fn select_adapter(settings: &RenderSettings) -> Result<wgpu::Adapter> {
        let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        inst_desc.backends = gpu_backends();
        let instance = wgpu::Instance::new(inst_desc);

        // Strictly prefer discrete GPU with hardware ray tracing (Vulkan/DX12/Metal), never iGPU!
        let adapters: Vec<wgpu::Adapter> =
            pollster::block_on(instance.enumerate_adapters(gpu_backends()));
        let filter_norm = settings
            .device_filter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));

        let adapter = if let Some(filt) = filter_norm {
            let filt_low = filt.to_lowercase();
            adapters
                .into_iter()
                .filter(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
                .filter(|a| {
                    let info = a.get_info();
                    let id = adapter_id(&info).to_lowercase();
                    id == filt_low || info.name.to_lowercase().contains(&filt_low)
                })
                .max_by_key(|a| adapter_score(a))
                .with_context(|| {
                    format!("No discrete GPU matching '{filt}' found! Refusing to run on integrated GPU.")
                })?
        } else {
            adapters
                .into_iter()
                .filter(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
                .max_by_key(|a| adapter_score(a))
                .context("No discrete Vulkan/DX12/Metal GPU found! Refusing to run on integrated GPU.")?
        };

        Ok(adapter)
    }

    pub fn new(scene: &Scene, settings: &RenderSettings) -> Result<Self> {
        Self::with_adapter(scene, settings, Self::select_adapter(settings)?)
    }

    fn with_adapter(scene: &Scene, settings: &RenderSettings, adapter: wgpu::Adapter) -> Result<Self> {
        // Preview buffers are native resolution. Exports retain their full-size passes.
        let tile_dim = settings.tile_dim;
        let shadow_dim = SHADOW_DIM.min(tile_dim * 2);
        let ao_dim = AO_DIM.min(tile_dim);
        let h_dim = (tile_dim * 2).min(4096);
        let arr_dim = tile_dim.min(2048);
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?}, {})", info.name, info.backend, info.driver_info);
        println!("[GPU] Selected discrete adapter: {adapter_name}");

        let adapter_features = adapter.features();
        let has_hw_rt = adapter_features.contains(
            wgpu::Features::EXPERIMENTAL_RAY_QUERY
                | wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
        );
        println!(
            "[GPU] Hardware Ray Tracing (VK_KHR_ray_query + vertex_return): {}",
            if has_hw_rt { "ENABLED" } else { "unavailable" }
        );

        let mut limits = wgpu::Limits::default();
        let adapter_limits = adapter.limits();
        if has_hw_rt && settings.use_rt {
            limits = limits.using_minimum_supported_acceleration_structure_values();
            limits.max_tlas_instance_count = adapter_limits.max_tlas_instance_count.min(1 << 20);
            limits.max_blas_primitive_count = adapter_limits.max_blas_primitive_count.min(1 << 26);
            limits.max_blas_geometry_count = adapter_limits.max_blas_geometry_count.min(65536);
        }
        limits.max_texture_dimension_2d = adapter_limits.max_texture_dimension_2d.min(8192);
        limits.max_texture_array_layers = adapter_limits.max_texture_array_layers.min(1024);
        limits.max_buffer_size = adapter_limits.max_buffer_size.min(1024 * 1024 * 1024);
        limits.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(512 * 1024 * 1024);
        limits.max_sampled_textures_per_shader_stage = adapter_limits
            .max_sampled_textures_per_shader_stage
            .min(32);
        limits.max_storage_buffers_per_shader_stage = adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(12);

        let mut required_features = wgpu::Features::FLOAT32_FILTERABLE;
        if has_hw_rt && settings.use_rt {
            required_features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY
                | wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("isle_map_device"),
            required_features,
            required_limits: limits,
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .context("Failed to create wgpu Device with FLOAT32_FILTERABLE + RT on discrete GPU")?;

        // Generous RX 9070 XT VRAM cache budget: 1.5 GB meshes + 5.5 GB textures (fits entire Gateway scene with zero evictions!)
        let cache = GpuCache::new(
            &device,
            &queue,
            1536 * 1024 * 1024,
            5632 * 1024 * 1024,
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("map_shaders"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::MAP.into()),
        });

        // --- Render targets ---
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_map"),
            size: wgpu::Extent3d {
                width: shadow_dim,
                height: shadow_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let ao_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ao_depth_map"),
            size: wgpu::Extent3d {
                width: ao_dim,
                height: ao_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let ao_depth_view = ao_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let msaa_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa_color"),
            size: wgpu::Extent3d {
                width: tile_dim,
                height: tile_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let msaa_color_view = msaa_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let msaa_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa_depth"),
            size: wgpu::Extent3d {
                width: tile_dim,
                height: tile_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let msaa_depth_view = msaa_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let opaque_resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("opaque_resolve"),
            size: wgpu::Extent3d {
                width: tile_dim,
                height: tile_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let opaque_resolve_view =
            opaque_resolve_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let water_input_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water_input"),
            size: wgpu::Extent3d {
                width: tile_dim,
                height: tile_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let water_input_view = water_input_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let water_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water_depth"),
            size: wgpu::Extent3d {
                width: tile_dim,
                height: tile_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let water_depth_view = water_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let tonemap_out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tonemap_out"),
            size: wgpu::Extent3d {
                width: tile_dim,
                height: tile_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let tonemap_out_view = tonemap_out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bpr = tile_dim * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback_bytes_per_row = (unpadded_bpr + align - 1) / align * align;
        let make_rb = |lbl| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: (readback_bytes_per_row as u64) * (tile_dim as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        let readback_bufs = [make_rb("readback_buf_0"), make_rb("readback_buf_1")];

        // --- Global heightmap texture (4096x4096 R32Float -> 3m water depth & terrain cavity AO!) ---
        println!("[GPU] Uploading {h_dim}x{h_dim} global terrain depth & cavity AO lookup texture...");

        if tile_dim < SUBTILE_DIM { println!("@@LIGHT_STAGE@@ Building terrain"); }
        let h_floats = scene.build_global_height_tex(h_dim as usize);
        let global_h_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("global_height_r32f"),
            size: wgpu::Extent3d {
                width: h_dim,
                height: h_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &global_h_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&h_floats),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(h_dim * 4),
                rows_per_image: Some(h_dim),
            },
            wgpu::Extent3d {
                width: h_dim,
                height: h_dim,
                depth_or_array_layers: 1,
            },
        );
        let terrain = &scene.manifest.landscape;
        let coast_view = coast::upload(
            &device,
            &queue,
            &h_floats,
            h_dim as usize,
            terrain.ocean_height,
            [
                (terrain.grid_width - 1) as f32 * terrain.scale_x,
                (terrain.grid_height - 1) as f32 * terrain.scale_y,
            ],
        );
        drop(h_floats);
        let global_h_view = global_h_tex.create_view(&wgpu::TextureViewDescriptor::default());
        queue.submit(std::iter::empty());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_cmp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("clamp_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniforms"),
            size: std::mem::size_of::<CameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ao_cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ao_camera_uniforms"),
            size: std::mem::size_of::<CameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_bgl"),
            entries: &[
                bgl_uni(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let shadow_cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_cam_bgl"),
            entries: &[bgl_uni(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let shadow_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_cam_bg"),
            layout: &shadow_cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            }],
        });
        let ao_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ao_cam_bg"),
            layout: &shadow_cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ao_cam_buf.as_entire_binding(),
            }],
        });

        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_bg"),
            layout: &cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&global_h_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&ao_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&coast_view),
                },
            ],
        });
        let _ = nearest_clamp_sampler;

        // With `FLOAT32_FILTERABLE` enabled, both `global_height_tex` (R32Float world cm) and
        // `ls_w0/1/2` weightmaps share `clamp_sampler` with hardware bilinear filtering.

        // --- Landscape 9-layer textures (2048x2048 texture_2d_array with mips for maximum 8K ground sharpness!) ---
        println!("[GPU] Building 9-layer {arr_dim}x{arr_dim} biome albedo & normal texture arrays...");
        if tile_dim < SUBTILE_DIM { println!("@@LIGHT_STAGE@@ Loading ground textures"); }
        let ls = &scene.manifest.landscape;

        let mut owned_textures: Vec<wgpu::Texture> = vec![
            shadow_tex,
            ao_depth_tex,
            msaa_color_tex,
            msaa_depth_tex,
            water_depth_tex,
            global_h_tex,
        ];
        let (ls_albedo_arr_tex, ls_albedo_arr_view, ls_normal_arr_tex, ls_normal_arr_view) =
            build_landscape_arrays(&device, &queue, scene, arr_dim)?;
        owned_textures.push(ls_albedo_arr_tex);
        owned_textures.push(ls_normal_arr_tex);

        let mut load_ls_tex = |tex_id: u32, srgb: bool, def: [u8; 4]| -> wgpu::TextureView {
            if tex_id != INVALID_ID {
                if let Ok(t) = scene.load_texture_data(tex_id) {
                    let (tex, view, _) =
                        upload_rgba_with_mips(&device, &queue, t.width, t.height, &t.rgba, srgb, false);
                    queue.submit(std::iter::empty());
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                    owned_textures.push(tex);
                    return view;
                }
            }
            create_1x1_tex(&device, &queue, def, srgb)
        };

        let ls_macro_view = load_ls_tex(ls.macro_variation_tex, false, [128, 128, 128, 255]);
        let ls_cliff_albedo_view = load_ls_tex(ls.cliff_albedo_tex, true, [110, 108, 105, 255]);
        let ls_cliff_normal_view = load_ls_tex(ls.cliff_normal_tex, false, [128, 128, 255, 255]);
        let ls_detail_albedo_view = load_ls_tex(ls.detail_albedo_tex, true, [45, 46, 37, 255]);
        let ls_detail_normal_view = load_ls_tex(ls.detail_normal_tex, false, [128, 128, 255, 255]);

        let mut layer_unis = [LandscapeLayerGpu {
            tint_bright: [1.0, 1.0, 1.0, 1.0],
            desat_rough_tile: [0.0, 0.85, 1.0 / 600.0, 0.0],
        }; 9];
        for l in &ls.layers {
            if l.index < 9 {
                layer_unis[l.index] = LandscapeLayerGpu {
                    tint_bright: [l.tint_color[0], l.tint_color[1], l.tint_color[2], l.brightness],
                    desat_rough_tile: [
                        l.desaturation,
                        l.roughness,
                        1.0 / l.tiling_cm.max(10.0),
                        0.0,
                    ],
                };
            }
        }
        let ls_uni = LandscapeUniforms {
            layers: layer_unis,
            cliff_tint_rough: [
                ls.cliff_tint[0],
                ls.cliff_tint[1],
                ls.cliff_tint[2],
                ls.cliff_roughness,
            ],
            cliff_tile_wet: [
                1.0 / ls.cliff_tiling_cm.max(10.0),
                ls.ocean_height,
                ls.ocean_wetness_blend,
                0.0,
            ],
        };
        let ls_uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ls_uni_buf"),
            contents: bytemuck::bytes_of(&ls_uni),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let ls_repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ls_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let ls_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("landscape_bgl"),
            entries: &[
                bgl_uni(0, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d(1),
                bgl_tex2d(2),
                bgl_tex2d(3),
                bgl_tex2d(4),
                bgl_tex2d(5),
                bgl_tex2d(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                bgl_tex2d(10),
                bgl_tex2d(11),
            ],
        });

        let water_scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water_scene_bgl"),
            entries: &[
                bgl_tex2d(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let water_input_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water_input_bg"),
            layout: &water_scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&water_input_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&clamp_sampler),
                },
            ],
        });

        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap_bgl"),
            entries: &[
                bgl_tex2d(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                bgl_uni(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let tone_init = settings.tone_uniforms();
        let tonemap_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tonemap_uni"),
            contents: bytemuck::cast_slice(&tone_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap_bg"),
            layout: &tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&opaque_resolve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tonemap_buf.as_entire_binding(),
                },
            ],
        });

        // --- Vertex layouts ---
        let (mesh_vbuf_layout, inst_vbuf_layout) = Self::mesh_layouts();
        let ls_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LandscapeVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
            ],
        };

        // --- Pipeline layouts ---
        let shadow_mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_mesh_pl"),
            bind_group_layouts: &[Some(&shadow_cam_bgl), Some(&cache.mat_bind_group_layout)],
            immediate_size: 0,
        });
        let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_pl"),
            bind_group_layouts: &[Some(&cam_bgl), Some(&cache.mat_bind_group_layout)],
            immediate_size: 0,
        });
        let ls_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ls_shadow_pl"),
            bind_group_layouts: &[Some(&shadow_cam_bgl)],
            immediate_size: 0,
        });
        let ls_main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ls_main_pl"),
            bind_group_layouts: &[Some(&cam_bgl), Some(&ls_bgl)],
            immediate_size: 0,
        });
        let water_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water_pl"),
            bind_group_layouts: &[
                Some(&cam_bgl),
                Some(&cache.mat_bind_group_layout),
                Some(&water_scene_bgl),
            ],
            immediate_size: 0,
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap_pl"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });

        let shadow_depth_state = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.8,
                clamp: 0.0,
            },
        };

        let shadow_mesh_opaque_pipe =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow_mesh_opaque"),
                layout: Some(&shadow_mesh_pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow_mesh"),
                    buffers: &[Some(mesh_vbuf_layout.clone()), Some(inst_vbuf_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(shadow_depth_state.clone()),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        let shadow_mesh_masked_pipe =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow_mesh_masked"),
                layout: Some(&shadow_mesh_pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow_mesh"),
                    buffers: &[Some(mesh_vbuf_layout.clone()), Some(inst_vbuf_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_shadow_mesh_masked"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(shadow_depth_state.clone()),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        let shadow_ls_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow_landscape"),
            layout: Some(&ls_shadow_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow_landscape"),
                buffers: &[Some(ls_vbuf_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(shadow_depth_state),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let main_depth = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let hdr_target = [Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let msaa_state = wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let main_ls_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("main_landscape"),
            layout: Some(&ls_main_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_landscape"),
                buffers: &[Some(ls_vbuf_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_landscape"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(main_depth.clone()),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let main_mesh_opaque_pipe =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("main_mesh_opaque"),
                layout: Some(&mesh_pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_mesh"),
                    buffers: &[Some(mesh_vbuf_layout.clone()), Some(inst_vbuf_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_mesh"),
                    targets: &hdr_target,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(main_depth.clone()),
                multisample: msaa_state,
                multiview_mask: None,
                cache: None,
            });

        let main_mesh_masked_pipe =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("main_mesh_masked"),
                layout: Some(&mesh_pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_mesh"),
                    buffers: &[Some(mesh_vbuf_layout.clone()), Some(inst_vbuf_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_mesh"),
                    targets: &hdr_target,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(main_depth.clone()),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            });

        let water_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water_pipe"),
            layout: Some(&water_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(mesh_vbuf_layout), Some(inst_vbuf_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_water"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(main_depth),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let tonemap_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tonemap_pipe"),
            layout: Some(&tonemap_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_tonemap"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_tonemap"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Build Hardware Ray-Traced Path-Tracing pipeline if supported and enabled!
        let rt = if has_hw_rt && settings.use_rt {
            if tile_dim < SUBTILE_DIM { println!("@@LIGHT_STAGE@@ Preparing ray tracing"); }
            Some(RtPipelineBundle::new(
                tile_dim,
                &device,
                &queue,
                scene,
                &shader,
                &cam_bgl,
                &cache.mat_bind_group_layout,
                &ls_bgl,
                &water_scene_bgl,
                &shadow_view,
                &shadow_sampler,
                &global_h_view,
                &coast_view,
                &clamp_sampler,
                &ao_depth_view,
                &mesh_pl,
                &ls_main_pl,
            )?)
        } else {
            None
        };

        let mut this = Self {
            tile_dim,
            device,
            queue,
            adapter_name,
            cam_buf,
            ao_cam_buf,
            cam_bgl,
            cam_bg,
            shadow_cam_bg,
            ao_cam_bg,
            shadow_mesh_opaque_pipe,
            shadow_mesh_masked_pipe,
            shadow_ls_pipe,
            main_ls_pipe,
            main_mesh_opaque_pipe,
            main_mesh_masked_pipe,
            water_pipe,
            tonemap_pipe,
            _owned_textures: owned_textures,
            ls_bgl,
            ls_uni_buf,
            ls_albedo_arr_view,
            ls_normal_arr_view,
            ls_macro_view,
            ls_cliff_albedo_view,
            ls_cliff_normal_view,
            ls_detail_albedo_view,
            ls_detail_normal_view,
            ls_repeat_sampler,
            shadow_view,
            ao_depth_view,
            msaa_color_view,
            msaa_depth_view,
            opaque_resolve_tex,
            opaque_resolve_view,
            water_input_tex,
            water_input_bg,
            water_depth_view,
            tonemap_out_tex,
            tonemap_out_view,
            tonemap_buf,
            tonemap_bg,
            readback_bufs,
            readback_bytes_per_row,
            cache,
            rt,
        };

        // One-time bake of 4096x4096 global landscape albedo texture for O(1) GI terrain bounce!
        if this.rt.is_some() {
            this.bake_global_landscape_albedo(scene)?;
        }

        Ok(this)
    }

    fn bake_global_landscape_albedo(&mut self, scene: &Scene) -> Result<()> {
        let ls = &scene.manifest.landscape;
        let ls_w = (ls.grid_width - 1) as f32 * ls.scale_x;
        let ls_h = (ls.grid_height - 1) as f32 * ls.scale_y;
        let x0 = ls.origin_x;
        let y0 = ls.origin_y;
        let x1 = x0 + ls_w;
        let y1 = y0 + ls_h;
        let z_min = scene.manifest.world_min[2] - 10_000.0;
        let z_max = scene.manifest.world_max[2] + 10_000.0;

        let Some(patch) = scene.build_landscape_patch(x0, y0, x1, y1, (8192 / self.tile_dim) as usize) else {
            return Ok(());
        };
        let lg = self.upload_landscape_patch(&patch);

        let cam_uni = CameraUniforms {
            view_proj: ortho_topdown(x0, x1, y0, y1, z_min, z_max),
            light_view_proj: ortho_topdown(x0, x1, y0, y1, z_min, z_max),
            sun_dir: [0.0, 0.0, 1.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 1.0],
            sky_color: [1.0, 1.0, 1.0, 1.0],
            ground_color: [1.0, 1.0, 1.0, 1.0],
            landscape_bounds: [x0, y0, 1.0 / ls_w.max(1.0), 1.0 / ls_h.max(1.0)],
            water_params: [ls.ocean_height, ls.ocean_wetness_blend, 0.0, ls_w],
            ao_bounds: [0.0; 4],
            ao_z_params: [0.0; 4],
        };
        self.queue
            .write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_uni));

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bake_global_ls_albedo_enc"),
            });
        {
            let rt = self.rt.as_ref().unwrap();
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bake_global_ls_albedo_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &rt.rt_scene.global_ls_albedo_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.08,
                            g: 0.09,
                            b: 0.04,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&rt.ls_bake_pipe);
            pass.set_bind_group(0, &self.cam_bg, &[]);
            pass.set_bind_group(1, &lg.bg, &[]);
            pass.set_vertex_buffer(0, lg.vb.slice(..));
            pass.set_index_buffer(lg.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..lg.index_count, 0, 0..1);
        }
        self.queue.submit([enc.finish()]);
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        lg.vb.destroy();
        lg.ib.destroy();
        lg._t0.destroy();
        lg._t1.destroy();
        lg._t2.destroy();
        println!("[RT] Baked global landscape albedo map for O(1) GI bounce.");
        Ok(())
    }

    /// Renders an arbitrary world-space rectangle [x0..x1] x [y0..y1] into an RGB8 image of `out_dim x out_dim`.
    /// `out_dim` must be a multiple of `SUBTILE_DIM` (or smaller; for `out_dim == 2048` it's 1x1 subtile,
    /// for `out_dim == 8192` it's 4x4 seamless 2048x2048 subtiles, each with its own 4096x4096 shadow map!).
    pub fn render_tile_rgb8(
        &mut self,
        scene: &Scene,
        settings: &RenderSettings,
        world_x0: f32,
        world_y0: f32,
        world_x1: f32,
        world_y1: f32,
        out_dim: u32,
        image_progress: bool,
    ) -> Result<Vec<u8>> {
        // Support crisp supersampled 512 / 1024 tiles by rendering one 2048 subtile and box-downsampling.
        if out_dim > 0 && out_dim < self.tile_dim && self.tile_dim % out_dim == 0 {
            let full_rgb = self.render_tile_rgb8(
                scene,
                settings,
                world_x0,
                world_y0,
                world_x1,
                world_y1,
                self.tile_dim,
                image_progress,
            )?;
            return Ok(downsample_rgb8_square(
                &full_rgb,
                self.tile_dim as usize,
                out_dim as usize,
            ));
        }
        if out_dim == 0 || out_dim % self.tile_dim != 0 {
            bail!(
                "out_dim ({out_dim}) must be 512, 1024, or a positive multiple of {}", self.tile_dim
            );
        }

        let sub_grid = out_dim / self.tile_dim;
        let sub_world_w = (world_x1 - world_x0) / sub_grid as f32;
        let sub_world_h = (world_y1 - world_y0) / sub_grid as f32;
        let mut tile_rgb = vec![0u8; (out_dim as usize) * (out_dim as usize) * 3];

        // Determine terrain vertex step & GPU texture upload resolution based on pixel footprint:
        // - Whole-map previews (cm_per_px > 100): 256px albedo / 128px normal+ORM -> fits ENTIRE island in ~240 MB VRAM!
        // - 8K production tiles (13.5 cm/px): FULL 1024px albedo+alpha / 512px normal+ORM -> razor-sharp 8K quality within 2 GB cache!
        let cm_per_px = (world_x1 - world_x0) / out_dim as f32;
        if cm_per_px > 100.0 {
            self.cache.set_texture_caps(256, 128);
        } else {
            self.cache.set_texture_caps(1024, 512);
        }
        let ls_step = landscape_step(cm_per_px);

        for sy in 0..sub_grid {
            let sy0 = world_y0 + sy as f32 * sub_world_h;
            let sy1 = sy0 + sub_world_h;
            for sx in 0..sub_grid {
                let sx0 = world_x0 + sx as f32 * sub_world_w;
                let sx1 = sx0 + sub_world_w;
                crate::emit_stage(
                    image_progress, 2, "Rendering image", sy * sub_grid + sx, sub_grid * sub_grid,
                );
                self.cache.begin_tile(&self.device);

                let sub_rgba = self.render_subtile(scene, settings, sx0, sy0, sx1, sy1, ls_step)?;

                // Blit self.tile_dim x self.tile_dim RGBA8 -> out_dim x out_dim RGB8
                let dst_x0 = (sx * self.tile_dim) as usize;
                let dst_y0 = (sy * self.tile_dim) as usize;
                let out_w = out_dim as usize;
                let sub_w = self.tile_dim as usize;
                for row in 0..sub_w {
                    let src_row = &sub_rgba[row * sub_w * 4..(row + 1) * sub_w * 4];
                    let dst_off = ((dst_y0 + row) * out_w + dst_x0) * 3;
                    let dst_row = &mut tile_rgb[dst_off..dst_off + sub_w * 3];
                    for px in 0..sub_w {
                        dst_row[px * 3] = src_row[px * 4];
                        dst_row[px * 3 + 1] = src_row[px * 4 + 1];
                        dst_row[px * 3 + 2] = src_row[px * 4 + 2];
                    }
                }
            }
        }

        Ok(tile_rgb)
    }

    fn render_subtile(
        &mut self,
        scene: &Scene,
        settings: &RenderSettings,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        ls_step: usize,
    ) -> Result<Vec<u8>> {
        if self.rt.is_some() && settings.style_mode == 0 {
            return self.render_subtile_rt(scene, settings, x0, y0, x1, y1, ls_step);
        }
        let sun_dir = settings.sun_direction();

        let z_min = scene.manifest.world_min[2] - 10_000.0;
        let z_max = (scene.manifest.world_max[2] + 45_000.0).max(scene.manifest.landscape.ocean_height + 85_000.0);

        // Padded world-space AO guard band (26m on 8K tiles, 350m on 4K overview -> 100% tile-seamless GTAO!)
        let ao_pad = ((x1 - x0) * 0.08).clamp(2600.0, 35_000.0);
        let ao_x0 = x0 - ao_pad;
        let ao_x1 = x1 + ao_pad;
        let ao_y0 = y0 - ao_pad;
        let ao_y1 = y1 + ao_pad;

        // Shadow & AO caster XY margin extends in the sun direction AND across the full AO guard band!
        let max_rel_h = (z_max - z_min).min(60_000.0);
        let shadow_reach = (max_rel_h / sun_dir[2].max(0.25)).min(65_000.0);
        let pad_x0 = (x0 - (if sun_dir[0] < 0.0 { -sun_dir[0] * shadow_reach } else { 4000.0 }) - 2000.0)
            .min(ao_x0 - 500.0);
        let pad_x1 = (x1 + (if sun_dir[0] > 0.0 { sun_dir[0] * shadow_reach } else { 4000.0 }) + 2000.0)
            .max(ao_x1 + 500.0);
        let pad_y0 = (y0 - (if sun_dir[1] < 0.0 { -sun_dir[1] * shadow_reach } else { 4000.0 }) - 2000.0)
            .min(ao_y0 - 500.0);
        let pad_y1 = (y1 + (if sun_dir[1] > 0.0 { sun_dir[1] * shadow_reach } else { 4000.0 }) + 2000.0)
            .max(ao_y1 + 500.0);

        let view_proj = ortho_topdown(x0, x1, y0, y1, z_min, z_max);
        let ao_view_proj = ortho_topdown(ao_x0, ao_x1, ao_y0, ao_y1, z_min, z_max);
        let light_view_proj = ortho_sun_matrix(
            x0 - 2500.0,
            x1 + 2500.0,
            y0 - 2500.0,
            y1 + 2500.0,
            z_min,
            z_max,
            sun_dir,
        );

        let ls = &scene.manifest.landscape;
        let ls_world_w = (ls.grid_width - 1) as f32 * ls.scale_x;
        let ls_world_h = (ls.grid_height - 1) as f32 * ls.scale_y;
        let sub_px_cm = (x1 - x0) / self.tile_dim as f32;

        let cam_uni = CameraUniforms {
            view_proj,
            light_view_proj,
            sun_dir: [sun_dir[0], sun_dir[1], sun_dir[2], 0.0005],
            sun_color: [settings.sun_color[0], settings.sun_color[1], settings.sun_color[2], 1.0],
            sky_color: [0.34, 0.48, 0.72, 0.26 + 0.34 * settings.overcast_factor],
            ground_color: [0.16, 0.14, 0.08, settings.sun_half_angle_deg.to_radians()],
            landscape_bounds: [
                ls.origin_x,
                ls.origin_y,
                1.0 / ls_world_w.max(1.0),
                1.0 / ls_world_h.max(1.0),
            ],
            water_params: [
                ls.ocean_height,
                ls.ocean_wetness_blend,
                settings.style_mode as f32,
                x1 - x0,
            ],
            ao_bounds: [
                ao_x0,
                ao_y0,
                1.0 / (ao_x1 - ao_x0).max(1.0),
                1.0 / (ao_y1 - ao_y0).max(1.0),
            ],
            ao_z_params: [
                z_max,
                (z_max - z_min).max(1.0),
                sub_px_cm,
                if settings.style_mode != 1 { 1.0 } else { 0.0 },
            ],
        };
        self.queue
            .write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_uni));

        let mut ao_cam_uni = cam_uni;
        ao_cam_uni.light_view_proj = ao_view_proj;
        self.queue
            .write_buffer(&self.ao_cam_buf, 0, bytemuck::bytes_of(&ao_cam_uni));

        let tone_uni = settings.tone_uniforms();
        self.queue
            .write_buffer(&self.tonemap_buf, 0, bytemuck::cast_slice(&tone_uni));

        // 1. Build landscape patch covering shadow + view area
        let ls_patch = scene.build_landscape_patch(pad_x0, pad_y0, pad_x1, pad_y1, ls_step);
        let ls_gpu = ls_patch.as_ref().map(|p| self.upload_landscape_patch(p));

        // 2. Query & batch opaque/foliage instances for shadow area and main view area
        let shadow_inst_ids = scene.query_instances(pad_x0, pad_y0, pad_x1, pad_y1, false);
        let view_inst_ids = scene.query_instances(x0 - 500.0, y0 - 500.0, x1 + 500.0, y1 + 500.0, false);
        let water_inst_ids = scene.query_instances(x0 - 500.0, y0 - 500.0, x1 + 500.0, y1 + 500.0, true);

        let shadow_batches = self.prepare_draw_batches(scene, &shadow_inst_ids, true);
        let view_batches = self.prepare_draw_batches(scene, &view_inst_ids, false);
        let water_batches = self.prepare_draw_batches(scene, &water_inst_ids, false);

        // Preload all needed meshes & materials into GPU cache before opening render passes!
        for b in shadow_batches
            .iter()
            .chain(view_batches.iter())
            .chain(water_batches.iter())
        {
            if let Some(m) = self.cache.get_or_load_mesh(&self.device, scene, b.mesh_id) {
                let default_mats = m.default_materials.clone();
                let sections = m.sections.clone();
                for s in &sections {
                    let mid = scene.resolve_material_for_slot(
                        &default_mats,
                        b.override_offset,
                        b.override_count,
                        s.material_slot as usize,
                    );
                    let _ = self
                        .cache
                        .get_or_load_material(&self.device, &self.queue, scene, mid);
                }
            }
        }

        // Flush any remaining PendingWrites staging buffers cleanly before opening render passes
        self.cache.flush_uploads(&self.device, &self.queue);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subtile_encoder"),
            });

        // === PASS 1: 4096x4096 Sun Shadow Map ===
        if settings.style_mode != 1 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            if let Some(lg) = &ls_gpu {
                pass.set_pipeline(&self.shadow_ls_pipe);
                pass.set_bind_group(0, &self.shadow_cam_bg, &[]);
                pass.set_vertex_buffer(0, lg.vb.slice(..));
                pass.set_index_buffer(lg.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..lg.index_count, 0, 0..1);
            }

            // Opaque shadow casters
            pass.set_pipeline(&self.shadow_mesh_opaque_pipe);
            pass.set_bind_group(0, &self.shadow_cam_bg, &[]);
            for b in &shadow_batches {
                self.draw_batch_shadow(&mut pass, scene, b, false);
            }
            // Masked foliage shadow casters
            pass.set_pipeline(&self.shadow_mesh_masked_pipe);
            pass.set_bind_group(0, &self.shadow_cam_bg, &[]);
            for b in &shadow_batches {
                self.draw_batch_shadow(&mut pass, scene, b, true);
            }
        }

        // === PASS 1B: 2048x2048 Padded Top-Down World Heightfield for Seamless Multi-Scale GTAO ===
        if settings.style_mode != 1 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ao_depth_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.ao_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            if let Some(lg) = &ls_gpu {
                pass.set_pipeline(&self.shadow_ls_pipe);
                pass.set_bind_group(0, &self.ao_cam_bg, &[]);
                pass.set_vertex_buffer(0, lg.vb.slice(..));
                pass.set_index_buffer(lg.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..lg.index_count, 0, 0..1);
            }

            pass.set_pipeline(&self.shadow_mesh_opaque_pipe);
            pass.set_bind_group(0, &self.ao_cam_bg, &[]);
            for b in &shadow_batches {
                self.draw_batch_shadow(&mut pass, scene, b, false);
            }
            pass.set_pipeline(&self.shadow_mesh_masked_pipe);
            pass.set_bind_group(0, &self.ao_cam_bg, &[]);
            for b in &shadow_batches {
                self.draw_batch_shadow(&mut pass, scene, b, true);
            }
        }

        // === PASS 2: 4x MSAA HDR Opaque + Foliage Pass -> Store MSAA color+depth & resolve to opaque_resolve_tex ===
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_opaque_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa_color_view,
                    depth_slice: None,
                    resolve_target: Some(&self.opaque_resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.003,
                            g: 0.016,
                            b: 0.044,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.msaa_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            if let Some(lg) = &ls_gpu {
                pass.set_pipeline(&self.main_ls_pipe);
                pass.set_bind_group(0, &self.cam_bg, &[]);
                pass.set_bind_group(1, &lg.bg, &[]);
                pass.set_vertex_buffer(0, lg.vb.slice(..));
                pass.set_index_buffer(lg.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..lg.index_count, 0, 0..1);
            }

            pass.set_pipeline(&self.main_mesh_opaque_pipe);
            pass.set_bind_group(0, &self.cam_bg, &[]);
            for b in &view_batches {
                self.draw_batch_main(&mut pass, scene, b, false);
            }

            pass.set_pipeline(&self.main_mesh_masked_pipe);
            pass.set_bind_group(0, &self.cam_bg, &[]);
            for b in &view_batches {
                self.draw_batch_main(&mut pass, scene, b, true);
            }
        }

        // === PASS 3: 4x MSAA Water, Rivers, Lakes, Swamps, Waterfalls & Semi-Transparent Architectural Glass ===
        // Copies resolved opaque seabed + Dome interior -> water_input_tex, then draws water & translucent glass
        // with LoadOp::Load on MSAA color+depth so piers/bridges/rocks/trees/Dome ribs occlude cleanly!
        if !water_batches.is_empty() || !view_batches.is_empty() {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.opaque_resolve_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.water_input_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.tile_dim,
                    height: self.tile_dim,
                    depth_or_array_layers: 1,
                },
            );

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water_and_glass_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa_color_view,
                    depth_slice: None,
                    resolve_target: Some(&self.opaque_resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.msaa_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_pipeline(&self.water_pipe);
            pass.set_bind_group(0, &self.cam_bg, &[]);
            pass.set_bind_group(2, &self.water_input_bg, &[]);
            // 1. Ocean/Lake/Swamp/River/Mud
            for b in &water_batches {
                self.draw_batch_water(&mut pass, scene, b, false);
            }
            // 2. BeachFoam & Whitewater Waterfalls
            for b in &water_batches {
                self.draw_batch_water(&mut pass, scene, b, true);
            }
            // 3. Semi-transparent architectural glass (Dome skylight panels & oculus over rendered interior jungle!)
            for b in &view_batches {
                self.draw_batch_glass(&mut pass, scene, b);
            }
        }

        // === PASS 4: ACES Filmic Tonemapping -> RGBA8 ===
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.tonemap_out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.tonemap_pipe);
            pass.set_bind_group(0, &self.tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.tonemap_out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_bufs[0],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.readback_bytes_per_row),
                    rows_per_image: Some(self.tile_dim),
                },
            },
            wgpu::Extent3d {
                width: self.tile_dim,
                height: self.tile_dim,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        // Map and copy out tightly packed RGBA8 pixels
        let slice = self.readback_bufs[0].slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;

        let mapped = slice.get_mapped_range()?;
        let mut rgba = vec![0u8; (self.tile_dim as usize) * (self.tile_dim as usize) * 4];
        let row_bytes = (self.tile_dim * 4) as usize;
        let stride = self.readback_bytes_per_row as usize;
        for y in 0..self.tile_dim as usize {
            rgba[y * row_bytes..(y + 1) * row_bytes]
                .copy_from_slice(&mapped[y * stride..y * stride + row_bytes]);
        }
        drop(mapped);
        self.readback_bufs[0].unmap();

        // Explicitly destroy temporary per-subtile GPU buffers & weightmaps so Vulkan reclaims VRAM immediately
        if let Some(lg) = ls_gpu {
            lg.vb.destroy();
            lg.ib.destroy();
            lg._t0.destroy();
            lg._t1.destroy();
            lg._t2.destroy();
        }
        for b in shadow_batches
            .into_iter()
            .chain(view_batches.into_iter())
            .chain(water_batches.into_iter())
        {
            b.inst_buf.destroy();
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        Ok(rgba)
    }

    fn prepare_draw_batches(
        &self,
        scene: &Scene,
        inst_ids: &[u32],
        shadow_only: bool,
    ) -> Vec<DrawBatch> {
        self.prepare_draw_batches_with_extra(scene, inst_ids, &[], shadow_only)
    }

    fn prepare_draw_batches_with_extra(
        &self,
        scene: &Scene,
        inst_ids: &[u32],
        extra_insts: &[InstanceRecordBin],
        shadow_only: bool,
    ) -> Vec<DrawBatch> {
        let insts = scene.instances();
        let mut groups: HashMap<(u32, u32, u16), Vec<GpuInstance>> = HashMap::new();
        for &idx in inst_ids {
            let rec: &InstanceRecordBin = &insts[idx as usize];
            if shadow_only && !scene.instance_casts_rt_shadow(rec) {
                continue;
            }
            groups
                .entry((rec.mesh_id, rec.override_offset, rec.override_count))
                .or_default()
                .push(GpuInstance {
                    row0: rec.row0,
                    row1: rec.row1,
                    row2: rec.row2,
                    flags: rec.flags as u32,
                });
        }
        for rec in extra_insts {
            if shadow_only && !scene.instance_casts_rt_shadow(rec) {
                continue;
            }
            groups
                .entry((rec.mesh_id, rec.override_offset, rec.override_count))
                .or_default()
                .push(GpuInstance {
                    row0: rec.row0,
                    row1: rec.row1,
                    row2: rec.row2,
                    flags: rec.flags as u32,
                });
        }

        let mut out = Vec::with_capacity(groups.len());
        for ((mesh_id, override_offset, override_count), list) in groups {
            let count = list.len() as u32;
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("inst_buf"),
                    contents: bytemuck::cast_slice(&list),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            out.push(DrawBatch {
                mesh_id,
                override_offset,
                override_count,
                inst_buf: buf,
                inst_count: count,
            });
        }
        out
    }

    fn upload_raw_batch_arena(&self, raw: RawBatchArena) -> BatchArenaGpu {
        let inst_buf = if raw.instances.is_empty() {
            None
        } else {
            Some(
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("inst_arena"),
                        contents: bytemuck::cast_slice(&raw.instances),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        };
        BatchArenaGpu {
            inst_buf,
            spans: raw.spans,
        }
    }

    pub fn needs_block_flush(&self, scene: &Scene, settings: &RenderSettings, prep: &PreparedTileCpu) -> bool {
        if prep.is_pure_ocean {
            return false;
        }
        let Some(rt) = self.rt.as_ref() else {
            return false;
        };
        rt.rt_scene
            .will_rebuild_block(scene, prep.x0, prep.y0, prep.x1, prep.y1, settings.sun_direction())
    }

    fn yield_gpu(&self, encoder: wgpu::CommandEncoder, last_pause: &mut std::time::Instant) -> Result<wgpu::CommandEncoder> {
        self.queue.submit([encoder.finish()]);
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        // Always drain each strip, but avoid charging a fixed sleep for every
        // fast sky/water strip. Heavy strips still get the full desktop break.
        if last_pause.elapsed() >= std::time::Duration::from_millis(7) {
            std::thread::sleep(std::time::Duration::from_millis(2));
            *last_pause = std::time::Instant::now();
        }
        Ok(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rt_interactive_batch"),
        }))
    }

    /// Interactive jobs pace the compute work within each tile.
    pub fn submit_prepared_tile_rt(
        &mut self,
        scene: &Scene,
        settings: &RenderSettings,
        prep: PreparedTileCpu,
        slot: usize,
    ) -> Result<InFlightTile> {
        let gbuf_dim = self.tile_dim + 2 * GUARD_PX;
        self.cache.begin_tile(&self.device);

        let sun_dir = settings.sun_direction();
        // Calibrated sun radiance (default Reference midday [9.60, 8.95, 7.65] or preset-tuned)
        let sun_color = [
            settings.sun_color[0],
            settings.sun_color[1],
            settings.sun_color[2],
            1.0f32,
        ];

        let ls = &scene.manifest.landscape;
        let ls_world_w = (ls.grid_width - 1) as f32 * ls.scale_x;
        let ls_world_h = (ls.grid_height - 1) as f32 * ls.scale_y;
        let landscape_bounds = [
            ls.origin_x,
            ls.origin_y,
            1.0 / ls_world_w.max(1.0),
            1.0 / ls_world_h.max(1.0),
        ];

        let z_min = (prep.ls_zmin - 25_000.0).min(ls.ocean_height - 15_000.0);
        // Ensure orthographic near plane clears tall structures (e.g. 360m-tall Geodesic Dome roof at Z=73,051 cm
        // over valleys & offshore sea stacks up to Z=65,000 cm over seabed) with zero clipping on any tile!
        let z_max = (prep.ls_zmax + 55_000.0)
            .max(scene.manifest.world_max[2] + 35_000.0)
            .max(ls.ocean_height + 85_000.0);

        let view_proj = ortho_topdown(prep.x0, prep.x1, prep.y0, prep.y1, z_min, z_max);
        let gbuf_view_proj = ortho_topdown(prep.px0, prep.px1, prep.py0, prep.py1, z_min, z_max);

        let base_cam_uni = CameraUniforms {
            view_proj,
            light_view_proj: view_proj,
            sun_dir: [sun_dir[0], sun_dir[1], sun_dir[2], settings.sun_samples as f32],
            sun_color,
            sky_color: [0.34, 0.48, 0.72, settings.overcast_factor],
            ground_color: [0.16, 0.14, 0.08, settings.sun_half_angle_deg.to_radians()],
            landscape_bounds,
            water_params: [
                ls.ocean_height,
                ls.ocean_wetness_blend,
                settings.style_mode as f32,
                prep.x1 - prep.x0,
            ],
            ao_bounds: [0.0; 4],
            ao_z_params: [
                z_max,
                (z_max - z_min).max(1.0),
                prep.px_cm,
                if prep.is_pure_ocean { 1.0 } else { 0.0 },
            ],
        };
        self.queue
            .write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&base_cam_uni));

        let tone_uni = settings.tone_uniforms();
        self.queue
            .write_buffer(&self.tonemap_buf, 0, bytemuck::cast_slice(&tone_uni));

        let mut temp_bufs: Vec<wgpu::Buffer> = Vec::with_capacity(4);
        let mut temp_texs: Vec<wgpu::Texture> = Vec::with_capacity(3);

        // === PURE DEEP-OCEAN FAST PATH ===
        if prep.is_pure_ocean {
            let water_arena = self.upload_raw_batch_arena(prep.water_arena);
            for b in &water_arena.spans {
                if let Some(m) = self.cache.get_or_load_mesh(&self.device, scene, b.mesh_id) {
                    let default_mats = m.default_materials.clone();
                    let slots: Vec<u32> = m.sections.iter().map(|s| s.material_slot).collect();
                    for s_slot in slots {
                        let mid = scene.resolve_material_for_slot(
                            &default_mats,
                            b.override_offset,
                            b.override_count,
                            s_slot as usize,
                        );
                        let _ = self
                            .cache
                            .get_or_load_material(&self.device, &self.queue, scene, mid);
                    }
                }
            }
            self.cache.flush_uploads(&self.device, &self.queue);

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rt_pure_ocean_enc"),
                });
            {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ocean_clear_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.msaa_color_view,
                        depth_slice: None,
                        resolve_target: Some(&self.opaque_resolve_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.002,
                                g: 0.011,
                                b: 0.035,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.msaa_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            if let Some(ref wbuf) = water_arena.inst_buf {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.opaque_resolve_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.water_input_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: self.tile_dim,
                        height: self.tile_dim,
                        depth_or_array_layers: 1,
                    },
                );
                let rt = self.rt.as_ref().unwrap();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ocean_water_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.msaa_color_view,
                        depth_slice: None,
                        resolve_target: Some(&self.opaque_resolve_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Discard,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.msaa_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&rt.rt_water_pipe);
                pass.set_bind_group(0, &self.cam_bg, &[]);
                pass.set_bind_group(2, &self.water_input_bg, &[]);
                pass.set_bind_group(3, &rt.rt_scene.rt_bg, &[]);
                pass.set_vertex_buffer(1, wbuf.slice(..));
                for b in &water_arena.spans {
                    self.draw_span_water(&mut pass, scene, b, 0);
                }
                for b in &water_arena.spans {
                    self.draw_span_water(&mut pass, scene, b, 1);
                }
                pass.set_pipeline(&rt.rt_water_overlay_pipe);
                for b in &water_arena.spans {
                    self.draw_span_water(&mut pass, scene, b, 2);
                }
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ocean_tonemap_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.tonemap_out_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                pass.set_pipeline(&self.tonemap_pipe);
                pass.set_bind_group(0, &self.tonemap_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            if let Some(wbuf) = water_arena.inst_buf {
                temp_bufs.push(wbuf);
            }
            return Ok(self.submit_encoder_async(encoder, slot, temp_bufs, temp_texs));
        }

        // === LAND / COASTAL TILE FULL HARDWARE PATH-TRACED PIPELINE ===
        // 1. Incrementally update TLAS (keep static instances cached within a block)
        {
            let rt = self.rt.as_mut().unwrap();
            rt.rt_scene.prepare_tile_tlas(
                &self.device,
                &self.queue,
                scene,
                prep.x0,
                prep.y0,
                prep.x1,
                prep.y1,
                sun_dir,
                &prep.local_grass,
            )?;
        }

        // 2. Upload padded G-buffer camera, PT uniforms, 4-pass denoiser uniforms, & composite uniforms
        {
            let rt = self.rt.as_ref().unwrap();
            let mut gbuf_cam_uni = base_cam_uni;
            gbuf_cam_uni.view_proj = gbuf_view_proj;
            self.queue
                .write_buffer(&rt.gbuf_cam_buf, 0, bytemuck::bytes_of(&gbuf_cam_uni));

            let dx_per_px = (prep.px1 - prep.px0) / gbuf_dim as f32;
            let dy_per_px = (prep.py1 - prep.py0) / gbuf_dim as f32;
            let global_px_ox = (prep.px0 / dx_per_px).round() as i32;
            let global_px_oy = (prep.py0 / dy_per_px).round() as i32;

            let pt_uni = PtUniformsGpu {
                world_origin_step: [prep.px0, prep.py0, dx_per_px, dy_per_px],
                depth_range_px: [
                    z_max,
                    z_min,
                    prep.px_cm,
                    settings.sun_half_angle_deg.to_radians(),
                ],
                sun_dir_samples: [
                    sun_dir[0],
                    sun_dir[1],
                    sun_dir[2],
                    settings.sun_samples.max(1) as f32,
                ],
                sun_color_gi_samples: [
                    sun_color[0],
                    sun_color[1],
                    sun_color[2],
                    settings.gi_samples.max(1) as f32,
                ],
                landscape_bounds,
                dims_origin: [gbuf_dim as i32, gbuf_dim as i32, global_px_ox, global_px_oy],
                extra: [ls.ocean_height, settings.overcast_factor, 0.0, 0.0],
            };
            self.queue
                .write_buffer(&rt.pt_uni_buf, 0, bytemuck::bytes_of(&pt_uni));

            let steps = [1.0f32, 2.0, 4.0, 8.0];
            for (i, &st) in steps.iter().enumerate() {
                let dn_uni = DenoiseUniformsGpu {
                    params: [st, 0.0, prep.px_cm, 1.0],
                    dims: [gbuf_dim as i32, gbuf_dim as i32, i as i32, 0],
                };
                self.queue
                    .write_buffer(&rt.dn_uni_bufs[i], 0, bytemuck::bytes_of(&dn_uni));
            }

            let comp_uni = CompositeUniformsGpu {
                sun_dir: [sun_dir[0], sun_dir[1], sun_dir[2], 0.0],
                sun_color,
                depth_range: [z_max, z_min, GUARD_PX as f32, ls.ocean_height],
                fog_params: [70_000.0, 0.032, settings.overcast_factor, 0.0],
            };
            self.queue
                .write_buffer(&rt.comp_uni_buf, 0, bytemuck::bytes_of(&comp_uni));
        }

        // 3. Upload landscape patch + SINGLE-ARENA instance buffers (1 Vulkan alloc instead of 350!)
        let ls_gpu = prep
            .ls_patch
            .as_ref()
            .map(|p| self.upload_landscape_patch(p));
        let view_arena = self.upload_raw_batch_arena(prep.view_arena);
        let water_arena = self.upload_raw_batch_arena(prep.water_arena);

        for b in view_arena.spans.iter().chain(water_arena.spans.iter()) {
            if let Some(m) = self.cache.get_or_load_mesh(&self.device, scene, b.mesh_id) {
                let default_mats = m.default_materials.clone();
                let slots: Vec<u32> = m.sections.iter().map(|s| s.material_slot).collect();
                for s_slot in slots {
                    let mid = scene.resolve_material_for_slot(
                        &default_mats,
                        b.override_offset,
                        b.override_count,
                        s_slot as usize,
                    );
                    let _ = self
                        .cache
                        .get_or_load_material(&self.device, &self.queue, scene, mid);
                }
            }
        }
        self.cache.flush_uploads(&self.device, &self.queue);

        let rt = self.rt.as_ref().unwrap();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rt_subtile_enc"),
            });

        // === PASS 0: Build tile hardware TLAS inside the SAME command encoder (zero extra submit!) ===
        encoder.build_acceleration_structures(std::iter::empty(), [&rt.rt_scene.tlas]);

        // === PASS 1: Padded 2112x2112 4x MSAA G-Buffer (Terrain + Meshes + Full UE5 Grass!) ===
        {
            let clear_zero = wgpu::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt_gbuf_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &rt.gb0_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_zero),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &rt.gb1_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_zero),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &rt.gb2_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_zero),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &rt.gbuf_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            if let Some(lg) = &ls_gpu {
                pass.set_pipeline(&rt.gbuf_ls_pipe);
                pass.set_bind_group(0, &rt.gbuf_cam_bg, &[]);
                pass.set_bind_group(1, &lg.bg, &[]);
                pass.set_vertex_buffer(0, lg.vb.slice(..));
                pass.set_index_buffer(lg.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..lg.index_count, 0, 0..1);
            }

            if let Some(ref vbuf) = view_arena.inst_buf {
                pass.set_pipeline(&rt.gbuf_mesh_opaque_pipe);
                pass.set_bind_group(0, &rt.gbuf_cam_bg, &[]);
                pass.set_vertex_buffer(1, vbuf.slice(..));
                for b in &view_arena.spans {
                    self.draw_span_main(&mut pass, scene, b, false);
                }

                pass.set_pipeline(&rt.gbuf_mesh_masked_pipe);
                pass.set_bind_group(0, &rt.gbuf_cam_bg, &[]);
                pass.set_vertex_buffer(1, vbuf.slice(..));
                for b in &view_arena.spans {
                    self.draw_span_main(&mut pass, scene, b, true);
                }
            }
        }

        // === PASS 2: Hardware Vulkan Ray-Traced Path Tracing (Soft Sun + 3D Sky + 1-Bounce GI) ===
        let wg_x = (gbuf_dim + 7) / 8;
        let wg_y = (gbuf_dim + 7) / 8;
        let mut last_pause = std::time::Instant::now();
        // Leave room for the compositor between expensive batches. The
        // uniform offset advances only after submitting the preceding strip.
        if settings.interactive {
            encoder = self.yield_gpu(encoder, &mut last_pause)?;
        }
        for (start, rows) in trace_strips(wg_y, settings.interactive) {
            if start > 0 {
                let offset = std::mem::offset_of!(PtUniformsGpu, extra) as u64 + 8;
                let first_row = (start * 8) as f32;
                self.queue.write_buffer(&rt.pt_uni_buf, offset, bytemuck::bytes_of(&first_row));
            }
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rt_pathtrace_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&rt.pt_pipe);
            cpass.set_bind_group(0, &rt.rt_scene.rt_bg, &[]);
            cpass.set_bind_group(1, &rt.pt_io_bg, &[]);
            cpass.dispatch_workgroups(wg_x, rows, 1);
            drop(cpass);
            if settings.interactive {
                encoder = self.yield_gpu(encoder, &mut last_pause)?;
            }
        }

        // === PASS 3: Seamless 4-Pass Contact-Hardening Edge-Stopping À-Trous Denoiser (step = 1, 2, 4, 8) ===
        for i in 0..4 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rt_denoise_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&rt.dn_pipe);
            cpass.set_bind_group(0, &rt.dn_bgs[i], &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // === PASS 4: Per-MSAA-Sample PBR Composite -> 2048x2048 4x MSAA HDR + Depth ===
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa_color_view,
                    depth_slice: None,
                    resolve_target: Some(&self.opaque_resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.003,
                            g: 0.016,
                            b: 0.044,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.msaa_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&rt.comp_pipe);
            pass.set_bind_group(0, &rt.comp_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        if settings.interactive {
            encoder = self.yield_gpu(encoder, &mut last_pause)?;
        }

        // === PASS 5: Hardware Ray-Traced Water, Rivers, Lakes, Waterfalls, Foam & Dome Glass ===
        if water_arena.inst_buf.is_some() || view_arena.inst_buf.is_some() {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.opaque_resolve_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.water_input_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.tile_dim,
                    height: self.tile_dim,
                    depth_or_array_layers: 1,
                },
            );

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt_water_and_glass_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa_color_view,
                    depth_slice: None,
                    resolve_target: Some(&self.opaque_resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.msaa_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_pipeline(&rt.rt_water_pipe);
            pass.set_bind_group(0, &self.cam_bg, &[]);
            pass.set_bind_group(2, &self.water_input_bg, &[]);
            pass.set_bind_group(3, &rt.rt_scene.rt_bg, &[]);
            if let Some(ref wbuf) = water_arena.inst_buf {
                pass.set_vertex_buffer(1, wbuf.slice(..));
                // Layer 0: Ocean plane first
                for b in &water_arena.spans {
                    self.draw_span_water(&mut pass, scene, b, 0);
                }
                // Layer 1: Inland rivers, lakes, swamps & mud wallows over ocean plane
                for b in &water_arena.spans {
                    self.draw_span_water(&mut pass, scene, b, 1);
                }
                // Layer 2: Alpha-blended waterfalls & beach foam splines cleanly over rendered water
                pass.set_pipeline(&rt.rt_water_overlay_pipe);
                for b in &water_arena.spans {
                    self.draw_span_water(&mut pass, scene, b, 2);
                }
            }
            if let Some(ref vbuf) = view_arena.inst_buf {
                pass.set_pipeline(&rt.rt_water_pipe);
                pass.set_vertex_buffer(1, vbuf.slice(..));
                for b in &view_arena.spans {
                    self.draw_span_glass(&mut pass, scene, b);
                }
            }
        }

        // === PASS 6: Khronos PBR Neutral Filmic Tonemap -> RGBA8 ===
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt_tonemap_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.tonemap_out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.tonemap_pipe);
            pass.set_bind_group(0, &self.tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        if let Some(lg) = ls_gpu {
            temp_bufs.push(lg.vb);
            temp_bufs.push(lg.ib);
            temp_texs.push(lg._t0);
            temp_texs.push(lg._t1);
            temp_texs.push(lg._t2);
        }
        if let Some(vbuf) = view_arena.inst_buf {
            temp_bufs.push(vbuf);
        }
        if let Some(wbuf) = water_arena.inst_buf {
            temp_bufs.push(wbuf);
        }
        Ok(self.submit_encoder_async(encoder, slot, temp_bufs, temp_texs))
    }

    fn submit_encoder_async(
        &self,
        mut encoder: wgpu::CommandEncoder,
        slot: usize,
        temp_bufs: Vec<wgpu::Buffer>,
        temp_texs: Vec<wgpu::Texture>,
    ) -> InFlightTile {
        let rb = &self.readback_bufs[slot];
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.tonemap_out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: rb,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.readback_bytes_per_row),
                    rows_per_image: Some(self.tile_dim),
                },
            },
            wgpu::Extent3d {
                width: self.tile_dim,
                height: self.tile_dim,
                depth_or_array_layers: 1,
            },
        );
        let submission_idx = self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        InFlightTile {
            slot,
            submission_idx,
            rx,
            temp_bufs,
            temp_texs,
        }
    }

    /// Waits ONLY for `in_flight.submission_idx` (while the NEXT tile runs concurrently on the GPU!),
    /// copies RGBA8 -> RGB8 directly from mapped readback memory, and frees per-tile temp resources!
    pub fn harvest_in_flight_rgb8(&self, in_flight: InFlightTile) -> Result<Vec<u8>> {
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(in_flight.submission_idx),
            timeout: None,
        });
        in_flight.rx.recv()??;

        let rb = &self.readback_bufs[in_flight.slot];
        let mapped = rb.slice(..).get_mapped_range()?;
        let dim = self.tile_dim as usize;
        let stride = self.readback_bytes_per_row as usize;
        let mut rgb = vec![0u8; dim * dim * 3];
        for y in 0..dim {
            let src_row = &mapped[y * stride..y * stride + dim * 4];
            let dst_row = &mut rgb[y * dim * 3..(y + 1) * dim * 3];
            for x in 0..dim {
                let s = x * 4;
                let d = x * 3;
                dst_row[d] = src_row[s];
                dst_row[d + 1] = src_row[s + 1];
                dst_row[d + 2] = src_row[s + 2];
            }
        }
        drop(mapped);
        rb.unmap();

        for b in in_flight.temp_bufs {
            b.destroy();
        }
        for t in in_flight.temp_texs {
            t.destroy();
        }
        Ok(rgb)
    }

    fn harvest_in_flight_rgba8(&self, in_flight: InFlightTile) -> Result<Vec<u8>> {
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(in_flight.submission_idx),
            timeout: None,
        });
        in_flight.rx.recv()??;

        let rb = &self.readback_bufs[in_flight.slot];
        let mapped = rb.slice(..).get_mapped_range()?;
        let dim = self.tile_dim as usize;
        let row_bytes = dim * 4;
        let stride = self.readback_bytes_per_row as usize;
        let mut rgba = vec![0u8; dim * row_bytes];
        for y in 0..dim {
            rgba[y * row_bytes..(y + 1) * row_bytes]
                .copy_from_slice(&mapped[y * stride..y * stride + row_bytes]);
        }
        drop(mapped);
        rb.unmap();

        for b in in_flight.temp_bufs {
            b.destroy();
        }
        for t in in_flight.temp_texs {
            t.destroy();
        }
        Ok(rgba)
    }

    fn render_subtile_rt(
        &mut self,
        scene: &Scene,
        settings: &RenderSettings,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        ls_step: usize,
    ) -> Result<Vec<u8>> {
        let prep = prepare_tile_cpu(scene, settings, x0, y0, x1, y1, ls_step);
        let in_flight = self.submit_prepared_tile_rt(scene, settings, prep, 0)?;
        self.harvest_in_flight_rgba8(in_flight)
    }

    fn finish_and_readback(&self, encoder: wgpu::CommandEncoder) -> Result<Vec<u8>> {
        let in_flight = self.submit_encoder_async(encoder, 0, Vec::new(), Vec::new());
        self.harvest_in_flight_rgba8(in_flight)
    }

    fn draw_span_main<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &Scene,
        batch: &RawBatchSpan,
        masked_pass: bool,
    ) {
        let Some(mesh) = self.cache.get_mesh_ref(batch.mesh_id) else {
            return;
        };
        let mut bound = false;
        for sec in &mesh.sections {
            let mid = scene.resolve_material_for_slot(
                &mesh.default_materials,
                batch.override_offset,
                batch.override_count,
                sec.material_slot as usize,
            );
            let mat = self.cache.get_mat_ref(mid);
            if mat.map(|m| m.skip_render || m.is_glass).unwrap_or(false) {
                continue;
            }
            let is_masked = mat.map(|m| m.is_masked).unwrap_or(false);
            if is_masked != masked_pass {
                continue;
            }
            if !bound {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            let bg = mat.map(|m| &m.bind_group).unwrap_or(&self.cache.fallback_mat_bg);
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(
                sec.first_index..sec.first_index + sec.index_count,
                0,
                batch.first_inst..batch.first_inst + batch.inst_count,
            );
        }
    }

    fn draw_span_water<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &Scene,
        batch: &RawBatchSpan,
        layer: u8, // 0=ocean (wk=1), 1=inland water/mud (wk=2..5), 2=overlays (wk=6..7)
    ) {
        let Some(mesh) = self.cache.get_mesh_ref(batch.mesh_id) else {
            return;
        };
        let mut bound = false;
        for sec in &mesh.sections {
            let mid = scene.resolve_material_for_slot(
                &mesh.default_materials,
                batch.override_offset,
                batch.override_count,
                sec.material_slot as usize,
            );
            let mat = self.cache.get_mat_ref(mid);
            if mat.map(|m| m.skip_render || m.is_glass).unwrap_or(false) {
                continue;
            }
            let wk = mat.map(|m| m.water_kind).unwrap_or(0);
            let sec_layer = match wk {
                1 => 0u8,
                6 | 7 => 2u8,
                _ => 1u8,
            };
            if sec_layer != layer {
                continue;
            }
            if !bound {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            let bg = mat.map(|m| &m.bind_group).unwrap_or(&self.cache.fallback_mat_bg);
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(
                sec.first_index..sec.first_index + sec.index_count,
                0,
                batch.first_inst..batch.first_inst + batch.inst_count,
            );
        }
    }

    fn draw_span_glass<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &Scene,
        batch: &RawBatchSpan,
    ) {
        let Some(mesh) = self.cache.get_mesh_ref(batch.mesh_id) else {
            return;
        };
        let mut bound = false;
        for sec in &mesh.sections {
            let mid = scene.resolve_material_for_slot(
                &mesh.default_materials,
                batch.override_offset,
                batch.override_count,
                sec.material_slot as usize,
            );
            let Some(mat) = self.cache.get_mat_ref(mid) else {
                continue;
            };
            if mat.skip_render || !mat.is_glass {
                continue;
            }
            if !bound {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            pass.set_bind_group(1, &mat.bind_group, &[]);
            pass.draw_indexed(
                sec.first_index..sec.first_index + sec.index_count,
                0,
                batch.first_inst..batch.first_inst + batch.inst_count,
            );
        }
    }

    fn draw_batch_shadow<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &Scene,
        batch: &'a DrawBatch,
        masked_pass: bool,
    ) {
        let Some(mesh) = self.cache.get_mesh_ref(batch.mesh_id) else {
            return;
        };
        let mut bound = false;
        for sec in &mesh.sections {
            if (sec.flags & 1) == 0 {
                continue;
            }
            let mid = scene.resolve_material_for_slot(
                &mesh.default_materials,
                batch.override_offset,
                batch.override_count,
                sec.material_slot as usize,
            );
            let mat = self.cache.get_mat_ref(mid);
            if mat.map(|m| m.skip_render || m.is_glass).unwrap_or(false) {
                continue;
            }
            let is_masked = mat.map(|m| m.is_masked).unwrap_or(false);
            if is_masked != masked_pass {
                continue;
            }
            if !bound {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, batch.inst_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            let bg = mat.map(|m| &m.bind_group).unwrap_or(&self.cache.fallback_mat_bg);
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(
                sec.first_index..sec.first_index + sec.index_count,
                0,
                0..batch.inst_count,
            );
        }
    }

    fn draw_batch_main<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &Scene,
        batch: &'a DrawBatch,
        masked_pass: bool,
    ) {
        let Some(mesh) = self.cache.get_mesh_ref(batch.mesh_id) else {
            return;
        };
        let mut bound = false;
        for sec in &mesh.sections {
            let mid = scene.resolve_material_for_slot(
                &mesh.default_materials,
                batch.override_offset,
                batch.override_count,
                sec.material_slot as usize,
            );
            let mat = self.cache.get_mat_ref(mid);
            if mat.map(|m| m.skip_render || m.is_glass).unwrap_or(false) {
                continue;
            }
            let is_masked = mat.map(|m| m.is_masked).unwrap_or(false);
            if is_masked != masked_pass {
                continue;
            }
            if !bound {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, batch.inst_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            let bg = mat.map(|m| &m.bind_group).unwrap_or(&self.cache.fallback_mat_bg);
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(
                sec.first_index..sec.first_index + sec.index_count,
                0,
                0..batch.inst_count,
            );
        }
    }

    fn draw_batch_water<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &Scene,
        batch: &'a DrawBatch,
        overlay_pass: bool,
    ) {
        let Some(mesh) = self.cache.get_mesh_ref(batch.mesh_id) else {
            return;
        };
        let mut bound = false;
        for sec in &mesh.sections {
            let mid = scene.resolve_material_for_slot(
                &mesh.default_materials,
                batch.override_offset,
                batch.override_count,
                sec.material_slot as usize,
            );
            let mat = self.cache.get_mat_ref(mid);
            if mat.map(|m| m.skip_render || m.is_glass).unwrap_or(false) {
                continue;
            }
            let wk = mat.map(|m| m.water_kind).unwrap_or(0);
            let is_overlay = wk == 6 || wk == 7; // BeachFoam & Waterfall
            if is_overlay != overlay_pass {
                continue;
            }
            if !bound {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, batch.inst_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            let bg = mat.map(|m| &m.bind_group).unwrap_or(&self.cache.fallback_mat_bg);
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(
                sec.first_index..sec.first_index + sec.index_count,
                0,
                0..batch.inst_count,
            );
        }
    }

    fn draw_batch_glass<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &Scene,
        batch: &'a DrawBatch,
    ) {
        let Some(mesh) = self.cache.get_mesh_ref(batch.mesh_id) else {
            return;
        };
        let mut bound = false;
        for sec in &mesh.sections {
            let mid = scene.resolve_material_for_slot(
                &mesh.default_materials,
                batch.override_offset,
                batch.override_count,
                sec.material_slot as usize,
            );
            let Some(mat) = self.cache.get_mat_ref(mid) else {
                continue;
            };
            if mat.skip_render || !mat.is_glass {
                continue;
            }
            if !bound {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, batch.inst_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            pass.set_bind_group(1, &mat.bind_group, &[]);
            pass.draw_indexed(
                sec.first_index..sec.first_index + sec.index_count,
                0,
                0..batch.inst_count,
            );
        }
    }

    fn upload_landscape_patch(&self, p: &LandscapePatch) -> LandscapePatchGpu {
        let vb = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ls_vb"),
                contents: bytemuck::cast_slice(&p.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let ib = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ls_ib"),
                contents: bytemuck::cast_slice(&p.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        let make_wtex = |data: &[u8]| -> (wgpu::Texture, wgpu::TextureView) {
            let t = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ls_weight_patch"),
                size: wgpu::Extent3d {
                    width: p.patch_w,
                    height: p.patch_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &t,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(p.patch_w * 4),
                    rows_per_image: Some(p.patch_h),
                },
                wgpu::Extent3d {
                    width: p.patch_w,
                    height: p.patch_h,
                    depth_or_array_layers: 1,
                },
            );
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            (t, v)
        };

        let (t0, v0) = make_wtex(&p.weights0);
        let (t1, v1) = make_wtex(&p.weights1);
        let (t2, v2) = make_wtex(&p.weights2);

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ls_patch_bg"),
            layout: &self.ls_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.ls_uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&v0) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&v1) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&v2) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.ls_macro_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.ls_cliff_albedo_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.ls_cliff_normal_view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.ls_albedo_arr_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.ls_normal_arr_view) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.ls_repeat_sampler) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&self.ls_detail_albedo_view) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&self.ls_detail_normal_view) },
            ],
        });

        LandscapePatchGpu {
            vb,
            ib,
            index_count: p.indices.len() as u32,
            bg,
            _t0: t0,
            _t1: t1,
            _t2: t2,
        }
    }
}

struct DrawBatch {
    mesh_id: u32,
    override_offset: u32,
    override_count: u16,
    inst_buf: wgpu::Buffer,
    inst_count: u32,
}

struct LandscapePatchGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    bg: wgpu::BindGroup,
    _t0: wgpu::Texture,
    _t1: wgpu::Texture,
    _t2: wgpu::Texture,
}

fn bgl_uni(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_tex2d(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn downsample_rgb8_square(src: &[u8], src_dim: usize, dst_dim: usize) -> Vec<u8> {
    let factor = (src_dim / dst_dim).max(1);
    let area = (factor * factor) as u32;
    let half = area / 2;
    let mut dst = vec![0u8; dst_dim * dst_dim * 3];
    for dy in 0..dst_dim {
        let sy0 = dy * factor;
        for dx in 0..dst_dim {
            let sx0 = dx * factor;
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            for oy in 0..factor {
                let row_off = ((sy0 + oy) * src_dim + sx0) * 3;
                for ox in 0..factor {
                    let i = row_off + ox * 3;
                    sr += src[i] as u32;
                    sg += src[i + 1] as u32;
                    sb += src[i + 2] as u32;
                }
            }
            let out_i = (dy * dst_dim + dx) * 3;
            dst[out_i] = ((sr + half) / area) as u8;
            dst[out_i + 1] = ((sg + half) / area) as u8;
            dst[out_i + 2] = ((sb + half) / area) as u8;
        }
    }
    dst
}

/// Exact orthographic top-down projection matrix (column-major for WGSL mat4x4).
/// Maps world X in [x0..x1] -> NDC [-1..1], world Y in [y0..y1] -> NDC [1..-1] (top-down image),
/// world Z in [z_max..z_min] -> NDC [0..1] (high Z closer to camera = smaller depth!).
fn ortho_topdown(x0: f32, x1: f32, y0: f32, y1: f32, z_min: f32, z_max: f32) -> [[f32; 4]; 4] {
    let sx = 2.0 / (x1 - x0);
    let tx = -(x1 + x0) / (x1 - x0);
    let sy = -2.0 / (y1 - y0);
    let ty = (y1 + y0) / (y1 - y0);
    let sz = -1.0 / (z_max - z_min);
    let tz = z_max / (z_max - z_min);
    // WGSL mat4x4 is array of 4 columns!
    [
        [sx, 0.0, 0.0, 0.0],
        [0.0, sy, 0.0, 0.0],
        [0.0, 0.0, sz, 0.0],
        [tx, ty, tz, 1.0],
    ]
}

/// Tight orthographic directional sun shadow matrix enclosing the box [x0..x1] x [y0..y1] x [z_min..z_max].
fn ortho_sun_matrix(
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z_min: f32,
    z_max: f32,
    sun_dir: [f32; 3],
) -> [[f32; 4]; 4] {
    // Light looks FROM +sun_dir TOWARD origin, so light forward = -sun_dir
    let fwd = [-sun_dir[0], -sun_dir[1], -sun_dir[2]];
    let up_ref = if fwd[2].abs() > 0.98 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let right = normalize3(cross3(fwd, up_ref));
    let up = normalize3(cross3(right, fwd));

    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let cz = 0.5 * (z_min + z_max);

    let mut lx_min = f32::MAX;
    let mut lx_max = f32::MIN;
    let mut ly_min = f32::MAX;
    let mut ly_max = f32::MIN;
    let mut lz_min = f32::MAX;
    let mut lz_max = f32::MIN;

    for &x in &[x0, x1] {
        for &y in &[y0, y1] {
            for &z in &[z_min, z_max] {
                let d = [x - cx, y - cy, z - cz];
                let lx = dot3(d, right);
                let ly = dot3(d, up);
                let lz = dot3(d, fwd);
                lx_min = lx_min.min(lx);
                lx_max = lx_max.max(lx);
                ly_min = ly_min.min(ly);
                ly_max = ly_max.max(ly);
                lz_min = lz_min.min(lz);
                lz_max = lz_max.max(lz);
            }
        }
    }

    // Pad Z slightly so shadow casters well above/below don't clip
    lz_min -= 40_000.0;
    lz_max += 20_000.0;

    let sx = 2.0 / (lx_max - lx_min).max(1.0);
    let sy = 2.0 / (ly_max - ly_min).max(1.0);
    let sz = 1.0 / (lz_max - lz_min).max(1.0);

    let ox = -(lx_max + lx_min) / (lx_max - lx_min).max(1.0);
    let oy = -(ly_max + ly_min) / (ly_max - ly_min).max(1.0);
    let oz = -lz_min * sz;

    // Row 0 of combined matrix = sx * right, translation = -sx * dot(center, right) + ox
    let r0 = [right[0] * sx, right[1] * sx, right[2] * sx];
    let r1 = [up[0] * sy, up[1] * sy, up[2] * sy];
    let r2 = [fwd[0] * sz, fwd[1] * sz, fwd[2] * sz];
    let t0 = -(cx * r0[0] + cy * r0[1] + cz * r0[2]) + ox;
    let t1 = -(cx * r1[0] + cy * r1[1] + cz * r1[2]) + oy;
    let t2 = -(cx * r2[0] + cy * r2[1] + cz * r2[2]) + oz;

    // Column-major
    [
        [r0[0], r1[0], r2[0], 0.0],
        [r0[1], r1[1], r2[1], 0.0],
        [r0[2], r1[2], r2[2], 0.0],
        [t0, t1, t2, 1.0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn build_landscape_arrays(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    dim: u32,
) -> Result<(wgpu::Texture, wgpu::TextureView, wgpu::Texture, wgpu::TextureView)> {
    let mip_levels = (32 - dim.leading_zeros()).max(1);
    let make_arr = |label: &str, format: wgpu::TextureFormat| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: dim,
                height: dim,
                depth_or_array_layers: 9,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    };

    let albedo_tex = make_arr("ls_albedo_arr", wgpu::TextureFormat::Rgba8UnormSrgb);
    let normal_tex = make_arr("ls_normal_arr", wgpu::TextureFormat::Rgba8Unorm);

    for layer in 0..9usize {
        let meta = scene.manifest.landscape.layers.iter().find(|l| l.index == layer);
        let a_rgba = load_resized_rgba(
            scene,
            meta.map(|m| m.albedo_tex).unwrap_or(INVALID_ID),
            dim,
            [115, 130, 85, 255],
            true,
        );
        let n_rgba = load_resized_rgba(
            scene,
            meta.map(|m| m.normal_tex).unwrap_or(INVALID_ID),
            dim,
            [128, 128, 255, 255],
            false,
        );
        upload_array_slice_with_mips(queue, &albedo_tex, layer as u32, dim, mip_levels, &a_rgba, true);
        upload_array_slice_with_mips(queue, &normal_tex, layer as u32, dim, mip_levels, &n_rgba, false);
        // Flush staging buffers after each 2048x2048 layer pair (~44 MB) so startup staging never spikes!
        queue.submit(std::iter::empty());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    let a_view = albedo_tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let n_view = normal_tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    Ok((albedo_tex, a_view, normal_tex, n_view))
}

fn load_resized_rgba(scene: &Scene, tex_id: u32, dim: u32, fallback: [u8; 4], srgb: bool) -> Vec<u8> {
    if tex_id != INVALID_ID {
        if let Ok(t) = scene.load_texture_data(tex_id) {
            if t.width == dim && t.height == dim {
                return t.rgba;
            }
            return resize_rgba_bilinear(
                &t.rgba,
                t.width as usize,
                t.height as usize,
                dim as usize,
                dim as usize,
                srgb,
            );
        }
    }
    let mut out = vec![0u8; (dim as usize) * (dim as usize) * 4];
    for px in out.chunks_exact_mut(4) {
        px.copy_from_slice(&fallback);
    }
    out
}

fn resize_rgba_bilinear(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    srgb: bool,
) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 4];
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, sw as isize - 1) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);

            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let o = (y * dw + x) * 4;
            if srgb {
                for c in 0..3 {
                    let top = crate::gpu_cache::srgb_u8_to_lin(src[i00 + c]) * (1.0 - wx)
                        + crate::gpu_cache::srgb_u8_to_lin(src[i10 + c]) * wx;
                    let bot = crate::gpu_cache::srgb_u8_to_lin(src[i01 + c]) * (1.0 - wx)
                        + crate::gpu_cache::srgb_u8_to_lin(src[i11 + c]) * wx;
                    dst[o + c] = crate::gpu_cache::lin_to_srgb_u8(top * (1.0 - wy) + bot * wy);
                }
                let top_a = src[i00 + 3] as f32 * (1.0 - wx) + src[i10 + 3] as f32 * wx;
                let bot_a = src[i01 + 3] as f32 * (1.0 - wx) + src[i11 + 3] as f32 * wx;
                dst[o + 3] = (top_a * (1.0 - wy) + bot_a * wy).round().clamp(0.0, 255.0) as u8;
            } else {
                for c in 0..4 {
                    let top = src[i00 + c] as f32 * (1.0 - wx) + src[i10 + c] as f32 * wx;
                    let bot = src[i01 + c] as f32 * (1.0 - wx) + src[i11 + c] as f32 * wx;
                    dst[o + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    dst
}

fn upload_array_slice_with_mips(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layer: u32,
    dim: u32,
    mip_levels: u32,
    base_rgba: &[u8],
    srgb: bool,
) {
    let mut cur_dim = dim as usize;
    let mut cur = base_rgba.to_vec();
    for mip in 0..mip_levels {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: mip,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            &cur,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((cur_dim * 4) as u32),
                rows_per_image: Some(cur_dim as u32),
            },
            wgpu::Extent3d {
                width: cur_dim as u32,
                height: cur_dim as u32,
                depth_or_array_layers: 1,
            },
        );
        if mip + 1 < mip_levels {
            let next_dim = (cur_dim / 2).max(1);
            let mut next = vec![0u8; next_dim * next_dim * 4];
            for y in 0..next_dim {
                for x in 0..next_dim {
                    let i00 = ((y * 2) * cur_dim + (x * 2)) * 4;
                    let i10 = ((y * 2) * cur_dim + (x * 2 + 1).min(cur_dim - 1)) * 4;
                    let i01 = (((y * 2 + 1).min(cur_dim - 1)) * cur_dim + (x * 2)) * 4;
                    let i11 = (((y * 2 + 1).min(cur_dim - 1)) * cur_dim + (x * 2 + 1).min(cur_dim - 1)) * 4;
                    let o = (y * next_dim + x) * 4;
                    if srgb {
                        // Physically accurate linear-space landscape mipmaps (fixes -18%..-35% Forest/Jungle/GI darkening!)
                        for c in 0..3 {
                            let lin = (crate::gpu_cache::srgb_u8_to_lin(cur[i00 + c])
                                + crate::gpu_cache::srgb_u8_to_lin(cur[i10 + c])
                                + crate::gpu_cache::srgb_u8_to_lin(cur[i01 + c])
                                + crate::gpu_cache::srgb_u8_to_lin(cur[i11 + c]))
                                * 0.25;
                            next[o + c] = crate::gpu_cache::lin_to_srgb_u8(lin);
                        }
                        next[o + 3] = ((cur[i00 + 3] as u32
                            + cur[i10 + 3] as u32
                            + cur[i01 + 3] as u32
                            + cur[i11 + 3] as u32
                            + 2)
                            / 4) as u8;
                    } else {
                        for c in 0..4 {
                            next[o + c] = ((cur[i00 + c] as u32
                                + cur[i10 + c] as u32
                                + cur[i01 + c] as u32
                                + cur[i11 + c] as u32
                                + 2)
                                / 4) as u8;
                        }
                    }
                }
            }
            cur = next;
            cur_dim = next_dim;
        }
    }
}

#[cfg(test)]
mod rt_smoke_tests {
    use wgpu::util::DeviceExt;

    #[test]
    fn interactive_batches_cover_every_row_once() {
        for groups in [1, 6, 19, (super::SUBTILE_DIM + 2 * super::GUARD_PX).div_ceil(8)] {
            let strips = super::trace_strips(groups, true);
            let covered = strips.flat_map(|(start, len)| start..start + len);
            assert!(covered.eq(0..groups));
            assert!(super::trace_strips(groups, false).eq([(0, groups)]));
        }
    }

    #[test]
    fn rx9070xt_hardware_ray_query_alpha_and_vertex_return() {
        let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        inst_desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(inst_desc);
        let adapters: Vec<wgpu::Adapter> =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let adapter = adapters
            .into_iter()
            .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            .expect("discrete GPU required");

        assert!(
            adapter.features().contains(
                wgpu::Features::EXPERIMENTAL_RAY_QUERY
                    | wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN
            ),
            "RX 9070 XT must support EXPERIMENTAL_RAY_QUERY + EXPERIMENTAL_RAY_HIT_VERTEX_RETURN"
        );

        let limits = wgpu::Limits::default().using_minimum_supported_acceleration_structure_values();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rt_smoke_dev"),
            required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY
                | wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
            required_limits: limits,
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .expect("request_device failed");

        // Triangle at z = 5.0 (non-opaque so candidate loop tests rayQueryConfirmIntersection!)
        let verts: [[f32; 3]; 3] = [[-2.0, -2.0, 5.0], [2.0, -2.0, 5.0], [0.0, 2.0, 5.0]];
        let indices: [u32; 3] = [0, 1, 2];
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("smoke_vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("smoke_ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });

        let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: 3,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(3),
            flags: wgpu::AccelerationStructureGeometryFlags::empty(), // NON-OPAQUE!
        };
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("smoke_blas"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                    | wgpu::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size_desc.clone()],
            },
        );
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("smoke_tlas"),
            max_instances: 4,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                | wgpu::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        tlas[0] = Some(wgpu::TlasInstance::new(
            &blas,
            [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
            ],
            42,
            0xFF,
        ));

        let wgsl = r#"
enable wgpu_ray_query;
enable wgpu_ray_query_vertex_return;

@group(0) @binding(0) var tlas: acceleration_structure<vertex_return>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32, 8>;

@compute @workgroup_size(1)
fn cs_main() {
    var rq: ray_query<vertex_return>;
    rayQueryInitialize(&rq, tlas, RayDesc(
        RAY_FLAG_NONE,
        0xFFu,
        0.01,
        100.0,
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    ));
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
        let v = getCommittedHitVertexPositions(&rq);
        out_buf[0] = hit.t;
        out_buf[1] = f32(hit.instance_custom_data);
        out_buf[2] = v[0].x;
        out_buf[3] = v[1].x;
        out_buf[4] = v[2].z;
    } else {
        out_buf[0] = -1.0;
    }
}
"#;
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_smoke_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_smoke_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: true,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_smoke_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt_smoke_pipe"),
            layout: Some(&pl),
            module: &sm,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let out_gpu = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smoke_out"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smoke_read"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tlas.as_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_gpu.as_entire_binding(),
                },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.build_acceleration_structures(
            [&wgpu::BlasBuildEntry {
                blas: &blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &size_desc,
                        vertex_buffer: &vb,
                        first_vertex: 0,
                        vertex_stride: 12,
                        index_buffer: Some(&ib),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            }],
            [&tlas],
        );
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(&pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_gpu, 0, &out_read, 0, 32);
        queue.submit([enc.finish()]);

        let slice = out_read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        let data: &[f32] = bytemuck::cast_slice(&mapped);
        assert!((data[0] - 5.0).abs() < 1e-4, "expected hit.t=5.0, got {:?}", data);
        assert_eq!(data[1] as u32, 42);
        assert!((data[2] - (-2.0)).abs() < 1e-4);
        assert!((data[3] - 2.0).abs() < 1e-4);
        assert!((data[4] - 5.0).abs() < 1e-4);
        println!("[RT Smoke Test] PASS on RX 9070 XT! hit.t={}, custom_data={}, v0.x={}, v1.x={}, v2.z={}",
            data[0], data[1], data[2], data[3], data[4]);
    }
}
