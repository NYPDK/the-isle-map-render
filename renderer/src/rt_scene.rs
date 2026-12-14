use crate::scene::{
    FLAG_IS_GRASS, INVALID_ID, InstanceRecordBin, LoadedMeshData, SPLINE_MESH_BIT, Scene,
};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

pub const RT_MAX_TLAS_INSTANCES: u32 = 262_144;
pub const RT_LANDSCAPE_CUSTOM_DATA: u32 = 0x00FF_FFFF;

// Unified GPU geometry attribute pool capacities (70.9 MB total VRAM, zero reallocation!)
// Static meshes occupy [0..SPLINE_*_BASE) permanently; active block spline meshes occupy [SPLINE_*_BASE..MAX_*)
const STATIC_UV_CAP: u32 = 3_600_000;
const SPLINE_UV_CAP: u32 = 1_200_000;
const TOTAL_UV_CAP: u32 = STATIC_UV_CAP + SPLINE_UV_CAP;

const STATIC_IDX_CAP: u32 = 10_000_000;
const SPLINE_IDX_CAP: u32 = 3_500_000;
const TOTAL_IDX_CAP: u32 = STATIC_IDX_CAP + SPLINE_IDX_CAP;

const STATIC_SEC_CAP: u32 = 16_384;
const SPLINE_SEC_CAP: u32 = 16_384;
const TOTAL_SEC_CAP: u32 = STATIC_SEC_CAP + SPLINE_SEC_CAP;

const ALPHA_ARRAY_DIM: u32 = 512;
const GI_ALBEDO_ARRAY_DIM: u32 = 128;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RtMaterialGpu {
    pub base_color: [f32; 4], // rgb = tint/base_color, a = subsurface_amount
    pub albedo_slice: i32,    // slice in gi_albedo_arr (-1 if none)
    pub alpha_slice: i32,     // slice in alpha_mask_arr (-1 if opaque)
    pub alpha_cutoff: f32,
    pub uv_scale: f32,
    pub flags: [u32; 4], // x: bit0=use_opacity, bit1=is_foliage, bit2=is_glass, bit3=has_moss_top, bit4=skip_render
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RtSectionGpu {
    pub material_slot: u32,
    pub default_mat_id: u32,
    pub index_offset: u32,  // start index in rt_indices
    pub vertex_offset: u32, // start vertex in rt_uvs (added to local mesh index)
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RtInstanceMetaGpu {
    pub section_base: u32, // rt_sections[section_base + geometry_index]
    pub override_offset: u32,
    pub override_count: u32,
    pub flags: u32,
}

pub struct MeshBlasEntry {
    pub blas: wgpu::Blas,
    pub section_base: u32,
    pub section_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockKey {
    pub bx: i32,
    pub by: i32,
    pub span_cm: i32,
    anchor: [u32; 2],
    sun: [u32; 3],
}

// Allow low-angle shadows from roughly 100 m structures up to the ray limit.
// The all-sided margin also covers soft rays and indirect illumination.
pub fn shadow_bounds(
    x0: f32, y0: f32, x1: f32, y1: f32, sun: [f32; 3], wide: bool,
) -> [f32; 4] {
    if wide {
        return [x0 - 45_000., y0 - 45_000., x1 + 45_000., y1 + 45_000.];
    }
    let reach = (10_000. / sun[2].max(0.01)).clamp(26_000., 65_000.);
    [
        x0 - 12_000. + sun[0].min(0.) * reach,
        y0 - 12_000. + sun[1].min(0.) * reach,
        x1 + 12_000. + sun[0].max(0.) * reach,
        y1 + 12_000. + sun[1].max(0.) * reach,
    ]
}

struct CachedBlock {
    key: BlockKey,
    // Keep landscape BLAS alive while referenced by TLAS
    _ls_blas: Option<wgpu::Blas>,
    // Keep active block's spline BLASes alive while referenced by TLAS
    _spline_blases: HashMap<u32, Option<MeshBlasEntry>>,
    // Counts of already-populated static TLAS slots & metadata entries (written once per block.)
    static_tlas_count: usize,
    static_meta_count: usize,
}

/// Manages hardware Vulkan Ray Tracing acceleration structures & global RT material/UV/texture tables.
pub struct RtScene {
    tile_dim: u32,
    pub rt_bgl: wgpu::BindGroupLayout,
    pub rt_bg: wgpu::BindGroup,

    pub tlas: wgpu::Tlas,
    prev_tlas_count: usize,

    // Global permanent RT textures (zero eviction!)
    _alpha_arr_tex: wgpu::Texture,
    _gi_albedo_arr_tex: wgpu::Texture,
    pub global_ls_albedo_tex: wgpu::Texture,
    pub global_ls_albedo_view: wgpu::TextureView,
    _rt_sampler: wgpu::Sampler,

    // Global permanent RT attribute & metadata buffers
    _mat_buf: wgpu::Buffer,
    _overrides_buf: wgpu::Buffer,
    rt_uvs_buf: wgpu::Buffer,
    rt_indices_buf: wgpu::Buffer,
    rt_sections_buf: wgpu::Buffer,
    rt_inst_meta_buf: wgpu::Buffer,

    // Permanent static mesh BLAS cache (all 2,447 static meshes fit in ~170 MB VRAM, never evicted!)
    static_blases: HashMap<u32, Option<MeshBlasEntry>>,
    static_uv_cursor: u32,
    static_idx_cursor: u32,
    static_sec_cursor: u32,

    // Per-block transient spline geometry & landscape BLAS cache
    spline_uv_cursor: u32,
    spline_idx_cursor: u32,
    spline_sec_cursor: u32,
    active_block: Option<CachedBlock>,

    // Pending BLAS builds batched cleanly before each TLAS build
    pub blas_builds_total: u64,
    pub tlas_builds_total: u64,
}

impl RtScene {
    pub fn new(
        tile_dim: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        global_height_view: &wgpu::TextureView,
        clamp_sampler: &wgpu::Sampler,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();

        // 1. Collect all unique alpha-mask textures (for candidate alpha testing) & mesh albedo textures (for bounce GI)
        let mut alpha_map: HashMap<(u32, bool), i32> = HashMap::new(); // (tex_id, from_alpha_channel) -> slice
        let mut alpha_list: Vec<(u32, bool)> = Vec::new();
        let mut albedo_map: HashMap<u32, i32> = HashMap::new();
        let mut albedo_list: Vec<u32> = Vec::new();

        for m in &scene.materials {
            if m.base_color_tex != INVALID_ID && !albedo_map.contains_key(&m.base_color_tex) {
                let s = albedo_list.len() as i32;
                albedo_map.insert(m.base_color_tex, s);
                albedo_list.push(m.base_color_tex);
            }
            if m.use_opacity {
                let key = if m.opacity_tex != INVALID_ID {
                    (m.opacity_tex, false) // read .r
                } else if m.base_color_tex != INVALID_ID {
                    (m.base_color_tex, true) // read .a
                } else {
                    (INVALID_ID, false)
                };
                if key.0 != INVALID_ID && !alpha_map.contains_key(&key) {
                    let s = alpha_list.len() as i32;
                    alpha_map.insert(key, s);
                    alpha_list.push(key);
                }
            }
        }

        // Ensure at least 2 layers so wgpu always treats texture_2d_array as D2Array cleanly
        let alpha_layers = (alpha_list.len() as u32).max(2);
        let albedo_layers = (albedo_list.len() as u32).max(2);

        println!(
            "[RT] Packing {} alpha masks ({}x{} R8) & {} GI albedos ({}x{} RGBA8 sRGB)...",
            alpha_list.len(),
            ALPHA_ARRAY_DIM,
            ALPHA_ARRAY_DIM,
            albedo_list.len(),
            GI_ALBEDO_ARRAY_DIM,
            GI_ALBEDO_ARRAY_DIM,
        );

        // Decode & downsample alpha masks in parallel on CPU via rayon!
        let alpha_slices_cpu: Vec<Vec<u8>> = alpha_list
            .par_iter()
            .map(|&(tex_id, from_alpha)| {
                let mut dst = vec![255u8; (ALPHA_ARRAY_DIM * ALPHA_ARRAY_DIM) as usize];
                if let Ok(t) = scene.load_texture_data(tex_id) {
                    let sw = t.width as usize;
                    let sh = t.height as usize;
                    let ch = if from_alpha { 3 } else { 0 };
                    downsample_channel_box(
                        &t.rgba,
                        sw,
                        sh,
                        ch,
                        ALPHA_ARRAY_DIM as usize,
                        &mut dst,
                    );
                }
                dst
            })
            .collect();

        // Decode & downsample GI albedo textures in parallel on CPU via rayon!
        let albedo_slices_cpu: Vec<Vec<u8>> = albedo_list
            .par_iter()
            .map(|&tex_id| {
                let mut dst = vec![180u8; (GI_ALBEDO_ARRAY_DIM * GI_ALBEDO_ARRAY_DIM * 4) as usize];
                if let Ok(t) = scene.load_texture_data(tex_id) {
                    downsample_rgba_box(
                        &t.rgba,
                        t.width as usize,
                        t.height as usize,
                        GI_ALBEDO_ARRAY_DIM as usize,
                        &mut dst,
                    );
                }
                dst
            })
            .collect();

        let alpha_arr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rt_alpha_mask_arr"),
            size: wgpu::Extent3d {
                width: ALPHA_ARRAY_DIM,
                height: ALPHA_ARRAY_DIM,
                depth_or_array_layers: alpha_layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (i, slice) in alpha_slices_cpu.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &alpha_arr_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: i as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                slice,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ALPHA_ARRAY_DIM),
                    rows_per_image: Some(ALPHA_ARRAY_DIM),
                },
                wgpu::Extent3d {
                    width: ALPHA_ARRAY_DIM,
                    height: ALPHA_ARRAY_DIM,
                    depth_or_array_layers: 1,
                },
            );
            if (i + 1) % 32 == 0 {
                queue.submit(std::iter::empty());
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
            }
        }
        queue.submit(std::iter::empty());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let gi_albedo_arr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rt_gi_albedo_arr"),
            size: wgpu::Extent3d {
                width: GI_ALBEDO_ARRAY_DIM,
                height: GI_ALBEDO_ARRAY_DIM,
                depth_or_array_layers: albedo_layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (i, slice) in albedo_slices_cpu.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &gi_albedo_arr_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: i as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                slice,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(GI_ALBEDO_ARRAY_DIM * 4),
                    rows_per_image: Some(GI_ALBEDO_ARRAY_DIM),
                },
                wgpu::Extent3d {
                    width: GI_ALBEDO_ARRAY_DIM,
                    height: GI_ALBEDO_ARRAY_DIM,
                    depth_or_array_layers: 1,
                },
            );
            if (i + 1) % 64 == 0 {
                queue.submit(std::iter::empty());
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
            }
        }
        queue.submit(std::iter::empty());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let alpha_arr_view = alpha_arr_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let gi_albedo_arr_view = gi_albedo_arr_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        // 2. Global 4096x4096 Landscape Albedo Map (populated by MapRenderer::bake_global_landscape_albedo!)
        let global_ls_albedo_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rt_global_ls_albedo"),
            size: wgpu::Extent3d {
                width: tile_dim * 2,
                height: tile_dim * 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let global_ls_albedo_view =
            global_ls_albedo_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 3. Build RtMaterialGpu table
        let mut rt_mats = Vec::with_capacity(scene.materials.len().max(1));
        for m in &scene.materials {
            let albedo_slice = albedo_map.get(&m.base_color_tex).copied().unwrap_or(-1);
            let alpha_slice = if m.use_opacity {
                let key = if m.opacity_tex != INVALID_ID {
                    (m.opacity_tex, false)
                } else {
                    (m.base_color_tex, true)
                };
                alpha_map.get(&key).copied().unwrap_or(-1)
            } else {
                -1
            };
            let mut flags = 0u32;
            if m.use_opacity && alpha_slice >= 0 {
                flags |= 1 << 0;
            }
            if m.is_foliage {
                flags |= 1 << 1;
            }
            if m.is_glass {
                flags |= 1 << 2;
            }
            if m.has_moss_top {
                flags |= 1 << 3;
            }
            if m.skip_render {
                flags |= 1 << 4;
            }
            let cutoff = if m.is_foliage {
                m.alpha_cutoff.clamp(0.18, 0.36)
            } else {
                m.alpha_cutoff.clamp(0.05, 0.90)
            };
            rt_mats.push(RtMaterialGpu {
                base_color: [
                    m.base_color[0],
                    m.base_color[1],
                    m.base_color[2],
                    m.subsurface_amount,
                ],
                albedo_slice,
                alpha_slice,
                alpha_cutoff: cutoff,
                uv_scale: m.uv_scale.max(0.01),
                flags: [flags, m.desaturation.to_bits(), 0, 0],
            });
        }
        if rt_mats.is_empty() {
            rt_mats.push(RtMaterialGpu::zeroed());
        }

        let mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt_materials_buf"),
            contents: bytemuck::cast_slice(&rt_mats),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let ov = scene.material_overrides();
        let dummy_ov = [INVALID_ID; 4];
        let ov_slice: &[u32] = if ov.is_empty() { &dummy_ov } else { ov };
        let overrides_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt_overrides_buf"),
            contents: bytemuck::cast_slice(ov_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Pre-allocate unified RT attribute mega-buffers (70.9 MB total VRAM!)
        let rt_uvs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_uvs_buf"),
            size: (TOTAL_UV_CAP as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rt_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_indices_buf"),
            size: (TOTAL_IDX_CAP as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rt_sections_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_sections_buf"),
            size: (TOTAL_SEC_CAP as u64) * std::mem::size_of::<RtSectionGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rt_inst_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_inst_meta_buf"),
            size: (RT_MAX_TLAS_INSTANCES as u64) * std::mem::size_of::<RtInstanceMetaGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let rt_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rt_repeat_linear_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // 4. Create persistent reusable TLAS (`vertex_return` enabled!)
        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("rt_world_tlas"),
            max_instances: RT_MAX_TLAS_INSTANCES,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                | wgpu::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });

        // Build once immediately (empty) so Vulkan TLAS handle is valid before first render
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rt_init_tlas_enc"),
            });
            enc.build_acceleration_structures(std::iter::empty(), [&tlas]);
            queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }

        // 5. Bind Group Layout & Bind Group shared by rt_pathtrace.wgsl AND rt_water shader!
        let vis = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT;
        let rt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_scene_bgl"),
            entries: &[
                // 0: TLAS
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vis,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: true,
                    },
                    count: None,
                },
                // 1: rt_materials
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 2: rt_sections
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 3: rt_inst_meta
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 4: rt_overrides
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 5: rt_uvs (packed f16x2 as u32)
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 6: rt_indices (u32)
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 7: alpha_mask_arr (512x512xN R8Unorm)
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // 8: gi_albedo_arr (128x128xN Rgba8UnormSrgb)
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // 9: global_ls_albedo (4096x4096 Rgba8UnormSrgb)
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 10: global_height_tex (4096x4096 R32Float for distant mountain shadow fallback!)
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 11: repeat linear sampler (for alpha/albedo arrays)
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: vis,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // 12: clamp linear sampler (for global height/landscape albedo)
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: vis,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let rt_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt_scene_bg"),
            layout: &rt_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tlas.as_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rt_sections_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: rt_inst_meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: overrides_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: rt_uvs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: rt_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&alpha_arr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&gi_albedo_arr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&global_ls_albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(global_height_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::Sampler(&rt_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::Sampler(clamp_sampler),
                },
            ],
        });

        println!(
            "[RT] Hardware Ray-Tracing scene initialized in {:.2}s (alpha_arr={:.1} MB, albedo_arr={:.1} MB, attr_pool=71 MB).",
            t0.elapsed().as_secs_f32(),
            (ALPHA_ARRAY_DIM as f64 * ALPHA_ARRAY_DIM as f64 * alpha_layers as f64) / 1048576.0,
            (GI_ALBEDO_ARRAY_DIM as f64 * GI_ALBEDO_ARRAY_DIM as f64 * 4.0 * albedo_layers as f64)
                / 1048576.0,
        );

        Ok(Self {
            tile_dim,
            rt_bgl,
            rt_bg,
            tlas,
            prev_tlas_count: 0,
            _alpha_arr_tex: alpha_arr_tex,
            _gi_albedo_arr_tex: gi_albedo_arr_tex,
            global_ls_albedo_tex,
            global_ls_albedo_view,
            _rt_sampler: rt_sampler,
            _mat_buf: mat_buf,
            _overrides_buf: overrides_buf,
            rt_uvs_buf,
            rt_indices_buf,
            rt_sections_buf,
            rt_inst_meta_buf,
            static_blases: HashMap::new(),
            static_uv_cursor: 0,
            static_idx_cursor: 0,
            static_sec_cursor: 0,
            spline_uv_cursor: STATIC_UV_CAP,
            spline_idx_cursor: STATIC_IDX_CAP,
            spline_sec_cursor: STATIC_SEC_CAP,
            active_block: None,
            blas_builds_total: 0,
            tlas_builds_total: 0,
        })
    }

    // Keep blocks near 1 km across. Four medium tiles span 3 km, enough to
    // exhaust the TLAS in dense forest and cut off shadows at block edges.
    fn block_span(tile_span: f32) -> f32 {
        if tile_span <= 25_000.0 {
            tile_span * 4.0
        } else if tile_span <= 50_000.0 {
            tile_span * 2.0
        } else {
            tile_span
        }
    }

    // A preview can pan anywhere within a block or change its sun direction.
    // Neither the old bounds nor the old up-light margin are then sufficient.
    fn block_key(
        &self, scene: &Scene, x: f32, y: f32, span: f32, sun: [f32; 3],
    ) -> (BlockKey, f32, f32, f32) {
        let size = if self.tile_dim == crate::lighting_preview::SIDE { span } else { Self::block_span(span) };
        let [ox, oy, _] = scene.manifest.world_min;
        let bx = ((x + 0.5 * span - ox) / size).floor() as i32;
        let by = ((y + 0.5 * span - oy) / size).floor() as i32;
        let ax = if size == span { x } else { ox + bx as f32 * size };
        let ay = if size == span { y } else { oy + by as f32 * size };
        let key = BlockKey {
            bx, by, span_cm: size.round() as i32,
            anchor: [ax.to_bits(), ay.to_bits()],
            sun: sun.map(f32::to_bits),
        };
        (key, ax, ay, size)
    }

    pub fn will_rebuild_block(
        &self,
        scene: &Scene,
        tile_min_x: f32,
        tile_min_y: f32,
        tile_max_x: f32,
        tile_max_y: f32,
        sun: [f32; 3],
    ) -> bool {
        let span = (tile_max_x - tile_min_x).max(tile_max_y - tile_min_y);
        let (key, ..) = self.block_key(scene, tile_min_x, tile_min_y, span, sun);
        self.active_block
            .as_ref()
            .map(|b| b.key != key)
            .unwrap_or(true)
    }

    /// Ensures the block's static world BLASes + Landscape Patch BLAS are cached & populated in TLAS[0..static],
    /// then incrementally patches ONLY the trailing local UE5 grass slice [static..total].
    /// Caller records `encoder.build_acceleration_structures(empty, [&rt_scene.tlas])` inside the tile's main encoder!
    pub fn prepare_tile_tlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        tile_min_x: f32,
        tile_min_y: f32,
        tile_max_x: f32,
        tile_max_y: f32,
        sun_dir: [f32; 3],
        local_grass: &[InstanceRecordBin],
    ) -> Result<usize> {
        let tile_span = (tile_max_x - tile_min_x).max(tile_max_y - tile_min_y);
        let is_wide_preview = tile_span > 100_000.0; // > 1 km = overview/preview mode

        let (key, b_min_x, b_min_y, block_span) =
            self.block_key(scene, tile_min_x, tile_min_y, tile_span, sun_dir);
        let (bx, by) = (key.bx, key.by);

        let need_rebuild_block = self
            .active_block
            .as_ref()
            .map(|b| b.key != key)
            .unwrap_or(true);

        let max_cap = RT_MAX_TLAS_INSTANCES as usize;

        if need_rebuild_block {
            // Clear old TLAS references BEFORE dropping previous block's spline/landscape BLASes!
            if self.prev_tlas_count > 0 {
                let clear_end = self.prev_tlas_count.min(max_cap);
                if let Some(sl) = self.tlas.get_mut_slice(0..clear_end) {
                    sl.fill(None);
                }
                self.prev_tlas_count = 0;
            }
            self.active_block = None;

            self.spline_uv_cursor = STATIC_UV_CAP;
            self.spline_idx_cursor = STATIC_IDX_CAP;
            self.spline_sec_cursor = STATIC_SEC_CAP;

            let b_max_x = b_min_x + block_span;
            let b_max_y = b_min_y + block_span;

            let [q_min_x, q_min_y, q_max_x, q_max_y] = shadow_bounds(
                b_min_x, b_min_y, b_max_x, b_max_y, sun_dir, is_wide_preview,
            );

            let mut inst_ids = scene.query_instances(q_min_x, q_min_y, q_max_x, q_max_y, false);

            // Filter before budgeting. If a region still overflows, retain
            // prominent casters across the entire block, independent of file order.
            let insts_all = scene.instances();
            inst_ids.retain(|&idx| {
                let rec = &insts_all[idx as usize];
                (!is_wide_preview || rec.flags & FLAG_IS_GRASS == 0)
                    && scene.instance_casts_rt_shadow(rec)
            });
            let budget = if is_wide_preview { 220_000 } else { max_cap - 2 };
            if inst_ids.len() > budget {
                println!("[RT] Shadow detail for region ({bx},{by}): using the largest {budget} of {} casters.", inst_ids.len());
                let mut scored: Vec<(u32, f32)> = inst_ids
                    .iter()
                    .filter_map(|&idx| {
                        let rec = &insts_all[idx as usize];
                        let hdr = scene.mesh_header(rec.mesh_id)?;
                        let ex = (hdr.bounds_max[0] - hdr.bounds_min[0]) * 0.5;
                        let ey = (hdr.bounds_max[1] - hdr.bounds_min[1]) * 0.5;
                        let ez = (hdr.bounds_max[2] - hdr.bounds_min[2]) * 0.5;
                        let sx = (rec.row0[0] * rec.row0[0]
                            + rec.row1[0] * rec.row1[0]
                            + rec.row2[0] * rec.row2[0])
                            .sqrt();
                        let sy = (rec.row0[1] * rec.row0[1]
                            + rec.row1[1] * rec.row1[1]
                            + rec.row2[1] * rec.row2[1])
                            .sqrt();
                        let rad = (ex * sx).max(ey * sy).max(ez * sx.max(sy));
                        Some((idx, rad))
                    })
                    .collect();
                if scored.len() > budget {
                    scored.select_nth_unstable_by(budget, |a, b| {
                        b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
                    });
                    scored.truncate(budget);
                }
                inst_ids = scored.into_iter().map(|(idx, _)| idx).collect();
            }

            let ls_step = crate::renderer::landscape_step(
                (tile_max_x - tile_min_x) / self.tile_dim as f32,
            );
            let ls_blas = if let Some((ls_pos, ls_idx)) =
                scene.build_landscape_rt_geometry(q_min_x, q_min_y, q_max_x, q_max_y, ls_step)
            {
                Some(self.build_landscape_blas(device, queue, &ls_pos, &ls_idx))
            } else {
                None
            };

            // Collect unique static & spline meshes needed by this block (respecting UE5 CastShadow & skipping flat road/paint decals!)
            let mut needed_static: Vec<u32> = Vec::new();
            let mut needed_spline: Vec<u32> = Vec::new();
            for &idx in &inst_ids {
                let rec = &insts_all[idx as usize];
                let mid = rec.mesh_id;
                if (mid & SPLINE_MESH_BIT) != 0 {
                    needed_spline.push(mid);
                } else if !self.static_blases.contains_key(&mid) {
                    needed_static.push(mid);
                }
            }
            needed_static.sort_unstable();
            needed_static.dedup();
            needed_spline.sort_unstable();
            needed_spline.dedup();

            // Load & build missing static mesh BLASes (cached permanently!)
            self.build_static_mesh_blases(device, queue, scene, &needed_static)?;

            // Load & build this block's spline mesh BLASes
            let mut spline_blases = HashMap::with_capacity(needed_spline.len());
            self.build_spline_mesh_blases(
                device,
                queue,
                scene,
                &needed_spline,
                &mut spline_blases,
            )?;

            // Populate self.tlas[0..static_tlas_count] & upload static_inst_meta once per block.
            let mut static_inst_meta = Vec::with_capacity(inst_ids.len());
            let mut static_tlas_count = 0usize;
            {
                let dst = self
                    .tlas
                    .get_mut_slice(0..max_cap)
                    .context("TLAS slice out of bounds")?;

                if let Some(ref lb) = ls_blas {
                    dst[0] = Some(wgpu::TlasInstance::new(
                        lb,
                        [
                            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                        ],
                        RT_LANDSCAPE_CUSTOM_DATA,
                        0x01,
                    ));
                    static_tlas_count = 1;
                }

                for &idx in &inst_ids {
                    let rec = &insts_all[idx as usize];
                    let entry_opt = if (rec.mesh_id & SPLINE_MESH_BIT) != 0 {
                        spline_blases.get(&rec.mesh_id).and_then(|o| o.as_ref())
                    } else {
                        self.static_blases.get(&rec.mesh_id).and_then(|o| o.as_ref())
                    };
                    let Some(entry) = entry_opt else { continue };
                    let custom_id = static_inst_meta.len() as u32;
                    static_inst_meta.push(RtInstanceMetaGpu {
                        section_base: entry.section_base,
                        override_offset: rec.override_offset,
                        override_count: rec.override_count as u32,
                        flags: rec.flags as u32,
                    });
                    dst[static_tlas_count] = Some(wgpu::TlasInstance::new(
                        &entry.blas,
                        [
                            rec.row0[0],
                            rec.row0[1],
                            rec.row0[2],
                            rec.row0[3],
                            rec.row1[0],
                            rec.row1[1],
                            rec.row1[2],
                            rec.row1[3],
                            rec.row2[0],
                            rec.row2[1],
                            rec.row2[2],
                            rec.row2[3],
                        ],
                        custom_id,
                        0x01, // World geometry: hit by BOTH shadow rays (0x03) and GI bounce rays (0x01)!
                    ));
                    static_tlas_count += 1;
                }
            }
            let static_meta_count = static_inst_meta.len();
            if !static_inst_meta.is_empty() {
                queue.write_buffer(
                    &self.rt_inst_meta_buf,
                    0,
                    bytemuck::cast_slice(&static_inst_meta),
                );
            }
            self.prev_tlas_count = static_tlas_count;

            self.active_block = Some(CachedBlock {
                key,
                _ls_blas: ls_blas,
                _spline_blases: spline_blases,
                static_tlas_count,
                static_meta_count,
            });
        }

        // Ensure all static grass mesh BLASes used by `local_grass` exist in permanent cache!
        if !local_grass.is_empty() {
            let mut missing_grass: Vec<u32> = Vec::new();
            for g in local_grass {
                if !self.static_blases.contains_key(&g.mesh_id) {
                    missing_grass.push(g.mesh_id);
                }
            }
            if !missing_grass.is_empty() {
                missing_grass.sort_unstable();
                missing_grass.dedup();
                self.build_static_mesh_blases(device, queue, scene, &missing_grass)?;
            }
        }

        // Incrementally patch ONLY the trailing grass range [static_tlas_count..total_tlas]!
        // Zero cloning of the 100k+ static world instances & zero re-upload of static_inst_meta!
        let (static_tlas_count, static_meta_count) = {
            let block = self.active_block.as_ref().unwrap();
            (block.static_tlas_count, block.static_meta_count)
        };
        let mut grass_meta: Vec<RtInstanceMetaGpu> = Vec::with_capacity(if is_wide_preview {
            0
        } else {
            local_grass.len()
        });
        let mut total_tlas = static_tlas_count;
        {
            let dst = self
                .tlas
                .get_mut_slice(static_tlas_count..max_cap)
                .context("TLAS grass slice out of bounds")?;

            if !is_wide_preview {
                // Spread a limited grass budget over the whole tile.
                let count = local_grass.len().min(max_cap - static_tlas_count);
                for i in 0..count {
                    let g = &local_grass[i * local_grass.len() / count];
                    let Some(Some(entry)) = self.static_blases.get(&g.mesh_id) else {
                        continue;
                    };
                    let custom_id = (static_meta_count + grass_meta.len()) as u32;
                    if custom_id >= RT_LANDSCAPE_CUSTOM_DATA - 1 {
                        break;
                    }
                    grass_meta.push(RtInstanceMetaGpu {
                        section_base: entry.section_base,
                        override_offset: g.override_offset,
                        override_count: g.override_count as u32,
                        flags: g.flags as u32,
                    });
                    dst[total_tlas - static_tlas_count] = Some(wgpu::TlasInstance::new(
                        &entry.blas,
                        [
                            g.row0[0], g.row0[1], g.row0[2], g.row0[3], g.row1[0], g.row1[1],
                            g.row1[2], g.row1[3], g.row2[0], g.row2[1], g.row2[2], g.row2[3],
                        ],
                        custom_id,
                        0x02,
                    ));
                    total_tlas += 1;
                }
            }

            // Clear any leftover tail grass instances from previous tile
            if self.prev_tlas_count > total_tlas {
                let clear_start = total_tlas - static_tlas_count;
                let clear_end = self.prev_tlas_count.min(max_cap) - static_tlas_count;
                if clear_end > clear_start {
                    dst[clear_start..clear_end].fill(None);
                }
            }
        }
        self.prev_tlas_count = total_tlas;

        if !grass_meta.is_empty() {
            let byte_off = (static_meta_count * std::mem::size_of::<RtInstanceMetaGpu>()) as u64;
            queue.write_buffer(
                &self.rt_inst_meta_buf,
                byte_off,
                bytemuck::cast_slice(&grass_meta),
            );
        }

        self.tlas_builds_total += 1;
        Ok(total_tlas)
    }

    fn build_landscape_blas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        positions: &[[f32; 3]],
        indices: &[u32],
    ) -> wgpu::Blas {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt_ls_vb"),
            contents: bytemuck::cast_slice(positions),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt_ls_ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: positions.len() as u32,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(indices.len() as u32),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("rt_ls_blas"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                    | wgpu::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size_desc.clone()],
            },
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rt_ls_blas_enc"),
        });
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
            std::iter::empty(),
        );
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        vb.destroy();
        ib.destroy();
        self.blas_builds_total += 1;
        blas
    }

    fn build_static_mesh_blases(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        mesh_ids: &[u32],
    ) -> Result<()> {
        if mesh_ids.is_empty() {
            return Ok(());
        }
        // Load mesh files in parallel from disk!
        let loaded: Vec<(u32, Option<LoadedMeshData>)> = mesh_ids
            .par_iter()
            .map(|&mid| (mid, scene.load_mesh_data(mid).ok()))
            .collect();

        self.build_blas_batch(device, queue, scene, loaded, false, None)
    }

    fn build_spline_mesh_blases(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        mesh_ids: &[u32],
        dst_map: &mut HashMap<u32, Option<MeshBlasEntry>>,
    ) -> Result<()> {
        if mesh_ids.is_empty() {
            return Ok(());
        }
        let loaded: Vec<(u32, Option<LoadedMeshData>)> = mesh_ids
            .par_iter()
            .map(|&mid| (mid, scene.load_mesh_data(mid).ok()))
            .collect();

        self.build_blas_batch(device, queue, scene, loaded, true, Some(dst_map))
    }

    fn build_blas_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        loaded: Vec<(u32, Option<LoadedMeshData>)>,
        is_spline: bool,
        mut spline_dst: Option<&mut HashMap<u32, Option<MeshBlasEntry>>>,
    ) -> Result<()> {
        struct PendingMesh {
            mesh_id: u32,
            vb: wgpu::Buffer,
            ib: wgpu::Buffer,
            blas: wgpu::Blas,
            size_descs: Vec<wgpu::BlasTriangleGeometrySizeDescriptor>,
            first_indices: Vec<u32>,
            section_base: u32,
            section_count: u32,
        }

        // Batch BLAS builds in chunks of 64 so temporary staging VB/IBs stay tiny (~8 MB)!
        for chunk in loaded.chunks(64) {
            let mut pending: Vec<PendingMesh> = Vec::with_capacity(chunk.len());

            for (mesh_id, data_opt) in chunk {
                let Some(data) = data_opt else {
                    if let Some(ref mut map) = spline_dst {
                        map.insert(*mesh_id, None);
                    } else {
                        self.static_blases.insert(*mesh_id, None);
                    }
                    continue;
                };
                if data.vertices.is_empty() || data.indices.is_empty() {
                    if let Some(ref mut map) = spline_dst {
                        map.insert(*mesh_id, None);
                    } else {
                        self.static_blases.insert(*mesh_id, None);
                    }
                    continue;
                }

                // Filter out glass, water, and skip_render sections from BLAS so sunlight streams through Dome skylights!
                let mut size_descs = Vec::new();
                let mut first_indices = Vec::new();
                let mut rt_secs = Vec::new();

                let (uv_cap, idx_cap, sec_cap) = if is_spline {
                    (TOTAL_UV_CAP, TOTAL_IDX_CAP, TOTAL_SEC_CAP)
                } else {
                    (STATIC_UV_CAP, STATIC_IDX_CAP, STATIC_SEC_CAP)
                };
                let (uv_cur, idx_cur, sec_cur) = if is_spline {
                    (
                        &mut self.spline_uv_cursor,
                        &mut self.spline_idx_cursor,
                        &mut self.spline_sec_cursor,
                    )
                } else {
                    (
                        &mut self.static_uv_cursor,
                        &mut self.static_idx_cursor,
                        &mut self.static_sec_cursor,
                    )
                };

                let vert_count = data.vertices.len() as u32;
                let idx_count = data.indices.len() as u32;
                let fits_attrs =
                    *uv_cur + vert_count <= uv_cap && *idx_cur + idx_count <= idx_cap;

                let mesh_uv_base = if fits_attrs {
                    let base = *uv_cur;
                    *uv_cur += vert_count;
                    base
                } else {
                    u32::MAX
                };
                let mesh_idx_base = if fits_attrs {
                    let base = *idx_cur;
                    *idx_cur += idx_count;
                    base
                } else {
                    u32::MAX
                };

                for sec in &data.sections {
                    if sec.index_count < 3 {
                        continue;
                    }
                    let slot = sec.material_slot as usize;
                    let def_mat_id = data
                        .default_materials
                        .get(slot)
                        .copied()
                        .unwrap_or(INVALID_ID);
                    let mat_entry = scene.materials.get(def_mat_id as usize);

                    // Skip glass, water, and invisible collision/decal sections in RT BLAS!
                    if let Some(me) = mat_entry {
                        if me.skip_render || me.is_glass || me.water_kind != 0 {
                            continue;
                        }
                    }

                    // Mark opaque unless default material uses opacity (or any override might, e.g. foliage meshes using foliage mats).
                    // Note: opaque meshes get hardware-accelerated zero-shader intersection!
                    let is_masked = mat_entry.map(|me| me.use_opacity).unwrap_or(false);
                    let geom_flags = if is_masked {
                        wgpu::AccelerationStructureGeometryFlags::empty()
                    } else {
                        wgpu::AccelerationStructureGeometryFlags::OPAQUE
                    };

                    size_descs.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        vertex_count: vert_count,
                        index_format: Some(wgpu::IndexFormat::Uint32),
                        index_count: Some(sec.index_count),
                        flags: geom_flags,
                    });
                    first_indices.push(sec.first_index);
                    rt_secs.push(RtSectionGpu {
                        material_slot: sec.material_slot,
                        default_mat_id: def_mat_id,
                        index_offset: if mesh_idx_base != u32::MAX {
                            mesh_idx_base + sec.first_index
                        } else {
                            u32::MAX
                        },
                        vertex_offset: mesh_uv_base,
                    });
                }

                if size_descs.is_empty() || *sec_cur + (rt_secs.len() as u32) > sec_cap {
                    if let Some(ref mut map) = spline_dst {
                        map.insert(*mesh_id, None);
                    } else {
                        self.static_blases.insert(*mesh_id, None);
                    }
                    continue;
                }

                let section_base = *sec_cur;
                *sec_cur += rt_secs.len() as u32;

                // Upload packed f16x2 UVs, indices, and section metadata to unified RT pool!
                if mesh_uv_base != u32::MAX && mesh_idx_base != u32::MAX {
                    let packed_uvs: Vec<u32> = data
                        .vertices
                        .iter()
                        .map(|v| pack_uv_f16x2(v.uv[0], v.uv[1]))
                        .collect();
                    queue.write_buffer(
                        &self.rt_uvs_buf,
                        (mesh_uv_base as u64) * 4,
                        bytemuck::cast_slice(&packed_uvs),
                    );
                    queue.write_buffer(
                        &self.rt_indices_buf,
                        (mesh_idx_base as u64) * 4,
                        bytemuck::cast_slice(&data.indices),
                    );
                }
                queue.write_buffer(
                    &self.rt_sections_buf,
                    (section_base as u64) * std::mem::size_of::<RtSectionGpu>() as u64,
                    bytemuck::cast_slice(&rt_secs),
                );

                // Temporary tightly-packed position-only VB + IB for BLAS build
                let positions: Vec<[f32; 3]> = data.vertices.iter().map(|v| v.pos).collect();
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rt_tmp_vb"),
                    contents: bytemuck::cast_slice(&positions),
                    usage: wgpu::BufferUsages::BLAS_INPUT,
                });
                let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rt_tmp_ib"),
                    contents: bytemuck::cast_slice(&data.indices),
                    usage: wgpu::BufferUsages::BLAS_INPUT,
                });

                let blas = device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some("rt_mesh_blas"),
                        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                            | wgpu::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: size_descs.clone(),
                    },
                );

                pending.push(PendingMesh {
                    mesh_id: *mesh_id,
                    vb,
                    ib,
                    blas,
                    size_descs,
                    first_indices,
                    section_base,
                    section_count: rt_secs.len() as u32,
                });
            }

            if !pending.is_empty() {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rt_blas_batch_enc"),
                });
                {
                    let entries: Vec<wgpu::BlasBuildEntry<'_>> = pending
                        .iter()
                        .map(|pm| {
                            let geoms: Vec<wgpu::BlasTriangleGeometry<'_>> = pm
                                .size_descs
                                .iter()
                                .zip(pm.first_indices.iter())
                                .map(|(sd, &fi)| wgpu::BlasTriangleGeometry {
                                    size: sd,
                                    vertex_buffer: &pm.vb,
                                    first_vertex: 0,
                                    vertex_stride: 12,
                                    index_buffer: Some(&pm.ib),
                                    first_index: Some(fi),
                                    transform_buffer: None,
                                    transform_buffer_offset: None,
                                })
                                .collect();
                            wgpu::BlasBuildEntry {
                                blas: &pm.blas,
                                geometry: wgpu::BlasGeometries::TriangleGeometries(geoms),
                            }
                        })
                        .collect();
                    enc.build_acceleration_structures(entries.iter(), std::iter::empty());
                }
                queue.submit([enc.finish()]);
                let _ = device.poll(wgpu::PollType::wait_indefinitely());

                for pm in pending {
                    pm.vb.destroy();
                    pm.ib.destroy();
                    let entry = MeshBlasEntry {
                        blas: pm.blas,
                        section_base: pm.section_base,
                        section_count: pm.section_count,
                    };
                    if let Some(ref mut map) = spline_dst {
                        map.insert(pm.mesh_id, Some(entry));
                    } else {
                        self.static_blases.insert(pm.mesh_id, Some(entry));
                    }
                    self.blas_builds_total += 1;
                }
            }
        }
        Ok(())
    }

    pub fn stats_summary(&self) -> (usize, u64, u64) {
        (
            self.static_blases.len(),
            self.blas_builds_total,
            self.tlas_builds_total,
        )
    }
}

fn downsample_channel_box(
    src_rgba: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    dim: usize,
    dst: &mut [u8],
) {
    if sw == 0 || sh == 0 {
        return;
    }
    let sx_scale = sw as f32 / dim as f32;
    let sy_scale = sh as f32 / dim as f32;
    for y in 0..dim {
        let y0 = ((y as f32) * sy_scale).floor() as usize;
        let y1 = (((y + 1) as f32) * sy_scale).ceil() as usize;
        let y0 = y0.min(sh - 1);
        let y1 = y1.max(y0 + 1).min(sh);
        for x in 0..dim {
            let x0 = ((x as f32) * sx_scale).floor() as usize;
            let x1 = (((x + 1) as f32) * sx_scale).ceil() as usize;
            let x0 = x0.min(sw - 1);
            let x1 = x1.max(x0 + 1).min(sw);
            let mut sum = 0u32;
            let mut cnt = 0u32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    sum += src_rgba[(row + sx) * 4 + ch] as u32;
                    cnt += 1;
                }
            }
            dst[y * dim + x] = (sum / cnt.max(1)).min(255) as u8;
        }
    }
}

fn downsample_rgba_box(src_rgba: &[u8], sw: usize, sh: usize, dim: usize, dst: &mut [u8]) {
    if sw == 0 || sh == 0 {
        return;
    }
    let sx_scale = sw as f32 / dim as f32;
    let sy_scale = sh as f32 / dim as f32;
    for y in 0..dim {
        let y0 = ((y as f32) * sy_scale).floor() as usize;
        let y1 = (((y + 1) as f32) * sy_scale).ceil() as usize;
        let y0 = y0.min(sh - 1);
        let y1 = y1.max(y0 + 1).min(sh);
        for x in 0..dim {
            let x0 = ((x as f32) * sx_scale).floor() as usize;
            let x1 = (((x + 1) as f32) * sx_scale).ceil() as usize;
            let x0 = x0.min(sw - 1);
            let x1 = x1.max(x0 + 1).min(sw);
            let mut r_w = 0.0f32;
            let mut g_w = 0.0f32;
            let mut b_w = 0.0f32;
            let mut w_sum = 0.0f32;
            let mut r_all = 0.0f32;
            let mut g_all = 0.0f32;
            let mut b_all = 0.0f32;
            let mut a_sum = 0u32;
            let mut cnt = 0u32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    let o = (row + sx) * 4;
                    let lr = crate::gpu_cache::srgb_u8_to_lin(src_rgba[o]);
                    let lg = crate::gpu_cache::srgb_u8_to_lin(src_rgba[o + 1]);
                    let lb = crate::gpu_cache::srgb_u8_to_lin(src_rgba[o + 2]);
                    let a = src_rgba[o + 3];
                    r_all += lr;
                    g_all += lg;
                    b_all += lb;
                    a_sum += a as u32;
                    cnt += 1;
                    // Opaque-alpha weighting eliminates black alpha=0 background bleed on foliage bounce GI!
                    if a > 16 {
                        let wf = a as f32 * (1.0 / 255.0);
                        r_w += lr * wf;
                        g_w += lg * wf;
                        b_w += lb * wf;
                        w_sum += wf;
                    }
                }
            }
            let (fr, fg, fb) = if w_sum > 1e-4 {
                (r_w / w_sum, g_w / w_sum, b_w / w_sum)
            } else {
                let inv = 1.0 / (cnt.max(1) as f32);
                (r_all * inv, g_all * inv, b_all * inv)
            };
            let cnt_u = cnt.max(1);
            let o = (y * dim + x) * 4;
            dst[o] = crate::gpu_cache::lin_to_srgb_u8(fr);
            dst[o + 1] = crate::gpu_cache::lin_to_srgb_u8(fg);
            dst[o + 2] = crate::gpu_cache::lin_to_srgb_u8(fb);
            dst[o + 3] = ((a_sum + cnt_u / 2) / cnt_u).min(255) as u8;
        }
    }
}

/// Exact IEEE-754 float32 -> float16 conversion matching WGSL `unpack2x16float`.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        // Inf or NaN
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - h_exp + 13);
        return sign | (m as u16);
    }
    sign | ((h_exp as u16) << 10) | ((mant >> 13) as u16)
}

#[inline]
pub fn pack_uv_f16x2(u: f32, v: f32) -> u32 {
    let hu = f32_to_f16(u.clamp(-65000.0, 65000.0)) as u32;
    let hv = f32_to_f16(v.clamp(-65000.0, 65000.0)) as u32;
    hu | (hv << 16)
}

#[cfg(test)]
mod block_tests {
    #[test]
    fn low_light_reaches_offscreen_casters_in_the_correct_direction() {
        let low = super::shadow_bounds(0., 0., 45_000., 45_000., [-0.98, 0., 0.19], false);
        let high = super::shadow_bounds(0., 0., 45_000., 45_000., [-0.6, 0., 0.8], false);
        assert!(low[0] < -60_000. && low[0] < high[0]);
        assert_eq!(low[2], high[2]);
        assert_eq!(low[3], high[3]);
    }

    #[test]
    fn shadow_blocks_stay_local_at_all_map_sizes() {
        for (grid, tiles) in [(75, 4), (38, 2), (16, 1), (4, 1)] {
            let span = 1_219_200.0 / grid as f32;
            assert_eq!(super::RtScene::block_span(span), span * tiles as f32);
        }
    }
}
