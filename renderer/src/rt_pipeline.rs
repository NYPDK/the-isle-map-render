use crate::renderer::{CameraUniforms, GpuInstance, MSAA_SAMPLES};
use crate::rt_scene::RtScene;
use crate::scene::{LandscapeVertex, MeshVertexBin, Scene};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

pub const GUARD_PX: u32 = 32;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PtUniformsGpu {
    pub world_origin_step: [f32; 4],
    pub depth_range_px: [f32; 4],
    pub sun_dir_samples: [f32; 4],
    pub sun_color_gi_samples: [f32; 4],
    pub landscape_bounds: [f32; 4],
    pub dims_origin: [i32; 4],
    pub extra: [f32; 4], // ocean height (cm), overcast, first row, unused
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DenoiseUniformsGpu {
    pub params: [f32; 4],
    pub dims: [i32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CompositeUniformsGpu {
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub depth_range: [f32; 4],
    pub fog_params: [f32; 4],
}

pub struct RtPipelineBundle {
    pub rt_scene: RtScene,

    // Padded 2112x2112 4x MSAA G-buffer targets
    pub _gb0_tex: wgpu::Texture,
    pub gb0_view: wgpu::TextureView,
    pub _gb1_tex: wgpu::Texture,
    pub gb1_view: wgpu::TextureView,
    pub _gb2_tex: wgpu::Texture,
    pub gb2_view: wgpu::TextureView,
    pub _gbuf_depth_tex: wgpu::Texture,
    pub gbuf_depth_view: wgpu::TextureView,

    // Padded 2112x2112 1x ping-pong irradiance, shadow, and guide buffers
    pub _gi_a_tex: wgpu::Texture,
    pub _gi_b_tex: wgpu::Texture,
    pub _shad_a_tex: wgpu::Texture,
    pub _shad_b_tex: wgpu::Texture,
    pub _guide_tex: wgpu::Texture,

    // Uniform buffers
    pub gbuf_cam_buf: wgpu::Buffer,
    pub gbuf_cam_bg: wgpu::BindGroup,
    pub pt_uni_buf: wgpu::Buffer,
    pub dn_uni_bufs: [wgpu::Buffer; 4],
    pub comp_uni_buf: wgpu::Buffer,

    // Pipelines & persistent bind groups
    pub gbuf_ls_pipe: wgpu::RenderPipeline,
    pub gbuf_mesh_opaque_pipe: wgpu::RenderPipeline,
    pub gbuf_mesh_masked_pipe: wgpu::RenderPipeline,
    pub ls_bake_pipe: wgpu::RenderPipeline,

    pub pt_pipe: wgpu::ComputePipeline,
    pub pt_io_bg: wgpu::BindGroup,

    pub dn_pipe: wgpu::ComputePipeline,
    pub dn_bgs: [wgpu::BindGroup; 4],

    pub comp_pipe: wgpu::RenderPipeline,
    pub comp_bg: wgpu::BindGroup,

    pub rt_water_pipe: wgpu::RenderPipeline,
    pub rt_water_overlay_pipe: wgpu::RenderPipeline,
}

impl RtPipelineBundle {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tile_dim: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        main_shader: &wgpu::ShaderModule,
        cam_bgl: &wgpu::BindGroupLayout,
        mat_bgl: &wgpu::BindGroupLayout,
        _ls_bgl: &wgpu::BindGroupLayout,
        water_scene_bgl: &wgpu::BindGroupLayout,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        global_h_view: &wgpu::TextureView,
        coast_view: &wgpu::TextureView,
        clamp_sampler: &wgpu::Sampler,
        ao_depth_view: &wgpu::TextureView,
        mesh_pl: &wgpu::PipelineLayout,
        ls_main_pl: &wgpu::PipelineLayout,
    ) -> Result<Self> {
        let gbuf_dim = tile_dim + 2 * GUARD_PX;
        let rt_scene = RtScene::new(tile_dim, device, queue, scene, global_h_view, clamp_sampler)?;

        // --- 1. Padded 2112x2112 4x MSAA G-Buffer targets ---
        let mk_gbuf = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: gbuf_dim,
                    height: gbuf_dim,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: MSAA_SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (gb0_tex, gb0_view) = mk_gbuf("rt_gb0_albedo_rough");
        let (gb1_tex, gb1_view) = mk_gbuf("rt_gb1_shade_n_meta");
        let (gb2_tex, gb2_view) = mk_gbuf("rt_gb2_geo_n_ao");
        let gbuf_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rt_gbuf_depth_msaa"),
            size: wgpu::Extent3d {
                width: gbuf_dim,
                height: gbuf_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let gbuf_depth_view = gbuf_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // --- 2. Padded 2112x2112 1x Ping-Pong Storage Textures ---
        let mk_stor = |label: &str, format: wgpu::TextureFormat| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: gbuf_dim,
                    height: gbuf_dim,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (gi_a_tex, gi_a_view) = mk_stor("rt_gi_a", wgpu::TextureFormat::Rgba16Float);
        let (gi_b_tex, gi_b_view) = mk_stor("rt_gi_b", wgpu::TextureFormat::Rgba16Float);
        let (shad_a_tex, shad_a_view) = mk_stor("rt_shad_a", wgpu::TextureFormat::Rgba16Float);
        let (shad_b_tex, shad_b_view) = mk_stor("rt_shad_b", wgpu::TextureFormat::Rgba16Float);
        let (guide_tex, guide_view) = mk_stor("rt_guide", wgpu::TextureFormat::Rgba32Float);

        // --- 3. Padded G-Buffer Camera Uniforms & BindGroup ---
        let gbuf_cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_gbuf_cam_buf"),
            size: std::mem::size_of::<CameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gbuf_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt_gbuf_cam_bg"),
            layout: cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gbuf_cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(global_h_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(ao_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(coast_view),
                },
            ],
        });

        // --- 4. G-Buffer Render Pipelines (3 MRT Rgba16Float + 4x MSAA) ---
        let mesh_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertexBin>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 24,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 40,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Unorm8x4,
                    offset: 48,
                    shader_location: 4,
                },
            ],
        };
        let inst_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 5,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 6,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 7,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 48,
                    shader_location: 8,
                },
            ],
        };
        let ls_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LandscapeVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                },
            ],
        };

        let gbuf_targets = [
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ];
        let depth_state = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let msaa_state = wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let gbuf_ls_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rt_gbuf_ls_pipe"),
            layout: Some(ls_main_pl),
            vertex: wgpu::VertexState {
                module: main_shader,
                entry_point: Some("vs_landscape"),
                buffers: &[Some(ls_vbuf_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: main_shader,
                entry_point: Some("fs_landscape_gbuf"),
                targets: &gbuf_targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_state.clone()),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let ls_bake_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rt_ls_bake_albedo_pipe"),
            layout: Some(ls_main_pl),
            vertex: wgpu::VertexState {
                module: main_shader,
                entry_point: Some("vs_landscape"),
                buffers: &[Some(ls_vbuf_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: main_shader,
                entry_point: Some("fs_landscape_bake_albedo"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let gbuf_mesh_opaque_pipe =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rt_gbuf_mesh_opaque"),
                layout: Some(mesh_pl),
                vertex: wgpu::VertexState {
                    module: main_shader,
                    entry_point: Some("vs_mesh"),
                    buffers: &[
                        Some(mesh_vbuf_layout.clone()),
                        Some(inst_vbuf_layout.clone()),
                    ],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: main_shader,
                    entry_point: Some("fs_mesh_gbuf"),
                    targets: &gbuf_targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(depth_state.clone()),
                multisample: msaa_state,
                multiview_mask: None,
                cache: None,
            });

        let gbuf_mesh_masked_pipe =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rt_gbuf_mesh_masked"),
                layout: Some(mesh_pl),
                vertex: wgpu::VertexState {
                    module: main_shader,
                    entry_point: Some("vs_mesh"),
                    buffers: &[
                        Some(mesh_vbuf_layout.clone()),
                        Some(inst_vbuf_layout.clone()),
                    ],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: main_shader,
                    entry_point: Some("fs_mesh_gbuf"),
                    targets: &gbuf_targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(depth_state.clone()),
                multisample: msaa_state,
                multiview_mask: None,
                cache: None,
            });

        // --- 5. Hardware Path-Tracing Compute Pipeline ---
        let pt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_pathtrace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::RT_PATHTRACE.into()),
        });
        let pt_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_pt_io_bgl"),
            entries: &[
                bgl_uni(0, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d_msaa(1, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d_msaa(2, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d_msaa(3, wgpu::ShaderStages::COMPUTE),
                bgl_depth_msaa(4, wgpu::ShaderStages::COMPUTE),
                bgl_stor2d(5, wgpu::TextureFormat::Rgba16Float),
                bgl_stor2d(6, wgpu::TextureFormat::Rgba16Float),
                bgl_stor2d(7, wgpu::TextureFormat::Rgba32Float),
            ],
        });
        let pt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_pt_pl"),
            bind_group_layouts: &[Some(&rt_scene.rt_bgl), Some(&pt_io_bgl)],
            immediate_size: 0,
        });
        let pt_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt_pt_pipe"),
            layout: Some(&pt_pl),
            module: &pt_shader,
            entry_point: Some("cs_pathtrace"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pt_uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_pt_uni"),
            size: std::mem::size_of::<PtUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pt_io_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt_pt_io_bg"),
            layout: &pt_io_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pt_uni_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&gb0_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&gb1_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&gb2_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&gbuf_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&gi_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&shad_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&guide_view),
                },
            ],
        });

        // --- 6. Seamless 4-Pass Edge-Stopping À-Trous Denoiser Pipeline ---
        let dn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_denoise_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::RT_DENOISE.into()),
        });
        let dn_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_dn_bgl"),
            entries: &[
                bgl_uni(0, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d_nonfilt(1, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d_nonfilt(2, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d_nonfilt(3, wgpu::ShaderStages::COMPUTE),
                bgl_stor2d(4, wgpu::TextureFormat::Rgba16Float),
                bgl_stor2d(5, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let dn_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_dn_pl"),
            bind_group_layouts: &[Some(&dn_bgl)],
            immediate_size: 0,
        });
        let dn_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt_dn_pipe"),
            layout: Some(&dn_pl),
            module: &dn_shader,
            entry_point: Some("cs_denoise"),
            compilation_options: Default::default(),
            cache: None,
        });
        let dn_uni_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(match i {
                    0 => "rt_dn_uni_0",
                    1 => "rt_dn_uni_1",
                    2 => "rt_dn_uni_2",
                    _ => "rt_dn_uni_3",
                }),
                size: std::mem::size_of::<DenoiseUniformsGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let dn_bgs = std::array::from_fn(|i| {
            let (src_gi, src_sh, dst_gi, dst_sh) = if i % 2 == 0 {
                (&gi_a_view, &shad_a_view, &gi_b_view, &shad_b_view)
            } else {
                (&gi_b_view, &shad_b_view, &gi_a_view, &shad_a_view)
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt_dn_bg"),
                layout: &dn_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: dn_uni_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src_gi),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(src_sh),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&guide_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(dst_gi),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(dst_sh),
                    },
                ],
            })
        });

        // --- 7. Per-MSAA-Sample Physically-Based Composite Pipeline (2048x2048 4x MSAA + Depth Copy) ---
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::RT_COMPOSITE.into()),
        });
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_comp_bgl"),
            entries: &[
                bgl_uni(0, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d_msaa(1, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d_msaa(2, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d_msaa(3, wgpu::ShaderStages::FRAGMENT),
                bgl_depth_msaa(4, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d_nonfilt(5, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d_nonfilt(6, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_comp_pl"),
            bind_group_layouts: &[Some(&comp_bgl)],
            immediate_size: 0,
        });
        let comp_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rt_comp_pipe"),
            layout: Some(&comp_pl),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: Some("vs_composite"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });
        let comp_uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_comp_uni"),
            size: std::mem::size_of::<CompositeUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt_comp_bg"),
            layout: &comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: comp_uni_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&gb0_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&gb1_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&gb2_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&gbuf_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&gi_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&shad_a_view),
                },
            ],
        });

        // --- 8. Hardware RT Water & Architectural Glass Pipeline ---
        let rt_water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_water_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::RT_WATER.into()),
        });
        let rt_water_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_water_pl"),
            bind_group_layouts: &[
                Some(cam_bgl),
                Some(mat_bgl),
                Some(water_scene_bgl),
                Some(&rt_scene.rt_bgl),
            ],
            immediate_size: 0,
        });
        let rt_water_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rt_water_pipe"),
            layout: Some(&rt_water_pl),
            vertex: wgpu::VertexState {
                module: main_shader,
                entry_point: Some("vs_mesh"),
                buffers: &[
                    Some(mesh_vbuf_layout.clone()),
                    Some(inst_vbuf_layout.clone()),
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &rt_water_shader,
                entry_point: Some("fs_water_rt"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_state.clone()),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        // Alpha-blended water overlay pipeline for waterfalls (wk=7) and beach foam splines (wk=6)
        // so frothy cascades and coastal lace blend seamlessly over rendered refracted/reflected water!
        let overlay_depth_state = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState {
                constant: -2,
                slope_scale: -1.0,
                clamp: 0.0,
            },
        };
        let rt_water_overlay_pipe =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rt_water_overlay_pipe"),
                layout: Some(&rt_water_pl),
                vertex: wgpu::VertexState {
                    module: main_shader,
                    entry_point: Some("vs_mesh"),
                    buffers: &[Some(mesh_vbuf_layout), Some(inst_vbuf_layout)],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &rt_water_shader,
                    entry_point: Some("fs_water_rt"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(overlay_depth_state),
                multisample: msaa_state,
                multiview_mask: None,
                cache: None,
            });

        Ok(Self {
            rt_scene,
            _gb0_tex: gb0_tex,
            gb0_view,
            _gb1_tex: gb1_tex,
            gb1_view,
            _gb2_tex: gb2_tex,
            gb2_view,
            _gbuf_depth_tex: gbuf_depth_tex,
            gbuf_depth_view,
            _gi_a_tex: gi_a_tex,
            _gi_b_tex: gi_b_tex,
            _shad_a_tex: shad_a_tex,
            _shad_b_tex: shad_b_tex,
            _guide_tex: guide_tex,
            gbuf_cam_buf,
            gbuf_cam_bg,
            pt_uni_buf,
            dn_uni_bufs,
            comp_uni_buf,
            gbuf_ls_pipe,
            gbuf_mesh_opaque_pipe,
            gbuf_mesh_masked_pipe,
            ls_bake_pipe,
            pt_pipe,
            pt_io_bg,
            dn_pipe,
            dn_bgs,
            comp_pipe,
            comp_bg,
            rt_water_pipe,
            rt_water_overlay_pipe,
        })
    }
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

fn bgl_tex2d_msaa(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: true,
        },
        count: None,
    }
}

fn bgl_depth_msaa(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: true,
        },
        count: None,
    }
}

fn bgl_tex2d_nonfilt(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_stor2d(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}
