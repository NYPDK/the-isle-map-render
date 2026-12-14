//! Orthographic first-surface depth. Reuse scene geometry, transforms and alpha
//! masks without allocating color, lighting, shadow or ray tracing targets.
use super::{
    CameraUniforms, MapRenderer, RenderSettings, bgl_uni, build_raw_batch_arena, ortho_topdown,
};
use crate::{gpu_cache::GpuCache, scene::Scene};
use anyhow::{Context, Result, ensure};
use bytemuck::Zeroable;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, Write};
use std::path::Path;
use wgpu::util::DeviceExt;

pub fn parse_size(value: &str) -> Result<u32, String> {
    match value.parse() {
        Ok(n @ (2048 | 4096 | 8192 | 16384 | 32768)) => Ok(n),
        _ => Err("choose 2048, 4096, 8192, 16384 or 32768 pixels".into()),
    }
}

pub fn export(
    scene: &Scene,
    settings: &RenderSettings,
    bounds: [f32; 4],
    dim: u32,
    path: &Path,
    events: bool,
) -> Result<()> {
    let adapter = MapRenderer::select_adapter(settings)?;
    println!("[Depth] Using {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("surface_depth"),
        required_limits: wgpu::Limits {
            max_buffer_size: adapter.limits().max_buffer_size.min(1 << 30),
            ..Default::default()
        },
        ..Default::default()
    }))?;
    let mut pass = DepthPass::new(&device, &queue, 1024);
    let mf = &scene.manifest;
    // Use the color camera's clipping planes for the entire map, including tall structures.
    let z = [
        mf.world_min[2] - 10_000.0,
        (mf.world_max[2] + 45_000.0).max(mf.landscape.ocean_height + 85_000.0),
    ];
    let mut rows = DepthRows::new(path, dim)?;
    pass.render(
        scene,
        settings.grass_density,
        bounds,
        z,
        dim,
        events,
        |strip| rows.append(strip),
    )?;
    drop(pass);
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let file = File::create_new(&tmp)?;
    let result = rows
        .write_png(BufWriter::new(file), dim, bounds, z, events)
        .context("Could not save the depth PNG. Check the output folder and free space")
        .and_then(|()| Ok(std::fs::rename(&tmp, path)?));
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}

struct DepthPass<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    cache: GpuCache,
    camera: wgpu::Buffer,
    camera_group: wgpu::BindGroup,
    terrain: wgpu::RenderPipeline,
    meshes: wgpu::RenderPipeline,
    target: wgpu::Texture,
    readback: wgpu::Buffer,
}

impl<'a> DepthPass<'a> {
    fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue, size: u32) -> Self {
        let cache = GpuCache::for_depth(device, queue);
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth_camera"),
            size: std::mem::size_of::<CameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[bgl_uni(0, wgpu::ShaderStages::VERTEX)],
        });
        let camera_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("depth"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::MAP.into()),
        });
        let pipeline = |vertex, buffers: &[Option<wgpu::VertexBufferLayout>], masked: bool| {
            let mut groups = vec![Some(&camera_layout)];
            if masked {
                groups.push(Some(&cache.mat_bind_group_layout));
            }
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vertex),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: masked.then_some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_surface_mesh"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let terrain = pipeline(
            "vs_surface_terrain",
            &[Some(wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
            })],
            false,
        );
        let (mesh, instance) = MapRenderer::mesh_layouts();
        let meshes = pipeline("vs_shadow_mesh", &[Some(mesh), Some(instance)], true);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("visible_surfaces"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth_readback"),
            size: u64::from(size) * u64::from(size) * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            device,
            queue,
            cache,
            camera,
            camera_group,
            terrain,
            meshes,
            target,
            readback,
        }
    }

    fn render(
        &mut self,
        scene: &Scene,
        density: f32,
        bounds: [f32; 4],
        z: [f32; 2],
        dim: u32,
        events: bool,
        mut write_strip: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let block = self.target.width();
        ensure!(dim > 0 && dim % block == 0 && block * 4 % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT == 0);
        let [left, top, right, bottom] = bounds;
        let n = dim / block;
        let dx = (right - left) / n as f32;
        let dy = (bottom - top) / n as f32;
        let pixel_cm = dx / block as f32;
        let step = super::landscape_step(pixel_cm);
        if pixel_cm > 100.0 {
            self.cache.set_texture_caps(256, 128);
        }
        // One horizontal strip, at most 128 MiB even at 32K.
        let mut strip = vec![1.0; dim as usize * block as usize];
        for y in 0..n {
            for x in 0..n {
                let x0 = left + x as f32 * dx;
                let y0 = top + y as f32 * dy;
                let x1 = left + (x + 1) as f32 * dx;
                let y1 = top + (y + 1) as f32 * dy;
                self.cache.begin_tile(self.device);
                let mut camera = CameraUniforms::zeroed();
                camera.light_view_proj = ortho_topdown(x0, x1, y0, y1, z[0], z[1]);
                self.queue
                    .write_buffer(&self.camera, 0, bytemuck::bytes_of(&camera));
                let terrain = scene.build_landscape_rt_geometry(x0, y0, x1, y1, step);
                let mut ids = scene.query_instances(x0, y0, x1, y1, false);
                ids.extend(scene.query_instances(x0, y0, x1, y1, true));
                let grass = scene
                    .grass_field
                    .as_ref()
                    .map(|field| {
                        field.generate_rect(
                            scene,
                            x0 - 300.,
                            y0 - 300.,
                            x1 + 300.,
                            y1 + 300.,
                            density,
                            pixel_cm,
                            220_000,
                        )
                    })
                    .unwrap_or_default();
                let arena = build_raw_batch_arena(scene, &ids, &grass);
                self.draw(scene, terrain, arena)?;
                let slice = self.readback.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                self.device.poll(wgpu::PollType::wait_indefinitely())?;
                rx.recv()??;
                let mapped = slice.get_mapped_range()?;
                for (row, src) in bytemuck::cast_slice::<u8, f32>(&mapped)
                    .chunks_exact(block as usize)
                    .enumerate()
                {
                    let start = row * dim as usize + (x * block) as usize;
                    strip[start..start + src.len()].copy_from_slice(src);
                }
                drop(mapped);
                self.readback.unmap();
                let completed = y * n + x + 1;
                println!("[Depth] Block {completed} of {}", n * n);
                crate::emit_event(
                    events,
                    serde_json::json!({
                        "event": "depth_progress", "completed": completed, "total": n * n,
                    }),
                );
            }
            write_strip(&strip)?;
        }
        Ok(())
    }

    fn draw(
        &mut self,
        scene: &Scene,
        terrain: Option<(Vec<[f32; 3]>, Vec<u32>)>,
        arena: super::RawBatchArena,
    ) -> Result<()> {
        let buffer = |contents: &[u8], usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage,
                })
        };
        let ground = terrain.map(|(vertices, indices)| {
            (
                buffer(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX),
                buffer(bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
                indices.len() as u32,
            )
        });
        let instances = (!arena.instances.is_empty()).then(|| {
            buffer(
                bytemuck::cast_slice(&arena.instances),
                wgpu::BufferUsages::VERTEX,
            )
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let target = self.target.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("surface_depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if let Some((vb, ib, count)) = &ground {
                pass.set_pipeline(&self.terrain);
                pass.set_bind_group(0, &self.camera_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..*count, 0, 0..1);
            }
            if let Some(instances) = &instances {
                pass.set_pipeline(&self.meshes);
                pass.set_bind_group(0, &self.camera_group, &[]);
                pass.set_vertex_buffer(1, instances.slice(..));
                for span in &arena.spans {
                    let mesh = self
                        .cache
                        .get_or_load_mesh(self.device, scene, span.mesh_id)
                        .with_context(|| format!("Cannot load surface mesh {}", span.mesh_id))?;
                    pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                    pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    let sections = mesh
                        .sections
                        .iter()
                        .map(|s| {
                            let id = scene.resolve_material_for_slot(
                                &mesh.default_materials,
                                span.override_offset,
                                span.override_count,
                                s.material_slot as usize,
                            );
                            (id, s.first_index..s.first_index + s.index_count)
                        })
                        .collect::<Vec<_>>();
                    for (id, indices) in sections {
                        if let Some(mat) =
                            self.cache
                                .get_or_load_material(self.device, self.queue, scene, id)
                        {
                            if mat.skip_render {
                                continue;
                            }
                            pass.set_bind_group(1, &mat.bind_group, &[]);
                        } else {
                            pass.set_bind_group(1, &self.cache.fallback_mat_bg, &[]);
                        }
                        pass.draw_indexed(
                            indices,
                            0,
                            span.first_inst..span.first_inst + span.inst_count,
                        );
                    }
                }
            }
        }
        self.cache.flush_uploads(self.device, self.queue);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                aspect: wgpu::TextureAspect::DepthOnly,
                ..self.target.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.target.width() * 4),
                    rows_per_image: None,
                },
            },
            self.target.size(),
        );
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
}

// Keep unquantized samples until we know the range of the entire map.
// A 32K float image would otherwise need 4 GiB of contiguous RAM.
enum Storage {
    Memory(Vec<f32>),
    Scratch(File),
}

struct DepthRows {
    storage: Storage,
    near: f32,
    far: f32,
}

impl DepthRows {
    fn new(path: &Path, dim: u32) -> Result<Self> {
        let storage = if dim <= 8192 {
            Storage::Memory(Vec::with_capacity(dim as usize * dim as usize))
        } else {
            // Use the output volume, not a potentially RAM-backed temp directory.
            // Let the OS reclaim scratch space even if Studio stops the process.
            let raw = path.with_extension(format!("{}.raw.tmp", std::process::id()));
            let mut options = File::options();
            options.create_new(true).read(true).write(true);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                options.custom_flags(0x04000000); // FILE_FLAG_DELETE_ON_CLOSE
            }
            let file = options
                .open(&raw)
                .context("Cannot create temporary depth data in the output folder")?;
            #[cfg(unix)]
            std::fs::remove_file(&raw)?;
            Storage::Scratch(file)
        };
        Ok(Self {
            storage,
            near: 1.0,
            far: 0.0,
        })
    }

    fn append(&mut self, strip: &[f32]) -> Result<()> {
        for &d in strip {
            ensure!((0.0..=1.0).contains(&d), "Invalid depth sample");
            if d < 1.0 {
                self.near = self.near.min(d);
                self.far = self.far.max(d);
            }
        }
        match &mut self.storage {
            Storage::Memory(pixels) => pixels.extend_from_slice(strip),
            Storage::Scratch(file) => file
                .write_all(bytemuck::cast_slice(strip))
                .context("Cannot store the depth strip. Check free space in the output folder")?,
        }
        Ok(())
    }

    // Fit one linear scale across the final image. Zero is reserved for a missed ray.
    fn write_png(
        mut self,
        mut dest: impl Write,
        dim: u32,
        bounds: [f32; 4],
        z: [f32; 2],
        events: bool,
    ) -> Result<()> {
        let (near, far) = (self.near, self.far);
        ensure!(near <= far, "No visible surfaces in the selected bounds");
        let count = u64::from(dim).pow(2);
        let mut source: Box<dyn Read + '_> = match &mut self.storage {
            Storage::Memory(pixels) => {
                ensure!(pixels.len() as u64 == count, "Incomplete depth map");
                Box::new(bytemuck::cast_slice(pixels))
            }
            Storage::Scratch(file) => {
                ensure!(file.stream_position()? == count * 4, "Incomplete depth map");
                file.rewind()?;
                Box::new(file)
            }
        };
        let world_z = |d: f32| z[1] - d * (z[1] - z[0]);
        let mut png = png::Encoder::new(&mut dest, dim, dim);
        png.set_color(png::ColorType::Grayscale);
        png.set_depth(png::BitDepth::Sixteen);
        png.set_compression(png::Compression::Fast);
        png.add_text_chunk(
            "SurfaceDepth".into(),
            serde_json::json!({
                "bounds_cm": bounds,
                "min_z_cm": world_z(far),
                "max_z_cm": world_z(near),
                "no_data": 0
            })
            .to_string(),
        )?;
        let mut writer = png.write_header()?;
        let mut stream = writer.stream_writer_with_size(128 * 1024)?;
        let mut src = vec![0.0f32; dim as usize];
        let mut row = vec![0; dim as usize * 2];
        for y in 0..dim {
            source.read_exact(bytemuck::cast_slice_mut(&mut src))?;
            for (&d, sample) in src.iter().zip(row.chunks_exact_mut(2)) {
                let val = if d == 1.0 {
                    0
                } else if far == near {
                    u16::MAX
                } else {
                    1 + (((far - d) / (far - near)) * 65534.0).round() as u16
                };
                sample.copy_from_slice(&val.to_be_bytes());
            }
            stream.write_all(&row)?;
            if events && (y + 1) * 100 / dim != y * 100 / dim {
                crate::emit_event(
                    true,
                    serde_json::json!({
                        "event": "depth_progress", "saving": true, "completed": y + 1, "total": dim,
                    }),
                );
            }
        }
        stream.finish()?;
        writer.finish()?;
        dest.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
