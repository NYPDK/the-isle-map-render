use crate::scene::{INVALID_ID, MaterialEntry, MeshSectionBin, Scene};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

static SRGB_TO_LIN_LUT: OnceLock<[f32; 256]> = OnceLock::new();
static LIN_TO_SRGB_LUT: OnceLock<[u8; 4096]> = OnceLock::new();

#[inline]
pub fn srgb_u8_to_lin(v: u8) -> f32 {
    let lut = SRGB_TO_LIN_LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for i in 0..256 {
            let s = i as f32 / 255.0;
            t[i] = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        t
    });
    lut[v as usize]
}

#[inline]
pub fn lin_to_srgb_u8(lin: f32) -> u8 {
    let c = lin.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        return (c * 12.92 * 255.0 + 0.5) as u8;
    }
    let lut = LIN_TO_SRGB_LUT.get_or_init(|| {
        let mut t = [0u8; 4096];
        for i in 0..4096 {
            let x = i as f32 / 4095.0;
            let s = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            t[i] = (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        t
    });
    let idx = (c * 4095.0 + 0.5) as usize;
    lut[idx.min(4095)]
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MaterialUniforms {
    pub base_color: [f32; 4],
    // x=roughness, y=metallic, z=alpha_cutoff, w=uv_scale
    pub pbr_params: [f32; 4],
    // x=desaturation, y=world_aligned_cm, z=uv_scale_y (0 => uv_scale), w=unused
    pub extra_params: [f32; 4],
    // rgb=real UE5 Moss - Color, w=unused
    pub moss_color: [f32; 4],
    // rgb=VariationColor / ColorVariation_B, w=scale_cm (>0 world noise, <0 per-instance hash)
    pub var_color: [f32; 4],
    // rgb=LayerBColor / RegR, w=tiling
    pub layer_b_params: [f32; 4],
    // rgb=LayerCColor / RegG, w=tiling
    pub layer_c_params: [f32; 4],
    // x=flags (bit0=use_opacity, bit1=has_opacity_tex, bit2=has_normal, bit3=has_orm,
    //          bit4=is_foliage, bit5=double_sided, bit6=is_glass, bit7=has_moss_top,
    //          bit8=is_rock, bit9=unscaled_normal, bit10=has_layer_b, bit11=has_layer_c, bit12=has_mask),
    // y=orm_layout, z=water_kind, w=multi_layer_kind
    pub flags: [u32; 4],
}

pub struct GpuMesh {
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub sections: Vec<MeshSectionBin>,
    pub default_materials: Vec<u32>,
    pub bytes: usize,
    pub last_used_frame: u64,
}

pub struct GpuTexture {
    pub _texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub bytes: usize,
    pub last_used_frame: u64,
}

pub struct GpuMaterial {
    pub bind_group: wgpu::BindGroup,
    pub is_masked: bool,
    pub is_glass: bool,
    pub double_sided: bool,
    pub skip_render: bool,
    pub water_kind: u8,
    pub last_used_frame: u64,
}

pub struct GpuCache {
    pub mat_bind_group_layout: wgpu::BindGroupLayout,
    pub linear_sampler: wgpu::Sampler,
    pub default_white_view: wgpu::TextureView,
    pub default_normal_view: wgpu::TextureView,
    pub default_orm_view: wgpu::TextureView,
    pub fallback_mat_bg: wgpu::BindGroup,

    meshes: HashMap<u32, Option<GpuMesh>>,
    // Keyed by (tex_id, srgb, preserve_alpha_coverage) so shared textures never collide across color spaces!
    textures: HashMap<(u32, bool, bool), Option<GpuTexture>>,
    materials: HashMap<u32, GpuMaterial>,

    mesh_bytes: usize,
    tex_bytes: usize,
    max_mesh_bytes: usize,
    max_tex_bytes: usize,
    max_albedo_dim: u32,
    max_aux_dim: u32,
    depth_only: bool,
    pending_upload_bytes: usize,
    frame_counter: u64,
}

impl GpuCache {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_mesh_bytes: usize,
        max_tex_bytes: usize,
    ) -> Self {
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mat_aniso_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let mat_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("material_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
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

        let default_white_view = create_1x1_tex(device, queue, [200, 200, 200, 255], true);
        let default_normal_view = create_1x1_tex(device, queue, [128, 128, 255, 255], false);
        let default_orm_view = create_1x1_tex(device, queue, [255, 217, 0, 255], false);

        let fallback_uni = MaterialUniforms {
            base_color: [0.55, 0.55, 0.52, 1.0],
            pbr_params: [0.85, 0.0, 0.333, 1.0],
            extra_params: [0.0, 0.0, 0.0, 0.0],
            moss_color: [0.18, 0.25, 0.10, 0.0],
            var_color: [0.0, 0.0, 0.0, 0.0],
            layer_b_params: [1.0, 1.0, 1.0, 1.0],
            layer_c_params: [1.0, 1.0, 1.0, 1.0],
            flags: [0, 1, 0, 0],
        };
        let fallback_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fallback_mat_uni"),
            contents: bytemuck::bytes_of(&fallback_uni),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let fallback_mat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fallback_mat_bg"),
            layout: &mat_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: fallback_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&default_white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&default_normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&default_orm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&default_white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&default_white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&default_white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&default_white_view),
                },
            ],
        });

        Self {
            mat_bind_group_layout,
            linear_sampler,
            default_white_view,
            default_normal_view,
            default_orm_view,
            fallback_mat_bg,
            meshes: HashMap::new(),
            textures: HashMap::new(),
            materials: HashMap::new(),
            mesh_bytes: 0,
            tex_bytes: 0,
            max_mesh_bytes,
            max_tex_bytes,
            max_albedo_dim: 1024,
            max_aux_dim: 512,
            depth_only: false,
            pending_upload_bytes: 0,
            frame_counter: 1,
        }
    }

    pub fn for_depth(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let mut cache = Self::new(device, queue, 1536 * 1024 * 1024, 512 * 1024 * 1024);
        cache.depth_only = true;
        cache
    }

    pub fn set_texture_caps(&mut self, max_albedo_dim: u32, max_aux_dim: u32) {
        self.max_albedo_dim = max_albedo_dim.max(64);
        self.max_aux_dim = max_aux_dim.max(64);
    }

    pub fn stats_mb(&self) -> (usize, usize) {
        (self.mesh_bytes / (1024 * 1024), self.tex_bytes / (1024 * 1024))
    }

    pub fn flush_uploads(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        // Only drain Vulkan staging memory on massive bursts (>= 192 MB); normal incremental loads
        // piggyback directly on the tile's own queue.submit with ZERO pipeline stall!
        if self.pending_upload_bytes >= 192 * 1024 * 1024 {
            queue.submit(std::iter::empty());
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            self.pending_upload_bytes = 0;
        } else {
            self.pending_upload_bytes = 0;
        }
    }

    pub fn begin_tile(&mut self, device: &wgpu::Device) {
        self.frame_counter += 1;
        let mut evicted_any = false;
        // Evict old resources if over VRAM budget, calling .destroy() so Vulkan releases memory immediately
        if self.mesh_bytes > self.max_mesh_bytes {
            let mut entries: Vec<(u32, u64, usize)> = self
                .meshes
                .iter()
                .filter_map(|(&id, m)| m.as_ref().map(|g| (id, g.last_used_frame, g.bytes)))
                .collect();
            entries.sort_by_key(|e| e.1);
            let target = self.max_mesh_bytes * 3 / 4;
            for (id, frame, bytes) in entries {
                if self.mesh_bytes <= target || frame >= self.frame_counter {
                    break;
                }
                if let Some(Some(m)) = self.meshes.remove(&id) {
                    m.vertex_buf.destroy();
                    m.index_buf.destroy();
                    evicted_any = true;
                }
                self.mesh_bytes = self.mesh_bytes.saturating_sub(bytes);
            }
        }
        if self.tex_bytes > self.max_tex_bytes {
            // Clear material bind groups referencing evicted textures too
            self.materials.clear();
            let mut entries: Vec<((u32, bool, bool), u64, usize)> = self
                .textures
                .iter()
                .filter_map(|(&k, t)| t.as_ref().map(|g| (k, g.last_used_frame, g.bytes)))
                .collect();
            entries.sort_by_key(|e| e.1);
            let target = self.max_tex_bytes * 3 / 4;
            for (k, frame, bytes) in entries {
                if self.tex_bytes <= target || frame >= self.frame_counter {
                    break;
                }
                if let Some(Some(t)) = self.textures.remove(&k) {
                    t._texture.destroy();
                    evicted_any = true;
                }
                self.tex_bytes = self.tex_bytes.saturating_sub(bytes);
            }
        }
        if evicted_any {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    pub fn get_mesh_ref(&self, mesh_id: u32) -> Option<&GpuMesh> {
        self.meshes.get(&mesh_id).and_then(|o| o.as_ref())
    }

    pub fn get_mat_ref(&self, mat_id: u32) -> Option<&GpuMaterial> {
        if mat_id == INVALID_ID {
            return None;
        }
        self.materials.get(&mat_id)
    }

    pub fn get_or_load_mesh(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        mesh_id: u32,
    ) -> Option<&GpuMesh> {
        let frame = self.frame_counter;
        if !self.meshes.contains_key(&mesh_id) {
            let loaded = match scene.load_mesh_data(mesh_id) {
                Ok(data) if !data.vertices.is_empty() && !data.indices.is_empty() => {
                    let vbytes = bytemuck::cast_slice(&data.vertices);
                    let ibytes = bytemuck::cast_slice(&data.indices);
                    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("mesh_vb"),
                        contents: vbytes,
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("mesh_ib"),
                        contents: ibytes,
                        usage: wgpu::BufferUsages::INDEX,
                    });
                    let bytes = vbytes.len() + ibytes.len();
                    self.mesh_bytes += bytes;
                    Some(GpuMesh {
                        vertex_buf,
                        index_buf,
                        sections: data.sections,
                        default_materials: data.default_materials,
                        bytes,
                        last_used_frame: frame,
                    })
                }
                _ => None,
            };
            self.meshes.insert(mesh_id, loaded);
        }

        if let Some(Some(m)) = self.meshes.get_mut(&mesh_id) {
            m.last_used_frame = frame;
            Some(m)
        } else {
            None
        }
    }

    pub fn ensure_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        tex_id: u32,
        srgb: bool,
        preserve_alpha_coverage: bool,
        max_dim: u32,
    ) {
        if tex_id == INVALID_ID {
            return;
        }
        let key = (tex_id, srgb, preserve_alpha_coverage);
        let frame = self.frame_counter;
        if let Some(Some(t)) = self.textures.get_mut(&key) {
            t.last_used_frame = frame;
            return;
        }
        if self.textures.contains_key(&key) {
            return;
        }

        let loaded = match scene.load_texture_data(tex_id) {
            Ok(data) if data.width > 0 && data.height > 0 => {
                let (tex, view, bytes) = upload_rgba_with_mips_capped(
                    device,
                    queue,
                    data.width,
                    data.height,
                    &data.rgba,
                    srgb,
                    preserve_alpha_coverage,
                    max_dim,
                );
                self.tex_bytes += bytes;
                self.pending_upload_bytes += bytes;
                // Flush wgpu PendingWrites staging buffers every 192 MB so staging VRAM stays bounded without stalling
                if self.pending_upload_bytes >= 192 * 1024 * 1024 {
                    queue.submit(std::iter::empty());
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                    self.pending_upload_bytes = 0;
                }
                Some(GpuTexture {
                    _texture: tex,
                    view,
                    bytes,
                    last_used_frame: frame,
                })
            }
            _ => None,
        };
        self.textures.insert(key, loaded);
    }

    pub fn texture_view_or<'a>(
        &'a self,
        tex_id: u32,
        srgb: bool,
        preserve_alpha_coverage: bool,
        fallback: &'a wgpu::TextureView,
    ) -> &'a wgpu::TextureView {
        if tex_id == INVALID_ID {
            return fallback;
        }
        self.textures
            .get(&(tex_id, srgb, preserve_alpha_coverage))
            .and_then(|o| o.as_ref())
            .map(|t| &t.view)
            .unwrap_or(fallback)
    }

    pub fn get_or_load_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        mat_id: u32,
    ) -> Option<&GpuMaterial> {
        if mat_id == INVALID_ID || (mat_id as usize) >= scene.materials.len() {
            return None;
        }
        let frame = self.frame_counter;
        if !self.materials.contains_key(&mat_id) {
            let entry: &MaterialEntry = &scene.materials[mat_id as usize];
            let alpha_preserve = entry.use_opacity || entry.is_foliage || entry.blend_mode == 1;
            let alb_cap = self.max_albedo_dim;
            let aux_cap = self.max_aux_dim;
            let mask_is_srgb = entry.multi_layer_kind == 2; // M_MasterModularBuilding_V2 Dirt_Mask is sRGB; Rock/Regional masks are linear
            if !self.depth_only || entry.use_opacity {
                self.ensure_texture(device, queue, scene, entry.base_color_tex, true, alpha_preserve, alb_cap);
                self.ensure_texture(device, queue, scene, entry.opacity_tex, false, true, alb_cap);
            }
            if !self.depth_only {
                self.ensure_texture(device, queue, scene, entry.normal_tex, false, false, aux_cap);
                self.ensure_texture(device, queue, scene, entry.orm_tex, false, false, aux_cap);
                self.ensure_texture(device, queue, scene, entry.layer_b_tex, true, false, alb_cap);
                self.ensure_texture(device, queue, scene, entry.layer_c_tex, true, false, alb_cap);
                self.ensure_texture(device, queue, scene, entry.mask_tex, mask_is_srgb, false, alb_cap);
            }

            let has_normal = entry.normal_tex != INVALID_ID
                && self.textures.get(&(entry.normal_tex, false, false)).and_then(|o| o.as_ref()).is_some();
            let has_orm = entry.orm_tex != INVALID_ID
                && self.textures.get(&(entry.orm_tex, false, false)).and_then(|o| o.as_ref()).is_some();
            let has_opacity_tex = entry.opacity_tex != INVALID_ID
                && self.textures.get(&(entry.opacity_tex, false, true)).and_then(|o| o.as_ref()).is_some();
            let has_layer_b = entry.layer_b_tex != INVALID_ID
                && self.textures.get(&(entry.layer_b_tex, true, false)).and_then(|o| o.as_ref()).is_some();
            let has_layer_c = entry.layer_c_tex != INVALID_ID
                && self.textures.get(&(entry.layer_c_tex, true, false)).and_then(|o| o.as_ref()).is_some();
            let has_mask = entry.mask_tex != INVALID_ID
                && self.textures.get(&(entry.mask_tex, mask_is_srgb, false)).and_then(|o| o.as_ref()).is_some();
            let use_opacity = entry.use_opacity && (entry.base_color_has_alpha || has_opacity_tex);

            let mut flag_bits = 0u32;
            if use_opacity {
                flag_bits |= 1 << 0;
            }
            if has_opacity_tex {
                flag_bits |= 1 << 1;
            }
            if has_normal {
                flag_bits |= 1 << 2;
            }
            if has_orm {
                flag_bits |= 1 << 3;
            }
            let lower_path = entry.path.to_lowercase();
            let is_foliage = entry.is_foliage
                || ((lower_path.contains("leaf")
                    || lower_path.contains("leaves")
                    || lower_path.contains("fern")
                    || lower_path.contains("frond"))
                    && !lower_path.contains("bark")
                    && !lower_path.contains("trunk"));
            if is_foliage {
                flag_bits |= 1 << 4;
            }
            if entry.double_sided || is_foliage {
                flag_bits |= 1 << 5;
            }
            if entry.is_glass {
                flag_bits |= 1 << 6;
            }
            if entry.has_moss_top {
                flag_bits |= 1 << 7;
            }
            if entry.is_rock {
                flag_bits |= 1 << 8;
            }
            if entry.unscaled_normal {
                flag_bits |= 1 << 9;
            }
            if has_layer_b {
                flag_bits |= 1 << 10;
            }
            if has_layer_c {
                flag_bits |= 1 << 11;
            }
            if has_mask {
                flag_bits |= 1 << 12;
            }

            // Pack true UE5 subsurface_amount (allowing 0.0 on dead leaves!) into base_color[3] when not waterfall alpha
            let bc_a = if entry.water_kind == 7 {
                entry.base_color[3].clamp(0.15, 1.0)
            } else if is_foliage {
                entry.subsurface_amount.clamp(0.0, 2.0)
            } else {
                entry.base_color[3]
            };

            let uni = MaterialUniforms {
                base_color: [entry.base_color[0], entry.base_color[1], entry.base_color[2], bc_a],
                pbr_params: [
                    entry.roughness.clamp(0.06, 1.0),
                    entry.metallic.clamp(0.0, 1.0),
                    entry.alpha_cutoff.clamp(0.05, 0.9),
                    entry.uv_scale.clamp(0.01, 100.0),
                ],
                extra_params: [
                    entry.desaturation.clamp(-0.3, 1.0),
                    entry.world_aligned_cm.max(0.0),
                    entry.uv_scale_y.max(0.0),
                    0.0,
                ],
                moss_color: [entry.moss_color[0], entry.moss_color[1], entry.moss_color[2], 0.0],
                var_color: entry.variation_color,
                layer_b_params: entry.layer_b_color,
                layer_c_params: entry.layer_c_color,
                flags: [
                    flag_bits,
                    entry.orm_layout as u32,
                    entry.water_kind as u32,
                    entry.multi_layer_kind as u32,
                ],
            };
            let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mat_uni"),
                contents: bytemuck::bytes_of(&uni),
                usage: wgpu::BufferUsages::UNIFORM,
            });

            let bc_view = self.texture_view_or(entry.base_color_tex, true, alpha_preserve, &self.default_white_view);
            let n_view = self.texture_view_or(entry.normal_tex, false, false, &self.default_normal_view);
            let orm_view = self.texture_view_or(entry.orm_tex, false, false, &self.default_orm_view);
            let op_view = self.texture_view_or(entry.opacity_tex, false, true, &self.default_white_view);
            let lb_view = self.texture_view_or(entry.layer_b_tex, true, false, &self.default_white_view);
            let lc_view = self.texture_view_or(entry.layer_c_tex, true, false, &self.default_white_view);
            let mask_view = self.texture_view_or(entry.mask_tex, mask_is_srgb, false, &self.default_white_view);

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mat_bg"),
                layout: &self.mat_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uni_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(bc_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(n_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(orm_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(op_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(lb_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(lc_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(mask_view),
                    },
                ],
            });

            self.materials.insert(
                mat_id,
                GpuMaterial {
                    bind_group: bg,
                    is_masked: use_opacity,
                    is_glass: entry.is_glass,
                    double_sided: entry.double_sided || is_foliage,
                    skip_render: entry.skip_render,
                    water_kind: entry.water_kind,
                    last_used_frame: frame,
                },
            );
        }

        if let Some(m) = self.materials.get_mut(&mat_id) {
            m.last_used_frame = frame;
            Some(m)
        } else {
            None
        }
    }
}

pub fn create_1x1_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgba: [u8; 4],
    srgb: bool,
) -> wgpu::TextureView {
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("default_1x1"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub fn upload_rgba_with_mips(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    base_rgba: &[u8],
    srgb: bool,
    preserve_alpha_coverage: bool,
) -> (wgpu::Texture, wgpu::TextureView, usize) {
    upload_rgba_with_mips_capped(
        device,
        queue,
        width,
        height,
        base_rgba,
        srgb,
        preserve_alpha_coverage,
        u32::MAX,
    )
}

pub fn upload_rgba_with_mips_capped(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    base_rgba: &[u8],
    srgb: bool,
    preserve_alpha_coverage: bool,
    max_dim_cap: u32,
) -> (wgpu::Texture, wgpu::TextureView, usize) {
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_data = base_rgba.to_vec();

    // Downsample cleanly on CPU before allocating GPU texture if above cap (linear-space + alpha-preserving!)
    while cur_w.max(cur_h) > max_dim_cap && cur_w > 1 && cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        cur_data = downsample_rgba_2x2(
            &cur_data,
            cur_w as usize,
            cur_h as usize,
            next_w as usize,
            next_h as usize,
            srgb,
            preserve_alpha_coverage,
        );
        cur_w = next_w;
        cur_h = next_h;
    }

    let max_dim = cur_w.max(cur_h);
    let mip_levels = (32 - max_dim.leading_zeros()).max(1);
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cached_tex"),
        size: wgpu::Extent3d {
            width: cur_w,
            height: cur_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut total_bytes = 0usize;

    for mip in 0..mip_levels {
        total_bytes += cur_data.len();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &cur_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cur_w * 4),
                rows_per_image: Some(cur_h),
            },
            wgpu::Extent3d {
                width: cur_w,
                height: cur_h,
                depth_or_array_layers: 1,
            },
        );

        if mip + 1 < mip_levels {
            let next_w = (cur_w / 2).max(1);
            let next_h = (cur_h / 2).max(1);
            cur_data = downsample_rgba_2x2(
                &cur_data,
                cur_w as usize,
                cur_h as usize,
                next_w as usize,
                next_h as usize,
                srgb,
                preserve_alpha_coverage,
            );
            cur_w = next_w;
            cur_h = next_h;
        }
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view, total_bytes)
}

fn downsample_rgba_2x2(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    srgb: bool,
    preserve_alpha_coverage: bool,
) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 4];
    for y in 0..dh {
        let sy0 = (y * 2).min(sh - 1);
        let sy1 = (sy0 + 1).min(sh - 1);
        for x in 0..dw {
            let sx0 = (x * 2).min(sw - 1);
            let sx1 = (sx0 + 1).min(sw - 1);
            let i00 = (sy0 * sw + sx0) * 4;
            let i10 = (sy0 * sw + sx1) * 4;
            let i01 = (sy1 * sw + sx0) * 4;
            let i11 = (sy1 * sw + sx1) * 4;

            let mut a_sum = 0u32;
            let mut a_max = 0u8;
            for i in [i00, i10, i01, i11] {
                let a = src[i + 3];
                a_sum += a as u32;
                a_max = a_max.max(a);
            }

            let o = (y * dw + x) * 4;
            if srgb {
                // Physically accurate LINEAR-SPACE mipmap averaging (eliminates -7%..-22% foliage/terrain mip darkening!)
                let mut r = 0.0f32;
                let mut g = 0.0f32;
                let mut b = 0.0f32;
                let mut w_sum = 0.0f32;
                for i in [i00, i10, i01, i11] {
                    let a = src[i + 3];
                    let w = if preserve_alpha_coverage && a_sum > 0 {
                        a as f32
                    } else {
                        1.0
                    };
                    r += srgb_u8_to_lin(src[i]) * w;
                    g += srgb_u8_to_lin(src[i + 1]) * w;
                    b += srgb_u8_to_lin(src[i + 2]) * w;
                    w_sum += w;
                }
                let inv = 1.0 / w_sum.max(1e-6);
                dst[o] = lin_to_srgb_u8(r * inv);
                dst[o + 1] = lin_to_srgb_u8(g * inv);
                dst[o + 2] = lin_to_srgb_u8(b * inv);
            } else {
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut w_sum = 0u32;
                for i in [i00, i10, i01, i11] {
                    let a = src[i + 3];
                    let w = if preserve_alpha_coverage && a_sum > 0 {
                        a as u32
                    } else {
                        1
                    };
                    r += src[i] as u32 * w;
                    g += src[i + 1] as u32 * w;
                    b += src[i + 2] as u32 * w;
                    w_sum += w;
                }
                let w_div = w_sum.max(1);
                let half = w_div / 2;
                dst[o] = ((r + half) / w_div).min(255) as u8;
                dst[o + 1] = ((g + half) / w_div).min(255) as u8;
                dst[o + 2] = ((b + half) / w_div).min(255) as u8;
            }

            if preserve_alpha_coverage {
                // Blend average & max alpha slightly so fine tree canopies stay crisp and full in mipmaps!
                let avg = (a_sum + 2) / 4;
                dst[o + 3] = ((avg * 3 + a_max as u32 * 2 + 2) / 5).min(255) as u8;
            } else {
                dst[o + 3] = ((a_sum + 2) / 4) as u8;
            }
        }
    }
    dst
}
