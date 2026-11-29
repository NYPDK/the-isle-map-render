use crate::map_source::{MapSource, decode_rgba8};
use crossbeam_channel::{Receiver, Sender};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TileKey {
    pub z: u32,
    pub x: u32,
    pub y: u32,
}

struct DecodeReq {
    key: TileKey,
    path: PathBuf,
    generation: u64,
}

struct DecodeResp {
    key: TileKey,
    width: u32,
    height: u32,
    rgba: Option<Vec<u8>>, // None => file missing or decode error
}

pub struct GpuTile {
    pub texture: wgpu::Texture,
    pub bind_group: wgpu::BindGroup,
    pub bytes: u64,
    pub last_used: u64,
    pub loaded_at: Instant,
    pub pinned: bool,
}

pub struct TileCache {
    source: MapSource,
    tile_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,

    resident: HashMap<TileKey, GpuTile>,
    missing: HashSet<TileKey>,
    in_flight: HashSet<TileKey>,

    req_tx: Sender<DecodeReq>,
    resp_rx: Receiver<DecodeResp>,
    generation: Arc<AtomicU64>,

    used_bytes: u64,
    budget_bytes: u64,
    frame_tick: u64,
    pub total_decoded: u64,
}

impl TileCache {
    pub fn new(
        device: &wgpu::Device,
        source: MapSource,
        budget_mb: u64,
        decode_threads: usize,
    ) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tile_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let tile_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewer_tile_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let (req_tx, req_rx) = crossbeam_channel::bounded::<DecodeReq>(64);
        let (resp_tx, resp_rx) = crossbeam_channel::unbounded::<DecodeResp>();
        let generation = Arc::new(AtomicU64::new(1));

        let n_workers = decode_threads.clamp(2, 8);
        for _ in 0..n_workers {
            let rx = req_rx.clone();
            let tx = resp_tx.clone();
            let gen_ctr = Arc::clone(&generation);
            std::thread::spawn(move || {
                while let Ok(req) = rx.recv() {
                    // Drop stale requests from rapid zooming unless root overview z<=2
                    if req.key.z > 2 && req.generation + 4 < gen_ctr.load(Ordering::Relaxed) {
                        let _ = tx.send(DecodeResp {
                            key: req.key,
                            width: 0,
                            height: 0,
                            rgba: None,
                        });
                        continue;
                    }
                    if !req.path.exists() {
                        let _ = tx.send(DecodeResp {
                            key: req.key,
                            width: 0,
                            height: 0,
                            rgba: None,
                        });
                        continue;
                    }
                    match decode_rgba8(&req.path) {
                        Ok((w, h, rgba)) => {
                            let _ = tx.send(DecodeResp {
                                key: req.key,
                                width: w,
                                height: h,
                                rgba: Some(rgba),
                            });
                        }
                        Err(_) => {
                            let _ = tx.send(DecodeResp {
                                key: req.key,
                                width: 0,
                                height: 0,
                                rgba: None,
                            });
                        }
                    }
                }
            });
        }

        Self {
            source,
            tile_bgl,
            sampler,
            resident: HashMap::new(),
            missing: HashSet::new(),
            in_flight: HashSet::new(),
            req_tx,
            resp_rx,
            generation,
            used_bytes: 0,
            budget_bytes: budget_mb * 1024 * 1024,
            frame_tick: 0,
            total_decoded: 0,
        }
    }

    pub fn tile_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.tile_bgl
    }

    pub fn begin_frame(&mut self) {
        self.frame_tick += 1;
    }

    pub fn bump_zoom_generation(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    /// Re-check missing tiles (useful when viewing a live in-progress pyramid render!)
    pub fn clear_missing(&mut self) {
        self.missing.clear();
    }

    /// Uploads up to `max_uploads` decoded tiles per frame to keep UI locked at 120 FPS.
    /// Returns true if any new tile became resident (so caller requests a redraw).
    pub fn pump_uploads(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_uploads: usize,
    ) -> bool {
        let mut uploaded = 0usize;
        let mut any_change = false;
        while uploaded < max_uploads {
            let Ok(resp) = self.resp_rx.try_recv() else {
                break;
            };
            self.in_flight.remove(&resp.key);
            let Some(rgba) = resp.rgba else {
                // Only cache as missing if file genuinely doesn't exist on disk (not a dropped stale request!)
                if !self.source.tile_path(resp.key.z, resp.key.x, resp.key.y).exists() {
                    self.missing.insert(resp.key);
                }
                continue;
            };
            if resp.width == 0 || resp.height == 0 {
                continue;
            }
            if self.resident.contains_key(&resp.key) {
                continue;
            }

            let tex_bytes = (resp.width as u64) * (resp.height as u64) * 4;
            self.evict_to_fit(tex_bytes);

            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("map_tile_rgba8"),
                size: wgpu::Extent3d {
                    width: resp.width,
                    height: resp.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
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
                    bytes_per_row: Some(resp.width * 4),
                    rows_per_image: Some(resp.height),
                },
                wgpu::Extent3d {
                    width: resp.width,
                    height: resp.height,
                    depth_or_array_layers: 1,
                },
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("map_tile_bg"),
                layout: &self.tile_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });

            let pinned = resp.key.z <= 2;
            self.used_bytes += tex_bytes;
            self.total_decoded += 1;
            self.resident.insert(
                resp.key,
                GpuTile {
                    texture: tex,
                    bind_group: bg,
                    bytes: tex_bytes,
                    last_used: self.frame_tick,
                    loaded_at: Instant::now(),
                    pinned,
                },
            );
            uploaded += 1;
            any_change = true;
        }
        any_change
    }

    pub fn request(&mut self, key: TileKey) {
        if self.resident.contains_key(&key)
            || self.in_flight.contains(&key)
            || self.missing.contains(&key)
        {
            if let Some(t) = self.resident.get_mut(&key) {
                t.last_used = self.frame_tick;
            }
            return;
        }
        let path = self.source.tile_path(key.z, key.x, key.y);
        if !path.exists() {
            self.missing.insert(key);
            return;
        }
        let cur_gen = self.generation.load(Ordering::Relaxed);
        if self
            .req_tx
            .try_send(DecodeReq {
                key,
                path,
                generation: cur_gen,
            })
            .is_ok()
        {
            self.in_flight.insert(key);
        }
    }

    pub fn touch_and_get(&mut self, key: TileKey) -> Option<&GpuTile> {
        let tick = self.frame_tick;
        if let Some(t) = self.resident.get_mut(&key) {
            t.last_used = tick;
        }
        self.resident.get(&key)
    }

    pub fn get(&self, key: TileKey) -> Option<&GpuTile> {
        self.resident.get(&key)
    }

    pub fn stats(&self) -> (usize, u64, usize) {
        (
            self.resident.len(),
            self.used_bytes / (1024 * 1024),
            self.in_flight.len(),
        )
    }

    fn evict_to_fit(&mut self, incoming_bytes: u64) {
        while self.used_bytes + incoming_bytes > self.budget_bytes {
            let victim = self
                .resident
                .iter()
                .filter(|(_, v)| !v.pinned && v.last_used + 2 < self.frame_tick)
                .min_by_key(|(_, v)| v.last_used)
                .map(|(&k, _)| k);
            let Some(vk) = victim else { break };
            if let Some(old) = self.resident.remove(&vk) {
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                old.texture.destroy();
            }
        }
    }
}
