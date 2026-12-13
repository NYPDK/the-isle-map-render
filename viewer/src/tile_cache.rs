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
    priority: bool,
    source_epoch: u64,
}

struct DecodeResp {
    key: TileKey,
    mips: Option<Vec<(u32, u32, Vec<u8>)>>, // Full RGBA8 mip chain (mip 0..N); None => missing/error
    replace: bool,
    source_epoch: u64,
}

/// Generates a clean 2x2 box-filter RGBA8 mipmap chain on the background worker thread
/// so zoomed-out 2K/4K live tiles filter silky-smoothly with zero aliasing snow!
fn build_rgba8_mip_chain(w: u32, h: u32, rgba: Vec<u8>) -> Vec<(u32, u32, Vec<u8>)> {
    let mut mips = Vec::with_capacity(8);
    let mut cw = w;
    let mut ch = h;
    mips.push((cw, ch, rgba));
    while cw > 32 && ch > 32 && mips.len() < 8 {
        let nw = (cw / 2).max(1);
        let nh = (ch / 2).max(1);
        let prev = &mips.last().unwrap().2;
        let pw = cw as usize;
        let mut next = vec![0u8; (nw as usize) * (nh as usize) * 4];
        for y in 0..nh as usize {
            let sy = y * 2;
            let sy1 = (sy + 1).min(ch as usize - 1);
            for x in 0..nw as usize {
                let sx = x * 2;
                let sx1 = (sx + 1).min(cw as usize - 1);
                let i00 = (sy * pw + sx) * 4;
                let i10 = (sy * pw + sx1) * 4;
                let i01 = (sy1 * pw + sx) * 4;
                let i11 = (sy1 * pw + sx1) * 4;
                let d = (y * nw as usize + x) * 4;
                for c in 0..4 {
                    let s = prev[i00 + c] as u32
                        + prev[i10 + c] as u32
                        + prev[i01 + c] as u32
                        + prev[i11 + c] as u32;
                    next[d + c] = ((s + 2) >> 2) as u8;
                }
            }
        }
        cw = nw;
        ch = nh;
        mips.push((cw, ch, next));
    }
    mips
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
    source_epoch: u64,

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

        let (req_tx, req_rx) = crossbeam_channel::bounded::<DecodeReq>(96);
        let (resp_tx, resp_rx) = crossbeam_channel::unbounded::<DecodeResp>();
        let generation = Arc::new(AtomicU64::new(1));

        let n_workers = decode_threads.clamp(2, 8);
        for _ in 0..n_workers {
            let rx = req_rx.clone();
            let tx = resp_tx.clone();
            let gen_ctr = Arc::clone(&generation);
            std::thread::spawn(move || {
                while let Ok(req) = rx.recv() {
                    // Drop stale requests from rapid zooming unless root overview z<=2 or live priority tile
                    if !req.priority
                        && req.key.z > 2
                        && req.generation + 4 < gen_ctr.load(Ordering::Relaxed)
                    {
                        let _ = tx.send(DecodeResp {
                            key: req.key,
                            mips: None,
                            replace: false,
                            source_epoch: req.source_epoch,
                        });
                        continue;
                    }
                    if !req.path.is_file() {
                        let _ = tx.send(DecodeResp {
                            key: req.key,
                            mips: None,
                            replace: req.priority,
                            source_epoch: req.source_epoch,
                        });
                        continue;
                    }
                    match decode_rgba8(&req.path) {
                        Ok((w, h, rgba)) if w > 0 && h > 0 => {
                            let mips = build_rgba8_mip_chain(w, h, rgba);
                            let _ = tx.send(DecodeResp {
                                key: req.key,
                                mips: Some(mips),
                                replace: req.priority,
                                source_epoch: req.source_epoch,
                            });
                        }
                        _ => {
                            let _ = tx.send(DecodeResp {
                                key: req.key,
                                mips: None,
                                replace: req.priority,
                                source_epoch: req.source_epoch,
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
            source_epoch: 1,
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

    /// Re-check missing tiles (useful when viewing a live in-progress pyramid render)
    pub fn clear_missing(&mut self) {
        self.missing.clear();
    }

    /// Switches the active map source cleanly, releasing old GPU tile textures.
    pub fn set_source(&mut self, new_source: MapSource) {
        self.source = new_source;
        self.source_epoch += 1;
        for (_, old) in self.resident.drain() {
            old.texture.destroy();
        }
        self.missing.clear();
        self.in_flight.clear();
        self.used_bytes = 0;
        self.bump_zoom_generation();
    }

    /// Invalidates any existing/missing cache entry at `key` and immediately queues a
    /// high-priority decode of the freshly rendered tile so it drops in live!
    pub fn invalidate_and_reload(&mut self, key: TileKey, explicit_path: Option<PathBuf>) {
        self.missing.remove(&key);
        self.in_flight.remove(&key);
        if let Some(old) = self.resident.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
            old.texture.destroy();
        }
        let path = explicit_path
            .filter(|p| p.is_file())
            .unwrap_or_else(|| self.source.tile_path(key.z, key.x, key.y));
        if !path.is_file() {
            return;
        }
        let cur_gen = self.generation.load(Ordering::Relaxed);
        if self
            .req_tx
            .try_send(DecodeReq {
                key,
                path,
                generation: cur_gen,
                priority: true,
                source_epoch: self.source_epoch,
            })
            .is_ok()
        {
            self.in_flight.insert(key);
        }
    }

    /// Uploads a standalone RGBA8 texture (such as the dimmed live-render overview backdrop)
    /// bound with the same tile layout so it can render cleanly in the wgpu pass underneath live tiles.
    pub fn create_standalone_tile(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> GpuTile {
        let tex_bytes = (width as u64) * (height as u64) * 4;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("backdrop_rgba8"),
            size: wgpu::Extent3d {
                width,
                height,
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
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("backdrop_bg"),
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
        GpuTile {
            texture: tex,
            bind_group: bg,
            bytes: tex_bytes,
            last_used: 0,
            loaded_at: Instant::now() - std::time::Duration::from_secs(2),
            pinned: true,
        }
    }

    /// Synchronously decodes and uploads a tile directly into VRAM (used by offscreen/smoke tests).
    pub fn upload_tile_sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: TileKey,
        path: &std::path::Path,
    ) -> bool {
        let Ok((w, h, rgba)) = decode_rgba8(path) else {
            return false;
        };
        if w == 0 || h == 0 {
            return false;
        }
        let mips = build_rgba8_mip_chain(w, h, rgba);
        self.insert_rgba_mips(device, queue, key, &mips, true);
        if let Some(t) = self.resident.get_mut(&key) {
            t.loaded_at = Instant::now() - std::time::Duration::from_secs(2);
        }
        true
    }

    /// Uploads up to `max_uploads` decoded tiles per frame to keep UI smooth.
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
            if resp.source_epoch != self.source_epoch {
                continue;
            }
            self.in_flight.remove(&resp.key);
            let Some(mips) = resp.mips else {
                // Only cache as missing if file genuinely does not exist on disk
                if !self
                    .source
                    .tile_path(resp.key.z, resp.key.x, resp.key.y)
                    .is_file()
                {
                    self.missing.insert(resp.key);
                }
                continue;
            };
            if mips.is_empty() || mips[0].0 == 0 || mips[0].1 == 0 {
                continue;
            }
            if !resp.replace && self.resident.contains_key(&resp.key) {
                continue;
            }

            self.insert_rgba_mips(device, queue, resp.key, &mips, resp.replace);
            uploaded += 1;
            any_change = true;
        }
        any_change
    }

    fn insert_rgba_mips(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: TileKey,
        mips: &[(u32, u32, Vec<u8>)],
        replace: bool,
    ) {
        if replace {
            if let Some(old) = self.resident.remove(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                old.texture.destroy();
            }
        }
        let (width, height, _) = mips[0];
        let tex_bytes: u64 = mips.iter().map(|(_, _, b)| b.len() as u64).sum();
        self.evict_to_fit(tex_bytes);

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("map_tile_rgba8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (lvl, (mw, mh, data)) in mips.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: lvl as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(*mw * 4),
                    rows_per_image: Some(*mh),
                },
                wgpu::Extent3d {
                    width: *mw,
                    height: *mh,
                    depth_or_array_layers: 1,
                },
            );
        }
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

        let pinned = key.z <= 2;
        self.used_bytes += tex_bytes;
        self.total_decoded += 1;
        self.missing.remove(&key);
        self.resident.insert(
            key,
            GpuTile {
                texture: tex,
                bind_group: bg,
                bytes: tex_bytes,
                last_used: self.frame_tick,
                loaded_at: Instant::now(),
                pinned,
            },
        );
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
        if !path.is_file() {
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
                priority: false,
                source_epoch: self.source_epoch,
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
