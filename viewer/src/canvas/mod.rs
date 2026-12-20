mod camera;
mod overlays;

pub use camera::Camera;
pub(crate) use overlays::{draw_coord_grid, draw_ruler};

use crate::encode::save_png_rgb8;
use crate::live_spectacle::LiveSpectacleState;
use crate::map_source::{MapLayout, MapSource, decode_rgba8};
use crate::tile_cache::{TileCache, TileKey};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use crossbeam_channel::Receiver;
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

pub(crate) const MAX_DRAW_SLOTS: usize = 512;
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct TileUniforms {
    ndc_rect: [f32; 4],
    uv_rect: [f32; 4],
    params: [f32; 4],
}
pub(crate) struct DrawCmd {
    pub(crate) key: TileKey,
    pub(crate) uni: TileUniforms,
}
pub(crate) fn pick_best_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter> {
    let adapters: Vec<wgpu::Adapter> = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
    adapters
        .into_iter()
        .filter(|a| match surface {
            Some(s) => a.is_surface_supported(s),
            None => true,
        })
        .max_by_key(|a| {
            let info = a.get_info();
            let mut score = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => 1000,
                wgpu::DeviceType::IntegratedGpu => 100,
                wgpu::DeviceType::VirtualGpu => 50,
                _ => 10,
            };
            let n = info.name.to_lowercase();
            if n.contains("9070") || n.contains("radeon rx") || n.contains("rtx") {
                score += 400;
            }
            score
        })
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                force_fallback_adapter: false,
            }))
        })
        .context("No compatible GPU adapter found")
}

pub(crate) fn create_tile_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    tile_bgl: &wgpu::BindGroupLayout,
) -> (wgpu::RenderPipeline, wgpu::Buffer, wgpu::BindGroup, u32) {
    let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
    let uni_size = std::mem::size_of::<TileUniforms>() as u32;
    let uni_stride = (uni_size + align - 1) / align * align;

    let tile_uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_uni_ring"),
        size: (uni_stride as u64) * (MAX_DRAW_SLOTS as u64),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let uni_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tile_uni_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(uni_size as u64),
            },
            count: None,
        }],
    });

    let tile_uni_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tile_uni_bg"),
        layout: &uni_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &tile_uni_buf,
                offset: 0,
                size: wgpu::BufferSize::new(uni_size as u64),
            }),
        }],
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("viewer_tile_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("viewer_shader.wgsl").into()),
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("viewer_tile_pl"),
        bind_group_layouts: &[&uni_bgl, tile_bgl],
        push_constant_ranges: &[],
    });
    let tile_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("viewer_tile_pipe"),
        layout: Some(&pipe_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_tile"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_tile"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    (tile_pipe, tile_uni_buf, tile_uni_bg, uni_stride)
}

fn load_overview_rgba(source: &MapSource, dst: usize) -> Option<Vec<u8>> {
    let ov_path = source.overview_path()?;
    let (w, h, rgba) = decode_rgba8(&ov_path).ok()?;
    let (sw, sh, src_rgba) = if source.layout == MapLayout::Pyramid
        && ov_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.starts_with("000."))
            .unwrap_or(false)
    {
        let span = (1u32 << source.max_zoom) as f64;
        let valid = ((source.grid as f64 / span) * w as f64)
            .round()
            .clamp(1.0, w as f64) as usize;
        let mut crop = vec![0u8; valid * valid * 4];
        for r in 0..valid {
            crop[r * valid * 4..(r + 1) * valid * 4]
                .copy_from_slice(&rgba[r * w as usize * 4..r * w as usize * 4 + valid * 4]);
        }
        (valid, valid, crop)
    } else {
        (w as usize, h as usize, rgba)
    };

    let mut thumb = vec![255u8; dst * dst * 4];
    for y in 0..dst {
        let sy = (y * sh / dst).min(sh.saturating_sub(1));
        for x in 0..dst {
            let sx = (x * sw / dst).min(sw.saturating_sub(1));
            let s = (sy * sw + sx) * 4;
            let d = (y * dst + x) * 4;
            thumb[d..d + 4].copy_from_slice(&src_rgba[s..s + 4]);
        }
    }
    Some(thumb)
}

pub(crate) fn load_overview_texture(
    source: &MapSource,
    ctx: &egui::Context,
    name: &str,
    dst: usize,
) -> Option<egui::TextureHandle> {
    let thumb = load_overview_rgba(source, dst)?;
    let img = egui::ColorImage::from_rgba_unmultiplied([dst, dst], &thumb);
    Some(ctx.load_texture(name, img, egui::TextureOptions::LINEAR))
}

// Decode the overview once off the event thread. A new source drops the
// receiver, so an older decode can never replace the current map.
pub(crate) fn load_map_overview(source: &MapSource) -> Option<Receiver<Vec<u8>>> {
    if source.layout == MapLayout::SingleImage || source.is_live_blueprint {
        return None;
    }
    let source = source.clone();
    let (tx, rx) = crossbeam_channel::bounded(1);
    std::thread::Builder::new()
        .name("map-overview".into())
        .spawn(move || {
            if let Some(pixels) = load_overview_rgba(&source, 768) {
                let _ = tx.send(pixels);
            }
        })
        .ok()?;
    Some(rx)
}

pub(crate) fn compute_full_map_uniform(
    source: &MapSource,
    cam: &Camera,
    alpha: f32,
    win_w: f64,
    win_h: f64,
) -> TileUniforms {
    let (sx0, sy0) = cam.map_to_screen(0.0, 0.0, win_w, win_h);
    let (sx1, sy1) = cam.map_to_screen(
        source.total_width as f64,
        source.total_height as f64,
        win_w,
        win_h,
    );
    let ndc_x0 = (sx0 / win_w * 2.0 - 1.0) as f32;
    let ndc_y_top = (1.0 - sy0 / win_h * 2.0) as f32;
    let ndc_w = ((sx1 - sx0) / win_w * 2.0) as f32;
    let ndc_h = ((sy1 - sy0) / win_h * 2.0) as f32;
    TileUniforms {
        ndc_rect: [ndc_x0, ndc_y_top, ndc_w, ndc_h],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        params: [alpha, 0.0, 0.0, 0.0],
    }
}

pub(crate) fn compute_target_zoom_for(source: &MapSource, cam_zoom: f64) -> u32 {
    match source.layout {
        MapLayout::Pyramid => {
            let desired_scale = (1.0 / cam_zoom).max(1.0);
            let down = desired_scale.log2().floor().max(0.0) as u32;
            source.max_zoom.saturating_sub(down)
        }
        MapLayout::FlatGrid | MapLayout::SingleImage => 0,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_tile_draw_cmds(
    source: &MapSource,
    cam: &Camera,
    cache: &mut TileCache,
    spectacle: &LiveSpectacleState,
    target_z: u32,
    win_w: u32,
    win_h: u32,
    now: Instant,
) -> (Vec<DrawCmd>, bool) {
    let (vis_x0, vis_y0) = cam.screen_to_map(0.0, 0.0, win_w as f64, win_h as f64);
    let (vis_x1, vis_y1) =
        cam.screen_to_map(win_w as f64, win_h as f64, win_w as f64, win_h as f64);

    // During a live RT blueprint session, NEVER pull stale or mismatched z0..z{max-1} tiles from disk!
    // Draw ONLY the verified leaf tiles (max_zoom) confirmed by this live render session on top of
    // the clean dimmed full-island backdrop (which covers the exact [0..grid] world square).
    if source.is_live_blueprint && source.layout == MapLayout::Pyramid {
        let leaf_z = source.max_zoom;
        let leaf_span = source.tile_size as f64;
        let ltx0 =
            ((vis_x0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let ltx1 =
            ((vis_x1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty0 =
            ((vis_y0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty1 =
            ((vis_y1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;

        let visible = (ltx1 - ltx0 + 1) as u64 * (lty1 - lty0 + 1) as u64;
        cache.set_live_detail(visible, cam.zoom);
        let mut draw_cmds: Vec<DrawCmd> = Vec::new();
        let mut any_fading = false;
        for &(tx, ty) in spectacle.completed_tiles.union(&spectacle.skipped_tiles) {
            if tx < ltx0 || tx > ltx1 || ty < lty0 || ty > lty1 {
                continue;
            }
            let lk = TileKey {
                z: leaf_z,
                x: tx,
                y: ty,
            };
            cache.request(lk);
            if let Some(t) = cache.touch_and_get(lk) {
                let age = now.saturating_duration_since(t.loaded_at).as_secs_f32();
                let fade = (age / 0.22).clamp(0.0, 1.0);
                let smooth_fade = fade * fade * (3.0 - 2.0 * fade);
                if smooth_fade < 0.999 {
                    any_fading = true;
                }
                if draw_cmds.len() < MAX_DRAW_SLOTS {
                    if let Some(uni) = compute_tile_uniform(
                        source,
                        cam,
                        lk,
                        smooth_fade,
                        win_w as f64,
                        win_h as f64,
                    ) {
                        draw_cmds.push(DrawCmd { key: lk, uni });
                    }
                }
            }
        }
        return (draw_cmds, any_fading);
    }

    // Keep root levels z0..z1 warm when viewing a completed pyramid
    if source.layout == MapLayout::Pyramid {
        for rz in 0..=source.max_zoom.min(1) {
            let g = source.level_grid(rz);
            for ty in 0..g {
                for tx in 0..g {
                    cache.request(TileKey {
                        z: rz,
                        x: tx,
                        y: ty,
                    });
                }
            }
        }
    }

    let scale = source.level_scale(target_z) as f64;
    let tile_span = source.tile_size as f64 * scale;
    let level_g = source.level_grid(target_z);

    let tx0 = ((vis_x0 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
    let tx1 = ((vis_x1 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
    let ty0 = ((vis_y0 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;
    let ty1 = ((vis_y1 / tile_span).floor() as isize).clamp(0, level_g as isize - 1) as u32;

    let center_tx = (cam.cx / tile_span) as f32;
    let center_ty = (cam.cy / tile_span) as f32;
    let mut vis_tiles: Vec<(u32, u32)> = Vec::new();
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            vis_tiles.push((tx, ty));
        }
    }
    vis_tiles.sort_by(|&(ax, ay), &(bx, by)| {
        let da = (ax as f32 + 0.5 - center_tx).powi(2) + (ay as f32 + 0.5 - center_ty).powi(2);
        let db = (bx as f32 + 0.5 - center_tx).powi(2) + (by as f32 + 0.5 - center_ty).powi(2);
        da.total_cmp(&db)
    });

    let mut ancestors: Vec<TileKey> = Vec::new();
    let mut ancestor_seen: HashSet<TileKey> = HashSet::new();
    let mut foreground: Vec<(TileKey, f32)> = Vec::new();
    let mut any_fading = false;

    for &(tx, ty) in &vis_tiles {
        let key = TileKey {
            z: target_z,
            x: tx,
            y: ty,
        };
        cache.request(key);

        let mut need_ancestor = true;
        if let Some(t) = cache.touch_and_get(key) {
            let age = now.saturating_duration_since(t.loaded_at).as_secs_f32();
            let fade = (age / 0.14).clamp(0.0, 1.0);
            let smooth_fade = fade * fade * (3.0 - 2.0 * fade);
            foreground.push((key, smooth_fade));
            if smooth_fade >= 0.999 {
                need_ancestor = false;
            } else {
                any_fading = true;
            }
        }

        if need_ancestor && source.layout == MapLayout::Pyramid {
            let mut az = target_z;
            let mut ax = tx;
            let mut ay = ty;
            while az > 0 {
                az -= 1;
                ax /= 2;
                ay /= 2;
                let ak = TileKey {
                    z: az,
                    x: ax,
                    y: ay,
                };
                if cache.touch_and_get(ak).is_some() {
                    if ancestor_seen.insert(ak) {
                        ancestors.push(ak);
                    }
                    break;
                }
            }
        }
    }

    // 1-tile prefetch ring around viewport
    if vis_tiles.len() <= 36 {
        let ptx0 = tx0.saturating_sub(1);
        let ptx1 = (tx1 + 1).min(level_g - 1);
        let pty0 = ty0.saturating_sub(1);
        let pty1 = (ty1 + 1).min(level_g - 1);
        for ty in pty0..=pty1 {
            for tx in ptx0..=ptx1 {
                if tx < tx0 || tx > tx1 || ty < ty0 || ty > ty1 {
                    cache.request(TileKey {
                        z: target_z,
                        x: tx,
                        y: ty,
                    });
                }
            }
        }
    }

    // During live RT renders, also project any freshly rendered leaf tiles immediately onto the
    // canvas even when zoomed out (before upper mip levels z0..z{max-1} have been built)!
    let mut live_leaves: Vec<(TileKey, f32)> = Vec::new();
    if spectacle.active
        && source.root == spectacle.out_dir
        && source.layout == MapLayout::Pyramid
        && target_z < source.max_zoom
    {
        let leaf_z = source.max_zoom;
        let leaf_span = source.tile_size as f64;
        let ltx0 =
            ((vis_x0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let ltx1 =
            ((vis_x1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty0 =
            ((vis_y0 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        let lty1 =
            ((vis_y1 / leaf_span).floor() as isize).clamp(0, source.grid as isize - 1) as u32;
        for &(tx, ty) in spectacle.completed_tiles.union(&spectacle.skipped_tiles) {
            if tx < ltx0 || tx > ltx1 || ty < lty0 || ty > lty1 {
                continue;
            }
            let lk = TileKey {
                z: leaf_z,
                x: tx,
                y: ty,
            };
            cache.request(lk);
            if let Some(t) = cache.touch_and_get(lk) {
                let age = now.saturating_duration_since(t.loaded_at).as_secs_f32();
                let fade = (age / 0.22).clamp(0.0, 1.0);
                let smooth_fade = fade * fade * (3.0 - 2.0 * fade);
                if smooth_fade < 0.999 {
                    any_fading = true;
                }
                live_leaves.push((lk, smooth_fade));
            }
        }
    }

    ancestors.sort_by_key(|k| k.z);
    let mut draw_cmds: Vec<DrawCmd> =
        Vec::with_capacity(ancestors.len() + foreground.len() + live_leaves.len());
    for ak in ancestors {
        if draw_cmds.len() >= MAX_DRAW_SLOTS {
            break;
        }
        if let Some(uni) = compute_tile_uniform(source, cam, ak, 1.0, win_w as f64, win_h as f64) {
            draw_cmds.push(DrawCmd { key: ak, uni });
        }
    }
    for (fk, alpha) in foreground {
        if draw_cmds.len() >= MAX_DRAW_SLOTS {
            break;
        }
        if let Some(uni) = compute_tile_uniform(source, cam, fk, alpha, win_w as f64, win_h as f64)
        {
            draw_cmds.push(DrawCmd { key: fk, uni });
        }
    }
    for (lk, alpha) in live_leaves {
        if draw_cmds.len() >= MAX_DRAW_SLOTS {
            break;
        }
        if let Some(uni) = compute_tile_uniform(source, cam, lk, alpha, win_w as f64, win_h as f64)
        {
            draw_cmds.push(DrawCmd { key: lk, uni });
        }
    }

    (draw_cmds, any_fading)
}

fn compute_tile_uniform(
    source: &MapSource,
    cam: &Camera,
    key: TileKey,
    alpha: f32,
    win_w: f64,
    win_h: f64,
) -> Option<TileUniforms> {
    let scale = source.level_scale(key.z) as f64;
    let tile_map_px = source.tile_size as f64 * scale;
    let mx0 = key.x as f64 * tile_map_px;
    let my0 = key.y as f64 * tile_map_px;
    let mx1 = mx0 + tile_map_px;
    let my1 = my0 + tile_map_px;

    let cx0 = mx0.max(0.0);
    let cy0 = my0.max(0.0);
    let cx1 = mx1.min(source.total_width as f64);
    let cy1 = my1.min(source.total_height as f64);
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }

    let u0 = ((cx0 - mx0) / tile_map_px) as f32;
    let v0 = ((cy0 - my0) / tile_map_px) as f32;
    let u1 = ((cx1 - mx0) / tile_map_px) as f32;
    let v1 = ((cy1 - my0) / tile_map_px) as f32;

    let (sx0, sy0) = cam.map_to_screen(cx0, cy0, win_w, win_h);
    let (sx1, sy1) = cam.map_to_screen(cx1, cy1, win_w, win_h);

    let ndc_x0 = (sx0 / win_w * 2.0 - 1.0) as f32;
    let ndc_y_top = (1.0 - sy0 / win_h * 2.0) as f32;
    let ndc_w = ((sx1 - sx0) / win_w * 2.0) as f32;
    let ndc_h = ((sy1 - sy0) / win_h * 2.0) as f32;

    Some(TileUniforms {
        ndc_rect: [ndc_x0, ndc_y_top, ndc_w, ndc_h],
        uv_rect: [u0, v0, u1, v1],
        params: [alpha, 0.0, 0.0, 0.0],
    })
}
pub(crate) fn readback_buffer_to_png(
    device: &wgpu::Device,
    buf: wgpu::Buffer,
    win_w: u32,
    win_h: u32,
    bpr: u32,
    fmt: wgpu::TextureFormat,
    out_file: &Path,
) -> Result<()> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .context("GPU readback channel dropped")?
        .context("GPU readback map failed")?;
    let mapped = slice.get_mapped_range();
    let is_bgra = matches!(
        fmt,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let mut rgb = vec![0u8; (win_w as usize) * (win_h as usize) * 3];
    for y in 0..win_h as usize {
        let row = &mapped[y * bpr as usize..y * bpr as usize + (win_w as usize) * 4];
        for x in 0..win_w as usize {
            let o = (y * win_w as usize + x) * 3;
            if is_bgra {
                rgb[o] = row[x * 4 + 2];
                rgb[o + 1] = row[x * 4 + 1];
                rgb[o + 2] = row[x * 4];
            } else {
                rgb[o] = row[x * 4];
                rgb[o + 1] = row[x * 4 + 1];
                rgb[o + 2] = row[x * 4 + 2];
            }
        }
    }
    drop(mapped);
    buf.unmap();
    buf.destroy();
    save_png_rgb8(out_file, &rgb, win_w, win_h)?;
    Ok(())
}
