use anyhow::{Context, Result};
use clap::ValueEnum;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    /// Pure-Rust JPEG XL (VarDCT lossy — best visual fidelity per byte & fast parallel encode!)
    Jxl,
    /// Pure-Rust AVIF (rav1e)
    Avif,
    /// Lossless PNG
    Png,
}

impl OutputFormat {
    pub fn ext(self) -> &'static str {
        match self {
            OutputFormat::Jxl => "jxl",
            OutputFormat::Avif => "avif",
            OutputFormat::Png => "png",
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct EncodeOptions {
    pub format: OutputFormat,
    /// JXL butteraugli distance (0.5 = near-lossless, 1.0 = visually lossless, 1.5 = high quality compact)
    pub jxl_distance: f32,
    /// JXL effort (1..=9; 5-7 is great quality/speed balance)
    pub jxl_effort: u8,
    /// AVIF quality (1..=100; 80-88 is crisp & compact)
    pub avif_quality: f32,
    /// AVIF speed (1..=10; 7-8 recommended for 8K pure-Rust rav1e)
    pub avif_speed: u8,
}

pub fn save_rgb8(
    path: &Path,
    rgb: &[u8],
    width: u32,
    height: u32,
    opts: EncodeOptions,
) -> Result<u64> {
    match opts.format {
        OutputFormat::Jxl => {
            let bytes = jxl_encoder::LossyConfig::new(opts.jxl_distance)
                .with_effort(opts.jxl_effort)
                .encode(rgb, width, height, jxl_encoder::PixelLayout::Rgb8)
                .map_err(|e| anyhow::anyhow!("JXL encode failed: {e}"))?;
            std::fs::write(path, &bytes)
                .with_context(|| format!("Failed to write {}", path.display()))?;
            Ok(bytes.len() as u64)
        }
        OutputFormat::Avif => {
            let pixels: &[rgb::RGB8] = bytemuck::cast_slice(rgb);
            let img = ravif::Img::new(pixels, width as usize, height as usize);
            let encoded = ravif::Encoder::new()
                .with_quality(opts.avif_quality)
                .with_speed(opts.avif_speed)
                .with_bit_depth(ravif::BitDepth::Eight)
                .encode_rgb(img)
                .map_err(|e| anyhow::anyhow!("AVIF encode failed: {e}"))?;
            std::fs::write(path, &encoded.avif_file)
                .with_context(|| format!("Failed to write {}", path.display()))?;
            Ok(encoded.avif_file.len() as u64)
        }
        OutputFormat::Png => {
            save_png_rgb8(path, rgb, width, height)?;
            Ok(std::fs::metadata(path)?.len())
        }
    }
}

pub fn save_png_rgb8(path: &Path, rgb: &[u8], width: u32, height: u32) -> Result<()> {
    let file = File::create(path).with_context(|| format!("Failed to create {}", path.display()))?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgb)?;
    Ok(())
}

/// Linear-space box-downsamples a square RGB8 tile into `dst_dim x dst_dim` (zero sRGB darkening!).
pub fn downsample_rgb8_box(src: &[u8], src_dim: usize, dst_dim: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dst_dim * dst_dim * 3];
    let scale = src_dim as f64 / dst_dim as f64;
    for y in 0..dst_dim {
        let sy0 = (y as f64 * scale).floor() as usize;
        let sy1 = (((y + 1) as f64 * scale).ceil() as usize).min(src_dim);
        for x in 0..dst_dim {
            let sx0 = (x as f64 * scale).floor() as usize;
            let sx1 = (((x + 1) as f64 * scale).ceil() as usize).min(src_dim);
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut cnt = 0u32;
            for sy in sy0..sy1 {
                let row = sy * src_dim;
                for sx in sx0..sx1 {
                    let o = (row + sx) * 3;
                    r += crate::gpu_cache::srgb_u8_to_lin(src[o]);
                    g += crate::gpu_cache::srgb_u8_to_lin(src[o + 1]);
                    b += crate::gpu_cache::srgb_u8_to_lin(src[o + 2]);
                    cnt += 1;
                }
            }
            let inv = 1.0 / (cnt.max(1) as f32);
            let o = (y * dst_dim + x) * 3;
            dst[o] = crate::gpu_cache::lin_to_srgb_u8(r * inv);
            dst[o + 1] = crate::gpu_cache::lin_to_srgb_u8(g * inv);
            dst[o + 2] = crate::gpu_cache::lin_to_srgb_u8(b * inv);
        }
    }
    dst
}

/// Fast exact linear-space 2x2 box-downsample of a `dim x dim` RGB8 tile into one `(qx, qy)` quadrant (`half x half`)
/// of a `dim x dim` parent RGB8 tile! Preserves exact Forest & Dome brightness across all pyramid levels (z7 -> z0).
pub fn blit_downsample_2x2_quadrant(
    child_rgb: &[u8],
    parent_rgb: &mut [u8],
    dim: usize,
    qx: usize,
    qy: usize,
) {
    let half = dim / 2;
    let dst_x0 = qx * half;
    let dst_y0 = qy * half;
    for y in 0..half {
        let sy0 = (y * 2) * dim;
        let sy1 = (y * 2 + 1) * dim;
        let dy = (dst_y0 + y) * dim + dst_x0;
        for x in 0..half {
            let sx0 = (sy0 + x * 2) * 3;
            let sx1 = sx0 + 3;
            let sx2 = (sy1 + x * 2) * 3;
            let sx3 = sx2 + 3;
            let d = (dy + x) * 3;
            let r = (crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx0])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx1])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx2])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx3]))
                * 0.25;
            let g = (crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx0 + 1])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx1 + 1])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx2 + 1])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx3 + 1]))
                * 0.25;
            let b = (crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx0 + 2])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx1 + 2])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx2 + 2])
                + crate::gpu_cache::srgb_u8_to_lin(child_rgb[sx3 + 2]))
                * 0.25;
            parent_rgb[d] = crate::gpu_cache::lin_to_srgb_u8(r);
            parent_rgb[d + 1] = crate::gpu_cache::lin_to_srgb_u8(g);
            parent_rgb[d + 2] = crate::gpu_cache::lin_to_srgb_u8(b);
        }
    }
}

/// Pure-Rust decode of a JXL or PNG tile file back into tightly packed RGB8 `(width, height, rgb)`.
pub fn load_tile_rgb8(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "png" {
        let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let decoder = png::Decoder::new(file);
        let mut reader = decoder.read_info()?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf)?;
        let bytes = &buf[..info.buffer_size()];
        let w = info.width;
        let h = info.height;
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => {
                let mut out = Vec::with_capacity((w * h * 3) as usize);
                for px in bytes.chunks_exact(4) {
                    out.extend_from_slice(&px[..3]);
                }
                out
            }
            other => anyhow::bail!("Unsupported PNG color type {other:?}"),
        };
        return Ok((w, h, rgb));
    }

    // Pure-Rust JPEG XL decode via jxl-oxide
    let img = jxl_oxide::JxlImage::builder()
        .open(path)
        .map_err(|e| anyhow::anyhow!("Failed to open JXL {}: {e}", path.display()))?;
    let w = img.width();
    let h = img.height();
    let render = img
        .render_frame(0)
        .map_err(|e| anyhow::anyhow!("Failed to decode JXL {}: {e}", path.display()))?;
    let fb = render.image_all_channels();
    let ch = fb.channels();
    let src = fb.buf();
    let px_count = (w as usize) * (h as usize);
    let mut rgb = vec![0u8; px_count * 3];
    if ch >= 3 {
        for i in 0..px_count {
            let s = i * ch;
            rgb[i * 3] = (src[s].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[i * 3 + 1] = (src[s + 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[i * 3 + 2] = (src[s + 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    } else {
        for i in 0..px_count {
            let v = (src[i * ch].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[i * 3] = v;
            rgb[i * 3 + 1] = v;
            rgb[i * 3 + 2] = v;
        }
    }
    Ok((w, h, rgb))
}
