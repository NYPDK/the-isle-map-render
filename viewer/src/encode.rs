use anyhow::{Context, Result, bail};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static SRGB_TO_LIN_LUT: OnceLock<[f32; 256]> = OnceLock::new();
static LIN_TO_SRGB_LUT: OnceLock<[u8; 4096]> = OnceLock::new();
static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn srgb_u8_to_lin(v: u8) -> f32 {
    let lut = SRGB_TO_LIN_LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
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
        for (i, slot) in t.iter_mut().enumerate() {
            let x = i as f32 / 4095.0;
            let s = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        t
    });
    let idx = (c * 4095.0 + 0.5) as usize;
    lut[idx.min(4095)]
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    /// Lossless PNG
    Png,
    /// Pure-Rust JPEG XL (VarDCT lossy: high visual fidelity per byte with parallel encode)
    Jxl,
}

impl OutputFormat {
    pub fn ext(self) -> &'static str {
        match self {
            OutputFormat::Png => "png",
            OutputFormat::Jxl => "jxl",
        }
    }

    pub fn from_ext(ext: &str) -> Self {
        if ext.eq_ignore_ascii_case("jxl") {
            OutputFormat::Jxl
        } else {
            OutputFormat::Png
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            OutputFormat::Png => "PNG (lossless)",
            OutputFormat::Jxl => "JPEG XL (compact)",
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct EncodeOptions {
    pub format: OutputFormat,
    /// JXL butteraugli distance (0.5 = near-lossless, 1.0 = visually lossless, 1.5 = compact high quality)
    pub jxl_distance: f32,
    /// JXL effort (1..=9; 5-7 balances quality and encode speed)
    pub jxl_effort: u8,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            format: OutputFormat::Png,
            jxl_distance: 1.25,
            jxl_effort: 6,
        }
    }
}

pub fn save_rgb8(
    path: &Path,
    rgb: &[u8],
    width: u32,
    height: u32,
    opts: EncodeOptions,
) -> Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    match opts.format {
        OutputFormat::Jxl => {
            let bytes = jxl_encoder::LossyConfig::new(opts.jxl_distance)
                .with_effort(opts.jxl_effort.clamp(1, 9))
                .encode(rgb, width, height, jxl_encoder::PixelLayout::Rgb8)
                .map_err(|e| anyhow::anyhow!("JXL encode failed: {e}"))?;
            std::fs::write(path, &bytes)
                .with_context(|| format!("Failed to write {}", path.display()))?;
            Ok(bytes.len() as u64)
        }
        OutputFormat::Png => {
            save_png_rgb8(path, rgb, width, height)?;
            Ok(std::fs::metadata(path)?.len())
        }
    }
}

/// Atomically writes an encoded RGB8 image via a temporary sibling file followed by rename.
/// Prevents the live viewer from reading half-written tiles.
pub fn save_rgb8_atomic(
    path: &Path,
    rgb: &[u8],
    width: u32,
    height: u32,
    opts: EncodeOptions,
) -> Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("tile");
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{stem}.{}.{seq}.tmp.{}",
        std::process::id(),
        opts.format.ext()
    );
    let tmp_path = path.with_file_name(tmp_name);
    let written = save_rgb8(&tmp_path, rgb, width, height, opts)?;
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        // Fallback for Windows filesystems if destination exists and rename raced
        let _ = std::fs::remove_file(path);
        if let Err(err2) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            bail!(
                "Failed to atomically move {} to {}: {err} / {err2}",
                tmp_path.display(),
                path.display()
            );
        }
    }
    Ok(written)
}

pub fn save_png_rgb8(path: &Path, rgb: &[u8], width: u32, height: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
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

/// Deep ocean background fill for empty pyramid quadrants beyond the valid grid edge.
pub fn make_ocean_fill_tile(dim: usize) -> Vec<u8> {
    let mut buf = vec![0u8; dim * dim * 3];
    // Matches deep open-ocean color of Gateway maps
    const OCEAN_RGB: [u8; 3] = [14, 34, 62];
    for px in buf.chunks_exact_mut(3) {
        px.copy_from_slice(&OCEAN_RGB);
    }
    buf
}

/// Linear-space box-downsamples a square RGB8 image into `dst_dim x dst_dim` (avoids sRGB darkening).
pub fn downsample_rgb8_box(src: &[u8], src_dim: usize, dst_dim: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dst_dim * dst_dim * 3];
    let scale = src_dim as f64 / dst_dim.max(1) as f64;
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
                    r += srgb_u8_to_lin(src[o]);
                    g += srgb_u8_to_lin(src[o + 1]);
                    b += srgb_u8_to_lin(src[o + 2]);
                    cnt += 1;
                }
            }
            let inv = 1.0 / (cnt.max(1) as f32);
            let o = (y * dst_dim + x) * 3;
            dst[o] = lin_to_srgb_u8(r * inv);
            dst[o + 1] = lin_to_srgb_u8(g * inv);
            dst[o + 2] = lin_to_srgb_u8(b * inv);
        }
    }
    dst
}

/// Exact linear-space 2x2 box-downsample of a `dim x dim` RGB8 tile into one `(qx, qy)` quadrant
/// (`half x half`) of a `dim x dim` parent RGB8 tile. Preserves foliage and highlight brightness.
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
            let r = (srgb_u8_to_lin(child_rgb[sx0])
                + srgb_u8_to_lin(child_rgb[sx1])
                + srgb_u8_to_lin(child_rgb[sx2])
                + srgb_u8_to_lin(child_rgb[sx3]))
                * 0.25;
            let g = (srgb_u8_to_lin(child_rgb[sx0 + 1])
                + srgb_u8_to_lin(child_rgb[sx1 + 1])
                + srgb_u8_to_lin(child_rgb[sx2 + 1])
                + srgb_u8_to_lin(child_rgb[sx3 + 1]))
                * 0.25;
            let b = (srgb_u8_to_lin(child_rgb[sx0 + 2])
                + srgb_u8_to_lin(child_rgb[sx1 + 2])
                + srgb_u8_to_lin(child_rgb[sx2 + 2])
                + srgb_u8_to_lin(child_rgb[sx3 + 2]))
                * 0.25;
            parent_rgb[d] = lin_to_srgb_u8(r);
            parent_rgb[d + 1] = lin_to_srgb_u8(g);
            parent_rgb[d + 2] = lin_to_srgb_u8(b);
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
        let file =
            File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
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
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity((w * h * 3) as usize);
                for &g in bytes {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
            other => bail!("Unsupported PNG color type {other:?}"),
        };
        return Ok((w, h, rgb));
    }

    // Decode inside the worker that owns this tile. Nested global Rayon
    // jobs would bypass Studio's limit on concurrent work.
    let img = jxl_oxide::JxlImage::builder()
        .pool(jxl_oxide::JxlThreadPool::none())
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

/// Transcodes a PNG tile to JXL atomically and optionally deletes the source PNG once verified.
pub fn transcode_png_to_jxl(
    png_path: &Path,
    opts: EncodeOptions,
    remove_source_png: bool,
) -> Result<std::path::PathBuf> {
    let (w, h, rgb) = load_tile_rgb8(png_path)?;
    let jxl_path = png_path.with_extension("jxl");
    let jxl_opts = EncodeOptions {
        format: OutputFormat::Jxl,
        jxl_distance: opts.jxl_distance,
        jxl_effort: opts.jxl_effort,
    };
    save_rgb8_atomic(&jxl_path, &rgb, w, h, jxl_opts)?;
    if remove_source_png && jxl_path.is_file() {
        let _ = std::fs::remove_file(png_path);
    }
    Ok(jxl_path)
}
