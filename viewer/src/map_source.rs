use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub(crate) const DEPTH_FILES: [&str; 5] = [
    "depth_4096.png",
    "depth_8192.png",
    "depth_2048.png",
    "depth_16384.png",
    "depth_32768.png",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PyramidLevelMeta {
    pub z: u32,
    pub grid: u32,
    pub scale: u32,
    pub cm_per_pixel: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PyramidManifest {
    #[serde(default)]
    pub render_revision: u32,
    #[serde(default)]
    pub tile_settings: Option<crate::appearance::TileSettings>,
    pub map_path: String,
    pub grid: u32,
    pub tile_size: u32,
    pub max_zoom: u32,
    pub total_width: u32,
    pub total_height: u32,
    pub total_pixels: u64,
    pub cm_per_pixel: f32,
    pub format: String,
    pub world_min: [f32; 2],
    pub world_max: [f32; 2],
    #[serde(default)]
    pub total_bytes: u64,
    #[serde(default)]
    pub levels: Vec<PyramidLevelMeta>,
}

#[derive(Debug, Clone, Deserialize)]
struct FlatRenderManifest {
    pub map_path: String,
    pub grid: u32,
    pub tile_size: u32,
    pub total_pixels: u64,
    pub total_width: u32,
    pub total_height: u32,
    pub cm_per_pixel: f32,
    pub format: String,
    pub world_min: [f32; 2],
    pub world_max: [f32; 2],
    #[serde(default)]
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapLayout {
    /// Multi-resolution quadtree pyramid: tiles/z{z}/{y:03}/{x:03}.{ext}
    Pyramid,
    /// Legacy flat single-level tile grid: tiles/tile_{x:02}_{y:02}.{ext}
    FlatGrid,
    /// Single standalone image file
    SingleImage,
}

#[derive(Debug, Clone)]
pub struct Landmark {
    pub name: &'static str,
    /// Normalized map coordinates (0..1, 0..1) on full Gateway [-609600..609600]
    pub u: f64,
    pub v: f64,
    /// Target screen view span in meters when flying to this landmark
    pub view_meters: f64,
}

pub const GATEWAY_LANDMARKS: &[Landmark] = &[
    Landmark { name: "Full Island", u: 0.500, v: 0.500, view_meters: 12200.0 },
    Landmark { name: "Volcano", u: 0.720, v: 0.275, view_meters: 1100.0 },
    Landmark { name: "Dome", u: 0.468, v: 0.592, view_meters: 1150.0 },
    Landmark { name: "Dockyard", u: 0.915, v: 0.272, view_meters: 850.0 },
    Landmark { name: "NW Island", u: 0.290, v: 0.195, view_meters: 1600.0 },
    Landmark { name: "Dam", u: 0.558, v: 0.278, view_meters: 1100.0 },
    Landmark { name: "Waterfalls", u: 0.785, v: 0.362, view_meters: 950.0 },
    Landmark { name: "Highlands", u: 0.440, v: 0.375, view_meters: 1800.0 },
    Landmark { name: "South Delta", u: 0.465, v: 0.785, view_meters: 1900.0 },
    Landmark { name: "SW Compound", u: 0.205, v: 0.745, view_meters: 1200.0 },
];

#[derive(Debug, Clone)]
pub struct MapSource {
    pub root: PathBuf,
    pub layout: MapLayout,
    pub map_name: String,
    pub grid: u32,
    pub tile_size: u32,
    pub max_zoom: u32,
    pub total_width: u32,
    pub total_height: u32,
    pub cm_per_pixel: f32,
    pub format: String,
    pub world_min: [f32; 2],
    pub world_max: [f32; 2],
    pub total_bytes: u64,
    pub single_file: Option<PathBuf>,
    /// True when attached to a live RT render session or fresh blueprint canvas
    pub is_live_blueprint: bool,
}

impl MapSource {
    /// Creates a live blueprint map source for an active RT render output directory
    /// (works even before any tiles or pyramid_manifest.json exist on disk).
    pub fn blueprint_live(
        root: PathBuf,
        map_name: impl Into<String>,
        grid: u32,
        tile_size: u32,
        format: impl Into<String>,
        world_min: [f32; 2],
        world_max: [f32; 2],
    ) -> Self {
        let grid = grid.max(1);
        let tile_size = tile_size.max(64);
        let max_zoom = if grid <= 1 {
            0
        } else {
            (grid as f64).log2().ceil() as u32
        };
        let total_width = grid * tile_size;
        let total_height = grid * tile_size;
        let span_cm = (world_max[0] - world_min[0]).abs().max(1.0);
        let cm_per_pixel = span_cm / total_width.max(1) as f32;
        Self {
            root,
            layout: MapLayout::Pyramid,
            map_name: map_name.into(),
            grid,
            tile_size,
            max_zoom,
            total_width,
            total_height,
            cm_per_pixel,
            format: format.into(),
            world_min,
            world_max,
            total_bytes: 0,
            single_file: None,
            is_live_blueprint: true,
        }
    }

    /// Empty Gateway blueprint canvas used if no rendered map exists on disk yet at startup.
    pub fn empty_gateway(root: PathBuf) -> Self {
        Self::blueprint_live(
            root,
            "Gateway (Blueprint)",
            16,
            1024,
            "png",
            [-609_600.0, -609_600.0],
            [609_600.0, 609_600.0],
        )
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        if p.is_file() {
            let (w, h, bounds) = probe_image(p)?;
            let mut name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Map")
                .to_string();
            if bounds.is_some() && w.max(h) > 8192 {
                name.push_str(" (4K preview)");
            }
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("png")
                .to_ascii_lowercase();
            let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let [x0, y0, x1, y1] = bounds.unwrap_or([-609_600., -609_600., 609_600., 609_600.]);
            return Ok(Self {
                root: p.parent().unwrap_or(Path::new(".")).to_path_buf(),
                layout: MapLayout::SingleImage,
                map_name: name,
                grid: 1,
                tile_size: w.max(h),
                max_zoom: 0,
                total_width: w,
                total_height: h,
                cm_per_pixel: (x1 - x0) / w.max(1) as f32,
                format: ext,
                world_min: [x0, y0],
                world_max: [x1, y1],
                total_bytes: sz,
                single_file: Some(p.to_path_buf()),
                is_live_blueprint: false,
            });
        }

        let pyr_mf = p.join("pyramid_manifest.json");
        if pyr_mf.exists() {
            let mf: PyramidManifest = serde_json::from_str(
                &std::fs::read_to_string(&pyr_mf)
                    .with_context(|| format!("Failed to read {}", pyr_mf.display()))?,
            )?;
            let name = mf
                .map_path
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("Gateway")
                .trim_end_matches(".umap")
                .to_string();
            return Ok(Self {
                root: p.to_path_buf(),
                layout: MapLayout::Pyramid,
                map_name: name,
                grid: mf.grid,
                tile_size: mf.tile_size,
                max_zoom: mf.max_zoom,
                total_width: mf.total_width,
                total_height: mf.total_height,
                cm_per_pixel: mf.cm_per_pixel,
                format: mf.format,
                world_min: mf.world_min,
                world_max: mf.world_max,
                total_bytes: mf.total_bytes,
                single_file: None,
                is_live_blueprint: false,
            });
        }

        let flat_mf = p.join("render_manifest.json");
        if flat_mf.exists() {
            let mf: FlatRenderManifest = serde_json::from_str(
                &std::fs::read_to_string(&flat_mf)
                    .with_context(|| format!("Failed to read {}", flat_mf.display()))?,
            )?;
            let name = mf
                .map_path
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("Gateway")
                .trim_end_matches(".umap")
                .to_string();
            return Ok(Self {
                root: p.to_path_buf(),
                layout: MapLayout::FlatGrid,
                map_name: name,
                grid: mf.grid,
                tile_size: mf.tile_size,
                max_zoom: 0,
                total_width: mf.total_width,
                total_height: mf.total_height,
                cm_per_pixel: mf.cm_per_pixel,
                format: mf.format,
                world_min: mf.world_min,
                world_max: mf.world_max,
                total_bytes: mf.total_bytes,
                single_file: None,
                is_live_blueprint: false,
            });
        }

        for candidate in ["overview.png", "preview_4096.png", "preview_2048.png"]
            .into_iter()
            .chain(DEPTH_FILES)
        {
            let cp = p.join(candidate);
            if cp.exists() {
                return Self::open(cp);
            }
        }

        bail!(
            "No pyramid_manifest.json, render_manifest.json, preview or depth PNG found in {}",
            p.display()
        )
    }

    pub fn level_grid(&self, z: u32) -> u32 {
        match self.layout {
            MapLayout::Pyramid => {
                let scale = 1u32 << self.max_zoom.saturating_sub(z);
                (self.grid + scale - 1) / scale
            }
            MapLayout::FlatGrid => self.grid,
            MapLayout::SingleImage => 1,
        }
    }

    pub fn level_scale(&self, z: u32) -> u32 {
        match self.layout {
            MapLayout::Pyramid => 1u32 << self.max_zoom.saturating_sub(z),
            MapLayout::FlatGrid | MapLayout::SingleImage => 1,
        }
    }

    pub fn tile_path(&self, z: u32, tx: u32, ty: u32) -> PathBuf {
        match self.layout {
            MapLayout::Pyramid => {
                let dir = self
                    .root
                    .join("tiles")
                    .join(format!("z{z}"))
                    .join(format!("{ty:03}"));
                let primary = dir.join(format!("{tx:03}.{}", self.format));
                if primary.is_file() {
                    return primary;
                }
                // Fallback between JXL and PNG if tiles on disk use the alternate format
                let alt_ext = if self.format.eq_ignore_ascii_case("jxl") {
                    "png"
                } else {
                    "jxl"
                };
                let alt = dir.join(format!("{tx:03}.{alt_ext}"));
                if alt.is_file() {
                    return alt;
                }
                primary
            }
            MapLayout::FlatGrid => self
                .root
                .join("tiles")
                .join(format!("tile_{tx:02}_{ty:02}.{}", self.format)),
            MapLayout::SingleImage => self.single_file.clone().unwrap_or_default(),
        }
    }

    pub fn overview_path(&self) -> Option<PathBuf> {
        // A depth image may sit alongside a color pyramid in the same folder.
        if self.layout == MapLayout::SingleImage {
            return self.single_file.clone();
        }
        let ov = self.root.join("overview.png");
        if ov.is_file() {
            return Some(ov);
        }
        if self.layout == MapLayout::Pyramid {
            let z0 = self.tile_path(0, 0, 0);
            if z0.is_file() {
                return Some(z0);
            }
        }
        self.single_file.clone()
    }

    pub fn map_px_to_world_cm(&self, px: f64, py: f64) -> (f64, f64) {
        let wx = self.world_min[0] as f64
            + (px / self.total_width.max(1) as f64)
                * (self.world_max[0] - self.world_min[0]) as f64;
        let wy = self.world_min[1] as f64
            + (py / self.total_height.max(1) as f64)
                * (self.world_max[1] - self.world_min[1]) as f64;
        (wx, wy)
    }

    pub fn world_cm_to_map_px(&self, wx: f64, wy: f64) -> (f64, f64) {
        let span_x = (self.world_max[0] - self.world_min[0]).max(1.0) as f64;
        let span_y = (self.world_max[1] - self.world_min[1]).max(1.0) as f64;
        let px = ((wx - self.world_min[0] as f64) / span_x) * self.total_width as f64;
        let py = ((wy - self.world_min[1] as f64) / span_y) * self.total_height as f64;
        (px, py)
    }

    pub fn world_span_meters(&self) -> f64 {
        (self.world_max[0] - self.world_min[0]) as f64 * 0.01
    }
}

/// Reads WorldMin/WorldMax XY bounds from an extracted scene's `manifest.json` if available.
pub fn read_scene_world_bounds(scene_dir: &Path) -> Option<([f32; 2], [f32; 2], String)> {
    let mf_path = scene_dir.join("manifest.json");
    let raw = std::fs::read_to_string(mf_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let wmin = val.get("WorldMin")?.as_array()?;
    let wmax = val.get("WorldMax")?.as_array()?;
    if wmin.len() < 2 || wmax.len() < 2 {
        return None;
    }
    let x0 = wmin[0].as_f64()? as f32;
    let y0 = wmin[1].as_f64()? as f32;
    let x1 = wmax[0].as_f64()? as f32;
    let y1 = wmax[1].as_f64()? as f32;
    let span = (x1 - x0).max(y1 - y0);
    let map_path = val
        .get("MapPath")
        .and_then(|v| v.as_str())
        .unwrap_or("Gateway")
        .to_string();
    Some(([x0, y0], [x0 + span, y0 + span], map_path))
}

fn probe_image(path: &Path) -> Result<(u32, u32, Option<[f32; 4]>)> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "png" {
        let file = std::fs::File::open(path)?;
        let decoder = png::Decoder::new(file);
        let reader = decoder.read_info()?;
        let info = reader.info();
        #[derive(Deserialize)]
        struct DepthMetadata {
            bounds_cm: [f32; 4],
        }
        let bounds = info.uncompressed_latin1_text.iter()
            .find(|field| field.keyword == "SurfaceDepth")
            .and_then(|field| serde_json::from_str::<DepthMetadata>(&field.text).ok())
            .map(|meta| meta.bounds_cm)
            .filter(|[x0, y0, x1, y1]| x1 > x0 && y1 > y0);
        return Ok((info.width, info.height, bounds));
    }
    // Decode inside the worker that owns this tile. Nested global Rayon
    // jobs would bypass Studio's limit on concurrent work.
    let img = jxl_oxide::JxlImage::builder()
        .pool(jxl_oxide::JxlThreadPool::none())
        .open(path)
        .map_err(|e| anyhow::anyhow!("JXL probe failed for {}: {e}", path.display()))?;
    Ok((img.width(), img.height(), None))
}

// Large depth maps don't fit a single Studio texture. Average rows on the
// decode worker, keeping the original dimensions and bounds in MapSource.
fn depth_preview(mut reader: png::Reader<impl std::io::Read>) -> Result<(u32, u32, Vec<u8>)> {
    let (w, h) = reader.info().size();
    let step = w.max(h).div_ceil(4096);
    let (pw, ph) = (w.div_ceil(step), h.div_ceil(step));
    let mut rgba = Vec::with_capacity((pw * ph * 4) as usize);
    let mut sums = vec![0u64; pw as usize];
    for y in (0..h).step_by(step as usize) {
        let rows = step.min(h - y);
        sums.fill(0);
        for _ in 0..rows {
            let row = reader.next_row()?.context("Incomplete depth map")?;
            for (sum, group) in sums.iter_mut().zip(row.data().chunks(step as usize)) {
                *sum += group.iter().map(|&v| u64::from(v)).sum::<u64>();
            }
        }
        for (x, sum) in sums.iter().enumerate() {
            let cols = step.min(w - x as u32 * step);
            let count = u64::from(rows) * u64::from(cols);
            let v = ((sum + count / 2) / count) as u8;
            rgba.extend_from_slice(&[v, v, v, 255]);
        }
    }
    reader.finish()?;
    Ok((pw, ph, rgba))
}

/// Decode a JXL or PNG image into tightly packed RGBA8 for display.
pub fn decode_rgba8(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "png" {
        let file = std::fs::File::open(path)
            .with_context(|| format!("Failed to open {}", path.display()))?;
        let mut decoder = png::Decoder::new(file);
        // Only the display copy is reduced to 8 bits. The exported file stays 16-bit.
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info()?;
        let info = reader.info();
        if info.width.max(info.height) > 8192
            && reader.output_color_type() == (png::ColorType::Grayscale, png::BitDepth::Eight)
        {
            if info.interlaced || info.animation_control.is_some() {
                bail!("Large depth previews require a non-interlaced, single-frame PNG");
            }
            return depth_preview(reader);
        }
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf)?;
        let bytes = &buf[..info.buffer_size()];
        let w = info.width;
        let h = info.height;
        let rgba = match info.color_type {
            png::ColorType::Rgba => bytes.to_vec(),
            png::ColorType::Rgb => {
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for px in bytes.chunks_exact(3) {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for &g in bytes {
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for px in bytes.chunks_exact(2) {
                    out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
                out
            }
            other => bail!("Unsupported PNG color type {other:?}"),
        };
        return Ok((w, h, rgba));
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
    let mut rgba = vec![255u8; px_count * 4];
    if ch >= 3 {
        for i in 0..px_count {
            let s = i * ch;
            let d = i * 4;
            rgba[d] = (src[s].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba[d + 1] = (src[s + 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba[d + 2] = (src[s + 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    } else {
        for i in 0..px_count {
            let v = (src[i * ch].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let d = i * 4;
            rgba[d] = v;
            rgba[d + 1] = v;
            rgba[d + 2] = v;
        }
    }
    Ok((w, h, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_depth_maps_keep_full_coordinates_with_a_bounded_preview() -> Result<()> {
        let root = std::env::temp_dir().join(format!("studio_wide_depth_{}", std::process::id()));
        std::fs::create_dir(&root)?;
        for w in [16384u32, 32768] {
            // A thin strip exercises the real preview ratios without a full-size render.
            let step = w / 4096;
            let h = step + 1;
            let dir = root.join(format!("output/test_{w}"));
            std::fs::create_dir_all(&dir)?;
            let path = dir.join(format!("depth_{w}.png"));
            let mut encoder = png::Encoder::new(std::fs::File::create(&path)?, w, h);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Sixteen);
            encoder.add_text_chunk("SurfaceDepth".into(), r#"{"bounds_cm":[0,0,500,25]}"#.into())?;
            let mut writer = encoder.write_header()?;
            let mut pixels = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let v = if y == step { 255 } else if x % step == 0 { 128 } else { 0 };
                    pixels.extend_from_slice(&[v, 42]);
                }
            }
            writer.write_image_data(&pixels)?;
            writer.finish()?;
            assert!(crate::discovery::scan_map_sources(&root).contains(&path));
            let source = MapSource::open(&dir)?;
            assert_eq!(source.overview_path().as_ref(), Some(&path));
            assert_eq!(source.map_px_to_world_cm(w.into(), h.into()), (500., 25.));
            let (pw, ph, rgba) = decode_rgba8(&path)?;
            assert_eq!((pw, ph), (4096, 2));
            let g = (128 / step) as u8;
            assert_eq!(rgba, [[g, g, g, 255].repeat(4096), vec![255; 4096 * 4]].concat());
        }
        std::fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn depth_image_uses_its_own_bounds_and_overview_and_displays_high_bytes() -> Result<()> {
        let root = std::env::temp_dir().join(format!("studio_depth_{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let dir = root.join("output/test");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("overview.png"), [])?;
        let path = dir.join("depth_4096.png");
        let mut encoder = png::Encoder::new(std::fs::File::create(&path)?, 2, 2);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Sixteen);
        encoder.add_text_chunk("SurfaceDepth".into(), r#"{"bounds_cm":[-50,-100,150,100],"no_data":0}"#.into())?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&[0, 0, 10, 255, 128, 42, 255, 255])?;
        writer.finish()?;
        assert!(crate::discovery::scan_map_sources(&root).contains(&path));
        let source = MapSource::open(&path)?;
        assert_eq!(source.overview_path().as_ref(), Some(&path));
        assert_eq!(source.map_px_to_world_cm(0., 0.), (-50., -100.));
        assert_eq!(source.map_px_to_world_cm(2., 2.), (150., 100.));
        let (w, h, pixels) = decode_rgba8(&path)?;
        assert_eq!((w, h), (2, 2));
        assert_eq!(pixels, [0, 10, 128, 255].map(|v| [v, v, v, 255]).concat());
        std::fs::remove_dir_all(&root)?;
        Ok(())
    }
}
