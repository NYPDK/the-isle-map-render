//! One scene-wide distance field keeps shallow surf continuous across tile edges.
//! Red stores metres to land. Green stores a broader average of shelf depth.
use wgpu::util::DeviceExt;

pub(super) fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    heights: &[f32],
    side: usize,
    sea_cm: f32,
    span_cm: [f32; 2],
) -> wgpu::TextureView {
    let n = side / 2;
    let spacing = span_cm.map(|v| (v.abs() * 0.01 / n as f32).max(0.01));
    let data = field(heights, side, sea_cm, spacing);
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("coast_distance_depth"),
            size: wgpu::Extent3d {
                width: n as u32,
                height: n as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&data),
    );
    texture.create_view(&Default::default())
}

fn field(heights: &[f32], side: usize, sea_cm: f32, spacing: [f32; 2]) -> Vec<[f32; 2]> {
    let n = side / 2;
    let mut data = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let i = 2 * (y * side + x);
            let h =
                (heights[i] + heights[i + 1] + heights[i + side] + heights[i + side + 1]) * 0.25;
            let distance = if h > sea_cm + 5.0 { 0.0 } else { f32::INFINITY };
            data.push([distance, ((sea_cm - h) * 0.01).clamp(0.0, 60.0)]);
        }
    }

    // Minimise squared distance along each axis in linear time, then
    // round off the raster coastline and soften transitions between shores.
    let mut line = vec![0.0; n];
    let mut hull = Vec::with_capacity(n);
    for (axis, cell) in spacing.into_iter().enumerate() {
        for i in 0..n {
            let idx = |j| if axis == 0 { i * n + j } else { j * n + i };
            for j in 0..n {
                line[j] = data[idx(j)][0];
            }
            transform(&mut line, cell, &mut hull);
            for j in 0..n {
                data[idx(j)][0] = if axis == 0 {
                    line[j]
                } else {
                    line[j].sqrt().min(100_000.0)
                };
            }
        }
    }
    let mut prefix = vec![0.0_f64; n + 1];
    for (axis, cell) in spacing.into_iter().enumerate() {
        for i in 0..n {
            let idx = |j| if axis == 0 { i * n + j } else { j * n + i };
            for (channel, radius_m) in [10.0, 100.0].into_iter().enumerate() {
                let r = ((radius_m / cell).round() as usize).clamp(1, n.saturating_sub(1).max(1));
                for _ in 0..3 {
                    // Prefix sums give both channels a soft filter at fixed cost.
                    for j in 0..n {
                        prefix[j + 1] = prefix[j] + data[idx(j)][channel] as f64;
                    }
                    for j in 0..n {
                        let lo = j.saturating_sub(r);
                        let hi = (j + r + 1).min(n);
                        data[idx(j)][channel] =
                            ((prefix[hi] - prefix[lo]) / (hi - lo) as f64) as f32;
                    }
                }
            }
        }
    }
    data
}

// Each finite sample contributes a parabola. Keep only those that form the
// lower envelope, together with the position where each takes over.
fn transform(line: &mut [f32], cell: f32, hull: &mut Vec<(f32, f32, f32)>) {
    hull.clear();
    for (i, &height) in line.iter().enumerate() {
        if !height.is_finite() {
            continue;
        }
        let x = i as f32 * cell;
        let mut start = f32::NEG_INFINITY;
        while let Some(&(prev_x, prev_height, prev_start)) = hull.last() {
            start = 0.5 * (x + prev_x + (height - prev_height) / (x - prev_x));
            if start > prev_start {
                break;
            }
            hull.pop();
        }
        hull.push((x, height, start));
    }
    if hull.is_empty() {
        return;
    }
    let mut k = 0;
    for (i, d) in line.iter_mut().enumerate() {
        let x = i as f32 * cell;
        while k + 1 < hull.len() && x >= hull[k + 1].2 {
            k += 1;
        }
        *d = hull[k].1 + (x - hull[k].0).powi(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swell_follows_the_closest_land_on_both_axes() {
        let n = 128;
        let mut h = vec![-2000.0; n * n];
        for y in 60..68 {
            h[y * n + 60..y * n + 68].fill(200.0);
        }
        let f = field(&h, n, 0.0, [5.0, 10.0]);
        let at = |x: usize, y: usize| f[y * 64 + x][0];
        for i in 3..24 {
            assert!(at(i, 32) > at(i + 1, 32));
            assert!(at(32, i) > at(32, i + 1));
            assert!((at(i, 32) - at(63 - i, 32)).abs() < 0.01);
            assert!((at(32, i) - at(32, 63 - i)).abs() < 0.01);
        }
        assert!((at(32, 12) - 180.0).abs() < 2.0);
        assert!((at(12, 32) - 90.0).abs() < 2.0);
    }

    #[test]
    fn open_sea_is_finite_and_flat() {
        let f = field(&[-500.0; 64 * 64], 64, 0.0, [6.0; 2]);
        assert!(f.iter().all(|&v| v == [100_000.0, 5.0]));
    }
}
