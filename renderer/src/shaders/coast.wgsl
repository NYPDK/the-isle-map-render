// The ocean uses world coordinates throughout, including on all-sea tiles.
@group(0) @binding(6) var coast_tex: texture_2d<f32>;

struct CoastalWaves {
    normal: vec3<f32>,
    breaker: f32,
};

fn coast_sample(uv: vec2<f32>) -> vec2<f32> {
    return textureSampleLevel(coast_tex, clamp_sampler, uv, 0.0).rg;
}

// Limit direct sunlight on individual facets at map scale. Keep the sky
// reflection and the colour of the water independent of this highlight.
fn ocean_sheen(light: vec3<f32>) -> vec3<f32> {
    return light / (vec3<f32>(1.0) + light * 125.0);
}

fn coastal_waves(xy_cm: vec2<f32>, uv: vec2<f32>, inv_span: vec2<f32>, pixel_cm: f32,
                 distance_m: f32, depth_m: f32, exposure: f32) -> CoastalWaves {
    let p = xy_cm * 0.01;
    let px = pixel_cm * 0.01;
    // Open water has no distance-based phase. Vary the surface gently on
    // two scales and filter out ripples too small for the output pixels.
    let broad = vec2<f32>(
        fbm2(p * 0.028 + vec2<f32>(3.7, 7.6)),
        fbm2(rot2(p, vec2<f32>(0.8, 0.6)) * 0.034 + vec2<f32>(5.6, 2.2))
    ) - 0.5;
    let fine = vec2<f32>(
        fbm2(p * 0.14 + vec2<f32>(12.5, 20.8)),
        fbm2(rot2(p, vec2<f32>(0.6, -0.8)) * 0.17 + vec2<f32>(17.1, 36.9))
    ) - 0.5;
    let ripple = fine * (1.0 - smoothstep(0.5, 1.8, px));
    var tilt = (0.11 * broad + 0.05 * ripple) * mix(0.35, 1.0, exposure);

    // A single broken shoreward wave in shallow water. Distance is only
    // used here, so a small island cannot produce rings across the ocean.
    let shallows = (1.0 - smoothstep(1.5, 5.0, depth_m))
        * (1.0 - smoothstep(18.0, 52.0, distance_m));
    var breaker = 0.0;
    if (shallows > 0.0) {
        let du = 1.0 / vec2<f32>(textureDimensions(coast_tex));
        let dx = vec2<f32>(du.x, 0.0);
        let dy = vec2<f32>(0.0, du.y);
        let grad = vec2<f32>(
            coast_sample(uv + dx).x - coast_sample(uv - dx).x,
            coast_sample(uv + dy).x - coast_sample(uv - dy).x
        ) * (50.0 * inv_span / du);
        let strength = length(grad);
        let shoreward = -grad / max(0.2, strength);
        let reach = shallows * exposure * smoothstep(0.15, 0.8, strength);
        let front = distance_m - 14.0 + 14.0 * broad.x + 2.0 * ripple.y;
        let lift = exp(-front * front * 0.022);
        tilt += shoreward * (front * lift * 0.012 * reach);
        breaker = 0.24 * reach * smoothstep(0.08, 0.45, depth_m)
            * (1.0 - smoothstep(0.85, 1.8, depth_m))
            * (1.0 - smoothstep(0.0, 3.5, abs(front)))
            * smoothstep(-0.03, 0.24, broad.y + ripple.x * 0.3);
    }
    tilt *= smoothstep(0.02, 0.85, depth_m);
    return CoastalWaves(normalize(vec3<f32>(tilt, 1.0)), breaker);
}
