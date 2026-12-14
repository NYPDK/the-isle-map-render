// Per-MSAA-Sample Physically-Based Path-Traced Lighting Composite
// Crops padded (2048 + 2*GUARD_PX) G-buffer + denoised GI/shadows straight into 2048x2048 4x MSAA HDR + Depth!

const PI: f32 = 3.14159265359;

struct CompositeUniforms {
    sun_dir: vec4<f32>,      // xyz = sun direction
    sun_color: vec4<f32>,    // rgb = sun radiance
    depth_range: vec4<f32>,  // x = z_top, y = z_bot, z = guard_px, w = ocean_height
    fog_params: vec4<f32>,   // x = ref_z_cm, y = fog_strength, z = 0, w = 0
};

@group(0) @binding(0) var<uniform> comp: CompositeUniforms;
@group(0) @binding(1) var gb0_msaa: texture_multisampled_2d<f32>;
@group(0) @binding(2) var gb1_msaa: texture_multisampled_2d<f32>;
@group(0) @binding(3) var gb2_msaa: texture_multisampled_2d<f32>;
@group(0) @binding(4) var depth_msaa: texture_depth_multisampled_2d;
@group(0) @binding(5) var gi_tex: texture_2d<f32>;
@group(0) @binding(6) var shad_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_composite(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vi], 0.0, 1.0);
    return out;
}

fn d_ggx(ndh: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let d = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 1e-6);
}

fn g_schlick_ggx(ndv: f32, rough: f32) -> f32 {
    let r = rough + 1.0;
    let k = (r * r) / 8.0;
    return ndv / (ndv * (1.0 - k) + k + 1e-6);
}

fn g_smith(ndv: f32, ndl: f32, rough: f32) -> f32 {
    return g_schlick_ggx(ndv, rough) * g_schlick_ggx(ndl, rough);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn sample_sky_ibl(dir: vec3<f32>, sun_dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let up = clamp(dir.z, 0.0, 1.0);
    let overcast = clamp(comp.fog_params.z, 0.0, 0.95);
    let warm_low = smoothstep(0.55, 0.18, clamp(sun_dir.z, 0.05, 1.0));
    let zenith = mix(vec3<f32>(0.24, 0.46, 0.84), vec3<f32>(0.26, 0.36, 0.66), warm_low);
    let horizon = mix(vec3<f32>(0.78, 0.88, 0.98), vec3<f32>(1.08, 0.72, 0.45), warm_low);
    var sky = mix(horizon, zenith, pow(up, 0.55));
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_glow = pow(sun_dot, mix(64.0, 4.0, rough)) * mix(1.0, 0.14, rough);
    let sun_tint = mix(vec3<f32>(1.05, 0.94, 0.76), vec3<f32>(1.30, 0.82, 0.44), warm_low);
    sky += sun_tint * sun_glow * (1.0 - overcast * 0.78);
    let overcast_dome = vec3<f32>(0.72, 0.77, 0.84) * mix(0.84, 1.06, pow(up, 0.45));
    sky = mix(sky, overcast_dome, overcast);
    return sky * 0.48;
}

@fragment
fn fs_composite(in: VsOut, @builtin(sample_index) sample_idx: u32) -> FsOut {
    let guard = i32(comp.depth_range.z + 0.5);
    let coord = vec2<i32>(i32(floor(in.pos.x)) + guard, i32(floor(in.pos.y)) + guard);
    let s = i32(sample_idx);

    let d_sample = textureLoad(depth_msaa, coord, s);
    let gb1 = textureLoad(gb1_msaa, coord, s);
    let flags = u32(floor(gb1.w / 16.0 + 0.001));

    var out: FsOut;
    out.depth = d_sample;

    if ((flags & 8u) == 0u) {
        out.color = vec4<f32>(0.003, 0.016, 0.044, 1.0);
        return out;
    }

    let gb0 = textureLoad(gb0_msaa, coord, s);
    let gb2 = textureLoad(gb2_msaa, coord, s);
    let gi_sample = textureLoad(gi_tex, coord, 0);
    let sh_sample = textureLoad(shad_tex, coord, 0);

    let albedo = max(gb0.rgb, vec3<f32>(0.0));
    let rough = clamp(gb0.a, 0.06, 1.0);
    let n = normalize(gb1.xyz);
    let metallic = clamp((gb1.w - f32(flags) * 16.0) / 15.0, 0.0, 1.0);
    let is_foliage = (flags & 1u) != 0u;
    let is_grass = (flags & 2u) != 0u;

    let mat_ao = select(clamp(gb2.w, 0.35, 1.0), 1.0, is_foliage);
    let ss_amt = select(0.0, clamp(gb2.w, 0.0, 2.0), is_foliage);

    // Choose per-sample shadow cleanly on MSAA depth-split edges (grass blades & foliage silhouettes!)
    var shadow = sh_sample.x;
    if ((u32(sh_sample.w) & (1u << sample_idx)) != 0u) {
        shadow = sh_sample.y;
    }

    let indirect_irrad = max(gi_sample.rgb, vec3<f32>(0.0));
    let sky_vis = clamp(gi_sample.a, 0.0, 1.0);

    let v = vec3<f32>(0.0, 0.0, 1.0);
    let l = normalize(comp.sun_dir.xyz);
    let h = normalize(v + l);

    let ndv = max(dot(n, v), 0.001);
    let ndl = max(dot(n, l), 0.0);
    let ndh = max(dot(n, h), 0.0);
    let hdv = max(dot(h, v), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let d_term = d_ggx(ndh, rough);
    let g_term = g_smith(ndv, ndl, rough);
    let f_term = fresnel_schlick(hdv, f0);

    let spec = (d_term * g_term * f_term) / (4.0 * ndv * ndl + 0.001);
    let ks = f_term;
    let kd = (vec3<f32>(1.0) - ks) * (1.0 - metallic);

    let sun_rad = comp.sun_color.rgb;
    var direct = (kd * albedo / PI + spec) * sun_rad * ndl * shadow;

    // Foliage & grass translucent chlorophyll subsurface scatter (respects true UE5 SS Amount including 0.0 on dead leaves!)
    if (is_foliage && ss_amt > 0.01) {
        let wrap_ndl = clamp((dot(n, l) + 0.48) / 1.48, 0.0, 1.0);
        let ss_gain = clamp(ss_amt, 0.0, 2.0) * select(0.16, 0.21, is_grass);
        let ss_col = albedo * vec3<f32>(1.08, 1.36, 0.58) * ss_gain;
        // Sunlit canopy glows richly with natural sunlit tropical chlorophyll translucency!
        direct += ss_col * sun_rad * wrap_ndl * (0.06 + 0.94 * shadow) * 0.48;
    }

    // TRUE PATH-TRACED INDIRECT LIGHTING (exact metallic energy conservation: zero diffuse leak on metals!)
    let diffuse_gi = albedo * (1.0 - metallic) * indirect_irrad * mat_ao;

    // Physical Specular Sky IBL modulated strictly by true 3D sky visibility (`sky_vis`), NOT killed by sun shadow!
    let r_dir = reflect(-v, n);
    let sky_ibl = sample_sky_ibl(r_dir, l, rough);
    let f_ibl = fresnel_schlick(ndv, f0) * (1.0 - rough * 0.65);
    let ibl_strength = mix(0.28, 1.05, metallic) * (1.0 - rough * 0.58);
    let spec_ibl = sky_ibl * f_ibl * ibl_strength * sky_vis * mat_ao;

    var color = direct + diffuse_gi + spec_ibl;

    // Delicate warm-aerial atmospheric perspective across Gateway's 700m elevation range
    let world_z = comp.depth_range.x + d_sample * (comp.depth_range.y - comp.depth_range.x);
    let rel_h = clamp((comp.fog_params.x - world_z) / 90000.0, 0.0, 1.0);
    let overcast = clamp(comp.fog_params.z, 0.0, 0.95);
    let haze_col = mix(vec3<f32>(0.30, 0.38, 0.46), vec3<f32>(0.54, 0.58, 0.64), overcast);
    color = mix(color, haze_col, rel_h * comp.fog_params.y);

    out.color = vec4<f32>(color, 1.0);
    return out;
}
