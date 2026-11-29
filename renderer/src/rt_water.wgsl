enable wgpu_ray_query;
enable wgpu_ray_query_vertex_return;

// Hardware Ray-Traced Water, Rivers, Lakes, Swamps, Waterfalls, Beach Foam & Architectural Dome Glass!
// Reuses exact satellite water optics + inline hardware ray_query for crisp, zero-bias shadows!

const PI: f32 = 3.14159265359;
const INVALID_U32: u32 = 0xFFFFFFFFu;
const RT_LANDSCAPE_CUSTOM_DATA: u32 = 0x00FFFFFFu;

struct CameraUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_color: vec4<f32>,
    ground_color: vec4<f32>,
    landscape_bounds: vec4<f32>,
    water_params: vec4<f32>,
    ao_bounds: vec4<f32>,
    ao_z_params: vec4<f32>,
};

struct MaterialUniforms {
    base_color: vec4<f32>,
    pbr_params: vec4<f32>,
    extra_params: vec4<f32>,
    moss_color: vec4<f32>,
    var_color: vec4<f32>,
    layer_b_params: vec4<f32>,
    layer_c_params: vec4<f32>,
    flags: vec4<u32>,
};

struct RtMaterial {
    base_color: vec4<f32>,
    albedo_slice: i32,
    alpha_slice: i32,
    alpha_cutoff: f32,
    uv_scale: f32,
    flags: vec4<u32>,
};

struct RtSection {
    material_slot: u32,
    default_mat_id: u32,
    index_offset: u32,
    vertex_offset: u32,
};

struct RtInstanceMeta {
    section_base: u32,
    override_offset: u32,
    override_count: u32,
    flags: u32,
};

// Group 0: Camera (same cam_bg as shaders.wgsl!)
@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var _shadow_map_unused: texture_depth_2d;
@group(0) @binding(2) var _shadow_sampler_unused: sampler_comparison;
@group(0) @binding(3) var global_height_tex: texture_2d<f32>;
@group(0) @binding(4) var clamp_sampler: sampler;
@group(0) @binding(5) var _ao_depth_unused: texture_depth_2d;

// Group 1: Material (same mat_bg as shaders.wgsl!)
@group(1) @binding(0) var<uniform> mat: MaterialUniforms;
@group(1) @binding(1) var mat_base_tex: texture_2d<f32>;
@group(1) @binding(2) var mat_norm_tex: texture_2d<f32>;
@group(1) @binding(3) var mat_orm_tex: texture_2d<f32>;
@group(1) @binding(4) var mat_op_tex: texture_2d<f32>;
@group(1) @binding(5) var mat_sampler: sampler;

// Group 2: Resolved opaque HDR scene behind water/glass
@group(2) @binding(0) var scene_color_tex: texture_2d<f32>;
@group(2) @binding(1) var scene_sampler: sampler;

// Group 3: Global hardware RT scene (same rt_scene.rt_bg as rt_pathtrace.wgsl!)
@group(3) @binding(0) var tlas: acceleration_structure<vertex_return>;
@group(3) @binding(1) var<storage, read> rt_mats: array<RtMaterial>;
@group(3) @binding(2) var<storage, read> rt_secs: array<RtSection>;
@group(3) @binding(3) var<storage, read> rt_insts: array<RtInstanceMeta>;
@group(3) @binding(4) var<storage, read> rt_overrides: array<u32>;
@group(3) @binding(5) var<storage, read> rt_uvs: array<u32>;
@group(3) @binding(6) var<storage, read> rt_indices: array<u32>;
@group(3) @binding(7) var alpha_mask_arr: texture_2d_array<f32>;
@group(3) @binding(8) var _gi_albedo_arr: texture_2d_array<f32>;
@group(3) @binding(9) var _global_ls_albedo: texture_2d<f32>;
@group(3) @binding(10) var _rt_global_height: texture_2d<f32>;
@group(3) @binding(11) var rt_repeat_sampler: sampler;
@group(3) @binding(12) var _rt_clamp_sampler: sampler;

struct MeshVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) vcolor: vec4<f32>,
    @location(5) @interpolate(flat) inst_flags: u32,
    @location(6) @interpolate(flat) inst_rand: f32,
};

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    return value_noise(p) * 0.62 + value_noise(p * 2.07 + vec2<f32>(13.1, 7.7)) * 0.38;
}

fn rot2(p: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(p.x * cs.x - p.y * cs.y, p.x * cs.y + p.y * cs.x);
}

fn test_candidate_opaque(custom_data: u32, geom_idx: u32, prim_idx: u32, bary: vec2<f32>) -> bool {
    if (custom_data == RT_LANDSCAPE_CUSTOM_DATA) {
        return true;
    }
    let inst = rt_insts[custom_data];
    let sec = rt_secs[inst.section_base + geom_idx];
    var mat_id = sec.default_mat_id;
    if (inst.override_offset != INVALID_U32 && sec.material_slot < inst.override_count) {
        let ov = rt_overrides[inst.override_offset + sec.material_slot];
        if (ov != INVALID_U32) {
            mat_id = ov;
        }
    }
    if (mat_id >= arrayLength(&rt_mats)) {
        return true;
    }
    let rm = rt_mats[mat_id];
    if (rm.alpha_slice < 0 || sec.index_offset == INVALID_U32) {
        return true;
    }
    let i0 = rt_indices[sec.index_offset + prim_idx * 3u + 0u];
    let i1 = rt_indices[sec.index_offset + prim_idx * 3u + 1u];
    let i2 = rt_indices[sec.index_offset + prim_idx * 3u + 2u];
    let uv0 = unpack2x16float(rt_uvs[sec.vertex_offset + i0]);
    let uv1 = unpack2x16float(rt_uvs[sec.vertex_offset + i1]);
    let uv2 = unpack2x16float(rt_uvs[sec.vertex_offset + i2]);
    let w0 = 1.0 - bary.x - bary.y;
    let uv = (uv0 * w0 + uv1 * bary.x + uv2 * bary.y) * rm.uv_scale;
    let alpha = textureSampleLevel(alpha_mask_arr, rt_repeat_sampler, uv, rm.alpha_slice, 0.0).r;
    return alpha >= rm.alpha_cutoff;
}

fn ign_water(gx: i32, gy: i32, salt: f32) -> f32 {
    let fx = f32(((gx % 4096) + 4096) % 4096) + salt * 5.588238;
    let fy = f32(((gy % 4096) + 4096) % 4096) + salt * 11.176476;
    return fract(52.9829189 * fract(0.06711056 * fx + 0.00583715 * fy));
}

fn build_sun_onb(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.99);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

// 8-ray world-space blue-noise stratified physical area-sun shadow on rivers, lakes, waterfalls & Dome glass!
fn trace_water_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>, px_cm: f32) -> f32 {
    let base_origin = world_pos + vec3<f32>(0.0, 0.0, 2.5) + sun_dir * 1.5;
    let gx = i32(floor(world_pos.x / max(px_cm, 1.0)));
    let gy = i32(floor(world_pos.y / max(px_cm, 1.0)));
    let shift_a = vec2<f32>(ign_water(gx, gy, 3.0), ign_water(gy * 3 - gx, gx * 2 + gy, 19.3));
    let shift_b = vec2<f32>(ign_water(gx, gy, 11.0), ign_water(gy * 3 - gx, gx * 2 + gy, 29.7));
    let onb = build_sun_onb(sun_dir);
    let half_angle_rad = 0.0096; // 0.55 deg solar disk matching land path tracer!

    var rq: ray_query<vertex_return>;
    var vis_sum = 0.0;
    for (var si: u32 = 0u; si < 8u; si++) {
        // 4x2 stratified 2D disk + blue-noise Cranley-Patterson shift
        let cx = si % 4u;
        let cy = si / 4u;
        let j = fract(shift_a + vec2<f32>(f32(si) * 0.75487766, f32(si) * 0.56984029));
        let u = vec2<f32>((f32(cx) + j.x) * 0.25, (f32(cy) + j.y) * 0.5);
        let r = sqrt(max(u.x, 0.0)) * half_angle_rad;
        let phi = 2.0 * PI * u.y;
        let l_dir = normalize(sun_dir + onb[0] * (r * cos(phi)) + onb[1] * (r * sin(phi)));

        // Sub-pixel horizontal jitter eliminates 1-px staircasing on riverbanks & glass frames
        let sub_i = (si * 5u + 3u) % 8u;
        let sj = fract(shift_b + vec2<f32>(f32(sub_i) * 0.75487766, f32(sub_i) * 0.56984029));
        let jx = ((f32(sub_i % 4u) + sj.x) * 0.25 - 0.5) * px_cm * 0.85;
        let jy = ((f32(sub_i / 4u) + sj.y) * 0.5 - 0.5) * px_cm * 0.85;
        let origin = base_origin + vec3<f32>(jx, jy, 0.0);

        rayQueryInitialize(&rq, tlas, RayDesc(
            RAY_FLAG_TERMINATE_ON_FIRST_HIT,
            0x01u,
            1.5,
            65000.0,
            origin,
            l_dir,
        ));
        while (rayQueryProceed(&rq)) {
            let cand = rayQueryGetCandidateIntersection(&rq);
            if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
                if (test_candidate_opaque(cand.instance_custom_data, cand.geometry_index, cand.primitive_index, cand.barycentrics)) {
                    rayQueryConfirmIntersection(&rq);
                }
            }
        }
        let hit = rayQueryGetCommittedIntersection(&rq);
        if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
            vis_sum += 1.0;
        }
    }
    return vis_sum * 0.125;
}

fn sample_sky_ibl(dir: vec3<f32>, sun_dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let up = clamp(dir.z, 0.0, 1.0);
    let zenith = vec3<f32>(0.22, 0.48, 0.88);
    let horizon = vec3<f32>(0.76, 0.90, 1.00);
    var sky = mix(horizon, zenith, pow(up, 0.54));
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_glow = pow(sun_dot, mix(64.0, 4.0, rough)) * mix(1.0, 0.16, rough);
    sky += vec3<f32>(1.05, 0.94, 0.76) * sun_glow;
    return sky * 0.54;
}

// Organic sunlit shallow-water caustic network (pixel-footprint anti-aliased so z7 shimmers & z0-z4 stays silky!)
fn tropical_caustic(world_xy: vec2<f32>, px_cm: f32) -> f32 {
    let aa = smoothstep(55.0, 14.0, px_cm);
    if (aa < 0.01) {
        return 0.0;
    }
    let p1 = rot2(world_xy * 0.0085, vec2<f32>(0.88, 0.47)) + vec2<f32>(4.1, 9.3);
    let p2 = rot2(world_xy * 0.0135, vec2<f32>(-0.52, 0.85)) + vec2<f32>(17.7, 3.4);
    let n1 = abs(value_noise(p1) * 2.0 - 1.0);
    let n2 = abs(value_noise(p2) * 2.0 - 1.0);
    let web = pow(clamp(1.0 - min(n1, n2), 0.0, 1.0), 4.2);
    return web * aa;
}

fn organic_wave_octave(p: vec2<f32>, cs: vec2<f32>, freq: f32, stretch: f32, seed: vec2<f32>) -> f32 {
    let q = rot2(p, cs);
    let qs = vec2<f32>(q.x * freq, q.y * freq / stretch) + seed;
    let wx = value_noise(qs * 0.55 + vec2<f32>(13.7, 29.1)) - 0.5;
    let wy = value_noise(qs * 0.55 + vec2<f32>(47.3, 11.9)) - 0.5;
    let n = value_noise(qs + vec2<f32>(wx, wy) * 0.85);
    return n * (0.72 + 0.28 * n);
}

struct OceanWaveSample {
    normal: vec3<f32>,
    crest: f32,
};

fn ocean_wave_sample(world_xy: vec2<f32>, px_cm: f32, scale_mul: f32, amp: f32) -> OceanWaveSample {
    let d1 = vec2<f32>(0.934, 0.358);
    let d2 = vec2<f32>(0.438, -0.899);
    let d3 = vec2<f32>(-0.375, 0.927);
    let d4 = vec2<f32>(0.891, -0.454);
    let d5 = vec2<f32>(0.139, 0.990);

    let f1 = 0.000065 * scale_mul;
    let f2 = 0.000195 * scale_mul;
    let f3 = 0.000590 * scale_mul;
    let f4 = 0.001750 * scale_mul;
    let f5 = 0.004900 * scale_mul;

    let w1 = 0.34 * smoothstep(2.2, 5.5, (1.0 / f1) / max(px_cm, 1.0));
    let w2 = 0.27 * smoothstep(2.2, 5.5, (1.0 / f2) / max(px_cm, 1.0));
    let w3 = 0.20 * smoothstep(2.0, 5.0, (1.0 / f3) / max(px_cm, 1.0));
    let w4 = 0.12 * smoothstep(1.9, 4.5, (1.0 / f4) / max(px_cm, 1.0));
    let w5 = 0.07 * smoothstep(1.8, 4.2, (1.0 / f5) / max(px_cm, 1.0));

    let packet = 0.62 + 0.72 * fbm2(world_xy * 0.000014 + vec2<f32>(11.4, 27.9));
    let eps = max(px_cm * 0.55, 26.0);

    let h0 = (organic_wave_octave(world_xy, d1, f1, 1.90, vec2<f32>(1.3, 5.7)) * w1
            + organic_wave_octave(world_xy, d2, f2, 1.75, vec2<f32>(19.1, 8.3)) * w2
            + organic_wave_octave(world_xy, d3, f3, 1.60, vec2<f32>(43.7, 21.5)) * w3
            + organic_wave_octave(world_xy, d4, f4, 1.50, vec2<f32>(77.2, 61.9)) * w4
            + organic_wave_octave(world_xy, d5, f5, 1.35, vec2<f32>(113.4, 9.2)) * w5);
    let px = world_xy + vec2<f32>(eps, 0.0);
    let hx = (organic_wave_octave(px, d1, f1, 1.90, vec2<f32>(1.3, 5.7)) * w1
            + organic_wave_octave(px, d2, f2, 1.75, vec2<f32>(19.1, 8.3)) * w2
            + organic_wave_octave(px, d3, f3, 1.60, vec2<f32>(43.7, 21.5)) * w3
            + organic_wave_octave(px, d4, f4, 1.50, vec2<f32>(77.2, 61.9)) * w4
            + organic_wave_octave(px, d5, f5, 1.35, vec2<f32>(113.4, 9.2)) * w5);
    let py = world_xy + vec2<f32>(0.0, eps);
    let hy = (organic_wave_octave(py, d1, f1, 1.90, vec2<f32>(1.3, 5.7)) * w1
            + organic_wave_octave(py, d2, f2, 1.75, vec2<f32>(19.1, 8.3)) * w2
            + organic_wave_octave(py, d3, f3, 1.60, vec2<f32>(43.7, 21.5)) * w3
            + organic_wave_octave(py, d4, f4, 1.50, vec2<f32>(77.2, 61.9)) * w4
            + organic_wave_octave(py, d5, f5, 1.35, vec2<f32>(113.4, 9.2)) * w5);

    let w_sum = max(w1 + w2 + w3 + w4 + w5, 0.05);
    let slope_scale = amp * packet * (220.0 / eps) / w_sum;
    var out: OceanWaveSample;
    out.normal = normalize(vec3<f32>((h0 - hx) * slope_scale, (h0 - hy) * slope_scale, 1.0));
    out.crest = clamp((h0 / w_sum) * packet, 0.0, 1.4);
    return out;
}

fn water_wave_normal(world_xy: vec2<f32>, scale: f32, amp: f32) -> vec3<f32> {
    let p1 = world_xy * scale;
    let p2 = rot2(world_xy * (scale * 2.37), vec2<f32>(0.82, 0.57)) + vec2<f32>(17.3, 41.9);
    let p3 = rot2(world_xy * (scale * 5.11), vec2<f32>(-0.45, 0.89)) + vec2<f32>(71.1, 13.7);
    let e = 0.08;
    let h0 = value_noise(p1) * 0.55 + value_noise(p2) * 0.30 + value_noise(p3) * 0.15;
    let hx = value_noise(p1 + vec2<f32>(e, 0.0)) * 0.55 + value_noise(p2 + vec2<f32>(e * 2.0, 0.0)) * 0.30 + value_noise(p3 + vec2<f32>(e * 4.0, 0.0)) * 0.15;
    let hy = value_noise(p1 + vec2<f32>(0.0, e)) * 0.55 + value_noise(p2 + vec2<f32>(0.0, e * 2.0)) * 0.30 + value_noise(p3 + vec2<f32>(0.0, e * 4.0)) * 0.15;
    return normalize(vec3<f32>((h0 - hx) * amp, (h0 - hy) * amp, 1.0));
}

@fragment
fn fs_water_rt(in: MeshVertOut) -> @location(0) vec4<f32> {
    let uv = in.uv * mat.pbr_params.w;
    let uv_dx = dpdx(uv);
    let uv_dy = dpdy(uv);
    let px_cm = max(length(dpdx(in.world_pos.xy)), length(dpdy(in.world_pos.xy)));
    let water_kind = mat.flags.z;
    let is_glass = (mat.flags.x & 64u) != 0u;
    let tex_dims = vec2<f32>(textureDimensions(scene_color_tex));
    let screen_uv = in.clip_pos.xy / tex_dims;
    let underwater = textureSampleLevel(scene_color_tex, scene_sampler, screen_uv, 0.0).rgb;
    let l = normalize(cam.sun_dir.xyz);
    let v = vec3<f32>(0.0, 0.0, 1.0);
    let h_vec = normalize(l + v);

    // Neutral smoky architectural glass (Dome skylights over interior jungle — matches Vulnona!)
    if (is_glass) {
        let g_tex = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy);
        let n = normalize(in.world_normal);
        let shadow = trace_water_shadow(in.world_pos, l, px_cm);
        let ndl = max(dot(n, l), 0.0);
        let ndv_g = max(dot(n, v), 0.0);
        let tex_luma = dot(g_tex.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let mullion_t = smoothstep(0.28, 0.62, tex_luma);
        // Smoky neutral charcoal glass panes + warm-grey structural mullions (zero green tint!)
        let glass_albedo = mix(vec3<f32>(0.042, 0.044, 0.043), vec3<f32>(0.185, 0.184, 0.175), mullion_t);
        let sky_g = sample_sky_ibl(reflect(-v, n), l, 0.12) * (0.08 + 0.22 * pow(1.0 - ndv_g, 3.0));
        let spec = pow(max(dot(n, h_vec), 0.0), 72.0) * cam.sun_color.rgb * 0.032 * shadow;
        let glass_lit = glass_albedo * (cam.sun_color.rgb * ndl * shadow * 0.24 + vec3<f32>(0.14, 0.15, 0.16)) + sky_g + spec;
        let alpha = mix(0.62, 0.88, mullion_t);
        return vec4<f32>(mix(underwater * vec3<f32>(0.72, 0.72, 0.72), glass_lit, alpha), 1.0);
    }

    let h_uv = clamp(
        vec2<f32>(
            (in.world_pos.x - cam.landscape_bounds.x) * cam.landscape_bounds.z,
            (in.world_pos.y - cam.landscape_bounds.y) * cam.landscape_bounds.w
        ),
        vec2<f32>(0.00025),
        vec2<f32>(0.99975)
    );
    let seabed_z = textureSampleLevel(global_height_tex, clamp_sampler, h_uv, 0.0).r;
    let depth_m = max(0.0, (in.world_pos.z - seabed_z) * 0.01);

    // Waterfalls (kind == 7)
    if (water_kind == 7u) {
        let wf = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy);
        let foam_lin = clamp(max(wf.r, wf.g) * 1.15 + wf.b * 0.45, 0.0, 1.0);
        let foam_mask = pow(foam_lin, 0.40);
        let edge_u = smoothstep(0.0, 0.10, in.uv.x) * smoothstep(1.0, 0.90, in.uv.x);
        let edge_v = smoothstep(0.0, 0.08, in.uv.y) * smoothstep(1.0, 0.92, in.uv.y);
        let noise_mod = fbm2(in.world_pos.xy * 0.025);
        let alpha = clamp(smoothstep(0.18, 0.65, foam_mask) * edge_u * edge_v * (0.72 + 0.28 * noise_mod) * 0.96, 0.0, 0.96);
        let shadow = trace_water_shadow(in.world_pos, l, px_cm);
        let whitewater = mix(vec3<f32>(0.38, 0.56, 0.58), vec3<f32>(1.05, 1.10, 1.14), smoothstep(0.25, 0.68, foam_mask)) * mix(0.42, 1.0, shadow);
        return vec4<f32>(mix(underwater, whitewater, alpha), 1.0);
    }

    // Beach foam splines (kind == 6)
    if (water_kind == 6u) {
        let n_foam = fbm2(in.world_pos.xy * 0.0065) * 0.65 + value_noise(in.world_pos.xy * 0.028) * 0.35;
        let edge_fade = smoothstep(0.0, 0.32, in.uv.y) * smoothstep(1.0, 0.50, in.uv.y);
        let foam_a = clamp(edge_fade * smoothstep(0.36, 0.74, n_foam) * 0.48, 0.0, 0.58);
        let shadow = trace_water_shadow(in.world_pos, l, px_cm);
        let foam_col = vec3<f32>(0.90, 0.94, 0.97) * mix(0.44, 1.0, shadow);
        return vec4<f32>(mix(underwater, foam_col, foam_a), 1.0);
    }

    // Mud wallows (kind == 5)
    if (water_kind == 5u) {
        let wn = water_wave_normal(in.world_pos.xy, 0.012, 0.40);
        let shadow = trace_water_shadow(in.world_pos, l, px_cm);
        let mud_albedo = vec3<f32>(0.070, 0.052, 0.035);
        let ndl = max(dot(wn, l), 0.0);
        let spec = pow(max(dot(wn, h_vec), 0.0), 48.0) * cam.sun_color.rgb * 0.04 * shadow;
        let lit = mud_albedo * (cam.sun_color.rgb / PI * ndl * shadow + vec3<f32>(0.36, 0.46, 0.60)) + spec;
        return vec4<f32>(lit, 1.0);
    }

    // Smooth 2-ring Gaussian ocean depth
    var smooth_depth_m = depth_m;
    if (water_kind == 1u) {
        let r1 = 12000.0 * cam.landscape_bounds.z;
        let r2 = 28000.0 * cam.landscape_bounds.z;
        let mn = vec2<f32>(0.0005);
        let mx = vec2<f32>(0.9995);
        var s1 = 0.0;
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r1,  0.0), mn, mx), 0.0).r, in.world_pos.z);
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r1,  0.0), mn, mx), 0.0).r, in.world_pos.z);
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( 0.0,  r1), mn, mx), 0.0).r, in.world_pos.z);
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( 0.0, -r1), mn, mx), 0.0).r, in.world_pos.z);
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r1,  r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r1,  r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r1, -r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        s1 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r1, -r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        var s2 = 0.0;
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r2,  0.0), mn, mx), 0.0).r, in.world_pos.z);
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r2,  0.0), mn, mx), 0.0).r, in.world_pos.z);
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( 0.0,  r2), mn, mx), 0.0).r, in.world_pos.z);
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( 0.0, -r2), mn, mx), 0.0).r, in.world_pos.z);
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r2,  r2) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r2,  r2) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r2, -r2) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        s2 += min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r2, -r2) * 0.707, mn, mx), 0.0).r, in.world_pos.z);
        let avg_z = (s1 * 0.55 + s2 * 0.45) * 0.125;
        smooth_depth_m = max(0.0, (in.world_pos.z - avg_z) * 0.01);
    }

    let is_tidal_river = (water_kind == 4u) && (abs(in.world_pos.z - cam.water_params.x) < 90.0) && (in.world_pos.x < 40000.0);

    // =========================================================================
    // STYLIZED TROPICAL PARADISE WATER PALETTE
    //  - Ocean: luminous Caribbean aquamarine reefs -> vibrant cerulean lagoon -> deep jewel sapphire-indigo!
    //  - Lakes: bright reflective emerald-cerulean tropical mirror lakes!
    //  - Rivers: crystal-clear jewel emerald-turquoise jungle rivers with sunlit pebble caustics!
    // =========================================================================
    var shallow_tint = vec3<f32>(0.019, 0.155, 0.146);
    var mid_color    = vec3<f32>(0.005, 0.064, 0.104);
    var deep_color   = vec3<f32>(0.0017, 0.013, 0.049);
    var extinction   = vec3<f32>(1.85, 0.78, 0.66);
    var foam_dist_m  = 1.30;
    var foam_str     = 0.56;
    var shadow_floor = 0.42;
    var glint_str    = 0.36;
    var refl_str     = 0.24;
    var fresnel_base = 0.024;
    var caustic_str  = 0.34;

    if (is_tidal_river) {
        // Tidal tropical estuaries: glowing aqua-emerald shallows -> jewel marine teal-blue
        shallow_tint = vec3<f32>(0.022, 0.132, 0.124);
        mid_color    = vec3<f32>(0.008, 0.064, 0.092);
        deep_color   = vec3<f32>(0.004, 0.032, 0.068);
        extinction   = vec3<f32>(1.78, 0.86, 0.74);
        foam_dist_m  = 0.36;
        foam_str     = 0.25;
        shadow_floor = 0.40;
        glint_str    = 0.20;
        refl_str     = 0.24;
        fresnel_base = 0.030;
        caustic_str  = 0.26;
    } else if (water_kind == 2u) {
        // Inland Tropical Lakes (Highlands Lake, NE Lake, Dam Lake): luminous jade-cerulean with crisp sky reflection!
        shallow_tint = vec3<f32>(0.034, 0.118, 0.112);
        mid_color    = vec3<f32>(0.020, 0.082, 0.096);
        deep_color   = vec3<f32>(0.012, 0.056, 0.078);
        extinction   = vec3<f32>(1.75, 0.94, 0.84);
        foam_dist_m  = 0.24;
        foam_str     = 0.18;
        shadow_floor = 0.42;
        glint_str    = 0.16;
        refl_str     = 0.36;
        fresnel_base = 0.052;
        caustic_str  = 0.22;
    } else if (water_kind == 3u) {
        // Southern Swamp & Marsh: rich reflective jade-teak tropical bayou + organic duckweed
        shallow_tint = vec3<f32>(0.026, 0.064, 0.056);
        mid_color    = vec3<f32>(0.016, 0.048, 0.054);
        deep_color   = vec3<f32>(0.011, 0.036, 0.046);
        extinction   = vec3<f32>(2.10, 1.32, 1.18);
        foam_dist_m  = 0.10;
        foam_str     = 0.08;
        shadow_floor = 0.38;
        glint_str    = 0.12;
        refl_str     = 0.28;
        fresnel_base = 0.042;
        caustic_str  = 0.06;
    } else if (water_kind == 4u) {
        // Elevated Inland Jungle Rivers: vibrant clear emerald-turquoise water with sunlit shoals!
        shallow_tint = vec3<f32>(0.032, 0.142, 0.122);
        mid_color    = vec3<f32>(0.015, 0.088, 0.088);
        deep_color   = vec3<f32>(0.009, 0.056, 0.072);
        extinction   = vec3<f32>(1.65, 0.84, 0.74);
        foam_dist_m  = 0.35;
        foam_str     = 0.28;
        shadow_floor = 0.40;
        glint_str    = 0.22;
        refl_str     = 0.24;
        fresnel_base = 0.032;
        caustic_str  = 0.28;
    }

    if (water_kind == 1u) {
        let cur1 = fbm2(in.world_pos.xy * 0.0000042 + vec2<f32>(2.7, 8.1));
        let cur2 = fbm2(rot2(in.world_pos.xy * 0.000013, vec2<f32>(0.80, 0.60)) + vec2<f32>(19.3, 4.9));
        let current_t = cur1 * 0.62 + cur2 * 0.38;
        // Rich jewel sapphire-indigo -> tropical cobalt currents across the deep sea!
        let abyss_col   = vec3<f32>(0.0015, 0.0118, 0.043);
        let pelagic_alt = vec3<f32>(0.0050, 0.0350, 0.079);
        deep_color = mix(abyss_col, pelagic_alt, current_t);
        mid_color *= mix(0.86, 1.16, cur2);
    }

    // Skip RT shadow query in deep open ocean (>18 m depth & water_kind==1) where nothing can cast a shadow!
    var shadow = 1.0;
    if (water_kind != 1u || depth_m < 18.0) {
        shadow = trace_water_shadow(in.world_pos, l, px_cm);
    }

    // Sunlit shallow-water tropical seabed caustics (visible over 0.1..4.5m sandy reefs & clear rivers!)
    var underwater_lit = underwater;
    if (depth_m > 0.06 && depth_m < 4.5 && caustic_str > 0.01 && shadow > 0.05) {
        let caust = tropical_caustic(in.world_pos.xy, px_cm);
        let c_depth_w = smoothstep(0.06, 0.45, depth_m) * (1.0 - smoothstep(1.8, 4.5, depth_m));
        underwater_lit += vec3<f32>(0.24, 0.46, 0.42) * caust * c_depth_w * caustic_str * shadow;
    }

    let transmit = exp(-depth_m * extinction);
    let eff_mid_depth = select(depth_m, mix(depth_m, smooth_depth_m, smoothstep(1.4, 3.8, depth_m)), water_kind == 1u);
    let mid_t = 1.0 - exp(-eff_mid_depth * 0.28);
    let deep_t = 1.0 - exp(-max(0.0, smooth_depth_m - 3.2) * 0.090);
    let water_body = mix(mix(shallow_tint, mid_color, mid_t), deep_color, deep_t);
    var col = underwater_lit * transmit + water_body * (vec3<f32>(1.0) - transmit);

    if (water_kind == 3u) {
        let dw_n = fbm2(in.world_pos.xy * 0.0014 + vec2<f32>(4.2, 9.7)) * 0.65 + value_noise(in.world_pos.xy * 0.0065) * 0.35;
        let dw_mask = smoothstep(0.56, 0.74, dw_n) * (1.0 - transmit.g) * 0.52;
        let dw_col = vec3<f32>(0.072, 0.102, 0.036);
        col = mix(col, dw_col, dw_mask);
    }

    var wn = vec3<f32>(0.0, 0.0, 1.0);
    var crest = 0.0;
    if (water_kind == 1u) {
        let shelter = mix(0.28, 1.0, smoothstep(0.6, 5.5, depth_m));
        let ws = ocean_wave_sample(in.world_pos.xy, px_cm, 1.0, 0.30 * shelter);
        wn = ws.normal;
        crest = ws.crest * shelter;
    } else if (water_kind == 4u) {
        let ws = ocean_wave_sample(in.world_pos.xy, px_cm, 2.8, 0.20);
        wn = ws.normal;
        crest = ws.crest * 0.4;
    } else {
        let ws = ocean_wave_sample(in.world_pos.xy, px_cm, 2.0, 0.13);
        wn = ws.normal;
        crest = 0.0;
    }

    let ndl_w = clamp(dot(wn, l), 0.0, 1.0);
    let wave_shade = mix(0.84, 1.18, smoothstep(0.45, 0.90, ndl_w));
    col *= wave_shade;
    if (water_kind == 1u) {
        // Luminous tropical aquamarine subsurface glow through windward ocean wave crests!
        let sss_crest = smoothstep(0.72, 1.20, crest) * smoothstep(0.55, 0.90, ndl_w) * shadow;
        col += vec3<f32>(0.010, 0.056, 0.064) * sss_crest * 0.62;
    }

    let ndv = max(dot(wn, v), 0.0);
    let ndh = max(dot(wn, h_vec), 0.0);
    let fresnel = fresnel_base + 0.34 * pow(1.0 - ndv, 4.0);
    let sky_refl = sample_sky_ibl(reflect(-v, wn), l, 0.07) * refl_str;
    let broad_spec = pow(ndh, 32.0) * cam.sun_color.rgb * (glint_str * 0.042) * shadow;
    let sharp_glint = pow(ndh, 170.0) * cam.sun_color.rgb * (glint_str * 0.72) * shadow;

    // Gentle cool sky-tinted shadow on water instead of harsh darkening!
    let shadow_tint = mix(vec3<f32>(shadow_floor * 0.88, shadow_floor * 0.96, shadow_floor * 1.12), vec3<f32>(1.0), shadow);
    col = mix(col * shadow_tint, sky_refl, fresnel) + broad_spec + sharp_glint;

    if (water_kind == 1u && depth_m > 3.5) {
        let wc_n = value_noise(in.world_pos.xy * 0.0075 + vec2<f32>(3.7, 9.1));
        let wc = smoothstep(1.12, 1.34, crest) * smoothstep(0.68, 0.90, wc_n) * 0.36;
        let wc_col = vec3<f32>(0.88, 0.96, 0.99) * mix(0.48, 1.0, shadow);
        col = mix(col, wc_col, wc);
    }

    if (depth_m < foam_dist_m && depth_m > 0.01) {
        let f_n1 = fbm2(in.world_pos.xy * 0.0055 + vec2<f32>(1.7, 4.3));
        let f_n2 = value_noise(in.world_pos.xy * 0.024);
        let shore_t = 1.0 - depth_m / foam_dist_m;
        let wash = smoothstep(0.58, 0.95, shore_t + (f_n1 - 0.5) * 0.28) * (0.55 + 0.45 * f_n2);
        let wave_band = value_noise(in.world_pos.xy * 0.0038 + vec2<f32>(depth_m * 1.4, -depth_m * 0.9));
        let breaker = smoothstep(0.56, 0.88, wave_band) * smoothstep(0.10, 0.58, shore_t) * smoothstep(0.38, 0.78, f_n1) * 0.62;
        let foam = clamp((wash + breaker) * foam_str, 0.0, 0.88);
        let foam_lit = vec3<f32>(0.92, 0.98, 1.00) * mix(0.48, 1.0, shadow);
        col = mix(col, foam_lit, foam);
    }

    // Matching subtle atmospheric perspective (same ref_z=70000 & haze=0.032 as rt_composite.wgsl for seamless shorelines!)
    let rel_h = clamp((70000.0 - in.world_pos.z) / 90000.0, 0.0, 1.0);
    let haze_col = vec3<f32>(0.30, 0.38, 0.46);
    col = mix(col, haze_col, rel_h * 0.032);

    return vec4<f32>(col, 1.0);
}
