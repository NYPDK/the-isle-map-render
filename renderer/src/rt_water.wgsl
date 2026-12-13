enable wgpu_ray_query;
enable wgpu_ray_query_vertex_return;

// Hardware Ray-Traced Photorealistic Water, Rivers, Lakes, Swamps, Waterfalls, Beach Foam & Dome Glass.
// Features:
// - 6-band Nyquist-filtered directional trochoidal waves, cross-chop, wind wavelets & capillary micro-ripples
// - True optical Snell's law refraction (IOR 1.333) with dry-shore guard & subtle prismatic RGB dispersion
// - Real hardware ray_query reflections of overhanging trees, cliffs, boulders, Dome & physical sky dome
// - Dual-scale Voronoi F2-F1 sunlit underwater caustics occluded by 8-ray hardware RT area-sun shadows
// - Exposure-gated lacy Voronoi shoreline swash foam, curving shoaling surf arcs & wave-crest SSS glow
// - Biome-specific optics: exposed ocean, sheltered mangrove estuaries, wind-patched lakes, flowing rivers, mirror swamps

const PI: f32 = 3.14159265359;
const INVALID_U32: u32 = 0xFFFFFFFFu;
const RT_LANDSCAPE_CUSTOM_DATA: u32 = 0x00FFFFFFu;

struct CameraUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_color: vec4<f32>,       // rgb = sky tint/radiance scale, a = overcast_factor (0..1)
    ground_color: vec4<f32>,    // rgb = ground bounce tint, a = exposure
    landscape_bounds: vec4<f32>,
    water_params: vec4<f32>,    // x = ocean_height_cm, y = wetness_blend, z = style_mode, w = tile_world_cm
    ao_bounds: vec4<f32>,
    ao_z_params: vec4<f32>,     // x = z_max, y = z_span, z = px_cm, w = is_pure_ocean (>0.5 skips TLAS)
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

// Group 0: Camera
@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var _shadow_map_unused: texture_depth_2d;
@group(0) @binding(2) var _shadow_sampler_unused: sampler_comparison;
@group(0) @binding(3) var global_height_tex: texture_2d<f32>;
@group(0) @binding(4) var clamp_sampler: sampler;
@group(0) @binding(5) var _ao_depth_unused: texture_depth_2d;

// Group 1: Material
@group(1) @binding(0) var<uniform> mat: MaterialUniforms;
@group(1) @binding(1) var mat_base_tex: texture_2d<f32>;
@group(1) @binding(2) var mat_norm_tex: texture_2d<f32>;
@group(1) @binding(3) var mat_orm_tex: texture_2d<f32>;
@group(1) @binding(4) var mat_op_tex: texture_2d<f32>;
@group(1) @binding(5) var mat_sampler: sampler;

// Group 2: Resolved opaque HDR scene behind water/glass
@group(2) @binding(0) var scene_color_tex: texture_2d<f32>;
@group(2) @binding(1) var scene_sampler: sampler;

// Group 3: Global hardware RT scene
@group(3) @binding(0) var tlas: acceleration_structure<vertex_return>;
@group(3) @binding(1) var<storage, read> rt_mats: array<RtMaterial>;
@group(3) @binding(2) var<storage, read> rt_secs: array<RtSection>;
@group(3) @binding(3) var<storage, read> rt_insts: array<RtInstanceMeta>;
@group(3) @binding(4) var<storage, read> rt_overrides: array<u32>;
@group(3) @binding(5) var<storage, read> rt_uvs: array<u32>;
@group(3) @binding(6) var<storage, read> rt_indices: array<u32>;
@group(3) @binding(7) var alpha_mask_arr: texture_2d_array<f32>;
@group(3) @binding(8) var gi_albedo_arr: texture_2d_array<f32>;
@group(3) @binding(9) var global_ls_albedo: texture_2d<f32>;
@group(3) @binding(10) var _rt_global_height: texture_2d<f32>;
@group(3) @binding(11) var rt_repeat_sampler: sampler;
@group(3) @binding(12) var rt_clamp_sampler: sampler;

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

// =============================================================================
// Smooth C2 Quintic Noise, Voronoi F2-F1 & Math Primitives (100% World-Space)
// =============================================================================

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash_grad2(i: vec2<f32>) -> vec2<f32> {
    let a = hash21(i) * 6.28318530718;
    return vec2<f32>(cos(a), sin(a));
}

// Isotropic 2D Simplex Gradient Noise (value in 0..1 + exact analytic xy gradient).
// Completely eliminates square grid creases & boxy artifacts at 1:1 zoom!
fn quintic_noise_grad(p: vec2<f32>) -> vec3<f32> {
    let k1: f32 = 0.36602540378; // (sqrt(3) - 1) / 2
    let k2: f32 = 0.21132486541; // (3 - sqrt(3)) / 6

    let i = floor(p + (p.x + p.y) * k1);
    let a = p - i + (i.x + i.y) * k2;
    let m = select(0.0, 1.0, a.x > a.y);
    let o = vec2<f32>(m, 1.0 - m);
    let b = a - o + vec2<f32>(k2);
    let c = a - vec2<f32>(1.0 - 2.0 * k2);

    let ga = hash_grad2(i);
    let gb = hash_grad2(i + o);
    let gc = hash_grad2(i + vec2<f32>(1.0, 1.0));

    let va = dot(ga, a);
    let vb = dot(gb, b);
    let vc = dot(gc, c);

    let ta = max(0.5 - dot(a, a), 0.0);
    let tb = max(0.5 - dot(b, b), 0.0);
    let tc = max(0.5 - dot(c, c), 0.0);

    let ta2 = ta * ta;
    let tb2 = tb * tb;
    let tc2 = tc * tc;
    let ta4 = ta2 * ta2;
    let tb4 = tb2 * tb2;
    let tc4 = tc2 * tc2;

    let raw = ta4 * va + tb4 * vb + tc4 * vc;
    let draw = ta4 * ga - 8.0 * ta2 * ta * va * a
             + tb4 * gb - 8.0 * tb2 * tb * vb * b
             + tc4 * gc - 8.0 * tc2 * tc * vc * c;

    return vec3<f32>(clamp(raw * 42.0 + 0.5, 0.0, 1.0), draw.x * 42.0, draw.y * 42.0);
}

fn quintic_noise(p: vec2<f32>) -> f32 {
    return quintic_noise_grad(p).x;
}

fn fbm2(p: vec2<f32>) -> f32 {
    return quintic_noise(p) * 0.62 + quintic_noise(p * 2.07 + vec2<f32>(13.1, 7.7)) * 0.38;
}

fn fbm3(p: vec2<f32>) -> f32 {
    return quintic_noise(p) * 0.54
         + quintic_noise(p * 2.09 + vec2<f32>(13.1, 7.7)) * 0.30
         + quintic_noise(p * 4.21 + vec2<f32>(41.3, 19.9)) * 0.16;
}

fn rot2(p: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(p.x * cs.x - p.y * cs.y, p.x * cs.y + p.y * cs.x);
}

// True 2D Voronoi F2 - F1 distance-to-ridge (crisp organic cell web for caustics & lacy sea-foam)
fn voronoi_edge(p: vec2<f32>) -> f32 {
    let n = floor(p);
    let f = fract(p);
    var f1 = 8.0;
    var f2 = 8.0;
    for (var j: i32 = -1; j <= 1; j++) {
        for (var i: i32 = -1; i <= 1; i++) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = hash22(n + g) * 0.84 + vec2<f32>(0.08);
            let r = g + o - f;
            let d = dot(r, r);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return sqrt(f2) - sqrt(f1);
}

fn d_ggx(ndh: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let d = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 1e-6);
}

fn g_schlick_ggx(ndv: f32, rough: f32) -> f32 {
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    return ndv / (ndv * (1.0 - k) + k + 1e-6);
}

// =============================================================================
// Hardware Ray-Query Scene Helpers (Opaque Test, Shadows & Real RT Reflections)
// =============================================================================

fn resolve_hit_material(custom_data: u32, geom_idx: u32) -> u32 {
    let inst = rt_insts[custom_data];
    let sec = rt_secs[inst.section_base + geom_idx];
    var mat_id = sec.default_mat_id;
    if (inst.override_offset != INVALID_U32 && sec.material_slot < inst.override_count) {
        let ov = rt_overrides[inst.override_offset + sec.material_slot];
        if (ov != INVALID_U32) {
            mat_id = ov;
        }
    }
    return mat_id;
}

fn interpolate_hit_uv(sec: RtSection, prim_idx: u32, bary: vec2<f32>) -> vec2<f32> {
    let i0 = rt_indices[sec.index_offset + prim_idx * 3u + 0u];
    let i1 = rt_indices[sec.index_offset + prim_idx * 3u + 1u];
    let i2 = rt_indices[sec.index_offset + prim_idx * 3u + 2u];
    let uv0 = unpack2x16float(rt_uvs[sec.vertex_offset + i0]);
    let uv1 = unpack2x16float(rt_uvs[sec.vertex_offset + i1]);
    let uv2 = unpack2x16float(rt_uvs[sec.vertex_offset + i2]);
    let w0 = 1.0 - bary.x - bary.y;
    return uv0 * w0 + uv1 * bary.x + uv2 * bary.y;
}

fn test_candidate_opaque(custom_data: u32, geom_idx: u32, prim_idx: u32, bary: vec2<f32>) -> bool {
    if (custom_data == RT_LANDSCAPE_CUSTOM_DATA) {
        return true;
    }
    let inst = rt_insts[custom_data];
    let sec = rt_secs[inst.section_base + geom_idx];
    let mat_id = resolve_hit_material(custom_data, geom_idx);
    if (mat_id >= arrayLength(&rt_mats)) {
        return true;
    }
    let rm = rt_mats[mat_id];
    if (rm.alpha_slice < 0 || sec.index_offset == INVALID_U32) {
        return true;
    }
    let uv = interpolate_hit_uv(sec, prim_idx, bary) * rm.uv_scale;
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

// Physically calibrated sky dome radiance for water reflections (respects preset warmth & overcast!)
fn eval_water_sky(dir: vec3<f32>, sun_dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let up = clamp(dir.z, 0.0, 1.0);
    let sun_el = clamp(sun_dir.z, 0.05, 1.0);
    let warm_low = smoothstep(0.55, 0.18, sun_el);
    let overcast = clamp(cam.sky_color.a, 0.0, 0.95);

    let zenith_day = vec3<f32>(0.16, 0.42, 0.86);
    let horizon_day = vec3<f32>(0.70, 0.87, 1.00);
    let zenith_gold = vec3<f32>(0.22, 0.32, 0.64);
    let horizon_gold = vec3<f32>(1.12, 0.72, 0.44);

    let zenith = mix(zenith_day, zenith_gold, warm_low);
    let horizon = mix(horizon_day, horizon_gold, warm_low);
    var sky = mix(horizon, zenith, pow(up, 0.56));

    // Solar Mie aureole (clean physical atmosphere, no blotchy cloud spots in calm lakes!)
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_glow = pow(sun_dot, mix(68.0, 5.0, rough)) * mix(1.05, 0.18, rough);
    let sun_tint = normalize(max(cam.sun_color.rgb, vec3<f32>(0.1))) * 1.65;
    sky += sun_tint * sun_glow * (1.0 - overcast * 0.78);

    // Overcast cloud dome blend
    let overcast_dome = vec3<f32>(0.68, 0.74, 0.82) * mix(0.84, 1.08, pow(up, 0.45));
    sky = mix(sky, overcast_dome, overcast);

    return sky * 0.58;
}

// 8-ray world-space blue-noise stratified physical area-sun shadow on rivers, lakes, ocean, waterfalls & Dome glass
fn trace_water_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>, px_cm: f32) -> f32 {
    let base_origin = world_pos + vec3<f32>(0.0, 0.0, 2.5) + sun_dir * 1.5;
    let gx = i32(floor(world_pos.x / max(px_cm, 1.0)));
    let gy = i32(floor(world_pos.y / max(px_cm, 1.0)));
    let shift_a = vec2<f32>(ign_water(gx, gy, 3.0), ign_water(gy * 3 - gx, gx * 2 + gy, 19.3));
    let shift_b = vec2<f32>(ign_water(gx, gy, 11.0), ign_water(gy * 3 - gx, gx * 2 + gy, 29.7));
    let onb = build_sun_onb(sun_dir);
    let overcast = clamp(cam.sky_color.a, 0.0, 0.95);
    let half_angle_rad = mix(0.0096, 0.10, overcast);

    var rq: ray_query<vertex_return>;
    let coarse_overview = px_cm > 160.0;
    let ray_count: u32 = select(8u, 2u, coarse_overview);
    var vis_sum = 0.0;
    for (var si: u32 = 0u; si < ray_count; si++) {
        let cx = si % 4u;
        let cy = si / 4u;
        let j = fract(shift_a + vec2<f32>(f32(si) * 0.75487766, f32(si) * 0.56984029));
        let u = vec2<f32>((f32(cx) + j.x) * 0.25, (f32(cy) + j.y) * 0.5);
        let r = sqrt(max(u.x, 0.0)) * half_angle_rad;
        let phi = 2.0 * PI * u.y;
        let l_dir = normalize(sun_dir + onb[0] * (r * cos(phi)) + onb[1] * (r * sin(phi)));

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
    return vis_sum / f32(ray_count);
}

// True hardware ray-traced reflection of overhanging trees, cliffs, rocks, Dome & sky!
// Returns vec4(radiance.rgb, geom_hit_weight) where geom_hit_weight is 1.0 for nearby scene hits and 0.0 for sky.
// Reuses a single local ray_query sequentially (100% Mesa RADV + Windows DX12/Vulkan safe).
fn trace_water_reflection(world_pos: vec3<f32>, refl_dir: vec3<f32>, sun_dir: vec3<f32>, rough: f32) -> vec4<f32> {
    let sky_fallback = eval_water_sky(refl_dir, sun_dir, rough);
    let r_dir = normalize(vec3<f32>(refl_dir.x, refl_dir.y, max(refl_dir.z, 0.28)));
    let origin = world_pos + vec3<f32>(0.0, 0.0, 14.0);

    var rq: ray_query<vertex_return>;
    rayQueryInitialize(&rq, tlas, RayDesc(
        RAY_FLAG_NONE,
        0x01u,
        14.0,
        36000.0,
        origin,
        r_dir,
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
        return vec4<f32>(sky_fallback, 0.0);
    }

    let hit_t = hit.t;
    let hit_p = origin + r_dir * hit_t;
    let verts = getCommittedHitVertexPositions(&rq);
    let e1_w = (hit.object_to_world * vec4<f32>(verts[1] - verts[0], 0.0)).xyz;
    let e2_w = (hit.object_to_world * vec4<f32>(verts[2] - verts[0], 0.0)).xyz;
    var hit_n = normalize(cross(e1_w, e2_w) + vec3<f32>(0.0, 0.0, 1e-6));
    if (dot(hit_n, -r_dir) < 0.0) {
        hit_n = -hit_n;
    }

    var hit_albedo = vec3<f32>(0.12, 0.14, 0.09);
    var hit_is_foliage = false;

    if (hit.instance_custom_data == RT_LANDSCAPE_CUSTOM_DATA) {
        let ls_uv = clamp(
            vec2<f32>(
                (hit_p.x - cam.landscape_bounds.x) * cam.landscape_bounds.z,
                (hit_p.y - cam.landscape_bounds.y) * cam.landscape_bounds.w,
            ),
            vec2<f32>(0.0002),
            vec2<f32>(0.9998),
        );
        hit_albedo = textureSampleLevel(global_ls_albedo, rt_clamp_sampler, ls_uv, 0.0).rgb;
    } else {
        let inst = rt_insts[hit.instance_custom_data];
        let sec = rt_secs[inst.section_base + hit.geometry_index];
        let mat_id = resolve_hit_material(hit.instance_custom_data, hit.geometry_index);
        if (mat_id < arrayLength(&rt_mats)) {
            let rm = rt_mats[mat_id];
            hit_is_foliage = ((rm.flags.x & 2u) != 0u) || ((inst.flags & 4u) != 0u);
            var tex_c = vec3<f32>(0.24, 0.24, 0.24);
            if (rm.albedo_slice >= 0 && sec.index_offset != INVALID_U32) {
                let uv = interpolate_hit_uv(sec, hit.primitive_index, hit.barycentrics) * rm.uv_scale;
                tex_c = textureSampleLevel(gi_albedo_arr, rt_repeat_sampler, uv, rm.albedo_slice, 0.0).rgb;
            }
            let mat_desat = bitcast<f32>(rm.flags.y);
            let tex_luma = dot(tex_c, vec3<f32>(0.2126, 0.7152, 0.0722));
            let tex_d = max(mix(tex_c, vec3<f32>(tex_luma), clamp(mat_desat, -0.3, 1.0)), vec3<f32>(0.0));
            hit_albedo = tex_d * rm.base_color.rgb;
        }
    }

    // Fast 1-ray shadow check at reflected surface so reflected sunlit trees & shadowed cliffs have true depth!
    let sh_orig = hit_p + hit_n * 8.0 + sun_dir * 4.0;
    rayQueryInitialize(&rq, tlas, RayDesc(
        RAY_FLAG_TERMINATE_ON_FIRST_HIT,
        0x01u,
        4.0,
        32000.0,
        sh_orig,
        sun_dir,
    ));
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
            if (test_candidate_opaque(cand.instance_custom_data, cand.geometry_index, cand.primitive_index, cand.barycentrics)) {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let sh_hit = rayQueryGetCommittedIntersection(&rq);
    let refl_sun_vis = select(0.0, 1.0, sh_hit.kind == RAY_QUERY_INTERSECTION_NONE);

    let ndl = max(dot(hit_n, sun_dir), 0.0);
    // Backlit sunlit canopy looks warmly translucent from underneath when reflected in water
    let foliage_trans = select(0.0, max(dot(-hit_n, sun_dir), 0.0) * 0.44 + 0.18, hit_is_foliage);
    let direct_r = hit_albedo * (cam.sun_color.rgb / PI) * (ndl + foliage_trans) * refl_sun_vis;
    let sky_amb = eval_water_sky(normalize(hit_n + vec3<f32>(0.0, 0.0, 0.65)), sun_dir, 0.85) * 0.72;
    var hit_radiance = direct_r + hit_albedo * sky_amb;

    // Smooth aerial fade into sky so nearby trees/cliffs reflect crisply without distant dark silhouette specks
    let dist_fade = smoothstep(4500.0, 26000.0, hit_t);
    hit_radiance = mix(hit_radiance, sky_fallback, dist_fade);
    return vec4<f32>(hit_radiance, 1.0 - dist_fade);
}

// =============================================================================
// Sunlit Organic Voronoi Underwater Caustics & Frothy Sea-Foam Lace
// =============================================================================

fn eval_voronoi_caustic_scalar(p_cm: vec2<f32>) -> f32 {
    // Two-scale optical wave-refraction domain warp so caustics form fluid curved ribbons (zero polygons!)
    let wx1 = fbm2(p_cm * 0.0028 + vec2<f32>(3.1, 7.4)) - 0.5;
    let wy1 = fbm2(p_cm * 0.0028 + vec2<f32>(19.7, 11.3)) - 0.5;
    let wx2 = quintic_noise(p_cm * 0.0115 + vec2<f32>(41.2, 6.8)) - 0.5;
    let wy2 = quintic_noise(p_cm * 0.0115 + vec2<f32>(13.9, 53.1)) - 0.5;
    let pw = p_cm + vec2<f32>(wx1, wy1) * 82.0 + vec2<f32>(wx2, wy2) * 20.0;

    let q1 = rot2(pw * 0.0074, vec2<f32>(0.883, 0.469)) + vec2<f32>(4.1, 9.3);
    let q2 = rot2(pw * 0.0138, vec2<f32>(-0.545, 0.838)) + vec2<f32>(17.7, 3.4);

    let e1 = voronoi_edge(q1);
    let e2 = voronoi_edge(q2);

    // Smooth glowing sunlight ribbons + bright hot-spot intersections where focused wave lenses cross
    let c1 = pow(clamp(1.0 - e1 * 2.55, 0.0, 1.0), 2.5);
    let c2 = pow(clamp(1.0 - e2 * 2.75, 0.0, 1.0), 2.7);
    return clamp(c1 * 0.68 + c2 * 0.48 + c1 * c2 * 0.68, 0.0, 1.65);
}

fn tropical_caustics_rgb(world_xy: vec2<f32>, refr_shift_cm: vec2<f32>, px_cm: f32) -> vec3<f32> {
    // Smoothly anti-alias caustics so z5-z7 shimmers crisply while z0-z3 overview stays clean
    let aa = smoothstep(54.0, 11.0, px_cm);
    if (aa < 0.01) {
        return vec3<f32>(0.0);
    }
    let p_base = world_xy + refr_shift_cm * 0.65;
    let disp = vec2<f32>(4.2, -2.8);
    let cr = eval_voronoi_caustic_scalar(p_base + disp);
    let cg = eval_voronoi_caustic_scalar(p_base);
    let cb = eval_voronoi_caustic_scalar(p_base - disp);
    return vec3<f32>(cr * 0.80, cg * 1.05, cb * 0.98) * aa;
}

// Organic frothy bubble sea-foam texture (heavily domain-warped multi-scale bubbles, zero polygonal lines!)
fn organic_foam_froth(world_xy: vec2<f32>, px_cm: f32) -> f32 {
    let wx = fbm2(world_xy * 0.0085 + vec2<f32>(4.3, 17.1)) - 0.5;
    let wy = fbm2(world_xy * 0.0085 + vec2<f32>(29.2, 8.7)) - 0.5;
    let swx = quintic_noise(world_xy * 0.034 + vec2<f32>(9.1, 31.4)) - 0.5;
    let swy = quintic_noise(world_xy * 0.034 + vec2<f32>(52.7, 14.2)) - 0.5;
    let pw = world_xy + vec2<f32>(wx, wy) * 58.0 + vec2<f32>(swx, swy) * 16.0;

    let cloud_f = fbm3(pw * 0.016 + vec2<f32>(2.3, 7.9));
    let bubble_fine = quintic_noise(pw * 0.088 + vec2<f32>(19.4, 6.2));
    let bubble_micro = quintic_noise(pw * 0.175 + vec2<f32>(7.1, 41.8));
    let hole_v1 = voronoi_edge(pw * 0.021 + vec2<f32>(3.7, 11.2));
    let hole_v2 = voronoi_edge(rot2(pw * 0.044, vec2<f32>(0.74, 0.67)) + vec2<f32>(15.1, 2.9));

    // Soft organic bubble-lace filaments blended with aerated milky froth
    let web1 = 1.0 - smoothstep(0.03, 0.34, hole_v1);
    let web2 = 1.0 - smoothstep(0.02, 0.30, hole_v2);
    let lacy = clamp(cloud_f * 0.62 + web1 * 0.36 + web2 * 0.24, 0.0, 1.0);
    let frothy = lacy * (0.64 + 0.36 * (bubble_fine * 0.6 + bubble_micro * 0.4));
    let detail_aa = smoothstep(42.0, 10.0, px_cm);
    return mix(0.45 + 0.55 * cloud_f, frothy, detail_aa);
}

// =============================================================================
// Slope-Balanced Phillips/JONSWAP Multi-Spectrum Waves (Analytic Gradients!)
// Every active Nyquist-safe octave contributes true physical wave slope tan(theta),
// so rolling 60m swells, 25m cross-swells, 9m wind chop, 3m wavelets, 1m ripples
// and 0.4m capillary facets ALL cast crisp 3D shading, Snell refraction & glints!
// =============================================================================

struct WaterWaveSample {
    normal: vec3<f32>,
    crest: f32,
    height: f32,
};

// Organic warped Gerstner/trochoidal wave train with wave-group packets.
// Returns vec4(height_01, crest_01, slope_x, slope_y) where slope magnitude is ~O(1) before weight scaling.
fn gerstner_train_band(
    world_xy: vec2<f32>,
    cs: vec2<f32>,
    freq: f32,
    stretch: f32,
    warp_rad: f32,
    seed: vec2<f32>,
) -> vec4<f32> {
    let q = rot2(world_xy, cs);
    let u = vec2<f32>(q.x * freq, q.y * freq / stretch) + seed;

    // Low-frequency organic phase warp bends wave fronts naturally into curving ocean wave sets
    let wp = vec2<f32>(0.48, 0.78);
    let nw = quintic_noise_grad(u * wp + seed * 1.7 + vec2<f32>(7.3, 19.1));
    let phase = 6.2831853 * u.x + warp_rad * (nw.x - 0.5);
    let dphase_du = vec2<f32>(6.2831853, 0.0) + warp_rad * nw.yz * wp;

    // Wave-group packet envelope so swells naturally rise into sets and calm in troughs
    let ep = vec2<f32>(0.28, 0.48);
    let ne = quintic_noise_grad(u * ep + seed * 2.3 + vec2<f32>(31.4, 5.7));
    let env = 0.34 + 0.66 * ne.x;
    let denv_du = 0.66 * ne.yz * ep;

    // Trochoidal skewed wave profile: narrower sharper crests, broader smooth troughs
    let s = sin(phase);
    let c = cos(phase);
    let base = clamp(0.5 + 0.5 * s, 0.0005, 1.0);
    let wave = pow(base, 1.48);
    let dwave_dphase = 1.48 * pow(base, 0.48) * 0.5 * c;

    let h = env * wave;
    // Chain rule in scaled u-space, normalized by 2*pi so output slope has physical O(1) unit scale!
    let dh_du = (denv_du * wave + env * dwave_dphase * dphase_du) * 0.28;
    let slope_q = vec2<f32>(dh_du.x, dh_du.y / stretch);
    let slope_w = rot2(slope_q, vec2<f32>(cs.x, -cs.y));
    return vec4<f32>(h, wave * env, slope_w.x, slope_w.y);
}

// Smooth C2 anisotropic warped trochoidal wavelet / chop / ripple octave with exact analytic gradient!
fn wavelet_chop_band(
    world_xy: vec2<f32>,
    cs: vec2<f32>,
    freq: f32,
    stretch: f32,
    warp_amt: f32,
    seed: vec2<f32>,
) -> vec4<f32> {
    let q = rot2(world_xy, cs);
    let u = vec2<f32>(q.x * freq, q.y * freq / stretch) + seed;

    let wf = 0.48;
    let wx = quintic_noise_grad(u * wf + vec2<f32>(13.7, 29.1));
    let wy = quintic_noise_grad(u * wf + vec2<f32>(47.3, 11.9));
    let uw = u + vec2<f32>(wx.x - 0.5, wy.x - 0.5) * warp_amt;
    let n = quintic_noise_grad(uw);

    // Smooth trochoidal crest shaping (C-infinity rounded ridge, zero sharp crease artifacts!)
    let d = n.x * 2.0 - 1.0;
    let sr = sqrt(d * d + 0.09);
    let ridge = clamp(1.18 - sr, 0.0, 1.0);
    let dridge_dn = (-2.0 * d / sr);
    let h = mix(n.x, ridge * ridge, 0.42);
    let dh_dn = mix(1.0, 2.0 * ridge * dridge_dn, 0.42);

    // Exact 2x2 Jacobian of domain warp uw(u)
    let duwx = vec2<f32>(1.0 + warp_amt * wf * wx.y, warp_amt * wf * wx.z);
    let duwy = vec2<f32>(warp_amt * wf * wy.y, 1.0 + warp_amt * wf * wy.z);
    let dn_du = vec2<f32>(n.y * duwx.x + n.z * duwy.x, n.y * duwx.y + n.z * duwy.y);
    let dh_du = dh_dn * dn_du * 0.55;

    let slope_q = vec2<f32>(dh_du.x, dh_du.y / stretch);
    let slope_w = rot2(slope_q, vec2<f32>(cs.x, -cs.y));
    return vec4<f32>(h, ridge * ridge, slope_w.x, slope_w.y);
}

fn water_wave_sample(
    world_xy: vec2<f32>,
    px_cm: f32,
    scale_mul: f32,
    amp: f32,
    micro_boost: f32,
    swell_ratio: f32,
) -> WaterWaveSample {
    let f1 = 0.000165 * scale_mul; // ~60.6 m primary ocean swell train
    let f2 = 0.000385 * scale_mul; // ~26.0 m secondary cross-swell train
    let f3 = 0.001050 * scale_mul; // ~9.5 m medium directional wind chop
    let f4 = 0.002950 * scale_mul; // ~3.4 m short wind wavelets
    let f5 = 0.008400 * scale_mul; // ~1.19 m crisp surface ripples
    let f6 = 0.023500 * scale_mul; // ~0.42 m capillary micro-ripples

    let safe_px = max(px_cm, 1.0);
    // Nyquist-safe per-band weights so z7 is razor-sharp while overview stays silky & alias-free
    let s1 = 0.20 * swell_ratio * smoothstep(2.2, 5.5, (1.0 / f1) / safe_px);
    let s2 = 0.19 * swell_ratio * smoothstep(2.2, 5.2, (1.0 / f2) / safe_px);
    let s3 = 0.27 * smoothstep(2.1, 5.0, (1.0 / f3) / safe_px);
    let s4 = 0.29 * smoothstep(2.0, 4.8, (1.0 / f4) / safe_px);
    let s5 = 0.26 * micro_boost * smoothstep(1.9, 4.4, (1.0 / f5) / safe_px);
    let s6 = 0.19 * micro_boost * smoothstep(1.8, 4.0, (1.0 / f6) / safe_px);

    // Macro ocean swell packet modulation (authentic rolling wave sets & serene patches)
    let packet = 0.62 + 0.72 * fbm2(world_xy * 0.000016 + vec2<f32>(11.4, 27.9));
    // Gently calm slopes at macro full-island overview so swells read cleanly without harsh busy contrast
    let zoom_cal = mix(1.0, 0.54, smoothstep(65.0, 420.0, safe_px));
    let master = amp * packet * zoom_cal;

    var grad = vec2<f32>(0.0, 0.0);
    var crest_acc = 0.0;
    var h_acc = 0.0;
    var w_acc = 0.0;

    if (s1 > 0.001) {
        let b1 = gerstner_train_band(world_xy, vec2<f32>(0.927, 0.375), f1, 2.55, 4.35, vec2<f32>(1.3, 5.7));
        grad += b1.zw * s1;
        crest_acc += b1.y * s1 * 1.15;
        h_acc += b1.x * s1;
        w_acc += s1;
    }
    if (s2 > 0.001) {
        let b2 = gerstner_train_band(world_xy, vec2<f32>(0.422, -0.906), f2, 2.25, 4.55, vec2<f32>(19.1, 8.3));
        grad += b2.zw * s2;
        crest_acc += b2.y * s2 * 1.10;
        h_acc += b2.x * s2;
        w_acc += s2;
    }
    if (s3 > 0.001) {
        let b3 = wavelet_chop_band(world_xy, vec2<f32>(-0.342, 0.940), f3, 2.10, 0.82, vec2<f32>(43.7, 21.5));
        grad += b3.zw * s3;
        crest_acc += b3.y * s3 * 0.95;
        h_acc += b3.x * s3;
        w_acc += s3;
    }
    if (s4 > 0.001) {
        let b4 = wavelet_chop_band(world_xy, vec2<f32>(0.883, -0.469), f4, 1.80, 0.78, vec2<f32>(77.2, 61.9));
        grad += b4.zw * s4;
        crest_acc += b4.y * s4 * 0.80;
        h_acc += b4.x * s4;
        w_acc += s4;
    }
    if (s5 > 0.001) {
        let b5 = wavelet_chop_band(world_xy, vec2<f32>(0.156, 0.988), f5, 1.50, 0.68, vec2<f32>(113.4, 9.2));
        grad += b5.zw * s5;
        crest_acc += b5.y * s5 * 0.65;
        h_acc += b5.x * s5;
        w_acc += s5;
    }
    if (s6 > 0.001) {
        let q6 = rot2(world_xy, vec2<f32>(-0.788, -0.616)) * f6 + vec2<f32>(53.1, 88.4);
        let n6 = quintic_noise_grad(q6);
        let g6 = rot2(n6.yz * 0.52, vec2<f32>(-0.788, 0.616));
        grad += g6 * s6;
        crest_acc += n6.x * s6 * 0.45;
        h_acc += n6.x * s6;
        w_acc += s6;
    }

    let slope = grad * master;
    let w_norm = max(w_acc, 0.05);
    var out: WaterWaveSample;
    out.normal = normalize(vec3<f32>(-slope.x, -slope.y, 1.0));
    out.crest = clamp((crest_acc / w_norm) * packet, 0.0, 1.55);
    out.height = h_acc / w_norm;
    return out;
}

fn mud_ripple_normal(world_xy: vec2<f32>, px_cm: f32) -> vec3<f32> {
    let eps = max(px_cm * 0.5, 4.0);
    let h0 = fbm3(world_xy * 0.011);
    let hx = fbm3((world_xy + vec2<f32>(eps, 0.0)) * 0.011);
    let hy = fbm3((world_xy + vec2<f32>(0.0, eps)) * 0.011);
    let s = 18.0 / eps;
    return normalize(vec3<f32>((h0 - hx) * s, (h0 - hy) * s, 1.0));
}

// Helper: sample landscape seabed Z in cm at any world XY
fn sample_seabed_z_cm(world_xy: vec2<f32>) -> f32 {
    let h_uv = clamp(
        vec2<f32>(
            (world_xy.x - cam.landscape_bounds.x) * cam.landscape_bounds.z,
            (world_xy.y - cam.landscape_bounds.y) * cam.landscape_bounds.w,
        ),
        vec2<f32>(0.00025),
        vec2<f32>(0.99975),
    );
    return textureSampleLevel(global_height_tex, clamp_sampler, h_uv, 0.0).r;
}

// =============================================================================
// Main Hardware RT Water, Overlay & Architectural Glass Fragment Shader
// =============================================================================

@fragment
fn fs_water_rt(in: MeshVertOut) -> @location(0) vec4<f32> {
    let uv = in.uv * mat.pbr_params.w;
    let uv_dx = dpdx(uv);
    let uv_dy = dpdy(uv);
    let px_cm = max(length(dpdx(in.world_pos.xy)), length(dpdy(in.world_pos.xy)));
    let water_kind = mat.flags.z;
    let is_glass = (mat.flags.x & 64u) != 0u;
    let is_pure_ocean = cam.ao_z_params.w > 0.5;
    let tex_dims = vec2<f32>(textureDimensions(scene_color_tex));
    let screen_uv = in.clip_pos.xy / tex_dims;
    let l = normalize(cam.sun_dir.xyz);
    let v = vec3<f32>(0.0, 0.0, 1.0);
    let h_vec = normalize(l + v);
    let overcast = clamp(cam.sky_color.a, 0.0, 0.95);

    // -------------------------------------------------------------------------
    // 1. Neutral Smoky Architectural Dome Glass (with RT Shadows & Sky Specular)
    // -------------------------------------------------------------------------
    if (is_glass) {
        let underwater_g = textureSampleLevel(scene_color_tex, scene_sampler, screen_uv, 0.0).rgb;
        let g_tex = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy);
        let n = normalize(in.world_normal);
        let shadow = select(trace_water_shadow(in.world_pos, l, px_cm), 1.0, is_pure_ocean);
        let ndl = max(dot(n, l), 0.0);
        let ndv_g = max(dot(n, v), 0.0);
        let tex_luma = dot(g_tex.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let mullion_t = smoothstep(0.28, 0.62, tex_luma);

        let glass_albedo = mix(vec3<f32>(0.040, 0.042, 0.042), vec3<f32>(0.185, 0.184, 0.175), mullion_t);
        let sky_g = eval_water_sky(reflect(-v, n), l, 0.10) * (0.09 + 0.24 * pow(1.0 - ndv_g, 3.0));
        let spec = d_ggx(max(dot(n, h_vec), 0.0), mix(0.08, 0.36, mullion_t)) * cam.sun_color.rgb * 0.0022 * shadow;
        let glass_lit = glass_albedo * (cam.sun_color.rgb * ndl * shadow * 0.24 + vec3<f32>(0.14, 0.15, 0.16)) + sky_g + spec;
        let alpha = mix(0.60, 0.88, mullion_t);
        return vec4<f32>(mix(underwater_g * vec3<f32>(0.72, 0.72, 0.72), glass_lit, alpha), 1.0);
    }

    // -------------------------------------------------------------------------
    // 2. Alpha-Blended Waterfalls (kind == 7, rendered on rt_water_overlay_pipe)
    // -------------------------------------------------------------------------
    if (water_kind == 7u) {
        let wf = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy);
        let foam_lin = clamp(max(wf.r, wf.g) * 1.18 + wf.b * 0.42, 0.0, 1.0);
        let foam_mask = pow(foam_lin, 0.42);
        let edge_u = smoothstep(0.0, 0.10, in.uv.x) * smoothstep(1.0, 0.90, in.uv.x);
        let edge_v = smoothstep(0.0, 0.08, in.uv.y) * smoothstep(1.0, 0.92, in.uv.y);

        // Streaked cascade turbulence + fine aerated spray lace
        let streak_n = fbm3(in.world_pos.xy * 0.018 + vec2<f32>(0.0, in.uv.y * 6.0));
        let spray_lace = 1.0 - smoothstep(0.04, 0.28, voronoi_edge(in.world_pos.xy * 0.032));
        let foam_rich = clamp(foam_mask * (0.78 + 0.30 * streak_n) + spray_lace * 0.16 * foam_mask, 0.0, 1.0);
        let alpha = clamp(smoothstep(0.14, 0.62, foam_rich) * edge_u * edge_v * 0.96, 0.0, 0.96);

        let shadow = select(trace_water_shadow(in.world_pos, l, px_cm), 1.0, is_pure_ocean);
        let wf_n = normalize(in.world_normal + vec3<f32>((streak_n - 0.5) * 0.45, (spray_lace - 0.5) * 0.45, 0.2));
        let wf_spec = d_ggx(max(dot(wf_n, h_vec), 0.0), 0.24) * cam.sun_color.rgb * 0.005 * shadow * (1.0 - overcast * 0.7);
        let aerated_teal = vec3<f32>(0.18, 0.56, 0.58);
        let froth_white = vec3<f32>(1.04, 1.09, 1.13);
        let whitewater = mix(aerated_teal, froth_white, smoothstep(0.22, 0.64, foam_rich)) * mix(0.42, 1.0, shadow) + wf_spec;
        return vec4<f32>(whitewater, alpha);
    }

    // -------------------------------------------------------------------------
    // 3. Alpha-Blended Beach Foam Splines (kind == 6, on rt_water_overlay_pipe)
    // -------------------------------------------------------------------------
    if (water_kind == 6u) {
        let f_macro = fbm2(in.world_pos.xy * 0.0055 + vec2<f32>(2.1, 7.3));
        let f_froth = organic_foam_froth(in.world_pos.xy, px_cm);
        let f_detail = mix(f_macro, f_froth, 0.65);
        let edge_fade = smoothstep(0.0, 0.30, in.uv.y) * smoothstep(1.0, 0.48, in.uv.y);
        let foam_a = clamp(edge_fade * smoothstep(0.30, 0.72, f_detail) * 0.50, 0.0, 0.60);
        let shadow = select(trace_water_shadow(in.world_pos, l, px_cm), 1.0, is_pure_ocean);
        let foam_col = vec3<f32>(0.92, 0.96, 0.99) * mix(0.46, 1.0, shadow);
        return vec4<f32>(foam_col, foam_a);
    }

    // -------------------------------------------------------------------------
    // 4. Wet Glossy Mud Wallows (kind == 5, with RT tree/sky puddle reflections)
    // -------------------------------------------------------------------------
    if (water_kind == 5u) {
        let wn = mud_ripple_normal(in.world_pos.xy, px_cm);
        let shadow = select(trace_water_shadow(in.world_pos, l, px_cm), 1.0, is_pure_ocean);
        let mud_var = fbm2(in.world_pos.xy * 0.0045);
        let mud_albedo = mix(vec3<f32>(0.056, 0.041, 0.027), vec3<f32>(0.088, 0.066, 0.044), mud_var);
        let ndl = max(dot(wn, l), 0.0);
        let ndv = max(dot(wn, v), 0.001);
        let ndh = max(dot(wn, h_vec), 0.0);
        let r_dir = reflect(-v, wn);
        let refl_res = select(trace_water_reflection(in.world_pos, r_dir, l, 0.16), vec4<f32>(eval_water_sky(r_dir, l, 0.16), 0.0), is_pure_ocean);
        let fresnel = 0.03 + 0.32 * pow(1.0 - ndv, 3.0) + refl_res.a * 0.14;
        let spec = d_ggx(ndh, 0.16) * cam.sun_color.rgb * 0.0032 * shadow * (1.0 - overcast * 0.7);
        let lit = mud_albedo * (cam.sun_color.rgb / PI * ndl * shadow + vec3<f32>(0.34, 0.44, 0.58));
        return vec4<f32>(mix(lit, refl_res.rgb, clamp(fresnel * 0.65, 0.0, 0.55)) + spec, 1.0);
    }

    // -------------------------------------------------------------------------
    // 5. Physical Bathymetry, Coastal Exposure & Biome Optical Palette
    // -------------------------------------------------------------------------
    let h_uv = clamp(
        vec2<f32>(
            (in.world_pos.x - cam.landscape_bounds.x) * cam.landscape_bounds.z,
            (in.world_pos.y - cam.landscape_bounds.y) * cam.landscape_bounds.w,
        ),
        vec2<f32>(0.00025),
        vec2<f32>(0.99975),
    );
    let seabed_z = textureSampleLevel(global_height_tex, clamp_sampler, h_uv, 0.0).r;
    let depth_m = max(0.0, (in.world_pos.z - seabed_z) * 0.01);

    // Smooth 2-ring Gaussian ocean shelf bathymetry + local shoreline gradient (for curving shoaling surf!)
    var smooth_depth_m = depth_m;
    var shore_grad = vec2<f32>(0.0, 0.0);
    if (water_kind == 1u) {
        let r1 = 12000.0 * cam.landscape_bounds.z;
        let r2 = 28000.0 * cam.landscape_bounds.z;
        let mn = vec2<f32>(0.0005);
        let mx = vec2<f32>(0.9995);

        let z_px = min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r1,  0.0), mn, mx), 0.0).r, in.world_pos.z);
        let z_nx = min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r1,  0.0), mn, mx), 0.0).r, in.world_pos.z);
        let z_py = min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( 0.0,  r1), mn, mx), 0.0).r, in.world_pos.z);
        let z_ny = min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( 0.0, -r1), mn, mx), 0.0).r, in.world_pos.z);
        let s1 = z_px + z_nx + z_py + z_ny
            + min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r1,  r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z)
            + min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r1,  r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z)
            + min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( r1, -r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z)
            + min(textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-r1, -r1) * 0.707, mn, mx), 0.0).r, in.world_pos.z);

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

        // Local seabed slope direction (points offshore from beach into deeper water)
        let rg = 650.0 * cam.landscape_bounds.z;
        let gx_p = textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>( rg, 0.0), mn, mx), 0.0).r;
        let gx_n = textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(-rg, 0.0), mn, mx), 0.0).r;
        let gy_p = textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(0.0,  rg), mn, mx), 0.0).r;
        let gy_n = textureSampleLevel(global_height_tex, clamp_sampler, clamp(h_uv + vec2<f32>(0.0, -rg), mn, mx), 0.0).r;
        shore_grad = vec2<f32>(gx_n - gx_p, gy_n - gy_p);
    }

    // Coastal wave exposure: sheltered bays & South Delta mangrove estuaries stay calm while exposed coasts surf!
    let ocean_exposure = select(0.0, smoothstep(1.1, 6.2, smooth_depth_m), water_kind == 1u);
    let is_tidal_river = (water_kind == 4u) && (abs(in.world_pos.z - cam.water_params.x) < 90.0) && (in.world_pos.x < 40000.0);

    // Per-biome optical absorption, water body scatter, reflections, caustics & surf tuning
    var shallow_tint    = vec3<f32>(0.020, 0.158, 0.148);
    var mid_color       = vec3<f32>(0.0048, 0.062, 0.104);
    var deep_color      = vec3<f32>(0.0014, 0.0115, 0.044);
    var extinction      = vec3<f32>(1.88, 0.72, 0.58); // Realistic RGB Beer-Lambert (red drops first, blue reaches deepest!)
    var foam_dist_m     = 1.95;
    var foam_str        = 0.74;
    var shadow_floor    = 0.40;
    var glint_str       = 1.10;
    var refl_str        = 0.62;
    var refl_geom_boost = 0.25;
    var fresnel_base    = 0.024;
    var caustic_str     = 0.46;
    var refr_boost      = 2.10;
    var rough_sharp     = 0.070;
    var rough_broad     = 0.24;
    var refl_tilt       = 1.35;

    if (is_tidal_river) {
        shallow_tint    = vec3<f32>(0.022, 0.136, 0.126);
        mid_color       = vec3<f32>(0.007, 0.064, 0.092);
        deep_color      = vec3<f32>(0.0035, 0.030, 0.065);
        extinction      = vec3<f32>(1.82, 0.84, 0.72);
        foam_dist_m     = 0.42;
        foam_str        = 0.34;
        shadow_floor    = 0.38;
        glint_str       = 0.72;
        refl_str        = 0.64;
        refl_geom_boost = 0.28;
        fresnel_base    = 0.030;
        caustic_str     = 0.36;
        refr_boost      = 2.15;
        rough_sharp     = 0.072;
        rough_broad     = 0.24;
        refl_tilt       = 1.65;
    } else if (water_kind == 2u) {
        // Inland Tropical Lakes (Highlands Lake, NE Lake, Dam Lake): mirror-clear emerald-cerulean with crisp wind patches!
        shallow_tint    = vec3<f32>(0.028, 0.122, 0.118);
        mid_color       = vec3<f32>(0.014, 0.078, 0.096);
        deep_color      = vec3<f32>(0.007, 0.048, 0.074);
        extinction      = vec3<f32>(1.74, 0.86, 0.76);
        foam_dist_m     = 0.26;
        foam_str        = 0.22;
        shadow_floor    = 0.40;
        glint_str       = 0.82;
        refl_str        = 0.68;
        refl_geom_boost = 0.36;
        fresnel_base    = 0.032;
        caustic_str     = 0.38;
        refr_boost      = 2.25;
        rough_sharp     = 0.062;
        rough_broad     = 0.21;
        refl_tilt       = 2.15;
    } else if (water_kind == 3u) {
        // Southern Swamp & Bayou: dark polished tannin mirror water contrasting crisp matte duckweed mats!
        shallow_tint    = vec3<f32>(0.020, 0.056, 0.048);
        mid_color       = vec3<f32>(0.010, 0.036, 0.040);
        deep_color      = vec3<f32>(0.0055, 0.022, 0.028);
        extinction      = vec3<f32>(2.15, 1.28, 1.15);
        foam_dist_m     = 0.12;
        foam_str        = 0.10;
        shadow_floor    = 0.36;
        glint_str       = 0.45;
        refl_str        = 0.76;
        refl_geom_boost = 0.42;
        fresnel_base    = 0.042;
        caustic_str     = 0.12;
        refr_boost      = 1.20;
        rough_sharp     = 0.055;
        rough_broad     = 0.19;
        refl_tilt       = 2.35;
    } else if (water_kind == 4u) {
        // Elevated Jungle Rivers: crystalline emerald-turquoise currents with sparkling riffles & canopy reflections!
        shallow_tint    = vec3<f32>(0.028, 0.146, 0.128);
        mid_color       = vec3<f32>(0.012, 0.084, 0.088);
        deep_color      = vec3<f32>(0.0065, 0.050, 0.068);
        extinction      = vec3<f32>(1.68, 0.78, 0.68);
        foam_dist_m     = 0.52;
        foam_str        = 0.48;
        shadow_floor    = 0.38;
        glint_str       = 0.96;
        refl_str        = 0.64;
        refl_geom_boost = 0.20;
        fresnel_base    = 0.030;
        caustic_str     = 0.44;
        refr_boost      = 2.35;
        rough_sharp     = 0.068;
        rough_broad     = 0.23;
        refl_tilt       = 1.45;
    }

    if (water_kind == 1u) {
        let cur1 = fbm2(in.world_pos.xy * 0.0000045 + vec2<f32>(2.7, 8.1));
        let cur2 = fbm2(rot2(in.world_pos.xy * 0.000014, vec2<f32>(0.80, 0.60)) + vec2<f32>(19.3, 4.9));
        let current_t = cur1 * 0.62 + cur2 * 0.38;
        let abyss_col   = vec3<f32>(0.0012, 0.0108, 0.041);
        let pelagic_alt = vec3<f32>(0.0044, 0.0335, 0.077);
        deep_color = mix(abyss_col, pelagic_alt, current_t);
        mid_color *= mix(0.86, 1.16, cur2);
    }

    // -------------------------------------------------------------------------
    // 6. Compute Slope-Balanced Multi-Spectrum Wave Normals & Crest Energy
    // -------------------------------------------------------------------------
    var wn = vec3<f32>(0.0, 0.0, 1.0);
    var crest = 0.0;
    var lake_calm_mirror = 0.0;

    if (water_kind == 1u) {
        let depth_shelter = mix(0.28, 1.0, smoothstep(0.35, 4.5, depth_m));
        let amp_exp = mix(0.45, 1.0, ocean_exposure);
        let ws = water_wave_sample(in.world_pos.xy, px_cm, 1.0, 0.78 * depth_shelter * amp_exp, 1.12, 1.0);
        wn = ws.normal;
        crest = ws.crest * depth_shelter * amp_exp;

        // Shore-parallel curving shoaling swell ridges approaching exposed sandy beaches!
        if (depth_m > 0.08 && depth_m < 4.8 && ocean_exposure > 0.08) {
            let sg_len = length(shore_grad);
            if (sg_len > 1.0) {
                let sg_dir = shore_grad / sg_len;
                let warp_sh = (fbm2(in.world_pos.xy * 0.0016 + vec2<f32>(6.4, 2.9)) - 0.5) * 3.1;
                let phase = depth_m * 4.4 + warp_sh;
                let sh_env = smoothstep(0.08, 0.50, depth_m) * (1.0 - smoothstep(2.0, 4.8, depth_m));
                let sh_slope = cos(phase) * 0.32 * ocean_exposure * sh_env;
                let sh_aa = smoothstep(55.0, 12.0, px_cm);
                wn = normalize(vec3<f32>(wn.x + sg_dir.x * sh_slope * sh_aa, wn.y + sg_dir.y * sh_slope * sh_aa, wn.z));
                crest = max(crest, pow(0.5 + 0.5 * sin(phase), 3.0) * sh_env * ocean_exposure * 1.15);
            }
        }
    } else if (water_kind == 4u) {
        // Jungle rivers: lively flowing anisotropic current ripples + extra riffle chop over shallows!
        let shallow_chop = mix(1.35, 0.92, smoothstep(0.15, 1.25, depth_m));
        let flow_patch = 0.72 + 0.48 * fbm2(in.world_pos.xy * 0.0012 + vec2<f32>(5.4, 14.8));
        let ws = water_wave_sample(in.world_pos.xy, px_cm, 1.95, 0.68 * shallow_chop * flow_patch, 1.28, 0.38);
        wn = ws.normal;
        crest = ws.crest * 0.55;
    } else if (water_kind == 2u) {
        // Inland lakes: glassy mirror coves smoothly transitioning into sparkling breezy cat's-paw wind bands!
        let wind_patch = smoothstep(0.32, 0.76, fbm2(in.world_pos.xy * 0.00016 + vec2<f32>(7.3, 19.1)));
        lake_calm_mirror = 1.0 - wind_patch;
        let lake_amp = mix(0.14, 0.56, wind_patch);
        rough_sharp = mix(0.048, 0.076, wind_patch);
        let ws = water_wave_sample(in.world_pos.xy, px_cm, 1.85, lake_amp, 1.18, 0.32);
        wn = ws.normal;
        crest = ws.crest * 0.25 * wind_patch;
    } else {
        // Bayou swamp: ultra-still dark mirror water with delicate surface-tension micro-ripples
        let ws = water_wave_sample(in.world_pos.xy, px_cm, 2.5, 0.16, 1.05, 0.12);
        wn = ws.normal;
        crest = 0.0;
    }

    // -------------------------------------------------------------------------
    // 7. Hardware RT Area-Sun Shadows on Water Surface & Seabed Caustics
    // -------------------------------------------------------------------------
    var shadow = 1.0;
    if (!is_pure_ocean && (water_kind != 1u || depth_m < 22.0)) {
        shadow = trace_water_shadow(in.world_pos, l, px_cm);
    }

    // -------------------------------------------------------------------------
    // 8. True Optical Snell's Law Refraction (IOR 1.333) + Dry-Shore Guard + Chromatic Dispersion
    // -------------------------------------------------------------------------
    let refr_dir = refract(-v, wn, 0.7501875); // exact 1.0 / 1.333
    let eff_refr_depth_cm = min(depth_m, 3.6) * 100.0;
    var delta_world_cm = refr_dir.xy * (eff_refr_depth_cm / max(-refr_dir.z, 0.45)) * refr_boost;

    // Fade refraction cleanly to 0 at shoreline edge and cap max lateral shift for crisp optical legibility
    let edge_depth_w = smoothstep(0.04, 0.28, depth_m);
    delta_world_cm *= edge_depth_w;
    let shift_len = length(delta_world_cm);
    if (shift_len > 68.0) {
        delta_world_cm *= (68.0 / shift_len);
    }

    // Dry-shore anti-bleed guard: verify refracted seabed point is strictly underwater!
    let refr_seabed_z = sample_seabed_z_cm(in.world_pos.xy + delta_world_cm);
    let refr_submerged_cm = in.world_pos.z - refr_seabed_z;
    let dry_guard = smoothstep(1.0, 22.0, refr_submerged_cm);
    delta_world_cm *= dry_guard;

    // Exact world-cm -> screen-UV conversion (ortho_topdown maps +X -> +u and +Y -> +v with exact tile_world_cm!)
    let tile_world_cm = max(cam.water_params.w, 1.0);
    // Softly damp UV displacement over the outer 2 pixels of a tile so tile borders stay 100% seamless
    let border_px = min(min(in.clip_pos.x, tex_dims.x - in.clip_pos.x), min(in.clip_pos.y, tex_dims.y - in.clip_pos.y));
    let border_guard = smoothstep(0.5, 4.0, border_px);
    let delta_uv = (delta_world_cm / tile_world_cm) * border_guard;

    let half_px = vec2<f32>(0.5) / tex_dims;
    let refr_uv = clamp(screen_uv + delta_uv, half_px, vec2<f32>(1.0) - half_px);

    // Sample refracted seabed with subtle prismatic RGB chromatic dispersion in bright crystal shallows!
    var underwater = textureSampleLevel(scene_color_tex, scene_sampler, refr_uv, 0.0).rgb;
    let disp_px = length(delta_uv * tex_dims);
    if (disp_px > 0.35 && depth_m < 3.6) {
        let uv_r = clamp(screen_uv + delta_uv * 1.06, half_px, vec2<f32>(1.0) - half_px);
        let uv_b = clamp(screen_uv + delta_uv * 0.94, half_px, vec2<f32>(1.0) - half_px);
        underwater.r = textureSampleLevel(scene_color_tex, scene_sampler, uv_r, 0.0).r;
        underwater.b = textureSampleLevel(scene_color_tex, scene_sampler, uv_b, 0.0).b;
    }

    // -------------------------------------------------------------------------
    // 9. Sunlit Dual-Scale Voronoi Underwater Caustics (Occluded by RT Shadows!)
    // -------------------------------------------------------------------------
    var underwater_lit = underwater;
    let caustic_sun_w = (1.0 - overcast * 0.85) * shadow;
    if (depth_m > 0.06 && depth_m < 4.8 && caustic_str > 0.01 && caustic_sun_w > 0.03) {
        let caust_rgb = tropical_caustics_rgb(in.world_pos.xy, delta_world_cm, px_cm);
        let c_depth_w = smoothstep(0.06, 0.42, depth_m) * (1.0 - smoothstep(1.9, 4.8, depth_m));
        let sun_caust_col = normalize(max(cam.sun_color.rgb, vec3<f32>(0.1))) * vec3<f32>(0.42, 0.72, 0.64);
        underwater_lit += underwater * (caust_rgb * c_depth_w * caustic_str * caustic_sun_w * 1.35)
                        + sun_caust_col * caust_rgb * (c_depth_w * caustic_str * caustic_sun_w * 0.48);
    }

    // -------------------------------------------------------------------------
    // 10. Beer-Lambert Spectral Absorption & Water Body In-Scattering
    // -------------------------------------------------------------------------
    let transmit = exp(-depth_m * extinction);
    let eff_mid_depth = select(depth_m, mix(depth_m, smooth_depth_m, smoothstep(1.3, 3.8, depth_m)), water_kind == 1u);
    let mid_t = 1.0 - exp(-eff_mid_depth * 0.29);
    let deep_t = 1.0 - exp(-max(0.0, smooth_depth_m - 3.0) * 0.092);
    let water_body = mix(mix(shallow_tint, mid_color, mid_t), deep_color, deep_t);
    var col = underwater_lit * transmit + water_body * (vec3<f32>(1.0) - transmit);

    // Bayou floating matte duckweed / algae clusters (organic drifted ribbons, zero blocky edges!)
    var duckweed_mask = 0.0;
    if (water_kind == 3u) {
        let dw_wx = fbm2(in.world_pos.xy * 0.0022 + vec2<f32>(1.4, 7.1)) - 0.5;
        let dw_wy = fbm2(in.world_pos.xy * 0.0022 + vec2<f32>(18.2, 3.6)) - 0.5;
        let dw_p = in.world_pos.xy + vec2<f32>(dw_wx, dw_wy) * 140.0;
        let dw_macro = fbm2(dw_p * 0.0014 + vec2<f32>(4.2, 9.7));
        let dw_clump = quintic_noise(dw_p * 0.0068 + vec2<f32>(11.9, 3.3));
        let dw_speck = quintic_noise(dw_p * 0.026);
        let dw_raw = dw_macro * 0.56 + dw_clump * 0.30 + dw_speck * 0.14;
        duckweed_mask = smoothstep(0.56, 0.74, dw_raw) * (1.0 - transmit.g * 0.65) * 0.80;
        let dw_col = mix(vec3<f32>(0.056, 0.088, 0.024), vec3<f32>(0.105, 0.132, 0.038), dw_speck);
        let dw_lit = dw_col * mix(0.42, 1.15, shadow);
        col = mix(col, dw_lit, duckweed_mask);
    }

    // Wave-slope 3D diffuse contrast + luminous aquamarine subsurface scatter through backlit ocean swell crests
    let ndl_w = clamp(dot(wn, l), 0.0, 1.0);
    let wave_shade = mix(0.76, 1.28, smoothstep(0.46, 0.94, ndl_w));
    col *= mix(wave_shade, 1.0, duckweed_mask);
    if (water_kind == 1u) {
        let sss_crest = smoothstep(0.58, 1.25, crest) * smoothstep(0.52, 0.94, ndl_w) * shadow * (1.0 - overcast * 0.75);
        col += vec3<f32>(0.014, 0.088, 0.095) * sss_crest * 0.85;
    }

    // -------------------------------------------------------------------------
    // 11. Real Hardware RT Reflections + Physical Fresnel + Sparkling GGX Sun Glints
    // -------------------------------------------------------------------------
    let ndv = max(dot(wn, v), 0.001);
    let ndh = max(dot(wn, h_vec), 0.0);

    // Clamp tilted reflection normal smoothly so reflection rays always rise cleanly above the water plane (no grazing flecks!)
    var rxy = wn.xy * refl_tilt;
    let rxy_len = length(rxy);
    if (rxy_len > 0.52) {
        rxy *= (0.52 / rxy_len);
    }
    let wn_refl = normalize(vec3<f32>(rxy, wn.z));
    let r_dir = reflect(-v, wn_refl);

    var refl_res = vec4<f32>(eval_water_sky(r_dir, l, rough_sharp), 0.0);
    // Only trace per-pixel RT reflections at detail zooms (px_cm < 120cm); at full-island overview (~595cm/px), sky dome is exact & TDR-safe!
    if (!is_pure_ocean && px_cm < 120.0 && (water_kind != 1u || depth_m < 32.0)) {
        refl_res = trace_water_reflection(in.world_pos, r_dir, l, rough_sharp);
    }

    // Physical Fresnel for sky reflection (keeps deep water rich & vivid, zero milky blotches!)
    // + wave-facet horizon highlight + enhanced photographic clarity when reflecting real trees/cliffs/Dome!
    let sky_fresnel = (fresnel_base + 0.36 * pow(clamp(1.0 - ndv, 0.0, 1.0), 1.45)) * refl_str;
    let lake_geom_scale = select(1.0, mix(0.70, 1.28, lake_calm_mirror), water_kind == 2u);
    let geom_fresnel = sky_fresnel + refl_res.a * refl_geom_boost * lake_geom_scale;
    let fresnel = clamp(geom_fresnel * (1.0 - duckweed_mask), 0.0, 0.60);

    // Dual-lobe GGX solar glints: crisp sparkling wave-facet diamonds + silky sunlit swell sheen
    let clear_sun_w = shadow * (1.0 - overcast * 0.85) * (1.0 - duckweed_mask);
    let sparkle_aa = smoothstep(90.0, 16.0, px_cm);
    let g_sharp = d_ggx(ndh, rough_sharp) * g_schlick_ggx(ndv, rough_sharp) * sparkle_aa;
    let g_broad = d_ggx(ndh, rough_broad) * g_schlick_ggx(ndv, rough_broad);
    let raw_glint = (g_sharp * 0.0018 + g_broad * 0.0088) * cam.sun_color.rgb * glint_str * clear_sun_w;
    // Soft HDR rolloff keeps sparkling glints luminous & jewel-like without harsh blowout
    let sun_glints = raw_glint / (vec3<f32>(1.0) + raw_glint * 0.55);

    // Cool sky-tinted water shadow + Fresnel RT reflection + sparkling sun glints
    let shadow_tint = mix(vec3<f32>(shadow_floor * 0.86, shadow_floor * 0.95, shadow_floor * 1.14), vec3<f32>(1.0), shadow);
    col = mix(col * shadow_tint, refl_res.rgb, fresnel) + sun_glints;

    // -------------------------------------------------------------------------
    // 12. Open-Ocean Wind Whitecaps & Layered Frothy Shoreline Surf / River Froth
    // -------------------------------------------------------------------------
    if (water_kind == 1u && depth_m > 3.2 && ocean_exposure > 0.25) {
        let wc_froth = organic_foam_froth(in.world_pos.xy, px_cm);
        let wc_patch = quintic_noise(in.world_pos.xy * 0.0055 + vec2<f32>(3.7, 9.1));
        let wc = smoothstep(0.95, 1.38, crest) * smoothstep(0.54, 0.86, wc_patch) * (0.35 + 0.65 * wc_froth) * ocean_exposure * 0.44;
        let wc_col = vec3<f32>(0.90, 0.96, 1.00) * mix(0.50, 1.0, shadow);
        col = mix(col, wc_col, wc);
    }

    if (depth_m < foam_dist_m && depth_m > 0.008) {
        let shore_t = 1.0 - depth_m / foam_dist_m;
        let f_macro = fbm2(in.world_pos.xy * 0.0050 + vec2<f32>(1.7, 4.3));
        let froth_tex = organic_foam_froth(in.world_pos.xy, px_cm);

        // Inner lacy frothy shoreline swash hugging the wet sand edge (0..0.65 m)
        let inner_t = clamp(1.0 - depth_m / 0.72, 0.0, 1.0);
        let wash = smoothstep(0.24, 0.90, inner_t + (f_macro - 0.5) * 0.34) * (0.48 + 0.52 * froth_tex);

        // Exposed-coast curving shore-parallel breaking surf arcs (automatically calm in sheltered estuaries!)
        var breaker = 0.0;
        if (water_kind == 1u) {
            let arc_warp = (fbm2(in.world_pos.xy * 0.0016 + vec2<f32>(6.4, 2.9)) - 0.5) * 3.1;
            let arc_wave = pow(0.5 + 0.5 * sin(depth_m * 4.4 + arc_warp), 5.0);
            let arc_break = smoothstep(0.32, 0.76, f_macro);
            breaker = arc_wave * arc_break * smoothstep(0.06, 0.45, shore_t) * (1.0 - smoothstep(0.74, 0.95, shore_t)) * ocean_exposure * 0.86 * (0.40 + 0.60 * froth_tex);
        } else if (water_kind == 4u) {
            // Crisp shallow river bank & emergent boulder whitewater froth
            breaker = smoothstep(0.30, 0.85, shore_t) * smoothstep(0.38, 0.74, f_macro) * 0.56 * froth_tex;
        }

        let coast_gate = select(1.0, mix(0.32, 1.0, ocean_exposure), water_kind == 1u);
        let foam = clamp((wash * coast_gate + breaker) * foam_str, 0.0, 0.90);
        let foam_lit = vec3<f32>(0.93, 0.98, 1.00) * mix(0.48, 1.0, shadow);
        col = mix(col, foam_lit, foam);
    }

    // Matching subtle atmospheric perspective (identical ref_z=70000 & haze=0.032 as rt_composite.wgsl!)
    let rel_h = clamp((70000.0 - in.world_pos.z) / 90000.0, 0.0, 1.0);
    let haze_col = mix(vec3<f32>(0.30, 0.38, 0.46), vec3<f32>(0.54, 0.58, 0.64), overcast);
    col = mix(col, haze_col, rel_h * 0.032);

    return vec4<f32>(col, 1.0);
}
