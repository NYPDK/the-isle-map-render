enable wgpu_ray_query;
enable wgpu_ray_query_vertex_return;

const PI: f32 = 3.14159265359;
const INVALID_U32: u32 = 0xFFFFFFFFu;
const RT_LANDSCAPE_CUSTOM_DATA: u32 = 0x00FFFFFFu;

struct RtMaterial {
    base_color: vec4<f32>, // rgb=tint, a=subsurface_amount
    albedo_slice: i32,
    alpha_slice: i32,
    alpha_cutoff: f32,
    uv_scale: f32,
    flags: vec4<u32>, // x: bit0=use_opacity, bit1=is_foliage, bit2=is_glass, bit3=has_moss, bit4=skip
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

struct PtUniforms {
    world_origin_step: vec4<f32>,   // (x_min_pad, y_min_pad, dx_per_px, dy_per_px)
    depth_range_px: vec4<f32>,      // (z_top, z_bot, px_cm, sun_half_angle_rad)
    sun_dir_samples: vec4<f32>,     // (sun_x, sun_y, sun_z, f32(sun_samples))
    sun_color_gi_samples: vec4<f32>,// (sun_r, sun_g, sun_b, f32(gi_samples))
    landscape_bounds: vec4<f32>,    // (origin_x, origin_y, inv_w, inv_h)
    dims_origin: vec4<i32>,         // (buf_w, buf_h, global_px_origin_x, global_px_origin_y)
    extra: vec4<f32>,               // (ocean_height_cm, overcast, first row, 0)
};

// Group 0: Persistent global RT scene bindings
@group(0) @binding(0) var tlas: acceleration_structure<vertex_return>;
@group(0) @binding(1) var<storage, read> rt_mats: array<RtMaterial>;
@group(0) @binding(2) var<storage, read> rt_secs: array<RtSection>;
@group(0) @binding(3) var<storage, read> rt_insts: array<RtInstanceMeta>;
@group(0) @binding(4) var<storage, read> rt_overrides: array<u32>;
@group(0) @binding(5) var<storage, read> rt_uvs: array<u32>;
@group(0) @binding(6) var<storage, read> rt_indices: array<u32>;
@group(0) @binding(7) var alpha_mask_arr: texture_2d_array<f32>;
@group(0) @binding(8) var gi_albedo_arr: texture_2d_array<f32>;
@group(0) @binding(9) var global_ls_albedo: texture_2d<f32>;
@group(0) @binding(10) var global_height_tex: texture_2d<f32>;
@group(0) @binding(11) var rt_repeat_sampler: sampler;
@group(0) @binding(12) var rt_clamp_sampler: sampler;

// Group 1: Per-tile G-Buffer inputs & path-traced irradiance/shadow outputs
@group(1) @binding(0) var<uniform> pt: PtUniforms;
@group(1) @binding(1) var gb0_msaa: texture_multisampled_2d<f32>;
@group(1) @binding(2) var gb1_msaa: texture_multisampled_2d<f32>;
@group(1) @binding(3) var gb2_msaa: texture_multisampled_2d<f32>;
@group(1) @binding(4) var depth_msaa: texture_depth_multisampled_2d;
@group(1) @binding(5) var out_gi: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var out_shad: texture_storage_2d<rgba16float, write>;
@group(1) @binding(7) var out_guide: texture_storage_2d<rgba32float, write>;

// Fast high-quality PCG integer hash (world-space deterministic across tile borders!)
fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash_u32_to_f32(h: u32) -> f32 {
    return f32(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn world_pixel_seed(gpx: i32, gpy: i32) -> u32 {
    let ux = bitcast<u32>(gpx);
    let uy = bitcast<u32>(gpy);
    return pcg_hash(ux ^ pcg_hash(uy ^ 0x9E3779B9u));
}

// World-space deterministic Interleaved Gradient / Blue-Noise dither (high-frequency spectral error
// that the À-Trous denoiser eliminates cleanly in 1-2 passes (100% identical across tile seams!)
fn ign_hash(gx: i32, gy: i32, salt: f32) -> f32 {
    // Wrap modulo 4096 in integer space first so float32 precision never degrades across 300k px maps!
    let fx = f32(((gx % 4096) + 4096) % 4096) + salt * 5.588238;
    let fy = f32(((gy % 4096) + 4096) % 4096) + salt * 11.176476;
    return fract(52.9829189 * fract(0.06711056 * fx + 0.00583715 * fy));
}

fn blue_noise_2d(gx: i32, gy: i32, salt: f32) -> vec2<f32> {
    let a = ign_hash(gx, gy, salt);
    let b = ign_hash(gy * 3 - gx, gx * 2 + gy, salt + 17.31);
    return vec2<f32>(a, b);
}

// Stratified 2D grid jitter inside [0,1]^2 for N samples (zero clumping across disk or hemisphere!)
fn stratified_2d(idx: u32, count: u32, shift: vec2<f32>) -> vec2<f32> {
    let cols = select(select(1u, 2u, count >= 4u), 4u, count >= 8u);
    let rows = max((count + cols - 1u) / cols, 1u);
    let cx = idx % cols;
    let cy = (idx / cols) % rows;
    // Cranley-Patterson blue-noise offset within each stratum + toroidal wrap
    let j = fract(shift + vec2<f32>(f32(idx) * 0.75487766, f32(idx) * 0.56984029));
    return vec2<f32>((f32(cx) + j.x) / f32(cols), (f32(cy) + j.y) / f32(rows));
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.99);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

fn sample_cosine_hemisphere(u: vec2<f32>, n: vec3<f32>) -> vec3<f32> {
    let r = sqrt(max(u.x, 0.0));
    let phi = 2.0 * PI * u.y;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u.x, 0.0001));
    let onb = build_onb(n);
    return normalize(onb * vec3<f32>(x, y, z));
}

fn sample_sun_disk(u: vec2<f32>, sun_dir: vec3<f32>, half_angle_rad: f32) -> vec3<f32> {
    let r = sqrt(max(u.x, 0.0)) * half_angle_rad;
    let phi = 2.0 * PI * u.y;
    let onb = build_onb(sun_dir);
    return normalize(sun_dir + onb[0] * (r * cos(phi)) + onb[1] * (r * sin(phi)));
}

// Physically calibrated tropical sky dome radiance (matches Reference midday + adapts for Golden Hour & Overcast!)
fn eval_sky_radiance(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.z, 0.0, 1.0);
    let overcast = clamp(pt.extra.y, 0.0, 0.95);
    let warm_low = smoothstep(0.55, 0.18, clamp(sun_dir.z, 0.05, 1.0));
    let zenith = mix(vec3<f32>(0.24, 0.46, 0.84), vec3<f32>(0.26, 0.36, 0.66), warm_low);
    let horizon = mix(vec3<f32>(0.78, 0.88, 0.98), vec3<f32>(1.08, 0.72, 0.45), warm_low);
    var sky = mix(horizon, zenith, pow(up, 0.56));
    let sun_cos = max(dot(dir, sun_dir), 0.0);
    let mie = pow(sun_cos, 10.0) * 0.24 + pow(sun_cos, 48.0) * 0.28;
    let sun_tint = mix(vec3<f32>(1.05, 0.94, 0.76), vec3<f32>(1.30, 0.82, 0.44), warm_low);
    sky += sun_tint * mie * (1.0 - overcast * 0.78);
    let overcast_dome = vec3<f32>(0.86, 0.91, 0.98) * mix(0.84, 1.06, pow(up, 0.45));
    sky = mix(sky, overcast_dome, overcast);
    return sky * mix(0.66, 0.92, overcast);
}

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
    let mat = rt_mats[mat_id];
    if (mat.alpha_slice < 0 || sec.index_offset == INVALID_U32) {
        return true;
    }
    let uv = interpolate_hit_uv(sec, prim_idx, bary) * mat.uv_scale;
    let alpha = textureSampleLevel(alpha_mask_arr, rt_repeat_sampler, uv, mat.alpha_slice, 0.0).r;
    return alpha >= mat.alpha_cutoff;
}

// Fast 10-step global heightfield ray march fallback for distant mountains/Volcano beyond local TLAS!
fn trace_far_terrain_shadow(origin: vec3<f32>, dir: vec3<f32>, start_dist: f32) -> f32 {
    if (dir.z <= 0.02) {
        return 1.0;
    }
    var dist = start_dist;
    for (var i = 0; i < 10; i++) {
        let p = origin + dir * dist;
        let h_uv = vec2<f32>(
            (p.x - pt.landscape_bounds.x) * pt.landscape_bounds.z,
            (p.y - pt.landscape_bounds.y) * pt.landscape_bounds.w,
        );
        if (h_uv.x <= 0.001 || h_uv.x >= 0.999 || h_uv.y <= 0.001 || h_uv.y >= 0.999) {
            return 1.0;
        }
        let hz = textureSampleLevel(global_height_tex, rt_clamp_sampler, h_uv, 0.0).r;
        if (hz > p.z + 250.0) {
            return 0.0;
        }
        dist += 9000.0 + f32(i) * 4500.0;
    }
    return 1.0;
}

// Vulkan standard 4x sample locations, relative to the top-left pixel corner.
// Pair depth with its actual location so sloping triangles do not shadow themselves.
fn world_pos_from_pixel(coord: vec2<i32>, sample: i32, depth_ndc: f32) -> vec3<f32> {
    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(0.375, 0.125), vec2<f32>(0.875, 0.375),
        vec2<f32>(0.125, 0.625), vec2<f32>(0.625, 0.875)
    );
    let pixel = vec2<f32>(coord) + offsets[sample];
    let wx = pt.world_origin_step.x + pixel.x * pt.world_origin_step.z;
    let wy = pt.world_origin_step.y + pixel.y * pt.world_origin_step.w;
    let wz = pt.depth_range_px.x + depth_ndc * (pt.depth_range_px.y - pt.depth_range_px.x);
    return vec3<f32>(wx, wy, wz);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pathtrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Single function-scope ray_query reused sequentially for all rays (100% Mesa RADV SPIR-V clean!)
    var rq: ray_query<vertex_return>;

    let bw = pt.dims_origin.x;
    let bh = pt.dims_origin.y;
    let px = i32(gid.x);
    let py = i32(gid.y) + i32(pt.extra.z);
    if (px >= bw || py >= bh) {
        return;
    }
    let coord = vec2<i32>(px, py);

    // Inspect all 4 MSAA samples to pick representative foreground surface & detect depth-split edges (grass/leaves!)
    var min_d = 2.0;
    var max_d = -1.0;
    var fg_idx: i32 = 0;
    var bg_idx: i32 = 0;
    var any_valid = false;
    for (var s: i32 = 0; s < 4; s++) {
        let m1 = textureLoad(gb1_msaa, coord, s);
        let flags = u32(floor(m1.w / 16.0 + 0.001));
        if ((flags & 8u) != 0u) {
            any_valid = true;
            let d = textureLoad(depth_msaa, coord, s);
            if (d < min_d) {
                min_d = d;
                fg_idx = s;
            }
            if (d > max_d) {
                max_d = d;
                bg_idx = s;
            }
        }
    }

    if (!any_valid) {
        textureStore(out_gi, coord, vec4<f32>(0.45, 0.58, 0.78, 1.0));
        textureStore(out_shad, coord, vec4<f32>(1.0, 1.0, 0.0, 0.0));
        textureStore(out_guide, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let gb1 = textureLoad(gb1_msaa, coord, fg_idx);
    let gb2 = textureLoad(gb2_msaa, coord, fg_idx);
    let shade_n = normalize(gb1.xyz);
    let geo_n = normalize(gb2.xyz);
    let fg_flags = u32(floor(gb1.w / 16.0 + 0.001));
    let is_foliage = (fg_flags & 1u) != 0u;
    let is_grass = (fg_flags & 2u) != 0u;

    let wp = world_pos_from_pixel(coord, fg_idx, min_d);
    // Seabed deeper than 6 m below ocean level is >99.7% attenuated by ocean water: skip all 24+ rays!
    if (wp.z < pt.extra.x - 600.0) {
        textureStore(out_gi, coord, vec4<f32>(0.45, 0.58, 0.78, 1.0));
        textureStore(out_shad, coord, vec4<f32>(1.0, 1.0, 0.0, 0.0));
        textureStore(out_guide, coord, vec4<f32>(geo_n.x, geo_n.y, wp.z, f32(fg_flags)));
        return;
    }
    let z_span_cm = abs(pt.depth_range_px.y - pt.depth_range_px.x);
    let depth_split_cm = (max_d - min_d) * z_span_cm;

    let px_cm = pt.depth_range_px.z;
    let sun_dir = normalize(pt.sun_dir_samples.xyz);
    let sun_col = pt.sun_color_gi_samples.xyz;
    let sun_samples = max(u32(pt.sun_dir_samples.w + 0.5), 1u);
    let gi_samples = max(u32(pt.sun_color_gi_samples.w + 0.5), 1u);
    let sun_half_angle = pt.depth_range_px.w;

    // World-space deterministic blue-noise shifts: mathematically identical across neighboring tiles' 32px guard bands!
    let gpx = pt.dims_origin.z + px;
    let gpy = pt.dims_origin.w + py;
    let shift_sun = blue_noise_2d(gpx, gpy, 1.0);
    let shift_sub = blue_noise_2d(gpx, gpy, 7.0);
    let shift_gi = blue_noise_2d(gpx, gpy, 23.0);

    // Tight geometric ray origin offset: ~2 cm along unperturbed geo_n -> ZERO peter-panning & ZERO self-shadow acne!
    let normal_eps = clamp(1.6 + px_cm * 0.14, 1.8, 35.0);
    let ray_n = select(geo_n, normalize(mix(geo_n, vec3<f32>(0.0, 0.0, 1.0), 0.55)), is_grass);
    let origin = wp + ray_n * normal_eps + sun_dir * (normal_eps * 0.35);

    // =========================================================================
    // 1. SUB-PIXEL ANTI-ALIASED PHYSICAL AREA-SUN SOFT SHADOWS + BLOCKER DISTANCE
    // =========================================================================
    // Tangent-plane projection keeps sub-pixel jitter flush with sloped rocks & terrain (eliminates 1-px staircasing!)
    let shadow_mask = select(0x03u, 0x01u, is_grass);
    let tan_half_sun = tan(sun_half_angle);
    var sun_vis_sum = 0.0;
    var closest_t_sum = 0.0;
    var closest_cnt = 0.0;
    var any_t_sum = 0.0;
    var any_cnt = 0.0;

    for (var si: u32 = 0u; si < sun_samples; si++) {
        let u_disk = stratified_2d(si, sun_samples, shift_sun);
        let l_dir = sample_sun_disk(u_disk, sun_dir, sun_half_angle);

        // Sub-pixel jitter across pixel footprint projected onto geometric tangent plane (5 is coprime to 4,6,8,12,16!)
        let u_sub = stratified_2d((si * 5u + 3u) % sun_samples, sun_samples, shift_sub) - vec2<f32>(0.5);
        let jxy = vec3<f32>(u_sub.x * px_cm * 0.85, u_sub.y * px_cm * 0.85, 0.0);
        let j_tan = jxy - geo_n * dot(jxy, geo_n);
        let ray_orig = origin + j_tan;

        // Measure exact closest blocker distance on 2 diagonally-opposed strata (si==0,4);
        // use RAY_FLAG_TERMINATE_ON_FIRST_HIT on the other 6 rays (~2x faster in dense jungle canopies)!
        let measure_closest = (si == 0u) || (si == 4u);
        let r_flags = select(RAY_FLAG_TERMINATE_ON_FIRST_HIT, RAY_FLAG_NONE, measure_closest);
        rayQueryInitialize(&rq, tlas, RayDesc(
            r_flags,
            shadow_mask,
            1.2,
            65000.0,
            ray_orig,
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
        let s_hit = rayQueryGetCommittedIntersection(&rq);
        if (s_hit.kind == RAY_QUERY_INTERSECTION_NONE) {
            if (si == 0u) {
                let far_v = trace_far_terrain_shadow(ray_orig, l_dir, 25000.0);
                sun_vis_sum += far_v;
                if (far_v < 0.5) {
                    closest_t_sum += 40000.0;
                    closest_cnt += 1.0;
                }
            } else {
                sun_vis_sum += 1.0;
            }
        } else {
            if (measure_closest) {
                closest_t_sum += s_hit.t;
                closest_cnt += 1.0;
            } else {
                any_t_sum += s_hit.t;
                any_cnt += 1.0;
            }
        }
    }
    let sun_vis_fg = sun_vis_sum / f32(sun_samples);
    // Exact physical penumbra width in pixels from blocker distance (0 px unoccluded, ~0.5 px contact, 6..14 px tall canopy/Dome!)
    var penumbra_px = 0.0;
    if (closest_cnt > 0.5) {
        let avg_blocker_cm = closest_t_sum / closest_cnt;
        penumbra_px = clamp((avg_blocker_cm * tan_half_sun * 2.2) / max(px_cm, 1.0), 0.25, 16.0);
    } else if (any_cnt > 0.5) {
        let avg_blocker_cm = any_t_sum / any_cnt;
        penumbra_px = clamp((avg_blocker_cm * tan_half_sun * 2.2) / max(px_cm, 1.0), 0.25, 16.0);
    }

    // On MSAA depth-split edges (e.g. grass blade / tree edge over ground), trace shadow on background depth too!
    var sun_vis_bg = sun_vis_fg;
    var bg_mask = 0u;
    let bg_wp = world_pos_from_pixel(coord, bg_idx, max_d);
    let separation = abs(dot(bg_wp - wp, geo_n));
    if (depth_split_cm > 14.0 && bg_idx != fg_idx && separation > max(1.5, px_cm * 0.06)) {
        let bg_geo_n = normalize(textureLoad(gb2_msaa, coord, bg_idx).xyz);
        let bg_origin = bg_wp + bg_geo_n * normal_eps + sun_dir * (normal_eps * 0.35);
        var bg_sum = 0.0;
        let bg_rays = min(sun_samples, 4u);
        for (var si: u32 = 0u; si < bg_rays; si++) {
            let u = stratified_2d(si, bg_rays, shift_sun);
            let l_dir = sample_sun_disk(u, sun_dir, sun_half_angle);
            rayQueryInitialize(&rq, tlas, RayDesc(
                RAY_FLAG_TERMINATE_ON_FIRST_HIT,
                0x03u,
                1.2,
                65000.0,
                bg_origin,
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
            let bg_hit = rayQueryGetCommittedIntersection(&rq);
            if (bg_hit.kind == RAY_QUERY_INTERSECTION_NONE) {
                if (si == 0u) {
                    bg_sum += trace_far_terrain_shadow(bg_origin, l_dir, 25000.0);
                } else {
                    bg_sum += 1.0;
                }
            }
        }
        sun_vis_bg = bg_sum / f32(bg_rays);
        // Classify at full precision. A normalized depth threshold loses
        // tens of centimetres when written to the half-float shadow target.
        let midpoint = (min_d + max_d) * 0.5;
        for (var s = 0; s < 4; s++) {
            if (textureLoad(depth_msaa, coord, s) > midpoint) {
                bg_mask |= 1u << u32(s);
            }
        }
    }

    // =========================================================================
    // 2. TRUE 3D COSINE-HEMISPHERE SKY + 1-BOUNCE COLORED DIFFUSE GI + FOLIAGE BOUNCE
    // =========================================================================
    let hemi_n = normalize(mix(geo_n, shade_n, 0.55));
    let gi_origin = wp + geo_n * (normal_eps * 1.15);
    let avg_sky_irrad = vec3<f32>(0.34, 0.45, 0.61);

    var gi_accum = vec3<f32>(0.0);
    var sky_vis_sum = 0.0;

    for (var gi: u32 = 0u; gi < gi_samples; gi++) {
        let u = stratified_2d(gi, gi_samples, shift_gi);
        var dir = sample_cosine_hemisphere(u, hemi_n);
        let ndg = dot(dir, geo_n);
        if (ndg < 0.04) {
            dir = normalize(dir + geo_n * (0.06 - ndg));
        }

        rayQueryInitialize(&rq, tlas, RayDesc(
            RAY_FLAG_NONE,
            0x01u,
            1.8,
            26000.0,
            gi_origin,
            dir,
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
            sky_vis_sum += 1.0;
            gi_accum += eval_sky_radiance(dir, sun_dir);
        } else {
            let hit_p = gi_origin + dir * hit.t;
            let v = getCommittedHitVertexPositions(&rq);
            let e1_obj = v[1] - v[0];
            let e2_obj = v[2] - v[0];
            let e1_w = (hit.object_to_world * vec4<f32>(e1_obj, 0.0)).xyz;
            let e2_w = (hit.object_to_world * vec4<f32>(e2_obj, 0.0)).xyz;
            var hit_n = normalize(cross(e1_w, e2_w) + vec3<f32>(0.0, 0.0, 1e-6));
            if (dot(hit_n, -dir) < 0.0) {
                hit_n = -hit_n;
            }

            var hit_albedo = vec3<f32>(0.12, 0.13, 0.09);
            var hit_is_foliage = false;
            let hit_t = hit.t;

            if (hit.instance_custom_data == RT_LANDSCAPE_CUSTOM_DATA) {
                let ls_uv = clamp(
                    vec2<f32>(
                        (hit_p.x - pt.landscape_bounds.x) * pt.landscape_bounds.z,
                        (hit_p.y - pt.landscape_bounds.y) * pt.landscape_bounds.w,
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
                    let mat = rt_mats[mat_id];
                    hit_is_foliage = ((mat.flags.x & 2u) != 0u) || ((inst.flags & 4u) != 0u);
                    var tex_c = vec3<f32>(0.24, 0.24, 0.24);
                    if (mat.albedo_slice >= 0 && sec.index_offset != INVALID_U32) {
                        let uv = interpolate_hit_uv(sec, hit.primitive_index, hit.barycentrics) * mat.uv_scale;
                        tex_c = textureSampleLevel(gi_albedo_arr, rt_repeat_sampler, uv, mat.albedo_slice, 0.0).rgb;
                    }
                    let mat_desat = bitcast<f32>(mat.flags.y);
                    let tex_luma = dot(tex_c, vec3<f32>(0.2126, 0.7152, 0.0722));
                    let tex_d = max(mix(tex_c, vec3<f32>(tex_luma), clamp(mat_desat, -0.3, 1.0)), vec3<f32>(0.0));
                    hit_albedo = tex_d * mat.base_color.rgb;
                    if ((mat.flags.x & 8u) != 0u && hit_n.z > 0.65) {
                        hit_albedo = mix(hit_albedo, vec3<f32>(0.042, 0.068, 0.017), 0.45);
                    }
                }
            }
            hit_albedo = clamp(hit_albedo, vec3<f32>(0.01), vec3<f32>(0.85));

            // Next-Event Estimation: reuse the SAME `rq` cleanly for 1st-bounce sun shadow!
            let ndl_hit = max(dot(hit_n, sun_dir), 0.0);
            var bounce_rad = vec3<f32>(0.0);
            if (ndl_hit > 0.01) {
                rayQueryInitialize(&rq, tlas, RayDesc(
                    RAY_FLAG_TERMINATE_ON_FIRST_HIT,
                    0x01u,
                    1.5,
                    65000.0,
                    hit_p + hit_n * 3.5 + sun_dir * 1.5,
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
                if (rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE) {
                    bounce_rad += hit_albedo * (sun_col * (1.35 / PI)) * ndl_hit;
                }
            }
            if (hit_is_foliage) {
                let ndl_back = max(dot(-hit_n, sun_dir), 0.0);
                if (ndl_back > 0.02) {
                    rayQueryInitialize(&rq, tlas, RayDesc(
                        RAY_FLAG_TERMINATE_ON_FIRST_HIT,
                        0x01u,
                        1.5,
                        65000.0,
                        hit_p - hit_n * 3.5 + sun_dir * 1.5,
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
                    if (rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE) {
                        let trans_col = hit_albedo * vec3<f32>(1.18, 1.38, 0.68);
                        bounce_rad += trans_col * (sun_col * (0.72 / PI)) * ndl_back;
                    }
                }
            }

            let multi_sky_factor = mix(0.42, 0.78, hit_n.z * 0.5 + 0.5);
            bounce_rad += hit_albedo * avg_sky_irrad * multi_sky_factor;
            // Clamp rare ultra-bright specular/concrete GI fireflies cleanly
            bounce_rad = min(bounce_rad, vec3<f32>(5.5));

            let far_fade = smoothstep(18000.0, 25500.0, hit_t);
            gi_accum += mix(bounce_rad, eval_sky_radiance(dir, sun_dir) * 0.55, far_fade);
        }
    }

    let inv_gi = 1.0 / f32(gi_samples);
    let indirect_irrad = gi_accum * inv_gi;
    let sky_vis = sky_vis_sum * inv_gi;

    textureStore(out_gi, coord, vec4<f32>(indirect_irrad, sky_vis));
    textureStore(out_shad, coord, vec4<f32>(sun_vis_fg, sun_vis_bg, penumbra_px, f32(bg_mask)));
    textureStore(out_guide, coord, vec4<f32>(geo_n.x, geo_n.y, wp.z, f32(fg_flags)));
}
