// ============================================================================
// Pure Rust / WGSL Ultra-High-Res Top-Down Map Shaders for The Isle (Gateway)
// Features:
//  - Zero-tiling Stochastic Hex-Tile Texture Bombing (rotated UV + counter-rotated normals)
//  - 16-tap World-Space Rotated Vogel Disk PCF Soft Sun Shadows (100% tile-seamless)
//  - Analytic Daytime Sky + Sun Specular IBL (realistic metal, glass, Dome roof, wet shore)
//  - Multi-scale Terrain Horizon/Cavity AO from 4096x4096 global heightmap
//  - Physically-based Foliage Subsurface Wrap + World-space Canopy Color Variation
//  - Mossy Upward-Facing Rock Top Blending (replicating UE5 M_MasterRock)
//  - Bathymetric Ocean/Lake/River/Swamp Beer-Lambert Optics + Whitewater Waterfalls
// ============================================================================

struct CameraUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,          // xyz = unit vector TO sun, w = shadow bias
    sun_color: vec4<f32>,        // rgb = sun radiance, w = shadow strength
    sky_color: vec4<f32>,        // rgb = hemisphere sky color, w = ambient intensity
    ground_color: vec4<f32>,     // rgb = earth bounce color, w = exposure
    landscape_bounds: vec4<f32>, // x=origin_x, y=origin_y, z=inv_world_w, w=inv_world_h
    water_params: vec4<f32>,     // x=ocean_height, y=wetness_blend, z=style_mode (0=realistic,1=unlit,2=topo), w=tile_world_size
    ao_bounds: vec4<f32>,        // x=ao_x0, y=ao_y0, z=inv_ao_w, w=inv_ao_h
    ao_z_params: vec4<f32>,      // x=z_max, y=z_range, z=px_cm, w=ao_enabled
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var global_height_tex: texture_2d<f32>;
@group(0) @binding(4) var clamp_sampler: sampler;
@group(0) @binding(5) var ao_depth_tex: texture_depth_2d;

// ----------------------------------------------------------------------------
// Deterministic World-Space Hashing & Value Noise (100% seamless across tiles!)
// ----------------------------------------------------------------------------
fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash23(p: vec2<f32>) -> vec3<f32> {
    var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i + vec2<f32>(0.0, 0.0)), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

fn fbm2(p: vec2<f32>) -> f32 {
    return value_noise(p) * 0.65 + value_noise(p * 2.13 + vec2<f32>(19.7, 37.1)) * 0.35;
}

// ----------------------------------------------------------------------------
// 16-Tap World-Space Rotated Vogel Disk PCF Sun Shadows
// ----------------------------------------------------------------------------
fn sample_shadow(world_pos: vec3<f32>, world_normal: vec3<f32>) -> f32 {
    let ndl = max(dot(world_normal, cam.sun_dir.xyz), 0.0);
    let normal_bias = (1.0 - ndl) * 32.0 + 10.0;
    let biased = world_pos + world_normal * normal_bias + cam.sun_dir.xyz * 16.0;
    let lp = cam.light_view_proj * vec4<f32>(biased, 1.0);
    let uv = vec2<f32>(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);
    let depth = lp.z;

    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }

    let texel = 1.0 / 4096.0;
    // Deterministic world-space rotation (identical across tile seams!)
    let rot = hash21(floor(world_pos.xy * 0.125)) * 6.2831853;
    let radius = 2.0 * texel;
    var sum = 0.0;

    for (var i = 0; i < 16; i++) {
        let fi = f32(i);
        let r = sqrt((fi + 0.5) / 16.0) * radius;
        let theta = fi * 2.39996323 + rot;
        let off = vec2<f32>(cos(theta), sin(theta)) * r;
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + off, depth);
    }
    return sum / 16.0;
}

// ----------------------------------------------------------------------------
// Seamless Multi-Scale World-Space Horizon Ambient Occlusion (GTAO / HBAO)
// Samples a 26m-350m padded top-down world depth buffer (terrain + trees +
// rocks + cliffs + buildings + Dome + bushes) for 100% tile-seamless contact AO!
// ----------------------------------------------------------------------------
fn sample_ao_z(world_xy: vec2<f32>) -> f32 {
    let u = (world_xy.x - cam.ao_bounds.x) * cam.ao_bounds.z;
    let v = (world_xy.y - cam.ao_bounds.y) * cam.ao_bounds.w;
    let dims = vec2<f32>(textureDimensions(ao_depth_tex));
    let px = clamp(vec2<i32>(vec2<f32>(u, v) * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let d = textureLoad(ao_depth_tex, px, 0);
    return cam.ao_z_params.x - d * cam.ao_z_params.y;
}

fn sample_world_gtao(world_pos: vec3<f32>, world_normal: vec3<f32>, is_foliage: bool) -> f32 {
    if (cam.ao_z_params.w < 0.5) {
        return 1.0;
    }

    let n = normalize(world_normal);
    let px_cm = max(cam.ao_z_params.z, 10.0);
    // Multi-scale world radii:
    //  - 8K (13.5 cm/px): 0.55m -> 2.0m -> 4.9m -> 11.0m (inside 26m guard band -> zero seams!)
    //  - 4K (298 cm/px):  3.7m  -> 8.5m -> 18.1m -> 38.0m (inside 350m guard band -> zero seams!)
    let r_min = max(55.0, px_cm * 1.25);
    let r_max = clamp(r_min * 18.0, 1100.0, 3800.0);
    var radii = array<f32, 4>(
        r_min,
        mix(r_min, r_max, 0.14),
        mix(r_min, r_max, 0.42),
        r_max
    );

    // Prevent self-occlusion on sloped terrain/roofs; deterministic world-space rotation is 100% seamless across tiles!
    let slope_bias = (1.0 - max(n.z, 0.15)) * r_min * 0.48;
    let z_bias = max(24.0, px_cm * 0.65) + slope_bias;
    let cell = max(px_cm * 1.25, 22.0);
    let base_rot = hash21(floor(world_pos.xy / cell)) * 6.2831853;

    var occ_sum = 0.0;
    for (var d_idx = 0; d_idx < 8; d_idx++) {
        let angle = base_rot + f32(d_idx) * 0.78539816; // 45 deg spacing
        let dir = vec2<f32>(cos(angle), sin(angle));
        var max_occ = 0.0;

        for (var r_idx = 0; r_idx < 4; r_idx++) {
            let r = radii[r_idx];
            let z_s = sample_ao_z(world_pos.xy + dir * r);
            let dz = z_s - (world_pos.z + z_bias);
            if (dz > 0.0) {
                let dist = sqrt(r * r + dz * dz);
                let sin_h = dz / dist;
                let ray_dir = vec3<f32>(dir.x * r, dir.y * r, dz) / dist;
                let n_dot_v = max(dot(n, ray_dir), 0.0);
                let r_att = 1.0 - smoothstep(r_max * 0.25, r_max * 1.08, r);
                let dz_att = 1.0 - smoothstep(r * 2.2 + 450.0, r * 4.8 + 2200.0, dz);
                let occ = sin_h * (0.38 + 0.62 * n_dot_v) * r_att * dz_att;
                max_occ = max(max_occ, occ);
            }
        }
        occ_sum += max_occ;
    }

    let raw_occ = clamp((occ_sum * 0.125) * 1.40, 0.0, 0.80);
    let vis = pow(1.0 - raw_occ, 1.15);
    return select(vis, mix(1.0, vis, 0.68), is_foliage);
}

// ----------------------------------------------------------------------------
// Analytic Daytime Sky + Sun Reflection IBL
// ----------------------------------------------------------------------------
fn sample_sky_ibl(dir: vec3<f32>, sun_dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let up = clamp(dir.z, 0.0, 1.0);
    let zenith = vec3<f32>(0.36, 0.62, 0.98);
    let horizon = vec3<f32>(0.82, 0.90, 0.98);
    var sky = mix(horizon, zenith, pow(up, 0.65));

    // Soft atmospheric sun glow & sun-disk reflection attenuated by roughness
    let cos_sun = max(dot(normalize(dir), sun_dir), 0.0);
    let glow_exp = mix(48.0, 3.0, roughness);
    let glow_amp = mix(1.35, 0.25, roughness);
    sky += cam.sun_color.rgb * (pow(cos_sun, glow_exp) * glow_amp * 0.28 + pow(cos_sun, 4.0) * 0.10);
    return sky;
}

fn eval_pbr_topdown(
    albedo: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ao: f32,
    shadow: f32,
    is_foliage: bool,
    is_glass: bool,
    ss_amount: f32,
    world_z: f32,
) -> vec3<f32> {
    let style = i32(cam.water_params.z + 0.5);
    if (style == 1) {
        return albedo * 0.95;
    }

    let n = normalize(normal);
    let l = normalize(cam.sun_dir.xyz);
    let v = vec3<f32>(0.0, 0.0, 1.0); // True top-down orthographic view vector
    let h = normalize(l + v);

    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let ndh = max(dot(n, h), 0.0);
    let hdv = max(dot(h, v), 0.0);

    let r = clamp(roughness, 0.06, 1.0);
    let a = r * r;
    let a2 = a * a;

    // GGX NDF
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_term = a2 / (3.14159265 * denom * denom + 1e-5);

    // Smith GGX Geometry
    let k = (r + 1.0) * (r + 1.0) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k) + k);
    let g_l = ndl / (ndl * (1.0 - k) + k);
    let g_term = g_v * g_l;

    // Schlick Fresnel (glass has crisp architectural reflectance)
    let dielectric_f0 = select(vec3<f32>(0.04), vec3<f32>(0.11), is_glass);
    let f0 = mix(dielectric_f0, albedo, metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - hdv, 5.0);

    let spec = (d_term * g_term * fresnel) / (4.0 * ndv * ndl + 0.001);
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = kd * albedo / 3.14159265;

    // Direct light + subtle multi-bounce crevice contact darkening in tight geometric concavities (open surfaces: direct_ao == 1.0!)
    let direct_ao = mix(0.64, 1.0, ao);
    var direct = (diffuse + spec * 0.72) * cam.sun_color.rgb * ndl * shadow * direct_ao;

    // Physically-inspired foliage subsurface wrap calibrated to real in-game M_MasterFoliage canopies!
    if (is_foliage) {
        let wrap = clamp((dot(n, l) + 0.50) / 1.50, 0.0, 1.0);
        let sss_scale = clamp(ss_amount, 0.50, 1.40) * 0.20;
        let sss_tint = albedo * vec3<f32>(1.06, 1.14, 0.88);
        direct += sss_tint * cam.sun_color.rgb * wrap * (0.04 + 0.96 * shadow) * sss_scale * mix(0.55, 1.0, ao);
    }

    // Hemisphere sky + warm earth bounce ambient with crisp near-black cast shadows matching Vulnona/UE5 midday sun!
    let hemi_t = clamp(n.z * 0.5 + 0.5, 0.0, 1.0);
    let ambient_light = mix(cam.ground_color.rgb, cam.sky_color.rgb, hemi_t) * cam.sky_color.w;
    let shadow_ao = mix(0.14, 1.0, shadow);
    let diffuse_ambient = albedo * (1.0 - metallic * 0.72) * ambient_light * ao * shadow_ao;

    // Analytic Sky Specular IBL (subtle natural metallic/roughness sheen without washing out shadows!)
    let refl_dir = reflect(-v, n);
    let sky_ibl = sample_sky_ibl(refl_dir, l, r);
    let f_ibl = f0 + (max(vec3<f32>(1.0 - r), f0) - f0) * pow(1.0 - ndv, 5.0);
    let ibl_strength = mix(0.42, 0.06, r);
    let spec_ibl = sky_ibl * f_ibl * ibl_strength * ao * mix(0.18, 1.0, shadow);

    var color = direct + diffuse_ambient + spec_ibl;

    if (style == 2) {
        let elev_m = (world_z - cam.water_params.x) * 0.01;
        if (elev_m > 0.0) {
            let minor = abs(fract(elev_m / 25.0 + 0.5) - 0.5) * 25.0;
            let major = abs(fract(elev_m / 100.0 + 0.5) - 0.5) * 100.0;
            if (major < 0.7) {
                color = mix(color, vec3<f32>(0.08, 0.06, 0.04), 0.55);
            } else if (minor < 0.4) {
                color = mix(color, vec3<f32>(0.12, 0.10, 0.08), 0.25);
            }
        }
    }

    return color;
}

// ============================================================================
// 1. MESH & INSTANCED FOLIAGE / PROP PIPELINE (Shadow + Main)
// ============================================================================
struct MaterialUniforms {
    base_color: vec4<f32>,     // rgb=tint, a=subsurface_amount (foliage) or opacity (waterfall)
    pbr_params: vec4<f32>,     // x=roughness, y=metallic, z=alpha_cutoff, w=uv_scale
    extra_params: vec4<f32>,   // x=desaturation, y=world_aligned_cm, z=uv_scale_y (0=>uv_scale), w=0
    moss_color: vec4<f32>,     // rgb=real UE5 Moss - Color, w=0
    var_color: vec4<f32>,      // rgb=VariationColor / ColorVariation_B, w=scale_cm (>0 world noise, <0 per-instance hash)
    layer_b_params: vec4<f32>, // rgb=LayerBColor / RegR, w=tiling
    layer_c_params: vec4<f32>, // rgb=LayerCColor / RegG, w=tiling
    flags: vec4<u32>,          // x=bits, y=orm_layout, z=water_kind, w=multi_layer_kind
};

@group(1) @binding(0) var<uniform> mat: MaterialUniforms;
@group(1) @binding(1) var mat_base_tex: texture_2d<f32>;
@group(1) @binding(2) var mat_norm_tex: texture_2d<f32>;
@group(1) @binding(3) var mat_orm_tex: texture_2d<f32>;
@group(1) @binding(4) var mat_op_tex: texture_2d<f32>;
@group(1) @binding(5) var mat_sampler: sampler;
@group(1) @binding(6) var mat_layer_b_tex: texture_2d<f32>;
@group(1) @binding(7) var mat_layer_c_tex: texture_2d<f32>;
@group(1) @binding(8) var mat_mask_tex: texture_2d<f32>;

struct MeshVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
};

struct InstanceIn {
    @location(5) row0: vec4<f32>,
    @location(6) row1: vec4<f32>,
    @location(7) row2: vec4<f32>,
    @location(8) inst_flags: u32,
};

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

fn transform_pos(p: vec3<f32>, inst: InstanceIn) -> vec3<f32> {
    let p4 = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(inst.row0, p4), dot(inst.row1, p4), dot(inst.row2, p4));
}

fn transform_dir(d: vec3<f32>, inst: InstanceIn) -> vec3<f32> {
    let m0 = inst.row0.xyz;
    let m1 = inst.row1.xyz;
    let m2 = inst.row2.xyz;
    let c0 = cross(m1, m2);
    let c1 = cross(m2, m0);
    let c2 = cross(m0, m1);
    let n = vec3<f32>(dot(c0, d), dot(c1, d), dot(c2, d));
    let len = length(n);
    if (len > 1e-6) {
        return n / len;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

@vertex
fn vs_shadow_mesh(v: MeshVertIn, inst: InstanceIn) -> MeshVertOut {
    let wp = transform_pos(v.pos, inst);
    var out: MeshVertOut;
    out.clip_pos = cam.light_view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    out.world_tangent = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    out.uv = v.uv;
    out.vcolor = v.color;
    out.inst_flags = inst.inst_flags;
    out.inst_rand = 0.0;
    return out;
}

@fragment
fn fs_shadow_mesh_masked(in: MeshVertOut) {
    let uv = in.uv * mat.pbr_params.w;
    let uv_dx = dpdx(uv);
    let uv_dy = dpdy(uv);
    let use_opacity = (mat.flags.x & 1u) != 0u;
    if (use_opacity) {
        let has_op_tex = (mat.flags.x & 2u) != 0u;
        var alpha = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy).a;
        if (has_op_tex) {
            alpha = textureSampleGrad(mat_op_tex, mat_sampler, uv, uv_dx, uv_dy).r;
        }
        if (alpha < mat.pbr_params.z) {
            discard;
        }
    }
}

@vertex
fn vs_mesh(v: MeshVertIn, inst: InstanceIn) -> MeshVertOut {
    let wp = transform_pos(v.pos, inst);
    let wn = transform_dir(v.normal, inst);
    let wt_xyz = normalize(vec3<f32>(
        dot(inst.row0.xyz, v.tangent.xyz),
        dot(inst.row1.xyz, v.tangent.xyz),
        dot(inst.row2.xyz, v.tangent.xyz)
    ) + vec3<f32>(1e-6, 0.0, 0.0));
    let neg_det = select(1.0, -1.0, (inst.inst_flags & 8u) != 0u);

    var out: MeshVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = wn * neg_det;
    out.world_tangent = vec4<f32>(wt_xyz, v.tangent.w * neg_det);
    out.uv = v.uv;
    out.vcolor = v.color;
    out.inst_flags = inst.inst_flags;
    // Exact deterministic UE5 PerInstanceRandom from world translation (identical across tiles & container vertices!)
    out.inst_rand = hash21(vec2<f32>(inst.row0.w * 0.0137, inst.row1.w * 0.0173));
    return out;
}

fn unpack_orm(orm: vec4<f32>, layout_id: u32, def_rough: f32, def_metal: f32) -> vec3<f32> {
    // Returns (ao, roughness, metallic)
    switch (layout_id) {
        case 1u: { return vec3<f32>(orm.r, orm.g, orm.b); } // ORM
        case 2u: { return vec3<f32>(orm.b, orm.r, orm.g); } // RMA
        case 3u: { return vec3<f32>(orm.g, orm.r, orm.b); } // ROM
        case 4u: { return vec3<f32>(1.0,   orm.r, orm.b); } // RSM
        case 5u, 6u: { return vec3<f32>(orm.b, orm.g, orm.r); } // MRA / MRO
        case 7u, 8u: { return vec3<f32>(1.0,   orm.g, orm.b); } // SRM / HRM
        case 9u, 11u: { return vec3<f32>(1.0,  orm.g, orm.r); } // MRH / MRS (The Isle M_Buildings_Master / M_Props_Master)
        case 10u: { return vec3<f32>(1.0,  orm.b, 0.0); }       // SHR (The Isle M_MasterRock)
        default: { return vec3<f32>(1.0, def_rough, def_metal); }
    }
}

struct GbufOut {
    @location(0) gb0: vec4<f32>, // albedo.rgb, roughness
    @location(1) gb1: vec4<f32>, // shade_n.xyz, packed_meta (flags*16 + metallic_q15)
    @location(2) gb2: vec4<f32>, // geo_n.xyz, select(mat_ao, ss_amt, is_foliage)
};

struct MeshSurface {
    albedo: vec3<f32>,
    shade_n: vec3<f32>,
    geo_n: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ao: f32,
    ss_amt: f32,
    is_foliage: bool,
    is_grass: bool,
    is_glass: bool,
};

fn pack_gbuf_meta(metallic: f32, is_foliage: bool, is_grass: bool, is_landscape: bool) -> f32 {
    var flags: u32 = 8u; // bit 3 = valid surface
    if (is_foliage) { flags |= 1u; }
    if (is_grass) { flags |= 2u; }
    if (is_landscape) { flags |= 4u; }
    let mq = floor(clamp(metallic, 0.0, 1.0) * 15.0 + 0.5);
    return f32(flags) * 16.0 + mq;
}

fn apply_desat(c: vec3<f32>, d: f32) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return max(mix(c, vec3<f32>(luma), d), vec3<f32>(0.0));
}

fn eval_mesh_surface(in: MeshVertOut, front_facing: bool) -> MeshSurface {
    // Compute all screen-space derivatives in uniform control flow BEFORE any conditional branches!
    let uv0_dx = dpdx(in.uv);
    let uv0_dy = dpdy(in.uv);
    let wp_dx = dpdx(in.world_pos.xy);
    let wp_dy = dpdy(in.world_pos.xy);

    let uv_sx = mat.pbr_params.w;
    let uv_sy = select(uv_sx, mat.extra_params.z, mat.extra_params.z > 0.001);
    let wa_cm = mat.extra_params.y;

    var uv = vec2<f32>(in.uv.x * uv_sx, in.uv.y * uv_sy);
    var uv_dx = vec2<f32>(uv0_dx.x * uv_sx, uv0_dx.y * uv_sy);
    var uv_dy = vec2<f32>(uv0_dy.x * uv_sx, uv0_dy.y * uv_sy);
    if (wa_cm > 1.0) {
        let inv_wa = 1.0 / wa_cm;
        uv = in.world_pos.xy * inv_wa;
        uv_dx = wp_dx * inv_wa;
        uv_dy = wp_dy * inv_wa;
    }

    let bc_sample = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy);

    let use_opacity = (mat.flags.x & 1u) != 0u;
    let has_op_tex = (mat.flags.x & 2u) != 0u;
    if (use_opacity) {
        var alpha = bc_sample.a;
        if (has_op_tex) {
            alpha = textureSampleGrad(mat_op_tex, mat_sampler, uv, uv_dx, uv_dy).r;
        }
        if (alpha < mat.pbr_params.z) {
            discard;
        }
    }

    let is_foliage = ((mat.flags.x & 16u) != 0u) || ((in.inst_flags & 4u) != 0u);
    let is_grass = (in.inst_flags & 16u) != 0u;
    let double_sided = (mat.flags.x & 32u) != 0u;
    let is_glass = (mat.flags.x & 64u) != 0u;
    let has_moss_top = (mat.flags.x & 128u) != 0u;
    let is_rock = (mat.flags.x & 256u) != 0u;
    let use_unscaled_norm = (mat.flags.x & 512u) != 0u;
    let has_layer_b = (mat.flags.x & 1024u) != 0u;
    let has_layer_c = (mat.flags.x & 2048u) != 0u;
    let has_mask = (mat.flags.x & 4096u) != 0u;
    let ml_kind = mat.flags.w;

    // Apply per-material Desaturation faithfully matching UE5:
    //  - Non-foliage (M_MasterRock, M_MasterBark, Dirt/Gravel): desaturate base texture BEFORE tint multiply!
    //  - Foliage (M_MasterFoliage): multiply tint then apply Desaturation!
    var base_tint = mat.base_color.rgb;
    // M_Props_Master per-instance ColorVariation_A/B (paints all 1,881 Dockyard shipping containers & props!)
    if (mat.var_color.w < -0.5) {
        let p_t = smoothstep(0.18, 0.82, in.inst_rand);
        base_tint = mix(base_tint, mat.var_color.rgb, p_t);
    }

    var albedo: vec3<f32>;
    if (is_foliage) {
        albedo = apply_desat(bc_sample.rgb * base_tint, mat.extra_params.x);
    } else {
        albedo = apply_desat(bc_sample.rgb, mat.extra_params.x) * base_tint;
    }

    var geo_n = normalize(in.world_normal);
    if ((double_sided || is_foliage) && !front_facing) {
        geo_n = -geo_n;
    }
    var n = geo_n;

    var ao = 1.0;
    var roughness = mat.pbr_params.x;
    var metallic = mat.pbr_params.y;
    if ((mat.flags.x & 8u) != 0u) {
        let orm_sample = textureSampleGrad(mat_orm_tex, mat_sampler, uv, uv_dx, uv_dy);
        let unpacked = unpack_orm(orm_sample, mat.flags.y, roughness, metallic);
        ao = clamp(unpacked.x, 0.35, 1.0);
        roughness = clamp(unpacked.y, 0.08, 1.0);
        metallic = clamp(unpacked.z, 0.0, 1.0);
    }

    // =========================================================================
    // PHASE 3 TRUE MULTI-LAYER UE5 MATERIAL EVALUATION
    // =========================================================================
    if (ml_kind == 1u) {
        // M_RockShader (7,671 ha cliffs/boulders): 4K T_Rock_Sharp_Mask: R=DetailB, G=AO Dirt crevices, B=Baked Mesh AO!
        var m_val = vec3<f32>(0.0, 0.0, 1.0);
        if (has_mask) {
            m_val = textureSampleGrad(mat_mask_tex, mat_sampler, in.uv, uv0_dx, uv0_dy).rgb;
        }
        if (has_layer_b) {
            let tb = mat.layer_b_params.w;
            let b_tex = textureSampleGrad(mat_layer_b_tex, mat_sampler, in.uv * tb, uv0_dx * tb, uv0_dy * tb).rgb;
            let b_col = b_tex * mat.layer_b_params.rgb * base_tint;
            let b_w = smoothstep(0.15, 0.78, m_val.r) * 0.65;
            albedo = mix(albedo, b_col, b_w);
        }
        if (has_layer_c) {
            let tc = mat.layer_c_params.w;
            let c_tex = textureSampleGrad(mat_layer_c_tex, mat_sampler, in.uv * tc, uv0_dx * tc, uv0_dy * tc).rgb;
            let c_col = c_tex * mat.layer_c_params.rgb;
            // G channel is DIRECT crevice dirt mask (0 on clean exposed stone, high ONLY in dirt cracks!)
            let dirt_w = clamp(m_val.g * 0.55, 0.0, 0.60);
            albedo = mix(albedo, c_col, dirt_w);
        }
        // B channel is baked mesh AO (p50=0.91 on clean exposed stone, darker in deep crevices!)
        ao *= mix(0.58, 1.0, m_val.b);
        albedo *= 1.12;
    } else if (ml_kind == 2u) {
        // M_MasterModularBuilding_V2 (272.5 ha Dome & Hangars): vertex color R=concrete, G=concrete2, B=dark steel!
        let vc_sum = in.vcolor.r + in.vcolor.g + in.vcolor.b;
        if (vc_sum < 2.85) {
            let w_g = clamp(in.vcolor.g * (1.0 - in.vcolor.r * 0.80), 0.0, 1.0);
            let w_b = clamp(in.vcolor.b * (1.0 - in.vcolor.r * 0.80), 0.0, 1.0);
            if (has_layer_b && w_g > 0.01) {
                let tg = mat.layer_b_params.w;
                let g_tex = textureSampleGrad(mat_layer_b_tex, mat_sampler, in.uv * tg, uv0_dx * tg, uv0_dy * tg).rgb;
                albedo = mix(albedo, g_tex * mat.layer_b_params.rgb, w_g);
            }
            if (has_layer_c && w_b > 0.01) {
                let tb = mat.layer_c_params.w;
                let b_tex = textureSampleGrad(mat_layer_c_tex, mat_sampler, in.uv * tb, uv0_dx * tb, uv0_dy * tb).rgb;
                albedo = mix(albedo, b_tex * mat.layer_c_params.rgb, w_b);
                roughness = mix(roughness, 0.38, w_b);
                metallic = mix(metallic, 0.22, w_b);
            }
        }
        // Subtle architectural grime/weathering modulation from Dirt_Mask
        if (has_mask) {
            let dm = textureSampleGrad(mat_mask_tex, mat_sampler, in.world_pos.xy * 0.00018, wp_dx * 0.00018, wp_dy * 0.00018).r;
            albedo *= mix(0.88, 1.05, dm);
        }
    } else if (ml_kind == 3u) {
        // M_Buildings_Master vertex-painted road/bridge splines & weathered walls (R_Albedo / B_Albedo)
        let vc_sum = in.vcolor.r + in.vcolor.g + in.vcolor.b;
        if (vc_sum < 2.85) {
            let w_r = clamp(in.vcolor.r * (1.0 - in.vcolor.g * 0.85), 0.0, 1.0);
            let w_b = clamp(in.vcolor.b * (1.0 - in.vcolor.r * 0.85), 0.0, 1.0);
            if (has_layer_b && w_r > 0.02) {
                let r_tex = textureSampleGrad(mat_layer_b_tex, mat_sampler, uv, uv_dx, uv_dy).rgb;
                albedo = mix(albedo, r_tex * mat.layer_b_params.rgb, w_r * 0.85);
            }
            if (has_layer_c && w_b > 0.02) {
                let b_tex = textureSampleGrad(mat_layer_c_tex, mat_sampler, uv, uv_dx, uv_dy).rgb;
                albedo = mix(albedo, b_tex * mat.layer_c_params.rgb, w_b * 0.85);
            }
        }
    } else if (ml_kind == 4u && has_mask) {
        // M_MasterRock Gateway world-space Regional Cliff Color Mask (T_RockCliffRegionalColorMask_Offset)
        let reg_uv = clamp(
            vec2<f32>(
                (in.world_pos.x - cam.landscape_bounds.x) * cam.landscape_bounds.z,
                (in.world_pos.y - cam.landscape_bounds.y) * cam.landscape_bounds.w
            ),
            vec2<f32>(0.001),
            vec2<f32>(0.999)
        );
        let reg_m = textureSampleLevel(mat_mask_tex, clamp_sampler, reg_uv, 0.0).rgb;
        let reg_r = clamp(reg_m.r, 0.0, 1.0) * 0.24;
        let reg_g = clamp(reg_m.g, 0.0, 1.0) * 0.24;
        albedo = mix(albedo, albedo * mat.layer_b_params.rgb, reg_r);
        albedo = mix(albedo, albedo * mat.layer_c_params.rgb, reg_g);
    }

    // Tangent-space normal map perturbation using explicit unscaled_normal & is_rock flags (no heuristic false positives!)
    let has_normal = (mat.flags.x & 4u) != 0u;
    if (has_normal) {
        let nuv = select(uv, in.uv, use_unscaled_norm);
        let ndx = select(uv_dx, uv0_dx, use_unscaled_norm);
        let ndy = select(uv_dy, uv0_dy, use_unscaled_norm);
        let nm_raw = textureSampleGrad(mat_norm_tex, mat_sampler, nuv, ndx, ndy).xyz * 2.0 - 1.0;
        let nm_z = sqrt(max(0.04, 1.0 - clamp(dot(nm_raw.xy, nm_raw.xy), 0.0, 0.96)));
        let nm_boost = select(1.0, 1.12, is_rock);
        let t_raw = in.world_tangent.xyz - n * dot(in.world_tangent.xyz, n);
        let t_fallback = cross(select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.99), n);
        let t = normalize(select(t_fallback, t_raw, dot(t_raw, t_raw) > 1e-8));
        let b = cross(n, t) * in.world_tangent.w;
        n = normalize(t * (nm_raw.x * nm_boost) + b * (nm_raw.y * nm_boost) + n * nm_z);
    }

    // Organic weathered stone mottling + micro-grain STRICTLY on real rock/cliff shaders (never bark, concrete, or roads!)
    if (is_rock) {
        let w_rock = fbm2(in.world_pos.xy * 0.0016 + vec2<f32>(3.1, 7.7)) * 0.65
                   + value_noise(in.world_pos.xy * 0.0068 + vec2<f32>(19.4, 5.2)) * 0.35;
        albedo *= mix(0.88, 1.12, w_rock);
        if (use_unscaled_norm) {
            let g_p = in.world_pos.xy * 0.028;
            let g0 = fbm2(g_p);
            let gx = fbm2(g_p + vec2<f32>(0.22, 0.0));
            let gy = fbm2(g_p + vec2<f32>(0.0, 0.22));
            let micro_n = vec3<f32>((g0 - gx) * 0.38, (g0 - gy) * 0.38, 0.0);
            n = normalize(n + micro_n);
        }
    }

    // Organic world-space canopy & meadow color variation for trees, bushes & grass (replicates M_MasterFoliage!)
    if (is_foliage) {
        n = normalize(mix(n, vec3<f32>(0.0, 0.0, 1.0), select(0.28, 0.52, is_grass)));
        // Calm extreme zero-blue chlorophyll textures (e.g. MI_LeafyCover with B=0) using Rec.709 luma
        let fol_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let zero_blue = smoothstep(0.14, 0.02, albedo.b / max(albedo.g, 1e-4));
        albedo = mix(albedo, vec3<f32>(fol_luma), zero_blue * 0.22);

        // Authentic UE5 MF_FoliageColorVariation (when present on material)
        if (mat.var_color.w > 1.0) {
            let vc_n = fbm2(in.world_pos.xy / mat.var_color.w + vec2<f32>(11.3, 27.9));
            let vc_mul = clamp(mat.var_color.rgb * 2.0, vec3<f32>(0.45), vec3<f32>(1.55));
            albedo = mix(albedo, albedo * vc_mul, smoothstep(0.32, 0.78, vc_n) * 0.55);
        }

        let v_macro = fbm2(in.world_pos.xy * 0.00055);
        let v_tree = value_noise(in.world_pos.xy * 0.0028 + vec2<f32>(7.3, 13.1));
        // Gentle warm/cool canopy variation without crushing blue under ACES Filmic!
        let warm_tint = mix(vec3<f32>(0.93, 0.99, 0.92), vec3<f32>(1.10, 1.05, 0.88), v_macro);
        let val_mod = mix(0.89, 1.13, v_tree);
        albedo *= warm_tint * val_mod;
    }

    // Upward-facing moss cap blending on mossy boulders & coastal cliffs using real UE5 Moss Diffuse & Moss - Color!
    if (has_moss_top) {
        let moss_n = fbm2(in.world_pos.xy * 0.0022);
        let moss_t = smoothstep(0.58, 0.88, n.z) * smoothstep(0.28, 0.70, moss_n) * 0.78;
        var moss_albedo = mat.moss_color.rgb * mix(0.32, 0.58, moss_n);
        if (ml_kind == 4u && has_layer_b) {
            let m_uv = in.world_pos.xy * (1.0 / 320.0);
            let m_tex = textureSampleGrad(mat_layer_b_tex, mat_sampler, m_uv, wp_dx * (1.0 / 320.0), wp_dy * (1.0 / 320.0)).rgb;
            moss_albedo = m_tex * mat.moss_color.rgb * 1.40;
        }
        albedo = mix(albedo, moss_albedo, moss_t);
        roughness = mix(roughness, 0.90, moss_t);
    }

    // Wet shoreline darkening STRICTLY on coastal rocks within UE5's +85cm wave splash zone (never Dockyard concrete or Swamp trees!)
    let ocean_h = cam.water_params.x;
    if (is_rock && in.world_pos.z < ocean_h + 95.0) {
        let rock_wet = 1.0 - smoothstep(ocean_h - 35.0, ocean_h + 85.0, in.world_pos.z);
        albedo *= mix(1.0, 0.62, rock_wet);
        roughness = mix(roughness, 0.26, rock_wet);
    }

    var s: MeshSurface;
    // Physically plausible diffuse albedo cap (<= 0.95 prevents non-physical energy gain in path-traced GI!)
    s.albedo = clamp(albedo, vec3<f32>(0.0), vec3<f32>(0.95));
    s.shade_n = n;
    s.geo_n = geo_n;
    s.roughness = roughness;
    s.metallic = metallic;
    s.ao = ao;
    s.ss_amt = mat.base_color.a;
    s.is_foliage = is_foliage;
    s.is_grass = is_grass;
    s.is_glass = is_glass;
    return s;
}

@fragment
fn fs_mesh(in: MeshVertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let s = eval_mesh_surface(in, front_facing);
    let shadow = sample_shadow(in.world_pos, s.shade_n);
    let gtao = sample_world_gtao(in.world_pos, s.shade_n, s.is_foliage);
    let total_ao = clamp(s.ao * gtao, 0.16, 1.0);
    let lit = eval_pbr_topdown(s.albedo, s.shade_n, s.roughness, s.metallic, total_ao, shadow, s.is_foliage, s.is_glass, s.ss_amt, in.world_pos.z);
    return vec4<f32>(lit, 1.0);
}

@fragment
fn fs_mesh_gbuf(in: MeshVertOut, @builtin(front_facing) front_facing: bool) -> GbufOut {
    let s = eval_mesh_surface(in, front_facing);
    var out: GbufOut;
    out.gb0 = vec4<f32>(s.albedo, s.roughness);
    out.gb1 = vec4<f32>(s.shade_n, pack_gbuf_meta(s.metallic, s.is_foliage, s.is_grass, false));
    out.gb2 = vec4<f32>(s.geo_n, select(s.ao, s.ss_amt, s.is_foliage));
    return out;
}

// ============================================================================
// 2. LANDSCAPE 9-LAYER STOCHASTIC HEX-TILE + CLIFF + CAVITY AO PIPELINE
// ============================================================================
struct LandscapeLayerGpu {
    tint_bright: vec4<f32>,      // rgb=tint, w=brightness
    desat_rough_tile: vec4<f32>, // x=desaturation, y=roughness, z=inv_tiling_cm, w=unused
};

struct LandscapeUniforms {
    layers: array<LandscapeLayerGpu, 9>,
    cliff_tint_rough: vec4<f32>, // rgb=tint, w=roughness
    cliff_tile_wet: vec4<f32>,   // x=inv_cliff_tiling, y=ocean_height, z=wetness_blend, w=unused
};

@group(1) @binding(0) var<uniform> ls_uni: LandscapeUniforms;
@group(1) @binding(1) var ls_w0_tex: texture_2d<f32>;
@group(1) @binding(2) var ls_w1_tex: texture_2d<f32>;
@group(1) @binding(3) var ls_w2_tex: texture_2d<f32>;
@group(1) @binding(4) var ls_macro_tex: texture_2d<f32>;
@group(1) @binding(5) var ls_cliff_albedo: texture_2d<f32>;
@group(1) @binding(6) var ls_cliff_norm: texture_2d<f32>;
@group(1) @binding(7) var ls_albedo_arr: texture_2d_array<f32>;
@group(1) @binding(8) var ls_normal_arr: texture_2d_array<f32>;
@group(1) @binding(9) var ls_repeat_sampler: sampler;
@group(1) @binding(10) var ls_detail_albedo: texture_2d<f32>;
@group(1) @binding(11) var ls_detail_norm: texture_2d<f32>;

struct LsVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) weight_uv: vec2<f32>,
};

struct LsVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) weight_uv: vec2<f32>,
};

@vertex
fn vs_shadow_landscape(v: LsVertIn) -> @builtin(position) vec4<f32> {
    return cam.light_view_proj * vec4<f32>(v.pos, 1.0);
}

@vertex
fn vs_landscape(v: LsVertIn) -> LsVertOut {
    var out: LsVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(v.pos, 1.0);
    out.world_pos = v.pos;
    out.world_normal = v.normal;
    out.weight_uv = v.weight_uv;
    return out;
}

fn adjust_layer_color(c: vec3<f32>, p: LandscapeLayerGpu) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let desat = mix(c, vec3<f32>(luma), p.desat_rough_tile.x);
    return desat * p.tint_bright.rgb * p.tint_bright.w;
}

struct HexSample {
    albedo: vec3<f32>,
    n_xy: vec2<f32>,
};

struct HexLattice {
    v1: vec2<f32>,
    v2: vec2<f32>,
    v3: vec2<f32>,
    w: vec3<f32>,
};

fn compute_hex_lattice(p: vec2<f32>) -> HexLattice {
    // Simplex triangular lattice (dual of hexagonal tiling; eliminates all rectangular/fixed-grid repetition!)
    let sk = vec2<f32>(p.x + p.y * -0.57735027, p.y * 1.15470054);
    let cell = floor(sk);
    let f = fract(sk);
    var out: HexLattice;
    var w1: f32;
    var w2: f32;
    var w3: f32;
    if (f.x > f.y) {
        out.v1 = cell;
        out.v2 = cell + vec2<f32>(1.0, 0.0);
        out.v3 = cell + vec2<f32>(1.0, 1.0);
        w1 = 1.0 - f.x;
        w2 = f.x - f.y;
        w3 = f.y;
    } else {
        out.v1 = cell;
        out.v2 = cell + vec2<f32>(1.0, 1.0);
        out.v3 = cell + vec2<f32>(0.0, 1.0);
        w1 = 1.0 - f.y;
        w2 = f.x;
        w3 = f.y - f.x;
    }
    // Variance-preserving sharp power blend preserves crisp high-frequency grain with completely invisible seams
    let bw = pow(max(vec3<f32>(w1, w2, w3), vec3<f32>(0.0001)), vec3<f32>(3.1));
    out.w = bw / (bw.x + bw.y + bw.z);
    return out;
}

fn rot2(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(cs.x * v.x - cs.y * v.y, cs.y * v.x + cs.x * v.y);
}

fn sample_hex_layer(
    p: vec2<f32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    layer_idx: i32,
) -> HexSample {
    let lat = compute_hex_lattice(p);
    let seed = vec2<f32>(f32(layer_idx) * 17.31, f32(layer_idx) * 43.19);

    let h1 = hash23(lat.v1 + seed);
    let a1 = h1.z * 6.2831853;
    let cs1 = vec2<f32>(cos(a1), sin(a1));
    let uv1 = rot2(p, cs1) + h1.xy;
    let c1 = textureSampleGrad(ls_albedo_arr, ls_repeat_sampler, uv1, layer_idx, rot2(dx, cs1), rot2(dy, cs1)).rgb;
    let n1 = rot2(textureSampleGrad(ls_normal_arr, ls_repeat_sampler, uv1, layer_idx, rot2(dx, cs1), rot2(dy, cs1)).xy * 2.0 - 1.0, vec2<f32>(cs1.x, -cs1.y));

    let h2 = hash23(lat.v2 + seed);
    let a2 = h2.z * 6.2831853;
    let cs2 = vec2<f32>(cos(a2), sin(a2));
    let uv2 = rot2(p, cs2) + h2.xy;
    let c2 = textureSampleGrad(ls_albedo_arr, ls_repeat_sampler, uv2, layer_idx, rot2(dx, cs2), rot2(dy, cs2)).rgb;
    let n2 = rot2(textureSampleGrad(ls_normal_arr, ls_repeat_sampler, uv2, layer_idx, rot2(dx, cs2), rot2(dy, cs2)).xy * 2.0 - 1.0, vec2<f32>(cs2.x, -cs2.y));

    let h3 = hash23(lat.v3 + seed);
    let a3 = h3.z * 6.2831853;
    let cs3 = vec2<f32>(cos(a3), sin(a3));
    let uv3 = rot2(p, cs3) + h3.xy;
    let c3 = textureSampleGrad(ls_albedo_arr, ls_repeat_sampler, uv3, layer_idx, rot2(dx, cs3), rot2(dy, cs3)).rgb;
    let n3 = rot2(textureSampleGrad(ls_normal_arr, ls_repeat_sampler, uv3, layer_idx, rot2(dx, cs3), rot2(dy, cs3)).xy * 2.0 - 1.0, vec2<f32>(cs3.x, -cs3.y));

    var res: HexSample;
    res.albedo = c1 * lat.w.x + c2 * lat.w.y + c3 * lat.w.z;
    res.n_xy = n1 * lat.w.x + n2 * lat.w.y + n3 * lat.w.z;
    return res;
}

fn sample_hex_cliff(p: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> HexSample {
    let lat = compute_hex_lattice(p);
    let seed = vec2<f32>(91.7, 23.4);

    let h1 = hash23(lat.v1 + seed);
    let a1 = h1.z * 6.2831853;
    let cs1 = vec2<f32>(cos(a1), sin(a1));
    let uv1 = rot2(p, cs1) + h1.xy;
    let c1 = textureSampleGrad(ls_cliff_albedo, ls_repeat_sampler, uv1, rot2(dx, cs1), rot2(dy, cs1)).rgb;
    let n1 = rot2(textureSampleGrad(ls_cliff_norm, ls_repeat_sampler, uv1, rot2(dx, cs1), rot2(dy, cs1)).xy * 2.0 - 1.0, vec2<f32>(cs1.x, -cs1.y));

    let h2 = hash23(lat.v2 + seed);
    let a2 = h2.z * 6.2831853;
    let cs2 = vec2<f32>(cos(a2), sin(a2));
    let uv2 = rot2(p, cs2) + h2.xy;
    let c2 = textureSampleGrad(ls_cliff_albedo, ls_repeat_sampler, uv2, rot2(dx, cs2), rot2(dy, cs2)).rgb;
    let n2 = rot2(textureSampleGrad(ls_cliff_norm, ls_repeat_sampler, uv2, rot2(dx, cs2), rot2(dy, cs2)).xy * 2.0 - 1.0, vec2<f32>(cs2.x, -cs2.y));

    let h3 = hash23(lat.v3 + seed);
    let a3 = h3.z * 6.2831853;
    let cs3 = vec2<f32>(cos(a3), sin(a3));
    let uv3 = rot2(p, cs3) + h3.xy;
    let c3 = textureSampleGrad(ls_cliff_albedo, ls_repeat_sampler, uv3, rot2(dx, cs3), rot2(dy, cs3)).rgb;
    let n3 = rot2(textureSampleGrad(ls_cliff_norm, ls_repeat_sampler, uv3, rot2(dx, cs3), rot2(dy, cs3)).xy * 2.0 - 1.0, vec2<f32>(cs3.x, -cs3.y));

    var res: HexSample;
    res.albedo = c1 * lat.w.x + c2 * lat.w.y + c3 * lat.w.z;
    res.n_xy = n1 * lat.w.x + n2 * lat.w.y + n3 * lat.w.z;
    return res;
}

// Multi-scale terrain cavity/valley AO from the 4096x4096 global heightmap
fn sample_terrain_cavity_ao(world_pos: vec3<f32>) -> f32 {
    let h_uv = clamp(
        vec2<f32>(
            (world_pos.x - cam.landscape_bounds.x) * cam.landscape_bounds.z,
            (world_pos.y - cam.landscape_bounds.y) * cam.landscape_bounds.w
        ),
        vec2<f32>(0.002),
        vec2<f32>(0.998)
    );
    let r1 = 1800.0 * cam.landscape_bounds.z; // 18m radius
    let r2 = 5500.0 * cam.landscape_bounds.z; // 55m radius

    var avg_h1 = 0.0;
    avg_h1 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>( r1, 0.0), 0.0).r;
    avg_h1 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>(-r1, 0.0), 0.0).r;
    avg_h1 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>(0.0,  r1), 0.0).r;
    avg_h1 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>(0.0, -r1), 0.0).r;
    avg_h1 *= 0.25;

    var avg_h2 = 0.0;
    avg_h2 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>( r2,  r2) * 0.707, 0.0).r;
    avg_h2 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>(-r2,  r2) * 0.707, 0.0).r;
    avg_h2 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>( r2, -r2) * 0.707, 0.0).r;
    avg_h2 += textureSampleLevel(global_height_tex, clamp_sampler, h_uv + vec2<f32>(-r2, -r2) * 0.707, 0.0).r;
    avg_h2 *= 0.25;

    // Positive diff => we sit inside a depression/ravine/crater below surrounding terrain
    let occ1 = clamp((avg_h1 - world_pos.z) / 1100.0, 0.0, 1.0);
    let occ2 = clamp((avg_h2 - world_pos.z) / 3200.0, 0.0, 1.0);
    return clamp(1.0 - occ1 * 0.36 - occ2 * 0.28, 0.42, 1.0);
}

struct LandscapeSurface {
    albedo: vec3<f32>,
    shade_n: vec3<f32>,
    geo_n: vec3<f32>,
    roughness: f32,
};

fn eval_landscape_surface(in: LsVertOut) -> LandscapeSurface {
    // Compute world-space derivatives ONCE in uniform control flow for textureSampleGrad!
    let wp_dx = dpdx(in.world_pos.xy);
    let wp_dy = dpdy(in.world_pos.xy);
    let w0 = textureSample(ls_w0_tex, clamp_sampler, in.weight_uv);
    let w1 = textureSample(ls_w1_tex, clamp_sampler, in.weight_uv);
    let w2 = textureSample(ls_w2_tex, clamp_sampler, in.weight_uv).r;

    var weights: array<f32, 9>;
    weights[0] = w0.r; // Sand
    weights[1] = w0.g; // Grassland
    weights[2] = w0.b; // Dirt
    weights[3] = w0.a; // Forest
    weights[4] = w1.r; // Jungle
    weights[5] = w1.g; // Rock
    weights[6] = w1.b; // Highland
    weights[7] = w1.a; // Redwoods
    weights[8] = w2;   // ForestDry

    var w_sum = 0.0;
    for (var i = 0; i < 9; i++) {
        w_sum += weights[i];
    }
    if (w_sum < 0.001) {
        weights[0] = 1.0;
        w_sum = 1.0;
    }

    var accum_albedo = vec3<f32>(0.0);
    var accum_n_xy = vec2<f32>(0.0);
    var accum_rough = 0.0;

    // Dual-scale (Close + Meso ~28m) variance-preserving hex-tiling so terrain has rich crisp texture at BOTH 4K overview AND 8K 1:1!
    for (var i = 0; i < 9; i++) {
        let wi = weights[i] / w_sum;
        if (wi > 0.005) {
            let p = ls_uni.layers[i];
            let s = p.desat_rough_tile.z;
            let hs_c = sample_hex_layer(in.world_pos.xy * s, wp_dx * s, wp_dy * s, i);
            let sm = s * 0.21;
            let hs_m = sample_hex_layer(in.world_pos.xy * sm + vec2<f32>(3.7, 7.1), wp_dx * sm, wp_dy * sm, i);
            var layer_alb = mix(hs_c.albedo, hs_m.albedo, 0.36);
            var layer_n = hs_c.n_xy * 0.72 + hs_m.n_xy * 0.52;

            accum_albedo += adjust_layer_color(layer_alb, p) * wi;
            accum_n_xy += layer_n * wi;
            accum_rough += p.desat_rough_tile.y * wi;
        }
    }

    // Gateway T_Landscape_Detail_01_D & _N (2048x2048) layered at two rotated non-repeating world scales (~14m & ~40m)
    let d1s = 1.0 / 1450.0;
    let d2s = 1.0 / 4100.0;
    let rot_d1 = vec2<f32>(0.927, 0.375);
    let rot_d2 = vec2<f32>(-0.545, 0.839);
    let d1_uv = rot2(in.world_pos.xy * d1s, rot_d1) + vec2<f32>(0.37, 0.81);
    let d2_uv = rot2(in.world_pos.xy * d2s, rot_d2) + vec2<f32>(0.64, 0.19);
    let det_c1 = textureSampleGrad(ls_detail_albedo, ls_repeat_sampler, d1_uv, rot2(wp_dx * d1s, rot_d1), rot2(wp_dy * d1s, rot_d1)).rgb;
    let det_c2 = textureSampleGrad(ls_detail_albedo, ls_repeat_sampler, d2_uv, rot2(wp_dx * d2s, rot_d2), rot2(wp_dy * d2s, rot_d2)).rgb;
    let det_luma = dot(det_c1 * 0.58 + det_c2 * 0.42, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sand_w = weights[0] / w_sum;
    let grass_forest_w = (weights[1] + weights[3] + weights[6] + weights[8]) / w_sum;
    let det_contrast = mix(0.42, 0.14, sand_w);
    let det_mod = clamp(1.0 + (det_luma / 0.027 - 1.0) * det_contrast, 0.75, 1.26);
    let tuft_n = value_noise(in.world_pos.xy * 0.0055 + vec2<f32>(4.1, 8.9)) * 0.55
               + value_noise(in.world_pos.xy * 0.0175 + vec2<f32>(21.3, 13.7)) * 0.45;
    let tuft_mod = mix(1.0, mix(0.86, 1.14, tuft_n), grass_forest_w * 0.80);
    accum_albedo *= det_mod * tuft_mod;

    let dn1 = rot2(textureSampleGrad(ls_detail_norm, ls_repeat_sampler, d1_uv, rot2(wp_dx * d1s, rot_d1), rot2(wp_dy * d1s, rot_d1)).xy * 2.0 - 1.0, vec2<f32>(rot_d1.x, -rot_d1.y));
    let dn2 = rot2(textureSampleGrad(ls_detail_norm, ls_repeat_sampler, d2_uv, rot2(wp_dx * d2s, rot_d2), rot2(wp_dy * d2s, rot_d2)).xy * 2.0 - 1.0, vec2<f32>(rot_d2.x, -rot_d2.y));
    accum_n_xy += (dn1 * 0.52 + dn2 * 0.36) * mix(1.0, 0.35, sand_w);

    // 3-scale non-repeating macro tonal variation centered around T_MacroVariation's true linear mean (0.555 -> 0.50!)
    let m1s = 1.0 / 2600.0;
    let m2s = 1.0 / 9800.0;
    let m3s = 1.0 / 32000.0;
    let rot_m2 = vec2<f32>(0.809, 0.588);
    let rot_m3 = vec2<f32>(-0.309, 0.951);
    let m1 = textureSampleGrad(ls_macro_tex, ls_repeat_sampler, in.world_pos.xy * m1s, wp_dx * m1s, wp_dy * m1s).r;
    let m2 = textureSampleGrad(ls_macro_tex, ls_repeat_sampler, rot2(in.world_pos.xy * m2s, rot_m2), rot2(wp_dx * m2s, rot_m2), rot2(wp_dy * m2s, rot_m2)).g;
    let m3 = textureSampleGrad(ls_macro_tex, ls_repeat_sampler, rot2(in.world_pos.xy * m3s, rot_m3), rot2(wp_dx * m3s, rot_m3), rot2(wp_dy * m3s, rot_m3)).b;
    let macro_val = clamp(m1 * 0.44 + m2 * 0.34 + m3 * 0.22 - 0.055, 0.0, 1.0);
    let macro_mod = mix(0.76, 1.24, macro_val);
    accum_albedo *= mix(macro_mod, mix(0.92, 1.08, macro_val), sand_w * 0.75);

    // Steep slope cliff rock auto-blend matching UE5 MI_Landscape_Island CliffAngle = 0.70 (preserves Volcano warm scree!)
    let base_n = normalize(in.world_normal);
    let cliff_mask = smoothstep(0.72, 0.45, base_n.z);
    if (cliff_mask > 0.005) {
        let cs = ls_uni.cliff_tile_wet.x;
        let cliff_p = in.world_pos.xy * cs + vec2<f32>(in.world_pos.z * cs * 0.28, -in.world_pos.z * cs * 0.17);
        let chs1 = sample_hex_cliff(cliff_p, wp_dx * cs, wp_dy * cs);
        let cs2 = cs * 0.26;
        let chs2 = sample_hex_cliff(cliff_p * 0.26 + vec2<f32>(5.3, 9.1), wp_dx * cs2, wp_dy * cs2);
        let cliff_c = mix(chs1.albedo, chs2.albedo, 0.42) * ls_uni.cliff_tint_rough.rgb * macro_mod * det_mod;
        accum_albedo = mix(accum_albedo, cliff_c, cliff_mask);
        accum_n_xy = mix(accum_n_xy, chs1.n_xy * 0.85 + chs2.n_xy * 0.65, cliff_mask);
        accum_rough = mix(accum_rough, ls_uni.cliff_tint_rough.w, cliff_mask);
    }

    // UE5 MF_Sand_Island wet shoreline ONLY on Sand up to OceanWetnessOffsetTop (+75 cm); NEVER wet Southern Swamp grass/dirt!
    let ocean_h = ls_uni.cliff_tile_wet.y;
    let wet_top = clamp(ls_uni.cliff_tile_wet.z, 55.0, 95.0);
    let raw_wet = 1.0 - smoothstep(ocean_h - 33.0, ocean_h + wet_top, in.world_pos.z);
    let wet_t = raw_wet * smoothstep(0.15, 0.65, sand_w);
    if (wet_t > 0.001) {
        accum_albedo *= mix(1.0, 0.62, wet_t);
        accum_rough = mix(accum_rough, 0.24, wet_t);
    }

    let detail_strength = mix(0.88, 0.45, sand_w);
    let t_vec = normalize(vec3<f32>(base_n.z, 0.0, -base_n.x));
    let b_vec = normalize(cross(base_n, t_vec));
    let final_n = normalize(base_n + (t_vec * accum_n_xy.x + b_vec * accum_n_xy.y) * detail_strength);

    var s: LandscapeSurface;
    s.albedo = clamp(accum_albedo, vec3<f32>(0.0), vec3<f32>(0.95));
    s.shade_n = final_n;
    s.geo_n = base_n;
    s.roughness = accum_rough;
    return s;
}

@fragment
fn fs_landscape(in: LsVertOut) -> @location(0) vec4<f32> {
    let s = eval_landscape_surface(in);
    let shadow = sample_shadow(in.world_pos, s.shade_n);
    let cavity_ao = sample_terrain_cavity_ao(in.world_pos);
    let gtao = sample_world_gtao(in.world_pos, s.shade_n, false);
    let total_ao = clamp(min(cavity_ao, gtao), 0.18, 1.0);
    let lit = eval_pbr_topdown(s.albedo, s.shade_n, s.roughness, 0.0, total_ao, shadow, false, false, 0.0, in.world_pos.z);
    return vec4<f32>(lit, 1.0);
}

@fragment
fn fs_landscape_gbuf(in: LsVertOut) -> GbufOut {
    let s = eval_landscape_surface(in);
    var out: GbufOut;
    out.gb0 = vec4<f32>(s.albedo, s.roughness);
    out.gb1 = vec4<f32>(s.shade_n, pack_gbuf_meta(0.0, false, false, true));
    out.gb2 = vec4<f32>(s.geo_n, 1.0);
    return out;
}

@fragment
fn fs_landscape_bake_albedo(in: LsVertOut) -> @location(0) vec4<f32> {
    let s = eval_landscape_surface(in);
    return vec4<f32>(clamp(s.albedo, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// ============================================================================
// 3. WATER, RIVERS, LAKES, SWAMPS, MUD, BEACH FOAM & WHITEWATER WATERFALLS
// ============================================================================
@group(2) @binding(0) var scene_color_tex: texture_2d<f32>;
@group(2) @binding(1) var scene_sampler: sampler;

// Organic domain-warped multi-octave aerial wave height (ZERO periodic sine stripes, true satellite ocean swells!)
fn organic_wave_octave(p: vec2<f32>, cs: vec2<f32>, freq: f32, stretch: f32, seed: vec2<f32>) -> f32 {
    let q = rot2(p, cs);
    let qs = vec2<f32>(q.x * freq, q.y * freq / stretch) + seed;
    // Organic domain warp curves and forks wave crests naturally like real wind-driven sea states!
    let wx = value_noise(qs * 0.55 + vec2<f32>(13.7, 29.1)) - 0.5;
    let wy = value_noise(qs * 0.55 + vec2<f32>(47.3, 11.9)) - 0.5;
    let n = value_noise(qs + vec2<f32>(wx, wy) * 0.85);
    // Gentle ocean-wave crest rounding (smooth troughs, slightly crisper peaks without washboard banding)
    return n * (0.72 + 0.28 * n);
}

struct OceanWaveSample {
    normal: vec3<f32>,
    crest: f32,
};

fn ocean_wave_sample(world_xy: vec2<f32>, px_cm: f32, scale_mul: f32, amp: f32) -> OceanWaveSample {
    // 5 intersecting irrational-angle wave trains with mild wind elongation (1.4-1.95:1, zero corduroy!)
    // Pixel-footprint anti-aliased so 4K overview is silky AND 8K 1:1 shows realistic sea-surface chop!
    let d1 = vec2<f32>(0.934, 0.358);   // ~21 deg broad swell
    let d2 = vec2<f32>(0.438, -0.899);  // ~-64 deg crossing swell
    let d3 = vec2<f32>(-0.375, 0.927);  // ~112 deg wind wave
    let d4 = vec2<f32>(0.891, -0.454);  // ~-27 deg secondary chop
    let d5 = vec2<f32>(0.139, 0.990);   // ~82 deg fine capillary ripples

    let f1 = 0.000065 * scale_mul; // ~155m broad ocean swell
    let f2 = 0.000195 * scale_mul; // ~51m crossing swell
    let f3 = 0.000590 * scale_mul; // ~17m wind waves
    let f4 = 0.001750 * scale_mul; // ~5.7m sea chop
    let f5 = 0.004900 * scale_mul; // ~2.0m fine ripples (8K close-up!)

    let w1 = 0.34 * smoothstep(2.2, 5.5, (1.0 / f1) / max(px_cm, 1.0));
    let w2 = 0.27 * smoothstep(2.2, 5.5, (1.0 / f2) / max(px_cm, 1.0));
    let w3 = 0.20 * smoothstep(2.0, 5.0, (1.0 / f3) / max(px_cm, 1.0));
    let w4 = 0.12 * smoothstep(1.9, 4.5, (1.0 / f4) / max(px_cm, 1.0));
    let w5 = 0.07 * smoothstep(1.8, 4.2, (1.0 / f5) / max(px_cm, 1.0));

    // Broad wind-gust / swell-group modulation across ~700m patches so sea state breathes organically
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
fn fs_water(in: MeshVertOut) -> @location(0) vec4<f32> {
    let uv = in.uv * mat.pbr_params.w;
    let uv_dx = dpdx(uv);
    let uv_dy = dpdy(uv);
    let px_cm = max(length(dpdx(in.world_pos.xy)), length(dpdy(in.world_pos.xy)));
    let water_kind = mat.flags.z;
    let is_glass = (mat.flags.x & 64u) != 0u;
    let tex_dims = vec2<f32>(textureDimensions(scene_color_tex));
    let screen_uv = in.clip_pos.xy / tex_dims;
    let underwater = textureSampleLevel(scene_color_tex, scene_sampler, screen_uv, 0.0).rgb;

    // True semi-transparent architectural glass (Dome skylight wedges & oculus rendered over interior jungle!)
    if (is_glass) {
        let g_tex = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy);
        let n = normalize(in.world_normal);
        let l = normalize(cam.sun_dir.xyz);
        let v = vec3<f32>(0.0, 0.0, 1.0);
        let h = normalize(l + v);
        let shadow = sample_shadow(in.world_pos, n);
        let ndl = max(dot(n, l), 0.0);
        let tex_luma = dot(g_tex.rgb, vec3<f32>(0.299, 0.587, 0.114));
        let mullion_t = smoothstep(0.32, 0.66, tex_luma);
        let glass_albedo = mix(vec3<f32>(0.026, 0.028, 0.022), vec3<f32>(0.16, 0.158, 0.145), mullion_t);
        let spec = pow(max(dot(n, h), 0.0), 64.0) * cam.sun_color.rgb * 0.022 * shadow;
        let glass_lit = glass_albedo * (cam.sun_color.rgb * ndl * shadow * 0.24 + vec3<f32>(0.06, 0.065, 0.07)) + spec;
        let alpha = mix(0.46, 0.82, mullion_t);
        return vec4<f32>(mix(underwater, glass_lit, alpha), 1.0);
    }

    // Sample true seabed height from 4096x4096 global terrain heightmap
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

    // Waterfalls (kind == 7): crisp bright frothy whitewater cascades & aerated mist!
    if (water_kind == 7u) {
        let wf = textureSampleGrad(mat_base_tex, mat_sampler, uv, uv_dx, uv_dy);
        let foam_lin = clamp(max(wf.r, wf.g) * 1.15 + wf.b * 0.45, 0.0, 1.0);
        let foam_mask = pow(foam_lin, 0.40);
        let edge_u = smoothstep(0.0, 0.10, in.uv.x) * smoothstep(1.0, 0.90, in.uv.x);
        let edge_v = smoothstep(0.0, 0.08, in.uv.y) * smoothstep(1.0, 0.92, in.uv.y);
        let noise_mod = fbm2(in.world_pos.xy * 0.025);
        let alpha = clamp(smoothstep(0.18, 0.65, foam_mask) * edge_u * edge_v * (0.72 + 0.28 * noise_mod) * 0.96, 0.0, 0.96);
        let shadow = sample_shadow(in.world_pos, vec3<f32>(0.0, 0.0, 1.0));
        let whitewater = mix(vec3<f32>(0.38, 0.56, 0.58), vec3<f32>(1.18, 1.22, 1.26), smoothstep(0.25, 0.68, foam_mask)) * mix(0.26, 1.0, shadow);
        return vec4<f32>(mix(underwater, whitewater, alpha), 1.0);
    }

    // Beach foam splines (kind == 6): crisp organic breaking surf ribbon along shorelines
    if (water_kind == 6u) {
        let n_foam = fbm2(in.world_pos.xy * 0.0065) * 0.65 + value_noise(in.world_pos.xy * 0.028) * 0.35;
        let edge_fade = smoothstep(0.0, 0.32, in.uv.y) * smoothstep(1.0, 0.50, in.uv.y);
        let foam_a = clamp(edge_fade * smoothstep(0.36, 0.74, n_foam) * 0.48, 0.0, 0.58);
        let shadow = sample_shadow(in.world_pos, vec3<f32>(0.0, 0.0, 1.0));
        let foam_col = vec3<f32>(0.94, 0.97, 0.99) * mix(0.30, 1.0, shadow);
        return vec4<f32>(mix(underwater, foam_col, foam_a), 1.0);
    }

    // Mud wallows (kind == 5): glossy wet dark earth
    if (water_kind == 5u) {
        let wn = water_wave_normal(in.world_pos.xy, 0.012, 0.40);
        let shadow = sample_shadow(in.world_pos, wn);
        let mud_albedo = vec3<f32>(0.065, 0.048, 0.032);
        let lit = eval_pbr_topdown(mud_albedo, wn, 0.16, 0.0, 1.0, shadow, false, false, 0.0, in.world_pos.z);
        return vec4<f32>(lit, 1.0);
    }

    // ========================================================================
    // PHOTOREALISTIC AERIAL SATELLITE WATER OPTICS (Ocean, Rivers, Lakes, Swamps)
    // ========================================================================
    // Smooth 2-ring Gaussian ocean depth (120m + 280m, zero center delta) eliminates any
    // underwater proxy-trench hard edges while preserving razor-sharp 0..3.5m reef/beach shallows!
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

    // Default: Ocean (kind == 1): crystal-clear tropical reef shallows -> rich coastal marine teal -> deep pelagic sapphire-navy!
    var shallow_tint = vec3<f32>(0.014, 0.068, 0.066);
    var mid_color    = vec3<f32>(0.0045, 0.024, 0.048);
    var deep_color   = vec3<f32>(0.0018, 0.0108, 0.035);
    var extinction   = vec3<f32>(2.30, 1.25, 0.98);
    var foam_dist_m  = 1.15;
    var foam_str     = 0.52;
    var shadow_floor = 0.22;
    var glint_str    = 0.36;
    var refl_str     = 0.21;

    if (is_tidal_river) {
        // Tidal estuaries & West Rail / South Plains River: smooth emerald-shallows -> rich deep marine blue-teal
        shallow_tint = vec3<f32>(0.016, 0.055, 0.054);
        mid_color    = vec3<f32>(0.006, 0.028, 0.048);
        deep_color   = vec3<f32>(0.0032, 0.017, 0.040);
        extinction   = vec3<f32>(2.00, 1.08, 0.88);
        foam_dist_m  = 0.32;
        foam_str     = 0.22;
        shadow_floor = 0.18;
        glint_str    = 0.18;
        refl_str     = 0.18;
    } else if (water_kind == 2u) {
        // Inland Lakes & Reservoirs (Dam Lake, Highlands Lake, Northern Lake, Forest Ponds)
        shallow_tint = vec3<f32>(0.028, 0.056, 0.050);
        mid_color    = vec3<f32>(0.019, 0.043, 0.044);
        deep_color   = vec3<f32>(0.014, 0.033, 0.038);
        extinction   = vec3<f32>(2.00, 1.22, 1.05);
        foam_dist_m  = 0.22;
        foam_str     = 0.16;
        shadow_floor = 0.18;
        glint_str    = 0.14;
        refl_str     = 0.20;
    } else if (water_kind == 3u) {
        // Southern Swamp & East Figure-8 Lake (dark glassy tannin slate-blue water + organic duckweed)
        shallow_tint = vec3<f32>(0.022, 0.038, 0.035);
        mid_color    = vec3<f32>(0.014, 0.030, 0.036);
        deep_color   = vec3<f32>(0.010, 0.022, 0.030);
        extinction   = vec3<f32>(2.20, 1.50, 1.32);
        foam_dist_m  = 0.10;
        foam_str     = 0.08;
        shadow_floor = 0.16;
        glint_str    = 0.11;
        refl_str     = 0.18;
    } else if (water_kind == 4u) {
        // Elevated Inland Rivers (NE Dam River, Eastern Waterfall River, Center-East Horseshoe River)
        shallow_tint = vec3<f32>(0.026, 0.068, 0.058);
        mid_color    = vec3<f32>(0.015, 0.048, 0.044);
        deep_color   = vec3<f32>(0.010, 0.036, 0.038);
        extinction   = vec3<f32>(1.85, 1.04, 0.90);
        foam_dist_m  = 0.32;
        foam_str     = 0.26;
        shadow_floor = 0.18;
        glint_str    = 0.20;
        refl_str     = 0.18;
    }

    // Large-scale organic pelagic ocean currents & deep-water tonal richness (rich sapphire-navy -> marine teal!)
    if (water_kind == 1u) {
        let cur1 = fbm2(in.world_pos.xy * 0.0000042 + vec2<f32>(2.7, 8.1));
        let cur2 = fbm2(rot2(in.world_pos.xy * 0.000013, vec2<f32>(0.80, 0.60)) + vec2<f32>(19.3, 4.9));
        let current_t = cur1 * 0.62 + cur2 * 0.38;
        let abyss_col   = vec3<f32>(0.0013, 0.0078, 0.028);
        let pelagic_alt = vec3<f32>(0.0036, 0.0205, 0.047);
        deep_color = mix(abyss_col, pelagic_alt, current_t);
        mid_color *= mix(0.86, 1.14, cur2);
    }

    // Beer-Lambert seabed transmittance (crystal-clear 0..2.5m tropical shallows; deep 5m+ seabed & offshore sandbars absorbed cleanly!)
    let transmit = exp(-depth_m * extinction);
    let eff_mid_depth = select(depth_m, mix(depth_m, smooth_depth_m, smoothstep(1.2, 3.4, depth_m)), water_kind == 1u);
    let mid_t = 1.0 - exp(-eff_mid_depth * 0.30);
    let deep_t = 1.0 - exp(-max(0.0, smooth_depth_m - 2.8) * 0.095);
    let water_body = mix(mix(shallow_tint, mid_color, mid_t), deep_color, deep_t);
    var col = underwater * transmit + water_body * (vec3<f32>(1.0) - transmit);

    // Organic floating mossy-olive duckweed clusters on Swamp/Marsh standing water (kind == 3)
    if (water_kind == 3u) {
        let dw_n = fbm2(in.world_pos.xy * 0.0014 + vec2<f32>(4.2, 9.7)) * 0.65 + value_noise(in.world_pos.xy * 0.0065) * 0.35;
        let dw_mask = smoothstep(0.56, 0.74, dw_n) * (1.0 - transmit.g) * 0.52;
        let dw_col = vec3<f32>(0.068, 0.095, 0.034);
        col = mix(col, dw_col, dw_mask);
    }

    // Multi-scale organic wave normals (calmer glassy ripples in shallow coves/lagoons, sweeping swells in open ocean!)
    var wn = vec3<f32>(0.0, 0.0, 1.0);
    var crest = 0.0;
    if (water_kind == 1u) {
        let shelter = mix(0.30, 1.0, smoothstep(0.6, 5.5, depth_m));
        let ws = ocean_wave_sample(in.world_pos.xy, px_cm, 1.0, 0.31 * shelter);
        wn = ws.normal;
        crest = ws.crest * shelter;
    } else if (water_kind == 4u) {
        let ws = ocean_wave_sample(in.world_pos.xy, px_cm, 2.8, 0.21);
        wn = ws.normal;
        crest = ws.crest * 0.4;
    } else {
        // Calm lakes & swamps with gentle organic wind catspaws
        let ws = ocean_wave_sample(in.world_pos.xy, px_cm, 2.0, 0.14);
        wn = ws.normal;
        crest = 0.0;
    }

    let l = normalize(cam.sun_dir.xyz);
    let v = vec3<f32>(0.0, 0.0, 1.0);
    let h = normalize(l + v);
    let shadow = sample_shadow(in.world_pos, wn);

    // Subtle realistic wave-slope shading + delicate emerald-teal subsurface glow on windward ocean swells
    let ndl_w = clamp(dot(wn, l), 0.0, 1.0);
    let wave_shade = mix(0.84, 1.18, smoothstep(0.45, 0.90, ndl_w));
    col *= wave_shade;
    if (water_kind == 1u) {
        let sss_crest = smoothstep(0.74, 1.22, crest) * smoothstep(0.55, 0.90, ndl_w) * shadow;
        col += vec3<f32>(0.006, 0.028, 0.036) * sss_crest * 0.58;
    }

    // Physical Fresnel zenith-sky reflection + crisp dual-lobe sun specular glitter
    let ndv = max(dot(wn, v), 0.0);
    let ndh = max(dot(wn, h), 0.0);
    let fresnel = 0.020 + 0.32 * pow(1.0 - ndv, 4.0);
    let sky_refl = sample_sky_ibl(reflect(-v, wn), l, 0.07) * refl_str;
    let broad_spec = pow(ndh, 32.0) * cam.sun_color.rgb * (glint_str * 0.042) * shadow;
    let sharp_glint = pow(ndh, 170.0) * cam.sun_color.rgb * (glint_str * 0.72) * shadow;

    // Subtle shoreline, overhang, bridge, pier & canopy contact AO on coastal/inland water (zero cost in deep open ocean!)
    var water_ao = 1.0;
    if (water_kind != 1u || depth_m < 14.0) {
        water_ao = mix(0.62, 1.0, sample_world_gtao(in.world_pos, vec3<f32>(0.0, 0.0, 1.0), false));
    }

    col *= mix(shadow_floor, 1.0, shadow) * water_ao;
    col = mix(col, sky_refl * water_ao, fresnel) + broad_spec + sharp_glint;

    // Very subtle open-ocean whitecap flecks on only the highest windward swells (ocean only!)
    if (water_kind == 1u && depth_m > 3.5) {
        let wc_n = value_noise(in.world_pos.xy * 0.0075 + vec2<f32>(3.7, 9.1));
        let wc = smoothstep(1.12, 1.34, crest) * smoothstep(0.68, 0.90, wc_n) * 0.34;
        let wc_col = vec3<f32>(0.86, 0.92, 0.96) * mix(0.30, 1.0, shadow);
        col = mix(col, wc_col, wc);
    }

    // Organic lacy breaking shoreline surf & coastal whitewater along beaches, reefs & headlands!
    if (depth_m < foam_dist_m && depth_m > 0.01) {
        let f_n1 = fbm2(in.world_pos.xy * 0.0055 + vec2<f32>(1.7, 4.3));
        let f_n2 = value_noise(in.world_pos.xy * 0.024);
        let shore_t = 1.0 - depth_m / foam_dist_m;
        let wash = smoothstep(0.60, 0.95, shore_t + (f_n1 - 0.5) * 0.28) * (0.55 + 0.45 * f_n2);
        let wave_band = value_noise(in.world_pos.xy * 0.0038 + vec2<f32>(depth_m * 1.4, -depth_m * 0.9));
        let breaker = smoothstep(0.58, 0.88, wave_band) * smoothstep(0.10, 0.58, shore_t) * smoothstep(0.38, 0.78, f_n1) * 0.58;
        let foam = clamp((wash + breaker) * foam_str, 0.0, 0.86);
        let foam_lit = vec3<f32>(0.92, 0.96, 0.99) * mix(0.28, 1.0, shadow);
        col = mix(col, foam_lit, foam);
    }

    return vec4<f32>(col, 1.0);
}

// ============================================================================
// 4. SEAMLESS ACES FILMIC TONEMAPPING PASS (Fixed Global Exposure)
// ============================================================================
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_sampler: sampler;
@group(0) @binding(2) var<uniform> tone_params: vec4<f32>; // x=exposure, y=saturation

struct ToneOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_tonemap(@builtin(vertex_index) vi: u32) -> ToneOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = positions[vi];
    var out: ToneOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

// Stephen Hill fitted UE5 ACES Filmic RRT+ODT tone mapper:
//  - Zero dark-foliage blue crush (fixes -74% PBR Neutral subtractive toe loss!)
//  - Rich filmic shadow contrast & warm natural sunlit roll-off matching UE5 in-game Gateway!
fn rrt_and_odt_fit(v: vec3<f32>) -> vec3<f32> {
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

fn aces_fitted_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    // Column-major Rec.709 (sRGB) -> ACES AP1 (D65) input matrix
    let aces_in = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777)
    );
    // Column-major ACES AP1 -> Rec.709 (sRGB) output matrix
    let aces_out = mat3x3<f32>(
        vec3<f32>( 1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108,  1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605,  1.07602)
    );
    var c = aces_in * max(color_in, vec3<f32>(0.0));
    c = rrt_and_odt_fit(c);
    c = aces_out * c;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_tonemap(in: ToneOut) -> @location(0) vec4<f32> {
    var c = textureSample(hdr_tex, hdr_sampler, in.uv).rgb * tone_params.x;
    c = aces_fitted_tonemap(c);
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = clamp(mix(vec3<f32>(luma), c, tone_params.y), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(c), 1.0);
}
