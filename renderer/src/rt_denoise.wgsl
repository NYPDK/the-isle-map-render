// Seamless 4-Pass Contact-Hardening Edge-Stopping À-Trous Spatial Denoiser
// (step = 1, 2, 4, 8 => max 30px reach < 32px guard band -> mathematically 0.00 tile seam!)
// Features:
//   - Blocker-distance penumbra gating (`in_shad.z = penumbra_px`): rock contact edges stay razor sharp
//     while tall tree / Dome / cliff penumbras (4..16px) denoise smoothly across all 4 passes!
//   - Neighborhood edge & penumbra propagation: NEVER skips unoccluded/occluded firefly pixels inside penumbras!
//   - Plane-projected depth edge-stopping: smooth 30-50° hillsides denoise cleanly without false depth stops!
//   - Foliage-aware guide weights: grass blades blend smoothly with terrain beneath them; canopy cards denoise
//     within the same crown without bleeding onto ground!

struct DenoiseUniforms {
    params: vec4<f32>, // x=step_size, y=unused, z=px_cm, w=filter_shadow_flag (1.0 on all 4 passes)
    dims: vec4<i32>,   // x=buf_w, y=buf_h, z=pass_idx (0..3), w=0
};

@group(0) @binding(0) var<uniform> dn: DenoiseUniforms;
@group(0) @binding(1) var in_gi: texture_2d<f32>;
@group(0) @binding(2) var in_shad: texture_2d<f32>;
@group(0) @binding(3) var guide_tex: texture_2d<f32>; // (geo_n.x, geo_n.y, world_z_cm, flags)
@group(0) @binding(4) var out_gi: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var out_shad: texture_storage_2d<rgba16float, write>;

fn reconstruct_n(xy: vec2<f32>) -> vec3<f32> {
    let nz = sqrt(max(0.0, 1.0 - dot(xy, xy)));
    return vec3<f32>(xy.x, xy.y, nz);
}

fn gi_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn cs_denoise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bw = dn.dims.x;
    let bh = dn.dims.y;
    let pass_idx = dn.dims.z;
    let px = i32(gid.x);
    let py = i32(gid.y);
    if (px >= bw || py >= bh) {
        return;
    }
    let coord = vec2<i32>(px, py);

    let center_gi = textureLoad(in_gi, coord, 0);
    let center_shad = textureLoad(in_shad, coord, 0);
    let g0 = textureLoad(guide_tex, coord, 0);
    let flags0 = u32(g0.w + 0.001);
    if ((flags0 & 8u) == 0u) {
        textureStore(out_gi, coord, center_gi);
        textureStore(out_shad, coord, center_shad);
        return;
    }

    let n0 = reconstruct_n(g0.xy);
    let z0 = g0.z;
    let is_fol0 = (flags0 & 1u) != 0u;
    let is_grass0 = (flags0 & 2u) != 0u;
    let is_canopy0 = is_fol0 && !is_grass0;

    let step_i = i32(dn.params.x + 0.5);
    let px_cm = dn.params.z;
    let do_shad_pass = dn.params.w > 0.5;

    var k_w = array<f32, 3>(0.375, 0.25, 0.0625);
    let center_w = 0.375 * 0.375;

    let z_sigma_gi_base = select(max(24.0, px_cm * 2.2), max(130.0, px_cm * 8.0), is_canopy0);
    let z_sigma_gi = z_sigma_gi_base * (1.0 + 0.25 * f32(step_i));
    let z_sigma_sh_base = select(max(16.0, px_cm * 1.6), max(90.0, px_cm * 6.0), is_canopy0);
    let z_sigma_sh = z_sigma_sh_base * (1.0 + 0.14 * f32(step_i));
    let center_luma = gi_luma(center_gi.rgb);
    let luma_sigma = max(0.38 + 0.55 * center_luma, 0.28);
    let inv_n0z = 1.0 / max(n0.z, 0.30);

    var gi_sum = center_gi * center_w;
    var gi_wsum = center_w;

    var sh_fg_sum = center_shad.x * center_w;
    var sh_bg_sum = center_shad.y * center_w;
    var sh_pen_sum = center_shad.z * center_w;
    var sh_wsum = center_w;

    var min_vis = center_shad.x;
    var max_vis = center_shad.x;
    var max_pen = center_shad.z;

    for (var dy: i32 = -2; dy <= 2; dy++) {
        let wy = k_w[abs(dy)];
        let sy = clamp(py + dy * step_i, 0, bh - 1);
        let off_y = f32(dy * step_i) * px_cm;
        for (var dx: i32 = -2; dx <= 2; dx++) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let wx = k_w[abs(dx)];
            let sx = clamp(px + dx * step_i, 0, bw - 1);
            let sc = vec2<i32>(sx, sy);

            let g1 = textureLoad(guide_tex, sc, 0);
            let flags1 = u32(g1.w + 0.001);
            if ((flags1 & 8u) == 0u) {
                continue;
            }

            let n1 = reconstruct_n(g1.xy);
            let z1 = g1.z;
            let is_fol1 = (flags1 & 1u) != 0u;
            let is_grass1 = (flags1 & 2u) != 0u;
            let is_canopy1 = is_fol1 && !is_grass1;

            // Surface-class stopping: keep trees strictly separate from ground, but let grass blades share
            // smooth ground shadows & sky GI with the terrain directly beneath them!
            var w_cls = 1.0;
            if (is_canopy0 != is_canopy1) {
                w_cls = 0.04;
            } else if (is_grass0 != is_grass1) {
                w_cls = 0.78;
            }

            // Foliage-aware normal edge stopping:
            //   - Solid terrain/rocks/buildings: tight pow(dot, 16) preserves crisp rock/wall corners
            //   - Canopy leaf cards & vertical grass blades: relaxed normal weight so foliage actually denoises!
            let ndot = max(dot(n0, n1), 0.0);
            var w_norm: f32;
            if (is_canopy0 && is_canopy1) {
                w_norm = 0.38 + 0.62 * ndot;
            } else if (is_grass0 || is_grass1) {
                w_norm = 0.50 + 0.50 * ndot;
            } else {
                w_norm = pow(ndot, 16.0);
            }

            // Plane-projected depth residual: smooth sloped hillsides have dz ~ 0 while cliff/rock steps stay sharp!
            let off_x = f32(dx * step_i) * px_cm;
            let dz_raw = z1 - z0;
            let dz_plane = -(n0.x * off_x + n0.y * off_y) * inv_n0z;
            let dz = select(
                min(abs(dz_raw), abs(dz_raw - dz_plane)),
                abs(dz_raw),
                is_canopy0 || is_canopy1 || is_grass0 || is_grass1,
            );

            let w_kern = wx * wy;
            let w_z_gi = exp(-dz / z_sigma_gi);
            var w_gi = w_kern * w_norm * w_z_gi * w_cls;
            if (w_gi > 1e-5) {
                let tap_gi = textureLoad(in_gi, sc, 0);
                // Preserve crisp micro-crevice AO on wide passes while smoothing broad sky/bounce GI cleanly
                if (pass_idx >= 2) {
                    let dl = abs(gi_luma(tap_gi.rgb) - center_luma);
                    w_gi *= exp(-dl / luma_sigma);
                }
                gi_sum += tap_gi * w_gi;
                gi_wsum += w_gi;
            }

            if (do_shad_pass) {
                let w_z_sh = exp(-dz / z_sigma_sh);
                let w_edge = w_norm * w_z_sh * w_cls;
                let w_sh = w_kern * w_edge;
                if (w_sh > 1e-5) {
                    let tap_sh = textureLoad(in_shad, sc, 0);
                    sh_fg_sum += tap_sh.x * w_sh;
                    sh_bg_sum += tap_sh.y * w_sh;
                    sh_pen_sum += tap_sh.z * w_sh;
                    sh_wsum += w_sh;
                    if (w_edge > 0.22) {
                        min_vis = min(min_vis, tap_sh.x);
                        max_vis = max(max_vis, tap_sh.x);
                        max_pen = max(max_pen, tap_sh.z);
                    }
                }
            }
        }
    }

    textureStore(out_gi, coord, gi_sum / max(gi_wsum, 1e-5));

    if (do_shad_pass) {
        let inv_sw = 1.0 / max(sh_wsum, 1e-5);
        let filt_fg = sh_fg_sum * inv_sw;
        let filt_bg = sh_bg_sum * inv_sw;
        let filt_pen = sh_pen_sum * inv_sw;

        let local_pen = max(center_shad.z, max_pen * 0.92);
        let has_edge = (max_vis - min_vis) > 0.002;

        // Contact-hardening per-pass blend gated strictly by physical blocker-distance penumbra width!
        var pass_strength = 0.0;
        if (has_edge || local_pen > 0.12) {
            if (pass_idx == 0) {
                // Step=1 (+-2px): smooths all 1-px Monte Carlo speckle & diagonal staircasing everywhere!
                pass_strength = mix(0.68, 1.0, smoothstep(0.25, 1.15, local_pen));
            } else if (pass_idx == 1) {
                // Step=2 (+-4px): kicks in for bushes/medium trees (penumbra > 1.2px); keeps rock contact razor-sharp!
                pass_strength = smoothstep(1.2, 3.0, local_pen);
            } else if (pass_idx == 2) {
                // Step=4 (+-8px): smooths tall jungle canopy & cliff penumbras (penumbra > 3.4px)!
                pass_strength = smoothstep(3.4, 6.8, local_pen);
            } else {
                // Step=8 (+-16px): silky wide penumbras on 35-60m Dome / redwoods / mountain rims!
                pass_strength = smoothstep(7.5, 12.5, local_pen);
            }
        }

        let out_fg = mix(center_shad.x, filt_fg, pass_strength);
        let out_bg = mix(center_shad.y, filt_bg, pass_strength);
        let out_pen = select(0.0, max(filt_pen, local_pen * 0.88), has_edge || center_shad.z > 0.05);
        textureStore(out_shad, coord, vec4<f32>(out_fg, out_bg, out_pen, center_shad.w));
    } else {
        textureStore(out_shad, coord, center_shad);
    }
}
