// Native GPU Map Tile Renderer Shader (wgpu WGSL)
// Draws arbitrarily zoomed & panned map tiles with exact [0..total_width] clipping & smooth cross-fade!

struct TileUniforms {
    // xy = NDC bottom-left (min_x, min_y), zw = NDC size (width, height)
    // Wait: screen top-left (x0, y0) in NDC [-1..1] where +Y is UP!
    ndc_rect: vec4<f32>,  // x=ndc_x0, y=ndc_y_top, z=ndc_w, w=ndc_h (positive downward -> ndc_y = y_top - v*h)
    uv_rect: vec4<f32>,   // x=u0, y=v0, z=u1, w=v1 (exact sub-rect for edge tiles clipped to map bounds!)
    params: vec4<f32>,    // x=alpha (smooth cross-fade 0..1), y=unused, z=unused, w=unused
};

@group(0) @binding(0) var<uniform> u: TileUniforms;
@group(1) @binding(0) var tile_tex: texture_2d<f32>;
@group(1) @binding(1) var tile_sampler: sampler;

struct VertOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_tile(@builtin(vertex_index) vi: u32) -> VertOut {
    // Two triangles covering [0..1] x [0..1]
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vi];
    let ndc_x = u.ndc_rect.x + c.x * u.ndc_rect.z;
    let ndc_y = u.ndc_rect.y - c.y * u.ndc_rect.w;

    var out: VertOut;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = vec2<f32>(
        mix(u.uv_rect.x, u.uv_rect.z, c.x),
        mix(u.uv_rect.y, u.uv_rect.w, c.y)
    );
    return out;
}

@fragment
fn fs_tile(in: VertOut) -> @location(0) vec4<f32> {
    let col = textureSample(tile_tex, tile_sampler, in.uv);
    return vec4<f32>(col.rgb, col.a * u.params.x);
}
