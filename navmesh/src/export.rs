use crate::format::{NavArea, NavMesh, NavPoly};
use anyhow::{Context, Result, bail};
use serde_json::json;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExportCoordSpace {
    /// Standard 3D / WebGL / glTF right-handed Y-up meters:
    /// (x_m = ue_x * 0.01, y_m = ue_z * 0.01, z_m = ue_y * 0.01)
    GltfYUpMeters,
    /// Unreal Engine Z-up meters: (x_m = ue_x * 0.01, y_m = ue_y * 0.01, z_m = ue_z * 0.01)
    UeZUpMeters,
    /// Raw Unreal Engine Z-up centimeters: (ue_x, ue_y, ue_z)
    UeZUpCm,
}

#[derive(Clone, Debug)]
pub struct ExportOptions {
    pub include_ocean: bool,
    pub bounds_xy_cm: Option<[f32; 4]>, // [min_x, min_y, max_x, max_y]
    pub coords: ExportCoordSpace,
    pub include_portals: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            include_ocean: true,
            bounds_xy_cm: None,
            coords: ExportCoordSpace::GltfYUpMeters,
            include_portals: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportSummary {
    pub poly_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub portal_count: usize,
    pub bytes_written: u64,
}

#[inline]
fn poly_passes_filter(p: &NavPoly, opts: &ExportOptions) -> bool {
    if p.area == 0 {
        return false;
    }
    if !opts.include_ocean && p.area == NavArea::Ocean as u8 {
        return false;
    }
    if let Some([bx0, by0, bx1, by1]) = opts.bounds_xy_cm {
        if p.max_x < bx0 || p.min_x > bx1 || p.max_y < by0 || p.min_y > by1 {
            return false;
        }
    }
    true
}

#[inline]
fn convert_pos(p_ue_cm: [f32; 3], coords: ExportCoordSpace) -> [f32; 3] {
    match coords {
        // UE (+X East, +Y South, +Z Up) -> glTF right-handed (+X East, +Y Up, +Z South) in meters.
        // Check handedness: (+X) x (+Y_up) = (+Z_south)! Right-handed!
        ExportCoordSpace::GltfYUpMeters => [p_ue_cm[0] * 0.01, p_ue_cm[2] * 0.01, p_ue_cm[1] * 0.01],
        ExportCoordSpace::UeZUpMeters => [p_ue_cm[0] * 0.01, p_ue_cm[1] * 0.01, p_ue_cm[2] * 0.01],
        ExportCoordSpace::UeZUpCm => p_ue_cm,
    }
}

#[inline]
fn poly_corners_ue(p: &NavPoly) -> [[f32; 3]; 4] {
    [
        [p.min_x, p.min_y, p.z_corners[0]],
        [p.max_x, p.min_y, p.z_corners[1]],
        [p.max_x, p.max_y, p.z_corners[2]],
        [p.min_x, p.max_y, p.z_corners[3]],
    ]
}

fn area_name(area: u8) -> &'static str {
    match area {
        1 => "Land",
        2 => "WaterShallow",
        3 => "WaterDeep",
        4 => "Ocean",
        _ => "Unwalkable",
    }
}

fn area_rgba_linear(area: u8) -> [f32; 4] {
    match area {
        1 => [0.06, 0.72, 0.16, 1.0],
        2 => [0.05, 0.80, 0.84, 1.0],
        3 => [0.04, 0.34, 0.96, 1.0],
        4 => [0.02, 0.16, 0.66, 0.85],
        _ => [0.5, 0.5, 0.5, 1.0],
    }
}

fn area_rgb_srgb(area: u8) -> [f32; 3] {
    match area {
        1 => [0.267, 0.863, 0.424],
        2 => [0.243, 0.910, 0.933],
        3 => [0.212, 0.596, 1.000],
        4 => [0.141, 0.400, 0.824],
        _ => [0.5, 0.5, 0.5],
    }
}

/// Quantized vertex deduplication key (1 cm precision) so shared quad corners collapse cleanly.
#[inline]
fn quant_key(p_ue_cm: [f32; 3]) -> (i32, i32, i32) {
    (
        p_ue_cm[0].round() as i32,
        p_ue_cm[1].round() as i32,
        p_ue_cm[2].round() as i32,
    )
}

/// Exports the NavMesh as a self-contained glTF 2.0 binary (`.glb`) readable by Blender,
/// Three.js / WebGL, React Three Fiber, Unity, Unreal Engine, Godot, and Windows 3D Viewer.
/// Uses standard glTF right-handed Y-up meters unless `opts.coords` overrides it.
pub fn export_glb(nav: &NavMesh, path: &Path, opts: &ExportOptions) -> Result<ExportSummary> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    struct AreaMesh {
        area: u8,
        positions: Vec<[f32; 3]>,
        indices: Vec<u32>,
        min_p: [f32; 3],
        max_p: [f32; 3],
        poly_count: usize,
    }

    let mut groups: Vec<AreaMesh> = Vec::new();
    let mut total_polys = 0usize;
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;

    let flip_winding = opts.coords == ExportCoordSpace::GltfYUpMeters;

    for area_id in [1u8, 2, 3, 4] {
        if !opts.include_ocean && area_id == NavArea::Ocean as u8 {
            continue;
        }
        let mut vert_map: HashMap<(i32, i32, i32), u32> = HashMap::new();
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        let mut pcount = 0usize;

        for p in &nav.polys {
            if p.area != area_id || !poly_passes_filter(p, opts) {
                continue;
            }
            pcount += 1;
            let corners = poly_corners_ue(p);
            let mut ci = [0u32; 4];
            for (k, &c_ue) in corners.iter().enumerate() {
                let qk = quant_key(c_ue);
                let idx = *vert_map.entry(qk).or_insert_with(|| {
                    let cp = convert_pos(c_ue, opts.coords);
                    for a in 0..3 {
                        if cp[a] < min_p[a] { min_p[a] = cp[a]; }
                        if cp[a] > max_p[a] { max_p[a] = cp[a]; }
                    }
                    let id = positions.len() as u32;
                    positions.push(cp);
                    id
                });
                ci[k] = idx;
            }
            // Counter-clockwise upward-facing winding
            if flip_winding {
                // In right-handed Y-up (+X East, +Y Up, +Z South):
                // c0=(min_x, z, min_y), c1=(max_x, z, min_y), c2=(max_x, z, max_y), c3=(min_x, z, max_y)
                // (c3 - c0) x (c1 - c0) = (0,0,+dy) x (+dx,0,0) = (0, +dx*dy, 0) = +Y Up!
                indices.extend_from_slice(&[ci[0], ci[3], ci[2], ci[0], ci[2], ci[1]]);
            } else {
                // In Z-up (+X East, +Y South, +Z Up):
                // (c1 - c0) x (c3 - c0) = (+dx,0,0) x (0,+dy,0) = (0, 0, +dx*dy) = +Z Up!
                indices.extend_from_slice(&[ci[0], ci[1], ci[2], ci[0], ci[2], ci[3]]);
            }
        }

        if pcount > 0 {
            total_polys += pcount;
            total_verts += positions.len();
            total_tris += indices.len() / 3;
            groups.push(AreaMesh {
                area: area_id,
                positions,
                indices,
                min_p,
                max_p,
                poly_count: pcount,
            });
        }
    }

    if groups.is_empty() {
        bail!("No navmesh polygons matched the export filter");
    }

    // Pack binary buffer (4-byte aligned segments) + build glTF 2.0 JSON tables
    let mut bin: Vec<u8> = Vec::with_capacity(total_verts * 12 + total_tris * 12);
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut materials = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();

    for (gi, g) in groups.iter().enumerate() {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let pos_off = bin.len();
        let pos_bytes = bytemuck::cast_slice::<[f32; 3], u8>(&g.positions);
        bin.extend_from_slice(pos_bytes);
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": pos_off,
            "byteLength": pos_bytes.len(),
            "target": 34962
        }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": g.positions.len(),
            "type": "VEC3",
            "min": [g.min_p[0], g.min_p[1], g.min_p[2]],
            "max": [g.max_p[0], g.max_p[1], g.max_p[2]]
        }));

        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let idx_off = bin.len();
        let idx_bytes = bytemuck::cast_slice::<u32, u8>(&g.indices);
        bin.extend_from_slice(idx_bytes);
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": idx_off,
            "byteLength": idx_bytes.len(),
            "target": 34963
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": g.indices.len(),
            "type": "SCALAR"
        }));

        let rgba = area_rgba_linear(g.area);
        let name = area_name(g.area);
        let alpha_mode = if rgba[3] < 0.99 { "BLEND" } else { "OPAQUE" };
        materials.push(json!({
            "name": name,
            "doubleSided": true,
            "alphaMode": alpha_mode,
            "pbrMetallicRoughness": {
                "baseColorFactor": rgba,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85
            }
        }));
        meshes.push(json!({
            "name": format!("NavMesh_{name}"),
            "primitives": [{
                "attributes": { "POSITION": pos_acc },
                "indices": idx_acc,
                "material": gi,
                "mode": 4
            }],
            "extras": {
                "areaId": g.area,
                "areaName": name,
                "polyCount": g.poly_count
            }
        }));
        nodes.push(json!({
            "name": format!("NavMesh_{name}"),
            "mesh": gi
        }));
    }

    // Pad BIN chunk to 4-byte boundary per glTF 2.0 specification
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let coord_label = match opts.coords {
        ExportCoordSpace::GltfYUpMeters => "gltf_right_handed_y_up_meters",
        ExportCoordSpace::UeZUpMeters => "ue5_z_up_meters",
        ExportCoordSpace::UeZUpCm => "ue5_z_up_cm",
    };

    let node_indices: Vec<usize> = (0..nodes.len()).collect();
    let gltf_json = json!({
        "asset": {
            "version": "2.0",
            "generator": "isle-navmesh",
            "extras": {
                "coordSpace": coord_label,
                "maxSlopeDeg": nav.header.max_slope_deg,
                "agentRadiusCm": nav.header.agent_radius_cm,
                "agentHeightCm": nav.header.agent_height_cm,
                "maxStepHeightCm": nav.header.max_step_height_cm,
                "oceanHeightCm": nav.header.ocean_height,
                "originCm": [nav.header.origin_x, nav.header.origin_y],
                "worldSizeCm": [nav.header.world_size_x, nav.header.world_size_y]
            }
        },
        "scene": 0,
        "scenes": [{ "name": "GatewayNavMesh", "nodes": node_indices }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }]
    });

    let mut json_bytes = serde_json::to_vec(&gltf_json)?;
    // Pad JSON chunk with ASCII spaces (0x20) to 4-byte boundary per glTF 2.0 spec
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(0x20);
    }

    let total_len: u32 = (12 + 8 + json_bytes.len() + 8 + bin.len())
        .try_into()
        .context("GLB output exceeds 4 GB glTF 2.0 binary container limit; try --no-ocean or --bounds")?;

    let f = File::create(path).with_context(|| format!("Creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    // GLB header: magic "glTF", version 2, total byte length
    w.write_all(&0x46546C67u32.to_le_bytes())?;
    w.write_all(&2u32.to_le_bytes())?;
    w.write_all(&total_len.to_le_bytes())?;
    // Chunk 0: JSON
    w.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    w.write_all(&0x4E4F534Au32.to_le_bytes())?;
    w.write_all(&json_bytes)?;
    // Chunk 1: BIN
    w.write_all(&(bin.len() as u32).to_le_bytes())?;
    w.write_all(&0x004E4942u32.to_le_bytes())?;
    w.write_all(&bin)?;
    w.flush()?;

    Ok(ExportSummary {
        poly_count: total_polys,
        vertex_count: total_verts,
        triangle_count: total_tris,
        portal_count: 0,
        bytes_written: total_len as u64,
    })
}

/// Exports the NavMesh as Wavefront OBJ + sibling `.mtl` material file with deduplicated vertices,
/// grouped by `NavArea` (`Land`, `WaterShallow`, `WaterDeep`, `Ocean`).
pub fn export_obj_with_options(
    nav: &NavMesh,
    path: &Path,
    opts: &ExportOptions,
) -> Result<ExportSummary> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mtl_path = path.with_extension("mtl");
    let mtl_name = mtl_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("navmesh.mtl");
    {
        let mut mw = BufWriter::new(File::create(&mtl_path)?);
        writeln!(mw, "# The Isle Gateway NavMesh Materials")?;
        for area_id in [1u8, 2, 3, 4] {
            let name = area_name(area_id);
            let rgb = area_rgb_srgb(area_id);
            let d = if area_id == 4 { 0.85 } else { 1.0 };
            writeln!(mw, "newmtl {name}")?;
            writeln!(mw, "Kd {:.4} {:.4} {:.4}", rgb[0], rgb[1], rgb[2])?;
            writeln!(mw, "Ka 0.05 0.05 0.05")?;
            writeln!(mw, "d {d:.2}")?;
            writeln!(mw)?;
        }
        mw.flush()?;
    }

    let f = File::create(path).with_context(|| format!("Creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    writeln!(w, "# The Isle Gateway NavMesh (worst-dino, no climbing)")?;
    writeln!(
        w,
        "# slope<={:.2} deg, radius={:.0} cm, height={:.0} cm, step<={:.0} cm",
        nav.header.max_slope_deg,
        nav.header.agent_radius_cm,
        nav.header.agent_height_cm,
        nav.header.max_step_height_cm
    )?;
    writeln!(w, "mtllib {mtl_name}")?;

    let mut vert_map: HashMap<(i32, i32, i32), u64> = HashMap::new();
    let mut next_v: u64 = 1;
    let mut area_faces: [Vec<[u64; 4]>; 5] = Default::default();
    let mut total_polys = 0usize;

    for p in &nav.polys {
        if !poly_passes_filter(p, opts) {
            continue;
        }
        let a = (p.area as usize).min(4);
        total_polys += 1;
        let corners = poly_corners_ue(p);
        let mut q = [0u64; 4];
        for (k, &c_ue) in corners.iter().enumerate() {
            let qk = quant_key(c_ue);
            let vid = match vert_map.get(&qk) {
                Some(&id) => id,
                None => {
                    let cp = convert_pos(c_ue, opts.coords);
                    writeln!(w, "v {:.3} {:.3} {:.3}", cp[0], cp[1], cp[2])?;
                    let id = next_v;
                    next_v += 1;
                    vert_map.insert(qk, id);
                    id
                }
            };
            q[k] = vid;
        }
        area_faces[a].push(q);
    }

    let flip_winding = opts.coords == ExportCoordSpace::GltfYUpMeters;
    for area_id in [1u8, 2, 3, 4] {
        let faces = &area_faces[area_id as usize];
        if faces.is_empty() {
            continue;
        }
        let name = area_name(area_id);
        writeln!(w, "g {name}")?;
        writeln!(w, "usemtl {name}")?;
        for &[v0, v1, v2, v3] in faces {
            if flip_winding {
                writeln!(w, "f {v0} {v3} {v2} {v1}")?;
            } else {
                writeln!(w, "f {v0} {v1} {v2} {v3}")?;
            }
        }
    }
    w.flush()?;

    let bytes_written = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(ExportSummary {
        poly_count: total_polys,
        vertex_count: (next_v - 1) as usize,
        triangle_count: total_polys * 2,
        portal_count: 0,
        bytes_written,
    })
}

/// Exports the NavMesh as RFC 7946 GeoJSON FeatureCollection with 3D polygon rings (`[x, y, z]`)
/// and per-polygon metadata (`poly_id`, `area`, `area_name`, `z_min`, `z_max`, `neighbors`).
/// Note: Uses planar map coordinates in meters (or cm if `UeZUpCm`) rather than WGS84 lat/lon.
pub fn export_geojson(nav: &NavMesh, path: &Path, opts: &ExportOptions) -> Result<ExportSummary> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let scale = match opts.coords {
        ExportCoordSpace::UeZUpCm => 1.0f32,
        ExportCoordSpace::UeZUpMeters | ExportCoordSpace::GltfYUpMeters => 0.01f32,
    };
    let units = if scale == 1.0 { "cm" } else { "m" };

    // Build filtered index mapping so neighbor IDs stay valid inside cropped exports
    let mut keep_map: HashMap<u32, u32> = HashMap::new();
    let mut kept_ids: Vec<u32> = Vec::new();
    for (pi, p) in nav.polys.iter().enumerate() {
        if poly_passes_filter(p, opts) {
            keep_map.insert(pi as u32, kept_ids.len() as u32);
            kept_ids.push(pi as u32);
        }
    }

    let f = File::create(path).with_context(|| format!("Creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    writeln!(w, "{{")?;
    writeln!(w, "  \"type\": \"FeatureCollection\",")?;
    writeln!(
        w,
        "  \"metadata\": {{\"units\": \"{units}\", \"coord_order\": \"[x_east, y_south, z_up]\", \"max_slope_deg\": {:.4}, \"agent_radius_cm\": {:.1}, \"agent_height_cm\": {:.1}, \"max_step_height_cm\": {:.1}, \"ocean_height_cm\": {:.1}, \"poly_count\": {}}},",
        nav.header.max_slope_deg,
        nav.header.agent_radius_cm,
        nav.header.agent_height_cm,
        nav.header.max_step_height_cm,
        nav.header.ocean_height,
        kept_ids.len()
    )?;
    writeln!(w, "  \"features\": [")?;

    let mut total_portals = 0usize;
    for (out_i, &orig_pi) in kept_ids.iter().enumerate() {
        let p = &nav.polys[orig_pi as usize];
        let x0 = p.min_x * scale;
        let y0 = p.min_y * scale;
        let x1 = p.max_x * scale;
        let y1 = p.max_y * scale;
        let z0 = p.z_corners[0] * scale;
        let z1 = p.z_corners[1] * scale;
        let z2 = p.z_corners[2] * scale;
        let z3 = p.z_corners[3] * scale;

        let mut neighbors = Vec::new();
        if opts.include_portals {
            for prt in nav.poly_portals(orig_pi) {
                if let Some(&mapped) = keep_map.get(&prt.target_poly) {
                    neighbors.push(mapped);
                    total_portals += 1;
                }
            }
        }

        let comma = if out_i + 1 < kept_ids.len() { "," } else { "" };
        writeln!(
            w,
            "    {{\"type\":\"Feature\",\"id\":{out_i},\"properties\":{{\"orig_poly_id\":{orig_pi},\"area\":{},\"area_name\":\"{}\",\"z_min\":{:.3},\"z_max\":{:.3},\"neighbors\":{:?}}},\"geometry\":{{\"type\":\"Polygon\",\"coordinates\":[[[{x0:.3},{y0:.3},{z0:.3}],[{x1:.3},{y0:.3},{z1:.3}],[{x1:.3},{y1:.3},{z2:.3}],[{x0:.3},{y1:.3},{z3:.3}],[{x0:.3},{y0:.3},{z0:.3}]]]}}}}{comma}",
            p.area,
            area_name(p.area),
            p.z_min * scale,
            p.z_max * scale,
            neighbors
        )?;
    }

    writeln!(w, "  ]")?;
    writeln!(w, "}}")?;
    w.flush()?;

    let bytes_written = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(ExportSummary {
        poly_count: kept_ids.len(),
        vertex_count: kept_ids.len() * 4,
        triangle_count: kept_ids.len() * 2,
        portal_count: total_portals,
        bytes_written,
    })
}

/// Exports the full polygon + portal navigation graph as portable open JSON so any language
/// or web/bot tool can inspect or route over it without parsing binary structs.
pub fn export_graph_json(nav: &NavMesh, path: &Path, opts: &ExportOptions) -> Result<ExportSummary> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let scale = match opts.coords {
        ExportCoordSpace::UeZUpCm => 1.0f32,
        ExportCoordSpace::UeZUpMeters | ExportCoordSpace::GltfYUpMeters => 0.01f32,
    };
    let units = if scale == 1.0 { "cm" } else { "m" };

    let mut keep_map: HashMap<u32, u32> = HashMap::new();
    let mut kept_ids: Vec<u32> = Vec::new();
    for (pi, p) in nav.polys.iter().enumerate() {
        if poly_passes_filter(p, opts) {
            keep_map.insert(pi as u32, kept_ids.len() as u32);
            kept_ids.push(pi as u32);
        }
    }

    let f = File::create(path).with_context(|| format!("Creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    writeln!(w, "{{")?;
    writeln!(w, "  \"format\": \"isle-navmesh-graph-v1\",")?;
    writeln!(w, "  \"units\": \"{units}\",")?;
    writeln!(w, "  \"coord_system\": \"ue5_z_up_x_east_y_south\",")?;
    writeln!(
        w,
        "  \"header\": {{\"origin\": [{:.3}, {:.3}], \"world_size\": [{:.3}, {:.3}], \"ocean_height\": {:.3}, \"max_slope_deg\": {:.4}, \"agent_radius_cm\": {:.1}, \"agent_height_cm\": {:.1}, \"max_step_height_cm\": {:.1}, \"poly_count\": {}}},",
        nav.header.origin_x * scale,
        nav.header.origin_y * scale,
        nav.header.world_size_x * scale,
        nav.header.world_size_y * scale,
        nav.header.ocean_height * scale,
        nav.header.max_slope_deg,
        nav.header.agent_radius_cm,
        nav.header.agent_height_cm,
        nav.header.max_step_height_cm,
        kept_ids.len()
    )?;
    writeln!(w, "  \"areas\": {{\"1\": \"Land\", \"2\": \"WaterShallow\", \"3\": \"WaterDeep\", \"4\": \"Ocean\"}},")?;
    writeln!(w, "  \"polys\": [")?;

    let mut total_portals = 0usize;
    for (out_i, &orig_pi) in kept_ids.iter().enumerate() {
        let p = &nav.polys[orig_pi as usize];
        let x0 = p.min_x * scale;
        let y0 = p.min_y * scale;
        let x1 = p.max_x * scale;
        let y1 = p.max_y * scale;
        let z0 = p.z_corners[0] * scale;
        let z1 = p.z_corners[1] * scale;
        let z2 = p.z_corners[2] * scale;
        let z3 = p.z_corners[3] * scale;

        write!(
            w,
            "    {{\"id\":{out_i},\"area\":{},\"bounds\":[{x0:.3},{y0:.3},{x1:.3},{y1:.3}],\"z\":[{z0:.3},{z1:.3},{z2:.3},{z3:.3}],\"portals\":[",
            p.area
        )?;
        let mut first_p = true;
        if opts.include_portals {
            for prt in nav.poly_portals(orig_pi) {
                if let Some(&mapped) = keep_map.get(&prt.target_poly) {
                    if !first_p {
                        write!(w, ",")?;
                    }
                    first_p = false;
                    total_portals += 1;
                    write!(
                        w,
                        "{{\"to\":{mapped},\"a\":[{:.3},{:.3},{:.3}],\"b\":[{:.3},{:.3},{:.3}]}}",
                        prt.ax * scale,
                        prt.ay * scale,
                        prt.az * scale,
                        prt.bx * scale,
                        prt.by * scale,
                        prt.bz * scale
                    )?;
                }
            }
        }
        let comma = if out_i + 1 < kept_ids.len() { "," } else { "" };
        writeln!(w, "]}}{comma}")?;
    }

    writeln!(w, "  ]")?;
    writeln!(w, "}}")?;
    w.flush()?;

    let bytes_written = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(ExportSummary {
        poly_count: kept_ids.len(),
        vertex_count: kept_ids.len() * 4,
        triangle_count: kept_ids.len() * 2,
        portal_count: total_portals,
        bytes_written,
    })
}
