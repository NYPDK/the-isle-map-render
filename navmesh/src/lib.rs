pub mod builder;
pub mod collision_scene;
pub mod export;
pub mod format;
pub mod pathfinder;

pub use builder::build_navmesh;
pub use collision_scene::CollisionScene;
pub use export::{
    ExportCoordSpace, ExportOptions, ExportSummary, export_geojson, export_glb, export_graph_json,
    export_obj_with_options,
};
pub use format::{
    INVALID_POLY, NAVMESH_MAGIC, NAVMESH_VERSION, NavArea, NavMesh, NavMeshConfig, NavMeshHeader,
    NavMeshStats, NavPoly, NavPortal, NavTileIndex, WaterMode,
};
pub use pathfinder::{PathfinderScratch, RoutePoint, RouteResult};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::build_synthetic_navmesh;

    fn add_quad(
        tris: &mut Vec<([f32; 3], [f32; 3], [f32; 3], u8, f32)>,
        p00: [f32; 3],
        p10: [f32; 3],
        p11: [f32; 3],
        p01: [f32; 3],
    ) {
        // Right-handed +Z up winding: (p10-p00) x (p01-p00) points +Z
        tris.push((p00, p10, p01, 0, 0.0));
        tris.push((p10, p11, p01, 0, 0.0));
    }

    fn test_cfg() -> NavMeshConfig {
        NavMeshConfig {
            tile_cells: 64,
            border_cells: 4,
            ..NavMeshConfig::default()
        }
    }

    #[test]
    fn test_slope_limit_44_vs_47_deg() {
        let cfg = test_cfg();
        let w = cfg.tile_cells as f32 * cfg.cell_size_cm; // 3200 cm

        // Case 1: 42 deg ramp (below 44.77 deg worst-dino limit) -> MUST be traversable
        let mut tris_ok = Vec::new();
        let rise_42 = 600.0 * 42.0f32.to_radians().tan();
        add_quad(&mut tris_ok, [0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [1000.0, w, 0.0], [0.0, w, 0.0]);
        add_quad(&mut tris_ok, [1000.0, 0.0, 0.0], [1600.0, 0.0, rise_42], [1600.0, w, rise_42], [1000.0, w, 0.0]);
        add_quad(&mut tris_ok, [1600.0, 0.0, rise_42], [w, 0.0, rise_42], [w, w, rise_42], [1600.0, w, rise_42]);
        let nav_ok = build_synthetic_navmesh(&tris_ok, &[], w, -1e9, &cfg);
        let route_ok = nav_ok.find_route([500.0, 1600.0], [2600.0, 1600.0], WaterMode::Normal);
        assert!(route_ok.is_some(), "42 deg ramp must be walkable for worst dino (44.77 deg limit)");

        // Case 2: 48 deg ramp (above 44.77 deg worst-dino limit) -> MUST be blocked
        let mut tris_steep = Vec::new();
        let rise_48 = 600.0 * 48.0f32.to_radians().tan();
        add_quad(&mut tris_steep, [0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [1000.0, w, 0.0], [0.0, w, 0.0]);
        add_quad(&mut tris_steep, [1000.0, 0.0, 0.0], [1600.0, 0.0, rise_48], [1600.0, w, rise_48], [1000.0, w, 0.0]);
        add_quad(&mut tris_steep, [1600.0, 0.0, rise_48], [w, 0.0, rise_48], [w, w, rise_48], [1600.0, w, rise_48]);
        let nav_steep = build_synthetic_navmesh(&tris_steep, &[], w, -1e9, &cfg);
        let route_steep = nav_steep.find_route([500.0, 1600.0], [2600.0, 1600.0], WaterMode::Normal);
        assert!(route_steep.is_none(), "48 deg ramp must be blocked for worst dino (44.77 deg limit)");
    }

    #[test]
    fn test_water_modes_avoid_normal_follow() {
        let cfg = test_cfg();
        let w = cfg.tile_cells as f32 * cfg.cell_size_cm; // 3200 cm

        // Terrain with a river channel running horizontally in the middle (y in [1200..2000], bed at z=-200)
        // and dry land bridges/banks around the West end (x < 700) and North/South (y < 1000 or y > 2200)
        let mut tris = Vec::new();
        // Flat dry floor at z=100 everywhere except river trough x in [700..3200], y in [1200..2000]
        add_quad(&mut tris, [0.0, 0.0, 100.0], [w, 0.0, 100.0], [w, 1100.0, 100.0], [0.0, 1100.0, 100.0]);
        add_quad(&mut tris, [0.0, 2100.0, 100.0], [w, 2100.0, 100.0], [w, w, 100.0], [0.0, w, 100.0]);
        add_quad(&mut tris, [0.0, 1100.0, 100.0], [700.0, 1100.0, 100.0], [700.0, 2100.0, 100.0], [0.0, 2100.0, 100.0]);
        // Gentle sloped river banks & deep bed at z=-150
        add_quad(&mut tris, [700.0, 1100.0, 100.0], [w, 1100.0, 100.0], [w, 1400.0, -150.0], [700.0, 1400.0, -150.0]);
        add_quad(&mut tris, [700.0, 1400.0, -150.0], [w, 1400.0, -150.0], [w, 1800.0, -150.0], [700.0, 1800.0, -150.0]);
        add_quad(&mut tris, [700.0, 1800.0, -150.0], [w, 1800.0, -150.0], [w, 2100.0, 100.0], [700.0, 2100.0, 100.0]);

        // River water surface at z=80 covering x in [700..3200], y in [1100..2100]
        let water_tris = vec![
            ([700.0, 1100.0, 80.0], [w, 1100.0, 80.0], [700.0, 2100.0, 80.0], 4u8),
            ([w, 1100.0, 80.0], [w, 2100.0, 80.0], [700.0, 2100.0, 80.0], 4u8),
        ];

        let nav = build_synthetic_navmesh(&tris, &water_tris, w, -1e9, &cfg);

        // Route from North-East bank (2200, 600) to South-East bank (2200, 2600):
        // AvoidWater should detour West around the river over dry land (x < 700), with ~0% water!
        // FollowWater / Normal should cross directly through the river!
        let r_avoid = nav.find_route([2200.0, 600.0], [2200.0, 2600.0], WaterMode::AvoidWater).unwrap();
        let r_normal = nav.find_route([2200.0, 600.0], [2200.0, 2600.0], WaterMode::Normal).unwrap();
        let r_follow = nav.find_route([1000.0, 600.0], [2800.0, 600.0], WaterMode::FollowWater).unwrap();
        let r_avoid2 = nav.find_route([1000.0, 600.0], [2800.0, 600.0], WaterMode::AvoidWater).unwrap();

        assert!(
            r_avoid.water_distance_cm() < 10.0,
            "AvoidWater should detour around river; got water={:.1}cm",
            r_avoid.water_distance_cm()
        );
        assert!(
            r_normal.water_distance_cm() > 400.0,
            "Normal mode should cross the short river directly; got water={:.1}cm",
            r_normal.water_distance_cm()
        );
        assert!(
            r_follow.water_distance_cm() > r_avoid2.water_distance_cm() + 800.0,
            "FollowWater should dip into and follow the river channel; follow_w={:.1}cm vs avoid_w={:.1}cm",
            r_follow.water_distance_cm(),
            r_avoid2.water_distance_cm()
        );
    }

    #[test]
    fn test_step_height_and_overhead_clearance() {
        let cfg = test_cfg();
        let w = cfg.tile_cells as f32 * cfg.cell_size_cm;

        // 24 cm flat step (<= 36 cm Dryosaurus limit) -> walkable
        let mut tris_step_ok = Vec::new();
        add_quad(&mut tris_step_ok, [0.0, 0.0, 0.0], [1600.0, 0.0, 0.0], [1600.0, w, 0.0], [0.0, w, 0.0]);
        add_quad(&mut tris_step_ok, [1600.0, 0.0, 24.0], [w, 0.0, 24.0], [w, w, 24.0], [1600.0, w, 24.0]);
        let nav_ok = build_synthetic_navmesh(&tris_step_ok, &[], w, -1e9, &cfg);
        assert!(nav_ok.find_route([600.0, 1600.0], [2600.0, 1600.0], WaterMode::Normal).is_some());

        // 60 cm flat step (> 36 cm limit) -> blocked
        let mut tris_step_hi = Vec::new();
        add_quad(&mut tris_step_hi, [0.0, 0.0, 0.0], [1600.0, 0.0, 0.0], [1600.0, w, 0.0], [0.0, w, 0.0]);
        add_quad(&mut tris_step_hi, [1600.0, 0.0, 60.0], [w, 0.0, 60.0], [w, w, 60.0], [1600.0, w, 60.0]);
        let nav_hi = build_synthetic_navmesh(&tris_step_hi, &[], w, -1e9, &cfg);
        assert!(nav_hi.find_route([600.0, 1600.0], [2600.0, 1600.0], WaterMode::Normal).is_none());

        // Low ceiling at 220 cm (< 344 cm T-Rex height) across entire middle -> blocked
        let mut tris_low_ceil = Vec::new();
        add_quad(&mut tris_low_ceil, [0.0, 0.0, 0.0], [w, 0.0, 0.0], [w, w, 0.0], [0.0, w, 0.0]);
        add_quad(&mut tris_low_ceil, [1300.0, 0.0, 220.0], [1900.0, 0.0, 220.0], [1900.0, w, 220.0], [1300.0, w, 220.0]);
        let nav_low = build_synthetic_navmesh(&tris_low_ceil, &[], w, -1e9, &cfg);
        assert!(nav_low.find_route([600.0, 1600.0], [2600.0, 1600.0], WaterMode::Normal).is_none());

        // High bridge at 450 cm (>= 344 cm T-Rex height) -> walkable underneath!
        let mut tris_hi_ceil = Vec::new();
        add_quad(&mut tris_hi_ceil, [0.0, 0.0, 0.0], [w, 0.0, 0.0], [w, w, 0.0], [0.0, w, 0.0]);
        add_quad(&mut tris_hi_ceil, [1300.0, 0.0, 450.0], [1900.0, 0.0, 450.0], [1900.0, w, 450.0], [1300.0, w, 450.0]);
        let nav_high = build_synthetic_navmesh(&tris_hi_ceil, &[], w, -1e9, &cfg);
        assert!(nav_high.find_route([600.0, 1600.0], [2600.0, 1600.0], WaterMode::Normal).is_some());
    }

    fn make_closed_box(x0: f32, y0: f32, z0: f32, x1: f32, y1: f32, z1: f32) -> Vec<([f32; 3], [f32; 3], [f32; 3], u8, f32)> {
        let mut out = Vec::new();
        // Top (+Z outward: CCW in +X right, +Y down means a->d->c->b for +Z? Recall tri_normal_z: add_quad uses (a,b,d),(b,c,d))
        // Check add_quad: (0,0)->(1,0)->(0,1) gives e1=(1,0,0), e2=(0,1,0), e1xe2 = +Z!
        add_quad(&mut out, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]); // top (+Z)
        add_quad(&mut out, [x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]); // bottom (-Z)
        add_quad(&mut out, [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]); // north (-Y)
        add_quad(&mut out, [x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]); // south (+Y)
        add_quad(&mut out, [x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]); // west (-X)
        add_quad(&mut out, [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]); // east (+X)
        out
    }

    #[test]
    fn test_solid_boulder_no_interior_navmesh_while_bridge_stays_two_layer() {
        use crate::builder::build_synthetic_navmesh_with_solids;

        let cfg = test_cfg();
        let w = cfg.tile_cells as f32 * cfg.cell_size_cm;

        // Flat lakebed at z=-200 with lake water at z=100 everywhere
        let mut terrain = Vec::new();
        add_quad(&mut terrain, [0.0, 0.0, -200.0], [w, 0.0, -200.0], [w, w, -200.0], [0.0, w, -200.0]);
        let water_tris = vec![
            ([0.0, 0.0, 100.0], [w, 0.0, 100.0], [0.0, w, 100.0], 2u8),
            ([w, 0.0, 100.0], [w, w, 100.0], [0.0, w, 100.0], 2u8),
        ];

        // 1. Huge closed boulder sitting in the lake: x=[800..1800], y=[800..1800], z=[-250..800]
        let boulder = make_closed_box(800.0, 800.0, -250.0, 1800.0, 1800.0, 800.0);
        // 2. Closed 1m-thick bridge deck floating 5m above the lake: x=[2100..2900], y=[400..2800], z=[600..700]
        let bridge = make_closed_box(2100.0, 400.0, 600.0, 2900.0, 2800.0, 700.0);

        let nav = build_synthetic_navmesh_with_solids(&terrain, &[boulder, bridge], &water_tris, w, -1e9, &cfg);

        // Inside the solid boulder (1300, 1300): MUST have ZERO water or low-Z polygons inside [-250..750]!
        for p in &nav.polys {
            if p.contains_xy(1300.0, 1300.0) {
                assert!(
                    p.z_min > 750.0,
                    "Found phantom navmesh INSIDE solid boulder at z={:.1}cm (area={:?})!",
                    p.z_min,
                    p.area_enum()
                );
            }
        }

        // Under the closed 1m bridge (2500, 1600): MUST have BOTH WaterDeep (z~100) AND Land deck (z~700)!
        let mut saw_river = false;
        let mut saw_deck = false;
        for p in &nav.polys {
            if p.contains_xy(2500.0, 1600.0) {
                if p.area_enum() == NavArea::WaterDeep && (p.z_min - 100.0).abs() < 30.0 {
                    saw_river = true;
                }
                if p.area_enum() == NavArea::Land && (p.z_min - 700.0).abs() < 30.0 {
                    saw_deck = true;
                }
            }
        }
        assert!(saw_river, "Closed bridge deck should still leave swimmable river open underneath!");
        assert!(saw_deck, "Closed bridge deck should remain walkable on top!");
    }

    #[test]
    fn test_tunnel_under_walkable_hill_routes_through_interior() {
        use crate::builder::build_synthetic_navmesh_with_solids;

        let cfg = test_cfg();
        let w = cfg.tile_cells as f32 * cfg.cell_size_cm; // 3200 cm

        // Terrain: flat approaches at z=0 on y=[0..900] and y=[2300..3200], and an impassable
        // steep-walled plateau/hill at z=1200 spanning y=[900..2300] across the entire X width!
        let mut terrain = Vec::new();
        add_quad(&mut terrain, [0.0, 0.0, 0.0], [w, 0.0, 0.0], [w, 900.0, 0.0], [0.0, 900.0, 0.0]);
        add_quad(&mut terrain, [0.0, 2300.0, 0.0], [w, 2300.0, 0.0], [w, w, 0.0], [0.0, w, 0.0]);
        add_quad(&mut terrain, [0.0, 900.0, 1200.0], [w, 900.0, 1200.0], [w, 2300.0, 1200.0], [0.0, 2300.0, 1200.0]);

        // Underground tunnel running straight through x=[1200..2000], y=[850..2350] at z=0..650:
        // solid floor slab z=[-40..0], solid ceiling slab z=[600..650], side walls
        let floor_slab = make_closed_box(1200.0, 850.0, -40.0, 2000.0, 2350.0, 0.0);
        let ceil_slab = make_closed_box(1200.0, 850.0, 600.0, 2000.0, 2350.0, 650.0);
        let left_wall = make_closed_box(1160.0, 850.0, -40.0, 1200.0, 2350.0, 650.0);
        let right_wall = make_closed_box(2000.0, 850.0, -40.0, 2040.0, 2350.0, 650.0);

        let nav = build_synthetic_navmesh_with_solids(
            &terrain,
            &[floor_slab, ceil_slab, left_wall, right_wall],
            &[],
            w,
            -1e9,
            &cfg,
        );

        // Inside tunnel midpoint (1600, 1600): BOTH tunnel floor (z~0) AND hill surface above (z~1200) must exist!
        let mut saw_tunnel = false;
        let mut saw_hilltop = false;
        for p in &nav.polys {
            if p.contains_xy(1600.0, 1600.0) {
                if (p.z_min - 0.0).abs() < 30.0 {
                    saw_tunnel = true;
                }
                if (p.z_min - 1200.0).abs() < 30.0 {
                    saw_hilltop = true;
                }
            }
        }
        assert!(saw_tunnel, "Underground tunnel floor must remain open under walkable hill!");
        assert!(saw_hilltop, "Walkable hill surface above tunnel must also exist!");

        // Route from north portal (1600, 400) to south portal (1600, 2800) MUST pass through the tunnel at z~0!
        let route = nav
            .find_route([1600.0, 400.0], [1600.0, 2800.0], WaterMode::Normal)
            .expect("Route through underground tunnel must succeed");
        assert!(
            route.total_distance_cm < 2600.0,
            "Tunnel route should be direct (~2400cm), got {:.1}cm",
            route.total_distance_cm
        );
        for pt in &route.points {
            assert!(
                pt.z.abs() < 50.0,
                "Tunnel route elevation must stay at tunnel floor z~0, jumped to z={:.1}cm at ({:.0},{:.0})",
                pt.z,
                pt.x,
                pt.y
            );
        }
    }

    #[test]
    fn test_open_format_exporters_glb_obj_geojson_json() {
        let cfg = test_cfg();
        let w = cfg.tile_cells as f32 * cfg.cell_size_cm;
        let mut tris = Vec::new();
        add_quad(&mut tris, [0.0, 0.0, 100.0], [w, 0.0, 100.0], [w, w, 100.0], [0.0, w, 100.0]);
        let nav = build_synthetic_navmesh(&tris, &[], w, -1e9, &cfg);

        let tmp = std::env::temp_dir().join("isle_navmesh_export_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let opts = ExportOptions::default();

        // 1. glTF 2.0 binary (.glb): verify magic, version, chunk tags, and JSON structure
        let glb_path = tmp.join("test.glb");
        let glb_sum = export_glb(&nav, &glb_path, &opts).unwrap();
        assert!(glb_sum.poly_count > 0 && glb_sum.triangle_count == glb_sum.poly_count * 2);
        let glb_bytes = std::fs::read(&glb_path).unwrap();
        assert_eq!(u32::from_le_bytes(glb_bytes[0..4].try_into().unwrap()), 0x46546C67);
        assert_eq!(u32::from_le_bytes(glb_bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(glb_bytes[8..12].try_into().unwrap()) as usize, glb_bytes.len());
        let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(glb_bytes[16..20].try_into().unwrap()), 0x4E4F534A);
        let gltf: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).unwrap();
        assert_eq!(gltf["asset"]["version"], "2.0");
        assert!(gltf["meshes"].as_array().unwrap().len() >= 1);

        // 2. Wavefront OBJ + MTL
        let obj_path = tmp.join("test.obj");
        let obj_sum = export_obj_with_options(&nav, &obj_path, &opts).unwrap();
        assert_eq!(obj_sum.poly_count, glb_sum.poly_count);
        assert!(tmp.join("test.mtl").is_file());
        let obj_txt = std::fs::read_to_string(&obj_path).unwrap();
        assert!(obj_txt.contains("mtllib test.mtl") && obj_txt.contains("g Land"));

        // 3. RFC 7946 GeoJSON
        let gj_path = tmp.join("test.geojson");
        let gj_sum = export_geojson(&nav, &gj_path, &opts).unwrap();
        assert_eq!(gj_sum.poly_count, glb_sum.poly_count);
        let gj: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&gj_path).unwrap()).unwrap();
        assert_eq!(gj["type"], "FeatureCollection");
        assert_eq!(gj["features"].as_array().unwrap().len(), glb_sum.poly_count);

        // 4. Open Graph JSON
        let j_path = tmp.join("test.json");
        let j_sum = export_graph_json(&nav, &j_path, &opts).unwrap();
        assert_eq!(j_sum.poly_count, glb_sum.poly_count);
        let jv: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&j_path).unwrap()).unwrap();
        assert_eq!(jv["format"], "isle-navmesh-graph-v1");
        assert_eq!(jv["polys"].as_array().unwrap().len(), glb_sum.poly_count);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
