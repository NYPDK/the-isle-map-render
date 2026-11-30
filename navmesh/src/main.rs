use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use isle_navmesh::{
    CollisionScene, ExportCoordSpace, ExportOptions, NavArea, NavMesh, NavMeshConfig, WaterMode,
    build_navmesh, export_geojson, export_glb, export_graph_json, export_obj_with_options,
};
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "isle-navmesh",
    about = "3D Multi-Layer NavMesh Builder and Pathfinder for The Isle (Worst-Dino Profile, No Climbing)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum WaterArg {
    Avoid,
    Normal,
    Follow,
}

impl From<WaterArg> for WaterMode {
    fn from(a: WaterArg) -> Self {
        match a {
            WaterArg::Avoid => WaterMode::AvoidWater,
            WaterArg::Normal => WaterMode::Normal,
            WaterArg::Follow => WaterMode::FollowWater,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ExportFormatArg {
    /// glTF 2.0 binary (.glb) for Blender, Three.js / WebGL, Unity, Unreal, Godot
    Glb,
    /// Wavefront OBJ + MTL (.obj) with deduplicated vertices and area groups
    Obj,
    /// RFC 7946 GeoJSON (.geojson) with 3D polygon rings and neighbor IDs
    Geojson,
    /// Open navigation graph JSON (.json) with polygons, heights, and portals
    Json,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CoordSpaceArg {
    /// Standard 3D/WebGL/glTF right-handed Y-up meters (x=East, y=Up, z=South)
    GltfMeters,
    /// Unreal Engine Z-up meters (x=East, y=South, z=Up)
    UeMeters,
    /// Raw Unreal Engine Z-up centimeters (x=East, y=South, z=Up)
    UeCm,
}

impl From<CoordSpaceArg> for ExportCoordSpace {
    fn from(c: CoordSpaceArg) -> Self {
        match c {
            CoordSpaceArg::GltfMeters => ExportCoordSpace::GltfYUpMeters,
            CoordSpaceArg::UeMeters => ExportCoordSpace::UeZUpMeters,
            CoordSpaceArg::UeCm => ExportCoordSpace::UeZUpCm,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Build a tiled 3D NavMesh from extracted Gateway landscape + UE5 Pawn collision bundle
    Build {
        #[arg(long, default_value = "extracted/gateway")]
        scene: PathBuf,

        #[arg(long, default_value = "extracted/gateway_collision")]
        collision: PathBuf,

        #[arg(long, default_value = "output/gateway_navmesh")]
        out: PathBuf,

        /// Horizontal voxel cell size in cm (default: 50 cm)
        #[arg(long, default_value_t = 50.0)]
        cell_size: f32,

        /// Export 3D navmesh polygons as Wavefront OBJ (can be large)
        #[arg(long)]
        export_obj: bool,
    },

    /// Export navmesh.bin to standard open formats (glTF 2.0 GLB, OBJ+MTL, GeoJSON, Graph JSON)
    Export {
        #[arg(long, default_value = "output/gateway_navmesh/navmesh.bin")]
        navmesh: PathBuf,

        /// Output format: glb, obj, geojson, or json
        #[arg(long, value_enum)]
        format: ExportFormatArg,

        /// Output file path
        #[arg(long)]
        out: PathBuf,

        /// Exclude coastal ocean polygons (much smaller file for land + inland rivers/lakes)
        #[arg(long)]
        no_ocean: bool,

        /// Optional XY crop bounds in UE centimeters: "min_x,min_y,max_x,max_y"
        #[arg(long)]
        bounds: Option<String>,

        /// Output coordinate system & units (default: gltf-meters for 3D tools, or ue-meters / ue-cm)
        #[arg(long, value_enum, default_value_t = CoordSpaceArg::GltfMeters)]
        coords: CoordSpaceArg,

        /// Omit portal/neighbor links from GeoJSON / Graph JSON exports
        #[arg(long)]
        no_portals: bool,
    },

    /// Compute and inspect a point-to-point route in world coordinates (cm)
    Route {
        #[arg(long, default_value = "output/gateway_navmesh/navmesh.bin")]
        navmesh: PathBuf,

        /// Start world XY in cm as "x,y"
        #[arg(long)]
        from: String,

        /// Goal world XY in cm as "x,y"
        #[arg(long)]
        to: String,

        /// Water routing preference
        #[arg(long, value_enum, default_value_t = WaterArg::Normal)]
        water: WaterArg,

        /// Print detailed route diagnostics and sample waypoints
        #[arg(long)]
        verbose: bool,

        /// Emit machine-readable JSON route output to stdout
        #[arg(long)]
        json: bool,
    },

    /// Render a visual overview PNG of the NavMesh (optionally overlaying test routes)
    Preview {
        #[arg(long, default_value = "output/gateway_navmesh/navmesh.bin")]
        navmesh: PathBuf,

        #[arg(long, default_value = "output/gateway_navmesh/navmesh_preview.png")]
        out: PathBuf,

        /// Optional sample route start "x,y" (overlays Avoid=orange, Normal=white, Follow=cyan)
        #[arg(long)]
        from: Option<String>,

        /// Optional sample route goal "x,y"
        #[arg(long)]
        to: Option<String>,
    },
}

fn parse_xy(s: &str) -> Result<[f32; 2]> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 2 {
        bail!("Expected 'x,y', got '{}'", s);
    }
    let x: f32 = parts[0].trim().parse().context("Invalid X coordinate")?;
    let y: f32 = parts[1].trim().parse().context("Invalid Y coordinate")?;
    Ok([x, y])
}

fn parse_bounds(s: &str) -> Result<[f32; 4]> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 4 {
        bail!("Expected 'min_x,min_y,max_x,max_y', got '{}'", s);
    }
    let x0: f32 = parts[0].trim().parse().context("Invalid min_x")?;
    let y0: f32 = parts[1].trim().parse().context("Invalid min_y")?;
    let x1: f32 = parts[2].trim().parse().context("Invalid max_x")?;
    let y1: f32 = parts[3].trim().parse().context("Invalid max_y")?;
    Ok([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Build {
            scene,
            collision,
            out,
            cell_size,
            export_obj,
        } => {
            std::fs::create_dir_all(&out)?;
            println!("[NavMesh] Loading scene from {} and collision from {}...", scene.display(), collision.display());
            let cs = CollisionScene::load(&scene, &collision)?;
            println!(
                "[NavMesh] Loaded {} collision meshes and {} instances.",
                cs.meshes.len(),
                cs.instances().len()
            );

            let cfg = NavMeshConfig {
                cell_size_cm: cell_size,
                ..NavMeshConfig::default()
            };
            let (navmesh, stats) = build_navmesh(&cs, &cfg)?;

            let bin_path = out.join("navmesh.bin");
            navmesh.save(&bin_path)?;
            let bin_mb = std::fs::metadata(&bin_path)?.len() as f64 / (1024.0 * 1024.0);

            let stats_path = out.join("stats.json");
            std::fs::write(&stats_path, serde_json::to_string_pretty(&stats)?)?;

            let preview_path = out.join("navmesh_preview.png");
            write_preview_png(&navmesh, &preview_path, None, None)?;

            if export_obj {
                let obj_path = out.join("navmesh.obj");
                println!("[NavMesh] Exporting Wavefront OBJ to {}...", obj_path.display());
                navmesh.export_obj(&obj_path)?;
            }

            println!("\n[NavMesh] DONE in {:.1}s!", stats.build_seconds);
            println!("  Output:         {} ({:.1} MB)", bin_path.display(), bin_mb);
            println!("  Active tiles:   {} / {}", stats.tiles_non_empty, stats.tiles_total);
            println!("  Polygons:       {}", stats.poly_count);
            println!("  Portals:        {}", stats.portal_count);
            println!("  Walkable Land:  {:.2} km^2", stats.land_area_km2);
            println!("  Shallow Water:  {:.2} km^2", stats.shallow_water_area_km2);
            println!("  Inland Water:   {:.2} km^2", stats.deep_water_area_km2);
            println!("  Coastal Ocean:  {:.2} km^2", stats.ocean_area_km2);
        }

        Command::Export {
            navmesh: nav_path,
            format,
            out,
            no_ocean,
            bounds,
            coords,
            no_portals,
        } => {
            let nav = NavMesh::load(&nav_path)?;
            let opts = ExportOptions {
                include_ocean: !no_ocean,
                bounds_xy_cm: bounds.as_deref().map(parse_bounds).transpose()?,
                coords: coords.into(),
                include_portals: !no_portals,
            };
            let t0 = std::time::Instant::now();
            let sum = match format {
                ExportFormatArg::Glb => export_glb(&nav, &out, &opts)?,
                ExportFormatArg::Obj => export_obj_with_options(&nav, &out, &opts)?,
                ExportFormatArg::Geojson => export_geojson(&nav, &out, &opts)?,
                ExportFormatArg::Json => export_graph_json(&nav, &out, &opts)?,
            };
            println!(
                "[Export {:?}] Wrote {} ({:.2} MB) in {:.2}s | {} polys | {} verts | {} tris{}",
                format,
                out.display(),
                sum.bytes_written as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64(),
                sum.poly_count,
                sum.vertex_count,
                sum.triangle_count,
                if sum.portal_count > 0 {
                    format!(" | {} portals", sum.portal_count)
                } else {
                    String::new()
                }
            );
        }

        Command::Route {
            navmesh: nav_path,
            from,
            to,
            water,
            verbose,
            json: as_json,
        } => {
            let nav = NavMesh::load(&nav_path)?;
            let a = parse_xy(&from)?;
            let b = parse_xy(&to)?;
            let mode: WaterMode = water.into();
            match nav.find_route(a, b, mode) {
                Some(r) => {
                    if as_json {
                        let pts: Vec<serde_json::Value> = r
                            .points
                            .iter()
                            .map(|p| {
                                serde_json::json!({
                                    "x_cm": p.x,
                                    "y_cm": p.y,
                                    "z_cm": p.z,
                                    "area": p.area as u8,
                                    "area_name": format!("{:?}", p.area),
                                })
                            })
                            .collect();
                        let out_json = serde_json::json!({
                            "found": true,
                            "mode": mode.label(),
                            "total_distance_m": r.total_distance_cm * 0.01,
                            "land_distance_m": r.land_distance_cm * 0.01,
                            "shallow_water_distance_m": r.shallow_water_distance_cm * 0.01,
                            "deep_water_distance_m": r.deep_water_distance_cm * 0.01,
                            "ocean_distance_m": r.ocean_distance_cm * 0.01,
                            "elevation_gain_m": r.elevation_gain_cm * 0.01,
                            "elevation_loss_m": r.elevation_loss_cm * 0.01,
                            "polygons_visited": r.polygons_visited,
                            "compute_ms": r.compute_ms,
                            "points": pts,
                        });
                        println!("{}", serde_json::to_string_pretty(&out_json)?);
                        return Ok(());
                    }
                    let mut dist2d_cm = 0.0f64;
                    let mut max_step_2d = 0.0f64;
                    let mut max_step_dz = 0.0f64;
                    let mut big_dz_cnt = 0usize;
                    let mut reversals = 0usize;
                    for i in 1..r.points.len() {
                        let p0 = r.points[i - 1];
                        let p1 = r.points[i];
                        let d2 = (((p1.x - p0.x) as f64).powi(2) + ((p1.y - p0.y) as f64).powi(2)).sqrt();
                        let dz = (p1.z - p0.z).abs() as f64;
                        dist2d_cm += d2;
                        max_step_2d = max_step_2d.max(d2);
                        max_step_dz = max_step_dz.max(dz);
                        if dz > 200.0 {
                            big_dz_cnt += 1;
                        }
                        if i >= 2 {
                            let pm = r.points[i - 2];
                            let v0x = (p0.x - pm.x) as f64;
                            let v0y = (p0.y - pm.y) as f64;
                            let v1x = (p1.x - p0.x) as f64;
                            let v1y = (p1.y - p0.y) as f64;
                            if v0x * v1x + v0y * v1y < -100.0 {
                                reversals += 1;
                            }
                        }
                    }
                    println!(
                        "[Route: {}] {:.1} m 3D ({:.1} m 2D) | Land {:.1} m ({:.1}%) | Water {:.1} m ({:.1}%: shallow {:.1}m, inland {:.1}m, ocean {:.1}m) | +/{:.1}m -/{:.1}m | {} pts | {} polys | {:.2} ms",
                        mode.label(),
                        r.total_distance_cm * 0.01,
                        dist2d_cm * 0.01,
                        r.land_distance_cm * 0.01,
                        100.0 * (1.0 - r.water_fraction()),
                        r.water_distance_cm() * 0.01,
                        100.0 * r.water_fraction(),
                        r.shallow_water_distance_cm * 0.01,
                        r.deep_water_distance_cm * 0.01,
                        r.ocean_distance_cm * 0.01,
                        r.elevation_gain_cm * 0.01,
                        r.elevation_loss_cm * 0.01,
                        r.points.len(),
                        r.polygons_visited,
                        r.compute_ms
                    );
                    if verbose {
                        println!(
                            "  [Diag] max_step_2d={:.1}m max_step_dz={:.1}m big_dz(>2m)={} reversals={}",
                            max_step_2d * 0.01,
                            max_step_dz * 0.01,
                            big_dz_cnt,
                            reversals
                        );
                        for (i, p) in r.points.iter().enumerate().take(40) {
                            println!("    [{i:3}] ({:9.1}, {:9.1}, z={:7.1}) {:?}", p.x, p.y, p.z, p.area);
                        }
                    }
                }
                None => {
                    if as_json {
                        println!(
                            "{}",
                            serde_json::json!({"found": false, "mode": mode.label()})
                        );
                    } else {
                        println!("[Route: {}] No walkable route found!", mode.label());
                    }
                }
            }
        }

        Command::Preview {
            navmesh: nav_path,
            out,
            from,
            to,
        } => {
            let nav = NavMesh::load(&nav_path)?;
            let start = from.as_deref().map(parse_xy).transpose()?;
            let goal = to.as_deref().map(parse_xy).transpose()?;
            write_preview_png(&nav, &out, start, goal)?;
            println!("[Preview] Wrote {}", out.display());
        }
    }
    Ok(())
}

fn write_preview_png(
    nav: &NavMesh,
    out_path: &PathBuf,
    from: Option<[f32; 2]>,
    to: Option<[f32; 2]>,
) -> Result<()> {
    let w = nav.header.overview_w as usize;
    let h = nav.header.overview_h as usize;
    let mut rgb = vec![0u8; w * h * 3];
    for i in 0..(w * h) {
        let col: [u8; 3] = match NavArea::from_u8(nav.overview_area[i]) {
            NavArea::Unwalkable => [28, 22, 26],      // dark cliff/obstacle/void
            NavArea::Land => [74, 186, 98],           // crisp walkable green
            NavArea::WaterShallow => [72, 212, 218],  // bright cyan shallow wading
            NavArea::WaterDeep => [48, 134, 232],     // river/lake/swamp blue
            NavArea::Ocean => [26, 72, 132],          // coastal ocean deep blue
        };
        rgb[i * 3] = col[0];
        rgb[i * 3 + 1] = col[1];
        rgb[i * 3 + 2] = col[2];
    }

    if let (Some(a), Some(b)) = (from, to) {
        let modes = [
            (WaterMode::AvoidWater, [255u8, 145, 30]),
            (WaterMode::Normal, [255u8, 255, 255]),
            (WaterMode::FollowWater, [40u8, 255, 255]),
        ];
        for (mode, color) in modes {
            if let Some(route) = nav.find_route(a, b, mode) {
                println!(
                    "  [Preview {}] {:.0}m | land {:.0}% | water {:.0}% | {:.1} ms",
                    mode.label(),
                    route.total_distance_cm * 0.01,
                    100.0 * (1.0 - route.water_fraction()),
                    100.0 * route.water_fraction(),
                    route.compute_ms
                );
                for seg in route.points.windows(2) {
                    let x0 = ((seg[0].x - nav.header.origin_x) / nav.header.world_size_x * w as f32) as i32;
                    let y0 = ((seg[0].y - nav.header.origin_y) / nav.header.world_size_y * h as f32) as i32;
                    let x1 = ((seg[1].x - nav.header.origin_x) / nav.header.world_size_x * w as f32) as i32;
                    let y1 = ((seg[1].y - nav.header.origin_y) / nav.header.world_size_y * h as f32) as i32;
                    draw_thick_line(&mut rgb, w, h, x0, y0, x1, y1, color, 2);
                }
            }
        }
    }

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let f = File::create(out_path)?;
    let mut enc = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(&rgb)?;
    Ok(())
}

fn draw_thick_line(rgb: &mut [u8], w: usize, h: usize, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 3], r: i32) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = (x0 as f32 + (x1 - x0) as f32 * t).round() as i32;
        let cy = (y0 as f32 + (y1 - y0) as f32 * t).round() as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                let px = cx + dx;
                let py = cy + dy;
                if px >= 0 && py >= 0 && px < w as i32 && py < h as i32 {
                    let idx = (py as usize * w + px as usize) * 3;
                    rgb[idx] = col[0];
                    rgb[idx + 1] = col[1];
                    rgb[idx + 2] = col[2];
                }
            }
        }
    }
}
