#!/usr/bin/env python3
"""
Production Blender 5.3 Cycles Orthographic Map Tile Renderer for The Isle (Gateway).

Features:
- Strict discrete GPU selection (OPTIX > CUDA > HIP > ONEAPI > METAL > CPU), never using
  integrated GPUs and never persisting Blender user preferences.
- Strictly orthographic straight-down (-Z) camera aligned to sub-pixel [world_min, world_max]
  tile coordinates matching pyramid_manifest.json.
- Macro-block spatial streaming (--block-size 4) with +240 m shadow/GI padding and Cycles
  use_persistent_data=True so BVH & textures build once per block while peak RAM stays < 8 GB.
- Deep open-ocean fast path (adaptive low sample count + OIDN) while full land/forest tiles
  render at full target samples.
- Atomic tile PNG writes (.tmp.png -> os.replace) + real-time @@ISLE_EVENT@@ JSON-lines stream.
- Optional --save-blend <path> to save a ready-to-open Blender project file.

Run via:
  blender -b --factory-startup --python-exit-code 1 --python blender_renderer/render_tiles.py -- \
    --scene extracted/gateway --out output/gateway_cycles --grid 75 --tile-size 1024 \
    --samples 64 --preset reference --tiles 34,43..35,44 --events-jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Ensure repo root is importable regardless of launch working directory (Linux + Windows).
_PKG_PARENT = str(Path(__file__).resolve().parent.parent)
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

import bpy

from blender_renderer import EVENT_PREFIX
from blender_renderer.build_project import (
    add_lighting_reference_marker,
    create_ortho_camera,
    load_preset_config,
    save_current_scene_as_blend,
)
from blender_renderer.gpu_devices import (
    configure_cycles_device,
    configure_cycles_render_settings,
    probe_cycles_devices,
)
from blender_renderer.scene_loader import (
    GatewaySceneData,
    populate_block_scene,
    reset_blender_scene,
)
from blender_renderer.shader_library import setup_world_lighting


# =============================================================================
# Event Emission & Pyramid Manifest Utilities
# =============================================================================

def emit_event(payload: dict[str, Any], enabled: bool = True) -> None:
    if not enabled:
        return
    line = EVENT_PREFIX + json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    print(line, flush=True)


def ceil_log2(n: int) -> int:
    return 0 if n <= 1 else (n - 1).bit_length()


def level_grid(leaf_grid: int, max_zoom: int, z: int) -> int:
    scale = 1 << (max_zoom - z)
    return (leaf_grid + scale - 1) // scale


def parse_tile_range(spec: str | None, grid: int) -> tuple[int, int, int, int]:
    """Parse 'x,y' or 'x0,y0..x1,y1' inclusive tile coordinates."""
    if not spec or not spec.strip():
        return 0, 0, grid - 1, grid - 1
    raw = spec.strip()
    if ".." in raw:
        a, b = raw.split("..", 1)
        x0, y0 = [int(v.strip()) for v in a.split(",")]
        x1, y1 = [int(v.strip()) for v in b.split(",")]
    else:
        x0, y0 = [int(v.strip()) for v in raw.split(",")]
        x1, y1 = x0, y0
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    if x0 < 0 or y0 < 0 or x1 >= grid or y1 >= grid:
        raise ValueError(
            f"Tile range ({x0},{y0}..{x1},{y1}) out of bounds for grid {grid}x{grid} (0..{grid - 1})"
        )
    return x0, y0, x1, y1


def build_pyramid_manifest(
    gw: GatewaySceneData,
    grid: int,
    tile_size: int,
    total_bytes: int = 0,
) -> dict[str, Any]:
    max_zoom = ceil_log2(grid)
    total_w = grid * tile_size
    total_h = grid * tile_size
    wx0, wy0 = gw.world_min_cm
    wx1, wy1 = gw.world_max_cm
    cm_per_px = (wx1 - wx0) / float(total_w)
    levels = []
    for z in range(max_zoom + 1):
        scale = 1 << (max_zoom - z)
        levels.append({
            "z": z,
            "grid": level_grid(grid, max_zoom, z),
            "scale": scale,
            "cm_per_pixel": round(cm_per_px * scale, 6),
        })
    return {
        "map_path": gw.manifest.get("MapPath", "TheIsle/Content/TheIsle/Maps/Game/Gateway/Gateway.umap"),
        "grid": grid,
        "tile_size": tile_size,
        "max_zoom": max_zoom,
        "total_width": total_w,
        "total_height": total_h,
        "total_pixels": total_w * total_h,
        "cm_per_pixel": round(cm_per_px, 6),
        "format": "png",
        "world_min": [wx0, wy0],
        "world_max": [wx1, wy1],
        "total_bytes": total_bytes,
        "levels": levels,
    }


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def dir_total_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def tile_rel_path(zoom: int, tx: int, ty: int) -> str:
    return f"tiles/z{zoom}/{ty:03d}/{tx:03d}.png"


# =============================================================================
# Macro-Block Persistent Tile Renderer
# =============================================================================

def partition_into_macro_blocks(
    tx_min: int,
    ty_min: int,
    tx_max: int,
    ty_max: int,
    block_size: int,
) -> list[dict[str, Any]]:
    """Group requested tiles into spatially coherent K x K macro-blocks."""
    bs = max(1, int(block_size))
    bx0 = tx_min // bs
    bx1 = tx_max // bs
    by0 = ty_min // bs
    by1 = ty_max // bs

    blocks: list[dict[str, Any]] = []
    for by in range(by0, by1 + 1):
        for bx in range(bx0, bx1 + 1):
            t_x0 = max(tx_min, bx * bs)
            t_x1 = min(tx_max, (bx + 1) * bs - 1)
            t_y0 = max(ty_min, by * bs)
            t_y1 = min(ty_max, (by + 1) * bs - 1)
            # Serpentine row order within block maximizes spatial cache locality
            tiles: list[tuple[int, int]] = []
            for row_i, ty in enumerate(range(t_y0, t_y1 + 1)):
                xs = range(t_x0, t_x1 + 1) if (row_i % 2 == 0) else range(t_x1, t_x0 - 1, -1)
                for tx in xs:
                    tiles.append((tx, ty))
            if tiles:
                blocks.append({
                    "bx": bx,
                    "by": by,
                    "tx0": t_x0,
                    "ty0": t_y0,
                    "tx1": t_x1,
                    "ty1": t_y1,
                    "tiles": tiles,
                })
    return blocks


def render_tile_grid(args: argparse.Namespace) -> None:
    t_run_start = time.perf_counter()
    events_on = bool(args.events_jsonl)

    # 1. Probe and validate Cycles device up front before heavy loading
    reset_blender_scene()
    dev_info = configure_cycles_device(bpy.context.scene, device_spec=args.device, verbose=True)
    if dev_info["active_devices"]:
        first_dev = dev_info["active_devices"][0]
        active_id = first_dev["id"]
        active_device_name = (
            f"{first_dev['name']} ({first_dev['type']})"
            if first_dev["type"] != "CPU"
            else first_dev["name"]
        )
    else:
        active_id = "CPU"
        active_device_name = "CPU"
    emit_event(
        {
            "event": "devices",
            "backend": dev_info["backend"],
            "compute_device": dev_info["compute_device"],
            "selected": active_id,
            "device_name": active_device_name,
            "devices": dev_info["devices"],
        },
        enabled=events_on,
    )

    cfg = load_preset_config(
        args.preset,
        sun_elevation=args.sun_elevation,
        sun_azimuth=args.sun_azimuth,
        exposure=args.exposure,
    )

    scene_dir = Path(args.scene).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".cycles_cache"

    gw = GatewaySceneData(scene_dir, tex_dir=args.textures, enable_grass=bool(args.grass))
    try:
        grid = int(args.grid)
        tile_size = int(args.tile_size)
        samples = max(1, int(args.samples))
        ocean_samples = max(4, min(samples, int(args.ocean_samples)))
        max_zoom = ceil_log2(grid)
        tx_min, ty_min, tx_max, ty_max = parse_tile_range(args.tiles, grid)
        total_tiles = (tx_max - tx_min + 1) * (ty_max - ty_min + 1)

        wx0, wy0 = gw.world_min_cm
        wx1, wy1 = gw.world_max_cm
        tile_span_cm = (wx1 - wx0) / float(grid)
        tile_span_m = tile_span_cm * 0.01
        px_cm = tile_span_cm / float(tile_size)
        cam_z_m = max(1200.0, gw.world_z_max_m + 450.0)

        # Write pyramid_manifest.json immediately so live Studio UI can attach & display tiles!
        manifest_path = out_dir / "pyramid_manifest.json"
        manifest_data = build_pyramid_manifest(gw, grid=grid, tile_size=tile_size, total_bytes=0)
        write_json_atomic(manifest_path, manifest_data)

        print(
            f"[OrthoRender] Grid {grid}x{grid} (z{max_zoom}) @ {tile_size}x{tile_size}px "
            f"({tile_span_m:.2f} m/tile, {px_cm:.2f} cm/px), preset={args.preset}, "
            f"sun=({cfg['sun_elevation']:.1f} deg elev, {cfg['sun_azimuth']:.1f} deg azim), "
            f"exposure={cfg['exposure']:.2f}, samples={samples} (deep-ocean={ocean_samples}), "
            f"tiles=({tx_min},{ty_min}..{tx_max},{ty_max}) [{total_tiles} tiles]"
        )

        emit_event(
            {
                "event": "init",
                "scene": str(scene_dir),
                "out": str(out_dir),
                "grid": grid,
                "tile_size": tile_size,
                "max_zoom": max_zoom,
                "samples": samples,
                "preset": args.preset,
                "device_name": active_device_name,
                "sun_elevation": float(cfg["sun_elevation"]),
                "sun_azimuth": float(cfg["sun_azimuth"]),
                "exposure": float(cfg["exposure"]),
                "total": total_tiles,
                "tx_min": tx_min,
                "ty_min": ty_min,
                "tx_max": tx_max,
                "ty_max": ty_max,
                "block_size": int(args.block_size),
                "world_min": [wx0, wy0],
                "world_max": [wx1, wy1],
                "manifest": "pyramid_manifest.json",
            },
            enabled=events_on,
        )

        # Cap macro-block physical world span to <= 3800m so GPU VRAM (<8GB) & host RAM (<8GB)
        # stay comfortably bounded even on coarse 2x2 or 4x4 overview grids!
        max_tiles_by_span = max(1, int(3800.0 // max(1.0, tile_span_m)))
        eff_block_size = max(1, min(int(args.block_size), max_tiles_by_span))

        # Scale shadow padding appropriately for low sun elevations (e.g. golden_hour) while keeping
        # at least --shadow-pad meters (default 240m) for seamless shadows & GI across tile seams!
        el_rad = math.radians(max(8.0, float(cfg["sun_elevation"])))
        auto_pad_m = min(520.0, max(float(args.shadow_pad), 180.0 / math.tan(el_rad)))
        eff_shadow_pad_m = 0.0 if (tile_span_m * eff_block_size >= 11500.0) else auto_pad_m
        tex_limit = "1024" if px_cm > 180.0 else "2048"

        blocks = partition_into_macro_blocks(tx_min, ty_min, tx_max, ty_max, eff_block_size)
        completed = 0
        rendered = 0
        skipped = 0
        saved_blend_once = False

        for b_idx, blk in enumerate(blocks, start=1):
            # Determine which tiles in this block still need rendering (respecting --resume for PNG or JXL)
            pending_tiles: list[tuple[int, int]] = []
            for tx, ty in blk["tiles"]:
                rel = tile_rel_path(max_zoom, tx, ty)
                dst = out_dir / rel
                dst_jxl = dst.with_suffix(".jxl")
                existing_rel: str | None = None
                if args.resume:
                    if dst.exists() and dst.stat().st_size > 128:
                        existing_rel = rel
                    elif dst_jxl.exists() and dst_jxl.stat().st_size > 128:
                        existing_rel = rel[:-4] + ".jxl"
                if existing_rel is not None:
                    completed += 1
                    skipped += 1
                    emit_event(
                        {
                            "event": "tile_skipped",
                            "tx": tx,
                            "ty": ty,
                            "zoom": max_zoom,
                            "path": existing_rel,
                            "completed": completed,
                            "total": total_tiles,
                            "skipped": True,
                        },
                        enabled=events_on,
                    )
                else:
                    pending_tiles.append((tx, ty))

            if not pending_tiles and (not args.save_blend or saved_blend_once):
                continue

            emit_event(
                {
                    "event": "block_loading",
                    "bx": blk["bx"],
                    "by": blk["by"],
                    "tx0": blk["tx0"],
                    "ty0": blk["ty0"],
                    "tx1": blk["tx1"],
                    "ty1": blk["ty1"],
                    "tile_count": len(pending_tiles),
                    "block_index": b_idx,
                    "block_total": len(blocks),
                },
                enabled=events_on,
            )

            # Compute exact block world bounds in UE cm
            bx0_ue = wx0 + blk["tx0"] * tile_span_cm
            bx1_ue = wx0 + (blk["tx1"] + 1) * tile_span_cm
            by0_ue = wy0 + blk["ty0"] * tile_span_cm
            by1_ue = wy0 + (blk["ty1"] + 1) * tile_span_cm

            # Cleanly reset Blender & persistent Cycles buffers before assembling new macro-block
            reset_blender_scene()
            scene = bpy.context.scene
            dev_live = configure_cycles_device(scene, device_spec=args.device, verbose=(b_idx == 1))

            b_tag = f"b{blk['bx']}_{blk['by']}_z{max_zoom}"
            stats = populate_block_scene(
                scene=scene,
                gw=gw,
                cache_dir=cache_dir,
                min_x_ue=bx0_ue,
                min_y_ue=by0_ue,
                max_x_ue=bx1_ue,
                max_y_ue=by1_ue,
                shadow_pad_m=eff_shadow_pad_m,
                px_cm=px_cm,
                enable_grass=bool(args.grass),
                block_tag=b_tag,
            )
            cols = stats["collections"]

            setup_world_lighting(
                scene=scene,
                sun_elevation_deg=float(cfg["sun_elevation"]),
                sun_azimuth_deg=float(cfg["sun_azimuth"]),
                sun_size_deg=float(cfg.get("sun_size_deg", 1.10)),
                sun_intensity=float(cfg.get("sun_intensity", 1.00)),
                sky_strength=float(cfg.get("sky_strength", 0.24)),
                air_density=float(cfg.get("air_density", 1.05)),
                aerosol_density=float(cfg.get("aerosol_density", 0.90)),
                ozone_density=float(cfg.get("ozone_density", 1.35)),
                overcast_factor=float(cfg.get("overcast_factor", 0.0)),
            )

            blk_center_bl = (0.5 * (bx0_ue + bx1_ue) * 0.01, -0.5 * (by0_ue + by1_ue) * 0.01)
            add_lighting_reference_marker(cols["Lighting"], blk_center_bl, cam_z_m, args.preset, cfg)

            cam_obj = create_ortho_camera(
                scene=scene,
                cam_col=cols["Camera_Ortho"],
                center_bl_xy=blk_center_bl,
                ortho_scale_m=tile_span_m,
                cam_z_m=cam_z_m,
            )

            configure_cycles_render_settings(
                scene=scene,
                width=tile_size,
                height=tile_size,
                samples=samples,
                exposure=float(cfg["exposure"]),
                look=str(cfg.get("look", "AgX - Medium High Contrast")),
                persistent_data=True,
                use_gpu=(dev_live["compute_device"] == "GPU"),
                texture_limit=tex_limit,
            )

            # Optional --save-blend: frame entire macro-block cleanly for GUI inspection, save, then restore tile ortho_scale!
            if args.save_blend and not saved_blend_once:
                blk_span_m = max(bx1_ue - bx0_ue, by1_ue - by0_ue) * 0.01
                cam_obj.data.ortho_scale = blk_span_m
                cam_obj.location = (blk_center_bl[0], blk_center_bl[1], cam_z_m)
                save_current_scene_as_blend(Path(args.save_blend))
                print(f"[OrthoRender] Saved Blender project to {Path(args.save_blend).resolve()}")
                cam_obj.data.ortho_scale = tile_span_m
                saved_blend_once = True

            # Stream every pending tile in this macro-block with Cycles persistent BVH & textures!
            for tx, ty in pending_tiles:
                t_tile = time.perf_counter()
                rel = tile_rel_path(max_zoom, tx, ty)
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp_dst = dst.with_name(f".{dst.stem}.tmp.png")

                tx0_ue = wx0 + tx * tile_span_cm
                tx1_ue = tx0_ue + tile_span_cm
                ty0_ue = wy0 + ty * tile_span_cm
                ty1_ue = ty0_ue + tile_span_cm
                cx_bl = 0.5 * (tx0_ue + tx1_ue) * 0.01
                cy_bl = -0.5 * (ty0_ue + ty1_ue) * 0.01

                # Deep open-ocean fast path: zero land/meshes in tile + margin -> lower adaptive samples!
                is_ocean_only = gw.is_pure_deep_ocean_ue(tx0_ue, ty0_ue, tx1_ue, ty1_ue)
                tile_spp = ocean_samples if is_ocean_only else samples
                scene.cycles.samples = tile_spp
                scene.cycles.adaptive_threshold = (
                    0.030 if is_ocean_only else (0.014 if tile_spp >= 96 else (0.022 if tile_spp >= 48 else 0.030))
                )
                if hasattr(scene.cycles, "adaptive_min_samples"):
                    scene.cycles.adaptive_min_samples = max(4, min(tile_spp, tile_spp // 4))

                # Strictly orthographic shift: rotation remains (0, 0, 0), ortho_scale remains tile_span_m!
                cam_obj.location = (cx_bl, cy_bl, cam_z_m)
                cam_obj.rotation_euler = (0.0, 0.0, 0.0)
                cam_obj.data.type = "ORTHO"
                cam_obj.data.ortho_scale = tile_span_m

                emit_event(
                    {
                        "event": "tile_start",
                        "tx": tx,
                        "ty": ty,
                        "zoom": max_zoom,
                    },
                    enabled=events_on,
                )

                scene.render.use_file_extension = True
                scene.render.filepath = str(tmp_dst)
                bpy.ops.render.render(write_still=True)

                if not tmp_dst.exists():
                    raise RuntimeError(f"Blender render did not produce expected file: {tmp_dst}")
                os.replace(tmp_dst, dst)

                elapsed_tile = time.perf_counter() - t_tile
                completed += 1
                rendered += 1
                ocean_tag = " [ocean-fast]" if is_ocean_only else ""
                print(
                    f"[Tile {completed}/{total_tiles}] z{max_zoom} ({tx:03d},{ty:03d}) "
                    f"{tile_spp} spp{ocean_tag} -> {rel} in {elapsed_tile:.2f}s",
                    flush=True,
                )
                emit_event(
                    {
                        "event": "tile_done",
                        "tx": tx,
                        "ty": ty,
                        "zoom": max_zoom,
                        "path": rel,
                        "elapsed_s": round(elapsed_tile, 3),
                        "completed": completed,
                        "total": total_tiles,
                        "skipped": False,
                    },
                    enabled=events_on,
                )

            # Drop Cycles persistent session buffers before moving to next macro-block
            scene.render.use_persistent_data = False

        # Update pyramid_manifest.json with final total_bytes atomically
        total_bytes = dir_total_bytes(out_dir / "tiles")
        manifest_data["total_bytes"] = total_bytes
        write_json_atomic(manifest_path, manifest_data)

        total_elapsed = time.perf_counter() - t_run_start
        print(
            f"[OrthoRender] Finished {completed}/{total_tiles} tiles "
            f"(rendered={rendered}, skipped={skipped}) in {total_elapsed:.2f}s "
            f"({total_bytes / (1024.0 * 1024.0):.1f} MB)",
            flush=True,
        )
        emit_event(
            {
                "event": "finished",
                "completed": completed,
                "rendered": rendered,
                "skipped": skipped,
                "total": total_tiles,
                "elapsed_s": round(total_elapsed, 3),
                "total_bytes": total_bytes,
            },
            enabled=events_on,
        )
    finally:
        gw.close()
        reset_blender_scene()


# =============================================================================
# CLI Entrypoint
# =============================================================================

def _parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Blender 5.3 Cycles Orthographic Top-Down Map Tile Renderer for The Isle"
    )
    ap.add_argument("--list-devices", action="store_true", help="Output JSON list of Cycles devices and exit 0")
    ap.add_argument("--scene", type=Path, default=None, help="Extracted scene directory (e.g. extracted/gateway)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for rendered tiles & manifest")
    ap.add_argument("--grid", type=int, default=4, help="Tile grid dimension NxN (e.g. 2, 4, 16, 38, 75)")
    ap.add_argument("--tile-size", type=int, default=1024, help="Square tile resolution in pixels (512, 1024, 2048)")
    ap.add_argument("--samples", type=int, default=64, help="Cycles samples per pixel on land/forest tiles")
    ap.add_argument("--ocean-samples", type=int, default=16, help="Cycles samples per pixel on pure deep-ocean tiles")
    ap.add_argument(
        "--preset",
        default="reference",
        choices=["reference", "golden_hour", "dramatic", "overcast"],
        help="Lighting & AgX tone preset",
    )
    ap.add_argument("--sun-elevation", type=float, default=None, help="Override sun elevation in degrees (2..89)")
    ap.add_argument("--sun-azimuth", type=float, default=None, help="Override sun azimuth in degrees (0=E,90=S,180=W,225=NW)")
    ap.add_argument("--exposure", type=float, default=None, help="Override AgX exposure in EV")
    ap.add_argument("--tiles", type=str, default=None, help="Optional tile filter: 'x,y' or 'x0,y0..x1,y1'")
    ap.add_argument("--resume", action="store_true", help="Skip tiles that already exist on disk")
    ap.add_argument("--device", type=str, default="auto", help="Cycles device ('auto', 'cpu', or exact device ID)")
    ap.add_argument("--block-size", type=int, default=4, help="Macro-block size K (KxK tiles per Cycles BVH build)")
    ap.add_argument("--shadow-pad", type=float, default=240.0, help="Shadow/GI padding border around macro-block (meters)")
    ap.add_argument("--save-blend", type=Path, default=None, help="Optionally save assembled scene as a .blend file")
    ap.add_argument("--textures", type=Path, default=None, help="Optional explicit PNG textures directory")
    grass_grp = ap.add_mutually_exclusive_group()
    grass_grp.add_argument("--grass", dest="grass", action="store_true", default=True, help="Enable high-zoom grass scatter")
    grass_grp.add_argument("--no-grass", dest="grass", action="store_false", help="Disable procedural grass scatter")
    ap.add_argument("--events-jsonl", action="store_true", help="Emit @@ISLE_EVENT@@ JSON-lines progress on stdout")
    return ap.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = _parse_args(argv)

    if args.list_devices:
        devices = probe_cycles_devices()
        recommended = next((d["id"] for d in devices if d.get("recommended")), "CPU")
        # Emit @@ISLE_EVENT@@ JSONL line so Studio UI and CLI callers both parse cleanly!
        emit_event(
            {
                "event": "devices",
                "selected": recommended,
                "devices": devices,
            },
            enabled=True,
        )
        return

    if args.scene is None or args.out is None:
        msg = "--scene and --out are required unless --list-devices is specified."
        emit_event({"event": "error", "message": msg}, enabled=bool(args.events_jsonl))
        print(f"Error: {msg}", file=sys.stderr)
        sys.exit(2)

    try:
        render_tile_grid(args)
    except Exception as exc:
        emit_event({"event": "error", "message": str(exc)}, enabled=bool(args.events_jsonl))
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
