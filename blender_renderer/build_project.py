#!/usr/bin/env python3
"""
Standalone .blend orthographic project builder for The Isle (Gateway).

Creates a clean, organized, ready-to-open Blender 5.3 Cycles orthographic scene
(e.g. blender_renderer/gateway_ortho.blend) with collections:
  Terrain, Ocean, Structures, Foliage, Water, Lighting, Camera_Ortho, _Prototypes

Run via:
  blender -b --factory-startup --python-exit-code 1 --python blender_renderer/build_project.py -- \
    --scene extracted/gateway --out blender_renderer/gateway_ortho.blend --preset reference
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure repo root is importable regardless of launch working directory (Linux + Windows).
_PKG_PARENT = str(Path(__file__).resolve().parent.parent)
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

import bpy

from blender_renderer.gpu_devices import configure_cycles_device, configure_cycles_render_settings
from blender_renderer.scene_loader import (
    GatewaySceneData,
    populate_block_scene,
    reset_blender_scene,
)
from blender_renderer.shader_library import setup_world_lighting

PRESETS_PATH = Path(__file__).resolve().parent / "presets.json"

NAMED_REGIONS_UV: dict[str, tuple[float, float, float]] = {
    # name: (center_u, center_v, span_m)
    "full": (0.500, 0.500, 12192.0),
    "dome": (0.468, 0.592, 1200.0),
    "volcano": (0.720, 0.275, 1400.0),
    "waterfalls": (0.785, 0.362, 1000.0),
    "delta": (0.465, 0.785, 2200.0),
    "dockyard": (0.915, 0.272, 1000.0),
    "highlands": (0.440, 0.375, 2000.0),
    "dam": (0.558, 0.278, 1200.0),
}


def load_preset_config(
    preset_name: str,
    sun_elevation: float | None = None,
    sun_azimuth: float | None = None,
    exposure: float | None = None,
) -> dict[str, Any]:
    presets = json.loads(PRESETS_PATH.read_text("utf-8"))
    if preset_name not in presets:
        raise ValueError(f"Unknown preset {preset_name!r}. Choices: {sorted(presets.keys())}")
    cfg = dict(presets[preset_name])
    if sun_elevation is not None:
        cfg["sun_elevation"] = float(sun_elevation)
    if sun_azimuth is not None:
        cfg["sun_azimuth"] = float(sun_azimuth)
    if exposure is not None:
        cfg["exposure"] = float(exposure)
    return cfg


def create_ortho_camera(
    scene: bpy.types.Scene,
    cam_col: bpy.types.Collection,
    center_bl_xy: tuple[float, float],
    ortho_scale_m: float,
    cam_z_m: float,
    name: str = "Camera_Ortho",
) -> bpy.types.Object:
    """Create a strictly top-down orthographic camera pointing straight along -Z."""
    cam_data = bpy.data.cameras.new(name)
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = float(ortho_scale_m)
    cam_data.sensor_fit = "AUTO"
    cam_data.clip_start = 1.0
    cam_data.clip_end = max(5000.0, float(cam_z_m) + 2500.0)

    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = (float(center_bl_xy[0]), float(center_bl_xy[1]), float(cam_z_m))
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    cam_col.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def add_lighting_reference_marker(
    lighting_col: bpy.types.Collection,
    center_bl_xy: tuple[float, float],
    cam_z_m: float,
    preset_name: str,
    cfg: dict[str, Any],
) -> bpy.types.Object:
    """Place a lightweight non-rendering sun-direction Empty inside Lighting for GUI inspection."""
    marker = bpy.data.objects.new(f"Sun_Rig_{preset_name}", None)
    marker.empty_display_type = "SINGLE_ARROW"
    marker.empty_display_size = 250.0
    marker.location = (center_bl_xy[0], center_bl_xy[1], cam_z_m * 0.75)
    az = math.radians(float(cfg["sun_azimuth"]))
    el = math.radians(float(cfg["sun_elevation"]))
    # Point arrow along incoming sun ray (from sun toward ground) in Blender RH coordinates.
    sx = -math.cos(el) * math.cos(az)
    sy = math.cos(el) * math.sin(az)
    sz = -math.sin(el)
    import mathutils
    marker.rotation_euler = mathutils.Vector((sx, sy, sz)).to_track_quat("Z", "Y").to_euler()
    marker["preset"] = preset_name
    marker["sun_elevation_deg"] = float(cfg["sun_elevation"])
    marker["sun_azimuth_deg"] = float(cfg["sun_azimuth"])
    marker["exposure"] = float(cfg["exposure"])
    lighting_col.objects.link(marker)
    return marker


def save_current_scene_as_blend(blend_path: Path) -> Path:
    """Save the active Blender scene as a compressed .blend file cleanly."""
    blend_path = Path(blend_path).resolve()
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)
    return blend_path


def build_project_blend(
    scene_dir: Path,
    out_blend: Path,
    preset: str = "reference",
    sun_elevation: float | None = None,
    sun_azimuth: float | None = None,
    exposure: float | None = None,
    samples: int = 64,
    resolution: int = 2048,
    region: str = "full",
    custom_bounds_ue: tuple[float, float, float, float] | None = None,
    device: str = "auto",
    enable_grass: bool = False,
    textures_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> Path:
    t0 = time.perf_counter()
    cfg = load_preset_config(preset, sun_elevation, sun_azimuth, exposure)
    gw = GatewaySceneData(scene_dir, tex_dir=textures_dir, enable_grass=enable_grass)

    try:
        if custom_bounds_ue is not None:
            x0_ue, y0_ue, x1_ue, y1_ue = custom_bounds_ue
        else:
            reg = region.lower()
            if reg not in NAMED_REGIONS_UV:
                raise ValueError(f"Unknown region {region!r}. Choices: {sorted(NAMED_REGIONS_UV.keys())}")
            cu, cv, span_m = NAMED_REGIONS_UV[reg]
            wx0, wy0 = gw.world_min_cm
            wx1, wy1 = gw.world_max_cm
            cx_ue = wx0 + cu * (wx1 - wx0)
            cy_ue = wy0 + cv * (wy1 - wy0)
            half_cm = min(span_m * 50.0, 0.5 * (wx1 - wx0))
            x0_ue = max(wx0, cx_ue - half_cm)
            x1_ue = min(wx1, cx_ue + half_cm)
            y0_ue = max(wy0, cy_ue - half_cm)
            y1_ue = min(wy1, cy_ue + half_cm)

        span_cm = max(x1_ue - x0_ue, y1_ue - y0_ue)
        span_m = span_cm * 0.01
        px_cm = span_cm / max(1, int(resolution))
        center_bl = (0.5 * (x0_ue + x1_ue) * 0.01, -0.5 * (y0_ue + y1_ue) * 0.01)
        cam_z_m = max(1200.0, gw.world_z_max_m + 450.0)

        if cache_dir is None:
            cache_dir = Path(out_blend).resolve().parent / ".cycles_cache"

        reset_blender_scene()
        scene = bpy.context.scene
        dev_info = configure_cycles_device(scene, device_spec=device, verbose=True)

        pad_m = 0.0 if span_m >= 11500.0 else 240.0
        stats = populate_block_scene(
            scene=scene,
            gw=gw,
            cache_dir=cache_dir,
            min_x_ue=x0_ue,
            min_y_ue=y0_ue,
            max_x_ue=x1_ue,
            max_y_ue=y1_ue,
            shadow_pad_m=pad_m,
            px_cm=px_cm,
            enable_grass=enable_grass,
            block_tag=f"proj_{region}",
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
        add_lighting_reference_marker(cols["Lighting"], center_bl, cam_z_m, preset, cfg)
        create_ortho_camera(scene, cols["Camera_Ortho"], center_bl, span_m, cam_z_m)

        configure_cycles_render_settings(
            scene=scene,
            width=resolution,
            height=resolution,
            samples=samples,
            exposure=float(cfg["exposure"]),
            look=str(cfg.get("look", "AgX - Medium High Contrast")),
            persistent_data=False,
            use_gpu=(dev_info["compute_device"] == "GPU"),
            texture_limit="1024" if px_cm > 180.0 else "2048",
        )

        saved = save_current_scene_as_blend(out_blend)
        sz_mb = saved.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[BuildProject] Saved {saved} ({sz_mb:.1f} MB) in {time.perf_counter() - t0:.2f}s "
            f"(region={region}, ortho_scale={span_m:.1f}m, preset={preset})"
        )
        return saved
    finally:
        gw.close()


def _parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build an organized Blender 5.3 Cycles orthographic .blend project for The Isle."
    )
    ap.add_argument("--scene", required=True, type=Path, help="Extracted scene directory (e.g. extracted/gateway)")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("blender_renderer/gateway_ortho.blend"),
        help="Destination .blend file path",
    )
    ap.add_argument("--preset", default="reference", choices=["reference", "golden_hour", "dramatic", "overcast"])
    ap.add_argument("--sun-elevation", type=float, default=None)
    ap.add_argument("--sun-azimuth", type=float, default=None)
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--tile-size", type=int, default=2048, help="Default render resolution in the .blend")
    ap.add_argument(
        "--region",
        default="full",
        choices=sorted(NAMED_REGIONS_UV.keys()),
        help="Region to frame and populate",
    )
    ap.add_argument("--bounds", type=str, default=None, help="Optional UE cm bounds 'x0,y0,x1,y1'")
    ap.add_argument("--device", default="auto", help="Cycles device ('auto', 'cpu', or device ID)")
    ap.add_argument("--textures", type=Path, default=None, help="Optional PNG textures directory")
    grass_grp = ap.add_mutually_exclusive_group()
    grass_grp.add_argument("--grass", dest="grass", action="store_true", default=False)
    grass_grp.add_argument("--no-grass", dest="grass", action="store_false")
    return ap.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = _parse_args(argv)
    custom_bounds = None
    if args.bounds:
        parts = [float(p.strip()) for p in args.bounds.split(",")]
        if len(parts) != 4:
            raise ValueError("--bounds must have 4 comma-separated UE cm floats: x0,y0,x1,y1")
        custom_bounds = (parts[0], parts[1], parts[2], parts[3])

    build_project_blend(
        scene_dir=args.scene,
        out_blend=args.out,
        preset=args.preset,
        sun_elevation=args.sun_elevation,
        sun_azimuth=args.sun_azimuth,
        exposure=args.exposure,
        samples=args.samples,
        resolution=args.tile_size,
        region=args.region,
        custom_bounds_ue=custom_bounds,
        device=args.device,
        enable_grass=args.grass,
        textures_dir=args.textures,
    )


if __name__ == "__main__":
    main()
