"""
Cycles PBR shader library for The Isle (Gateway) orthographic top-down rendering.

Highlights:
- Pure-Python fast 8-bit & 16-bit PNG writer (zero PIL dependency inside Blender).
- Automatic texture discovery from exported PNGs with lossless fallback to extracted
  ITEX (.tex) binary textures.
- 100% world-space deterministic shading (zero screen-space or camera-relative terms)
  so adjacent orthographic tiles and macro-blocks stitch with invisible seams.
- Authentic 9-layer UE5 biome landscape + dual-scale triplanar cliff shader + wet shore.
- Global 16-bit heightmap & 3-channel bathymetric ocean depth shader with Beer-Lambert
  shallow translucency, shadow-ray transmission (sunlit seabeds & riverbeds!), ripples,
  and shoreline surf foam.
- Physically calibrated foliage translucency, mossy rock tops, Dome vertex-colored steel/
  concrete & smoky architectural glass, waterfalls, rivers, lakes, swamps, and mud.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import bpy
import numpy as np

INVALID_ID = 0xFFFFFFFF
TEX_MAGIC = b"ITEX"


# =============================================================================
# Fast Pure-Python PNG Writer (8-bit Gray/RGB/RGBA & 16-bit Grayscale)
# =============================================================================

def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + ctype
        + payload
        + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
    )


def save_png_np(path: Path, arr: np.ndarray, compress_level: int = 1) -> None:
    """Save HxW (uint8/uint16 gray), HxWx3 (uint8 RGB), or HxWx4 (uint8 RGBA) array as PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if arr.ndim == 2 and arr.dtype == np.uint16:
        h, w = arr.shape
        bit_depth = 16
        color_type = 0
        raw = np.ascontiguousarray(arr, dtype=">u2").view(np.uint8).reshape(h, w * 2)
        rows = np.empty((h, w * 2 + 1), dtype=np.uint8)
        rows[:, 0] = 0
        rows[:, 1:] = raw
    else:
        if arr.ndim == 2:
            h, w = arr.shape
            color_type = 0
            c = 1
        elif arr.ndim == 3 and arr.shape[2] == 3:
            h, w, c = arr.shape
            color_type = 2
        elif arr.ndim == 3 and arr.shape[2] == 4:
            h, w, c = arr.shape
            color_type = 6
        else:
            raise ValueError(f"Unsupported PNG array shape {arr.shape} / dtype {arr.dtype}")
        bit_depth = 8
        u8 = np.ascontiguousarray(arr, dtype=np.uint8).reshape(h, w * c)
        rows = np.empty((h, w * c + 1), dtype=np.uint8)
        rows[:, 0] = 0
        rows[:, 1:] = u8

    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(rows.tobytes(), compress_level))
        + _png_chunk(b"IEND", b"")
    )
    tmp = path.with_suffix(".tmp.png")
    tmp.write_bytes(png)
    tmp.replace(path)


def convert_itex_to_png(tex_path: Path, out_png: Path) -> bool:
    """Decode an extracted ITEX binary texture (RGBA8) and cache it as PNG."""
    if out_png.exists():
        return True
    if not tex_path.exists():
        return False
    data = tex_path.read_bytes()
    if len(data) < 24 or data[0:4] != TEX_MAGIC:
        return False
    _magic, _ver, width, height, _is_srgb, _res = struct.unpack_from("<4s5I", data, 0)
    expected = width * height * 4
    if width == 0 or height == 0 or len(data) < 24 + expected:
        return False
    rgba = np.frombuffer(data, dtype=np.uint8, count=expected, offset=24).reshape(height, width, 4)
    save_png_np(out_png, rgba, compress_level=1)
    return True


def _box_blur_2d(img: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Fast separable box blur using cumulative sums (approx Gaussian when passes>=2)."""
    if radius <= 0:
        return img.astype(np.float32, copy=True)
    out = img.astype(np.float32, copy=True)
    for _ in range(passes):
        # Horizontal pass
        pad_x = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
        cs = np.cumsum(pad_x, axis=1, dtype=np.float64)
        cs = np.pad(cs, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
        w = out.shape[1]
        out = ((cs[:, 2 * radius + 1 : 2 * radius + 1 + w] - cs[:, :w]) / (2 * radius + 1)).astype(np.float32)
        # Vertical pass
        pad_y = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        cs = np.cumsum(pad_y, axis=0, dtype=np.float64)
        cs = np.pad(cs, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
        h = out.shape[0]
        out = ((cs[2 * radius + 1 : 2 * radius + 1 + h, :] - cs[:h, :]) / (2 * radius + 1)).astype(np.float32)
    return out


# =============================================================================
# Global Bathymetric Ocean Depth & 16-bit Terrain Height Map Cache
# =============================================================================

def ensure_global_water_maps(gw: Any, cache_dir: Path) -> dict[str, Any]:
    """
    Create cached global 4096x4096 ocean depth RGB PNG and 16-bit terrain height PNG.
    Covers the exact full landscape grid so every macro-block samples identical water
    optics across tile boundaries.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    ocean_png = cache_dir / "ocean_depth_4096.png"
    height_png = cache_dir / "global_height_4096.png"
    meta_path = cache_dir / "global_water_maps.meta"

    size = 4096
    z_min_m = float((gw.origin_z + ((0.0 - 32768.0) / 128.0) * gw.scale_z) * 0.01)
    z_max_m = float((gw.origin_z + ((65535.0 - 32768.0) / 128.0) * gw.scale_z) * 0.01)
    expected_sig = f"v3|{gw.gw}|{gw.gh}|{gw.ocean_z_m:.3f}|{z_min_m:.3f}|{z_max_m:.3f}"

    if ocean_png.exists() and height_png.exists() and meta_path.exists():
        if meta_path.read_text("utf-8").strip() == expected_sig:
            return {
                "ocean_depth_png": ocean_png,
                "global_height_png": height_png,
                "z_min_m": z_min_m,
                "z_max_m": z_max_m,
            }

    ys = np.linspace(0, gw.gh - 1, size).astype(np.int32)
    xs = np.linspace(0, gw.gw - 1, size).astype(np.int32)
    h16 = np.ascontiguousarray(gw.hm[np.ix_(ys, xs)])

    # 1. Exact 16-bit global heightmap (used by inland rivers, lakes, swamps for exact seabed depth!)
    save_png_np(height_png, h16, compress_level=1)

    # 2. 3-channel bathymetric ocean depth map:
    #    R = local depth_m non-linear (extra detail in 0..8m coastal reefs & beaches)
    #    G = smoothed wide-shelf depth (matches rt_water.wgsl 120m + 280m Gaussian halo)
    #    B = Beer-Lambert shallow clarity transmission exp(-depth_m * 0.44)
    z_m = (gw.origin_z + ((h16.astype(np.float32) - 32768.0) / 128.0) * gw.scale_z) * 0.01
    depth_m = np.clip(gw.ocean_z_m - z_m, 0.0, 48.0)

    # Downsample to 1024 for fast wide-shelf blur, then upsample smoothly back to 4096
    sub_z = np.minimum(z_m[::4, ::4], gw.ocean_z_m)
    px_m_1k = gw.world_span_x_m / 1024.0
    r1 = max(2, int(round(120.0 / max(px_m_1k, 1.0))))
    r2 = max(4, int(round(280.0 / max(px_m_1k, 1.0))))
    b1 = _box_blur_2d(sub_z, r1, passes=2)
    b2 = _box_blur_2d(sub_z, r2, passes=2)
    avg_sub_z = b1 * 0.55 + b2 * 0.45
    # Bilinear upsample 1024 -> 4096
    smooth_z = np.repeat(np.repeat(avg_sub_z, 4, axis=0), 4, axis=1)
    smooth_z = _box_blur_2d(smooth_z, 3, passes=1)
    smooth_depth_m = np.clip(gw.ocean_z_m - smooth_z, 0.0, 48.0)

    r_ch = np.clip(np.power(depth_m / 34.0, 0.62) * 255.0, 0.0, 255.0).astype(np.uint8)
    g_ch = np.clip(np.power(smooth_depth_m / 36.0, 0.64) * 255.0, 0.0, 255.0).astype(np.uint8)
    # Shallow reef transparency (reveals 0..2.5m submerged sandbars cleanly while 4m+ goes rich marine teal!)
    b_ch = np.clip(np.exp(-depth_m * 0.68) * 255.0, 0.0, 255.0).astype(np.uint8)

    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
    save_png_np(ocean_png, rgb, compress_level=1)
    meta_path.write_text(expected_sig, "utf-8")

    return {
        "ocean_depth_png": ocean_png,
        "global_height_png": height_png,
        "z_min_m": z_min_m,
        "z_max_m": z_max_m,
    }


# =============================================================================
# MaterialLibrary: UE5 Material & Texture Graph Builder for Cycles
# =============================================================================

class MaterialLibrary:
    def __init__(
        self,
        gw: Any,
        tex_png_dirs: list[Path],
        cache_dir: Path,
        water_maps: dict[str, Any],
    ) -> None:
        self.gw = gw
        self.tex_png_dirs = [p for p in tex_png_dirs if p is not None]
        self.cache_dir = cache_dir
        self.itex_cache_dir = cache_dir / "itex_png"
        self.water_maps = water_maps
        self.images: dict[tuple[int, str, bool], bpy.types.Image] = {}
        self.path_images: dict[tuple[str, str, bool], bpy.types.Image] = {}
        self.materials: dict[int, bpy.types.Material] = {}

    def _resolve_tex_png(self, tex_id: int) -> Path | None:
        fname = f"t_{tex_id:06d}.png"
        for d in self.tex_png_dirs:
            cand = d / fname
            if cand.exists():
                return cand
        # Fallback: decode extracted/gateway/textures/t_XXXXXX.tex into PNG cache.
        itex_path = self.gw.scene_dir / "textures" / f"t_{tex_id:06d}.tex"
        if itex_path.exists():
            cached = self.itex_cache_dir / fname
            if convert_itex_to_png(itex_path, cached):
                return cached
        return None

    def get_tex(
        self,
        tex_id: int,
        colorspace: str = "sRGB",
        channel_packed: bool = False,
    ) -> bpy.types.Image | None:
        if tex_id == INVALID_ID:
            return None
        key = (tex_id, colorspace, channel_packed)
        if key in self.images:
            return self.images[key]
        png_path = self._resolve_tex_png(tex_id)
        if png_path is None:
            return None
        img = bpy.data.images.load(str(png_path), check_existing=False)
        img.name = f"t_{tex_id:06d}_{colorspace}"
        img.colorspace_settings.name = colorspace
        if channel_packed:
            img.alpha_mode = "CHANNEL_PACKED"
        self.images[key] = img
        return img

    def get_path_img(
        self,
        path: Path,
        colorspace: str = "Non-Color",
        channel_packed: bool = True,
    ) -> bpy.types.Image:
        key = (str(path), colorspace, channel_packed)
        if key in self.path_images:
            return self.path_images[key]
        img = bpy.data.images.load(str(path), check_existing=False)
        img.colorspace_settings.name = colorspace
        if channel_packed:
            img.alpha_mode = "CHANNEL_PACKED"
        self.path_images[key] = img
        return img

    # -------------------------------------------------------------------------
    # Node Graph Utilities
    # -------------------------------------------------------------------------

    def _add_normal_map(self, nt, tex_img, uv_socket, strength: float = 1.0, flip_y: bool = True):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = tex_img
        if uv_socket is not None:
            nt.links.new(uv_socket, tex.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = strength
        if flip_y:
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            inv_g = nt.nodes.new("ShaderNodeMath")
            inv_g.operation = "SUBTRACT"
            inv_g.inputs[0].default_value = 1.0
            comb = nt.nodes.new("ShaderNodeCombineColor")
            nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
            nt.links.new(sep.outputs["Green"], inv_g.inputs[1])
            nt.links.new(inv_g.outputs["Value"], comb.inputs["Green"])
            nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
            nt.links.new(comb.outputs["Color"], nmap.inputs["Color"])
        else:
            nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
        return nmap.outputs["Normal"]

    def _desaturate(self, nt, color_sock, desat_amt: float):
        if desat_amt <= 0.005:
            return color_sock
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = max(0.0, 1.0 - desat_amt)
        nt.links.new(color_sock, hsv.inputs["Color"])
        return hsv.outputs["Color"]

    def _mix_color(self, nt, blend_type: str, factor, col_a, col_b, clamp_result: bool = False):
        m = nt.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = blend_type
        m.clamp_factor = True
        m.clamp_result = clamp_result
        if isinstance(factor, (int, float)):
            m.inputs["Factor"].default_value = float(factor)
        else:
            nt.links.new(factor, m.inputs["Factor"])
        if isinstance(col_a, (tuple, list)):
            m.inputs[6].default_value = tuple(col_a)
        else:
            nt.links.new(col_a, m.inputs[6])
        if isinstance(col_b, (tuple, list)):
            m.inputs[7].default_value = tuple(col_b)
        else:
            nt.links.new(col_b, m.inputs[7])
        return m.outputs[2]

    def _world_uv_node(self, nt, pos_sock):
        """Map Blender world XY meters to landscape normalized UV [0..1] (N=1, S=0, W=0, E=1)."""
        mp = nt.nodes.new("ShaderNodeMapping")
        inv_sx = 1.0 / max(1.0, self.gw.world_span_x_m)
        inv_sy = 1.0 / max(1.0, self.gw.world_span_y_m)
        # In Blender meters: X in [origin_x_m .. origin_x_m + span_x], Y in [bl_y_min_m .. bl_y_max_m]
        mp.vector_type = "POINT"
        # Mapping applies Scale then Location in Blender's POINT mode? Wait: Blender POINT does
        # Scale -> Rotate -> Translate! So Location must be -origin * scale!
        mp.inputs["Scale"].default_value = (inv_sx, inv_sy, 1.0)
        mp.inputs["Location"].default_value = (
            -self.gw.bl_x_min_m * inv_sx,
            -self.gw.bl_y_min_m * inv_sy,
            0.0,
        )
        nt.links.new(pos_sock, mp.inputs["Vector"])
        return mp.outputs["Vector"]

    def _seabed_depth_socket(self, nt, pos_sock):
        """Compute exact physical water depth in meters from global 16-bit terrain heightmap."""
        uv_sock = self._world_uv_node(nt, pos_sock)
        h_tex = nt.nodes.new("ShaderNodeTexImage")
        h_tex.image = self.get_path_img(
            self.water_maps["global_height_png"],
            colorspace="Non-Color",
            channel_packed=False,
        )
        h_tex.extension = "EXTEND"
        nt.links.new(uv_sock, h_tex.inputs["Vector"])

        z_min_m = float(self.water_maps["z_min_m"])
        z_max_m = float(self.water_maps["z_max_m"])
        z_span = z_max_m - z_min_m

        # seabed_z_m = z_min_m + h_tex * z_span
        mul_z = nt.nodes.new("ShaderNodeMath")
        mul_z.operation = "MULTIPLY_ADD"
        nt.links.new(h_tex.outputs["Color"], mul_z.inputs[0])
        mul_z.inputs[1].default_value = z_span
        mul_z.inputs[2].default_value = z_min_m

        psep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(pos_sock, psep.inputs["Vector"])

        sub_d = nt.nodes.new("ShaderNodeMath")
        sub_d.operation = "SUBTRACT"
        nt.links.new(psep.outputs["Z"], sub_d.inputs[0])
        nt.links.new(mul_z.outputs["Value"], sub_d.inputs[1])

        max_d = nt.nodes.new("ShaderNodeMath")
        max_d.operation = "MAXIMUM"
        nt.links.new(sub_d.outputs["Value"], max_d.inputs[0])
        max_d.inputs[1].default_value = 0.0
        return max_d.outputs["Value"]

    # -------------------------------------------------------------------------
    # Main Per-Material Builder
    # -------------------------------------------------------------------------

    def get_material(self, mat_id: int) -> bpy.types.Material:
        if mat_id in self.materials:
            return self.materials[mat_id]

        m = self.gw.mat_by_id.get(mat_id)
        short_name = ""
        if m is not None and m.get("Path"):
            short_name = "_" + m["Path"].rsplit("/", 1)[-1].split(".")[0][:32]
        mat = bpy.data.materials.new(name=f"M_{mat_id:04d}{short_name}")
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        if m is None or m.get("SkipRender", False):
            trans = nt.nodes.new("ShaderNodeBsdfTransparent")
            nt.links.new(trans.outputs["BSDF"], out.inputs["Surface"])
            self.materials[mat_id] = mat
            return mat

        water_kind = int(m.get("WaterKind", 0))
        if water_kind != 0:
            self._build_water_material(nt, out, m, water_kind)
            self.materials[mat_id] = mat
            return mat

        if m.get("IsGlass", False):
            self._build_glass_material(nt, out, m)
            self.materials[mat_id] = mat
            return mat

        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        is_foliage = bool(m.get("IsFoliage", False))
        is_rock = bool(m.get("IsRock", False))
        blend_mode = int(m.get("BlendMode", 0))
        uv_scale_x = float(m.get("UvScale", 1.0)) or 1.0
        uv_scale_y = float(m.get("UvScaleY", 0.0)) or uv_scale_x
        world_aligned_cm = float(m.get("WorldAlignedCm", 0.0))

        tc = nt.nodes.new("ShaderNodeTexCoord")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        uv0_sock = tc.outputs["UV"]
        if world_aligned_cm > 1.0:
            mp = nt.nodes.new("ShaderNodeMapping")
            s = 100.0 / world_aligned_cm
            mp.inputs["Scale"].default_value = (s, s, s)
            nt.links.new(geom.outputs["Position"], mp.inputs["Vector"])
            uv_sock = mp.outputs["Vector"]
            use_box = True
        elif abs(uv_scale_x - 1.0) > 1e-4 or abs(uv_scale_y - 1.0) > 1e-4:
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (uv_scale_x, uv_scale_y, 1.0)
            nt.links.new(uv0_sock, mp.inputs["Vector"])
            uv_sock = mp.outputs["Vector"]
            use_box = False
        else:
            uv_sock = uv0_sock
            use_box = False

        # Calibrate UE5 rock/concrete >1.35 tints for physically based Cycles sunlight
        bc_raw = m.get("BaseColor", [1.0, 1.0, 1.0, 1.0])
        rock_scale = 0.72 if is_rock else (0.86 if float(bc_raw[0]) > 1.35 else 1.0)
        base_tint = (
            max(0.0, min(1.30, float(bc_raw[0]) * rock_scale)),
            max(0.0, min(1.30, float(bc_raw[1]) * rock_scale)),
            max(0.0, min(1.30, float(bc_raw[2]) * rock_scale)),
            1.0,
        )

        # Deterministic per-instance color variation (Dockyard containers / varied props)
        var_col = m.get("VariationColor", [0.5, 0.5, 0.5, 0.0])
        tint_sock = None
        if len(var_col) >= 4 and float(var_col[3]) < -0.5:
            attr_r = nt.nodes.new("ShaderNodeAttribute")
            attr_r.attribute_type = "INSTANCER"
            attr_r.attribute_name = "inst_rand"
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.interpolation_type = "SMOOTHSTEP"
            mr.inputs["From Min"].default_value = 0.18
            mr.inputs["From Max"].default_value = 0.82
            mr.inputs["To Min"].default_value = 0.0
            mr.inputs["To Max"].default_value = 1.0
            nt.links.new(attr_r.outputs["Fac"], mr.inputs["Value"])
            tint_sock = self._mix_color(
                nt,
                "MIX",
                mr.outputs["Result"],
                base_tint,
                (float(var_col[0]), float(var_col[1]), float(var_col[2]), 1.0),
            )

        use_opacity = bool(m.get("UseOpacity", False)) or blend_mode == 1
        bc_tex_id = int(m.get("BaseColorTex", INVALID_ID))
        # Use CHANNEL_PACKED for alpha-masked textures so RGB bleed stays crisp without black halos!
        bc_img = self.get_tex(
            bc_tex_id,
            "sRGB",
            channel_packed=bool(use_opacity and m.get("BaseColorHasAlpha", False)),
        )
        bc_node = None
        if bc_img is not None:
            bc_node = nt.nodes.new("ShaderNodeTexImage")
            bc_node.image = bc_img
            if use_box:
                bc_node.projection = "BOX"
                bc_node.projection_blend = 0.25
            nt.links.new(uv_sock, bc_node.inputs["Vector"])
            albedo_sock = bc_node.outputs["Color"]
        else:
            rgb = nt.nodes.new("ShaderNodeRGB")
            rgb.outputs["Color"].default_value = base_tint
            albedo_sock = rgb.outputs["Color"]

        desat = float(m.get("Desaturation", 0.0))
        if bc_img is not None:
            if is_foliage:
                albedo_sock = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, tint_sock or base_tint)
                albedo_sock = self._desaturate(nt, albedo_sock, desat)
            else:
                albedo_sock = self._desaturate(nt, albedo_sock, desat)
                albedo_sock = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, tint_sock or base_tint)

        # World-space organic canopy / foliage color variation (100% tile-seamless!)
        if len(var_col) >= 4 and float(var_col[3]) > 1.0:
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 100.0 / max(50.0, float(var_col[3]))
            noise.inputs["Detail"].default_value = 3.0
            nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])
            vc_rgb = (
                max(0.45, min(1.45, float(var_col[0]) * 1.85)),
                max(0.45, min(1.45, float(var_col[1]) * 1.85)),
                max(0.45, min(1.45, float(var_col[2]) * 1.85)),
                1.0,
            )
            var_mr = nt.nodes.new("ShaderNodeMapRange")
            var_mr.interpolation_type = "SMOOTHSTEP"
            var_mr.inputs["From Min"].default_value = 0.32
            var_mr.inputs["From Max"].default_value = 0.78
            var_mr.inputs["To Min"].default_value = 0.0
            var_mr.inputs["To Max"].default_value = 0.48
            nt.links.new(noise.outputs["Fac"], var_mr.inputs["Value"])
            albedo_sock = self._mix_color(nt, "MULTIPLY", var_mr.outputs["Result"], albedo_sock, vc_rgb)

        if is_foliage:
            # Vibrant sunlit tropical canopy variation matching Gateway reference greens!
            fn_macro = nt.nodes.new("ShaderNodeTexNoise")
            fn_macro.inputs["Scale"].default_value = 0.045
            fn_macro.inputs["Detail"].default_value = 3.0
            nt.links.new(geom.outputs["Position"], fn_macro.inputs["Vector"])
            canopy_tint = self._mix_color(
                nt,
                "MIX",
                fn_macro.outputs["Fac"],
                (1.04, 1.16, 0.94, 1.0),
                (1.26, 1.24, 0.90, 1.0),
            )
            albedo_sock = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, canopy_tint)

        # Roughness, Metallic, AO from ORM texture
        base_rough = max(0.08, min(1.0, float(m.get("Roughness", 0.85))))
        base_metal = max(0.0, min(1.0, float(m.get("Metallic", 0.0))))
        rough_sock = None
        metal_sock = None
        ao_sock = None

        orm_tex_id = int(m.get("OrmTex", INVALID_ID))
        orm_layout = int(m.get("OrmLayout", 0))
        orm_img = self.get_tex(orm_tex_id, "Non-Color", channel_packed=True) if orm_layout != 0 else None
        if orm_img is not None:
            orm_n = nt.nodes.new("ShaderNodeTexImage")
            orm_n.image = orm_img
            if use_box:
                orm_n.projection = "BOX"
                orm_n.projection_blend = 0.25
            nt.links.new(uv_sock, orm_n.inputs["Vector"])
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(orm_n.outputs["Color"], sep.inputs["Color"])
            r_c, g_c, b_c = sep.outputs["Red"], sep.outputs["Green"], sep.outputs["Blue"]

            if orm_layout == 1:        # ORM
                ao_sock, rough_sock, metal_sock = r_c, g_c, b_c
            elif orm_layout == 2:      # RMA
                rough_sock, metal_sock, ao_sock = r_c, g_c, b_c
            elif orm_layout == 3:      # ROM
                rough_sock, ao_sock, metal_sock = r_c, g_c, b_c
            elif orm_layout == 4:      # RSM
                rough_sock, metal_sock = r_c, b_c
            elif orm_layout in (5, 6): # MRA / MRO
                metal_sock, rough_sock, ao_sock = r_c, g_c, b_c
            elif orm_layout in (7, 8): # SRM / HRM
                rough_sock, metal_sock = g_c, b_c
            elif orm_layout in (9, 11):# MRH / MRS
                metal_sock, rough_sock = r_c, g_c
            elif orm_layout == 10:     # SHR (M_MasterRock)
                rough_sock = b_c

        # Multi-layer UE5 materials (Rocks, Sanctuary Dome, Modular Buildings, Regional Cliffs)
        ml_kind = int(m.get("MultiLayerKind", 0))
        lb_img = self.get_tex(int(m.get("LayerBTex", INVALID_ID)), "sRGB")
        lc_img = self.get_tex(int(m.get("LayerCTex", INVALID_ID)), "sRGB")
        mk_img = self.get_tex(int(m.get("MaskTex", INVALID_ID)), "Non-Color", channel_packed=True)
        lb_col = m.get("LayerBColor", [1.0, 1.0, 1.0, 1.0])
        lc_col = m.get("LayerCColor", [1.0, 1.0, 1.0, 1.0])

        if ml_kind == 1 and mk_img is not None:
            # M_RockShader: R=LayerB detail, G=crevice dirt (LayerC), B=baked mesh AO
            mk_n = nt.nodes.new("ShaderNodeTexImage")
            mk_n.image = mk_img
            nt.links.new(uv0_sock, mk_n.inputs["Vector"])
            msep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(mk_n.outputs["Color"], msep.inputs["Color"])

            if lb_img is not None:
                lb_n = nt.nodes.new("ShaderNodeTexImage")
                lb_n.image = lb_img
                lbm = nt.nodes.new("ShaderNodeMapping")
                tb = float(lb_col[3]) if len(lb_col) >= 4 and float(lb_col[3]) > 0.01 else 1.0
                lbm.inputs["Scale"].default_value = (tb, tb, 1.0)
                nt.links.new(uv0_sock, lbm.inputs["Vector"])
                nt.links.new(lbm.outputs["Vector"], lb_n.inputs["Vector"])
                b_tinted = self._mix_color(
                    nt,
                    "MULTIPLY",
                    1.0,
                    lb_n.outputs["Color"],
                    (
                        float(lb_col[0]) * base_tint[0],
                        float(lb_col[1]) * base_tint[1],
                        float(lb_col[2]) * base_tint[2],
                        1.0,
                    ),
                )
                bw = nt.nodes.new("ShaderNodeMapRange")
                bw.interpolation_type = "SMOOTHSTEP"
                bw.inputs["From Min"].default_value = 0.15
                bw.inputs["From Max"].default_value = 0.78
                bw.inputs["To Min"].default_value = 0.0
                bw.inputs["To Max"].default_value = 0.62
                nt.links.new(msep.outputs["Red"], bw.inputs["Value"])
                albedo_sock = self._mix_color(nt, "MIX", bw.outputs["Result"], albedo_sock, b_tinted)

            if lc_img is not None:
                lc_n = nt.nodes.new("ShaderNodeTexImage")
                lc_n.image = lc_img
                lcm = nt.nodes.new("ShaderNodeMapping")
                tc_s = float(lc_col[3]) if len(lc_col) >= 4 and float(lc_col[3]) > 0.01 else 1.0
                lcm.inputs["Scale"].default_value = (tc_s, tc_s, 1.0)
                nt.links.new(uv0_sock, lcm.inputs["Vector"])
                nt.links.new(lcm.outputs["Vector"], lc_n.inputs["Vector"])
                c_tinted = self._mix_color(
                    nt,
                    "MULTIPLY",
                    1.0,
                    lc_n.outputs["Color"],
                    (float(lc_col[0]), float(lc_col[1]), float(lc_col[2]), 1.0),
                )
                dw = nt.nodes.new("ShaderNodeMath")
                dw.operation = "MULTIPLY"
                dw.inputs[1].default_value = 0.52
                nt.links.new(msep.outputs["Green"], dw.inputs[0])
                albedo_sock = self._mix_color(nt, "MIX", dw.outputs["Value"], albedo_sock, c_tinted)

            ao_remap = nt.nodes.new("ShaderNodeMapRange")
            ao_remap.inputs["To Min"].default_value = 0.56
            ao_remap.inputs["To Max"].default_value = 1.0
            nt.links.new(msep.outputs["Blue"], ao_remap.inputs["Value"])
            albedo_sock = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, ao_remap.outputs["Result"])

        elif ml_kind == 2:
            # M_MasterModularBuilding_V2 (Sanctuary Dome & Hangars):
            # Vertex color R=base concrete, G=concrete2, B=dark steel (guarded when Col is white or absent!)
            vcol = nt.nodes.new("ShaderNodeVertexColor")
            vcol.layer_name = "Col"
            vsep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(vcol.outputs["Color"], vsep.inputs["Color"])

            # Gate: only blend when (R + G + B) < 2.85 (avoids white unpainted meshes mixing 100%)
            rg_sum = nt.nodes.new("ShaderNodeMath")
            rg_sum.operation = "ADD"
            nt.links.new(vsep.outputs["Red"], rg_sum.inputs[0])
            nt.links.new(vsep.outputs["Green"], rg_sum.inputs[1])
            rgb_sum = nt.nodes.new("ShaderNodeMath")
            rgb_sum.operation = "ADD"
            nt.links.new(rg_sum.outputs["Value"], rgb_sum.inputs[0])
            nt.links.new(vsep.outputs["Blue"], rgb_sum.inputs[1])
            vc_gate = nt.nodes.new("ShaderNodeMath")
            vc_gate.operation = "LESS_THAN"
            nt.links.new(rgb_sum.outputs["Value"], vc_gate.inputs[0])
            vc_gate.inputs[1].default_value = 2.85

            # inv_r = 1 - R * 0.80
            r_mul = nt.nodes.new("ShaderNodeMath")
            r_mul.operation = "MULTIPLY_ADD"
            nt.links.new(vsep.outputs["Red"], r_mul.inputs[0])
            r_mul.inputs[1].default_value = -0.80
            r_mul.inputs[2].default_value = 1.0
            r_mul.use_clamp = True

            if lb_img is not None:
                lb_n = nt.nodes.new("ShaderNodeTexImage")
                lb_n.image = lb_img
                lbm = nt.nodes.new("ShaderNodeMapping")
                tg = float(lb_col[3]) if len(lb_col) >= 4 and float(lb_col[3]) > 0.01 else 1.0
                lbm.inputs["Scale"].default_value = (tg, tg, 1.0)
                nt.links.new(uv0_sock, lbm.inputs["Vector"])
                nt.links.new(lbm.outputs["Vector"], lb_n.inputs["Vector"])
                g_col = self._mix_color(
                    nt,
                    "MULTIPLY",
                    1.0,
                    lb_n.outputs["Color"],
                    (float(lb_col[0]), float(lb_col[1]), float(lb_col[2]), 1.0),
                )
                wg1 = nt.nodes.new("ShaderNodeMath")
                wg1.operation = "MULTIPLY"
                nt.links.new(vsep.outputs["Green"], wg1.inputs[0])
                nt.links.new(r_mul.outputs["Value"], wg1.inputs[1])
                wg = nt.nodes.new("ShaderNodeMath")
                wg.operation = "MULTIPLY"
                wg.use_clamp = True
                nt.links.new(wg1.outputs["Value"], wg.inputs[0])
                nt.links.new(vc_gate.outputs["Value"], wg.inputs[1])
                albedo_sock = self._mix_color(nt, "MIX", wg.outputs["Value"], albedo_sock, g_col)

            if lc_img is not None:
                lc_n = nt.nodes.new("ShaderNodeTexImage")
                lc_n.image = lc_img
                lcm = nt.nodes.new("ShaderNodeMapping")
                tb = float(lc_col[3]) if len(lc_col) >= 4 and float(lc_col[3]) > 0.01 else 1.0
                lcm.inputs["Scale"].default_value = (tb, tb, 1.0)
                nt.links.new(uv0_sock, lcm.inputs["Vector"])
                nt.links.new(lcm.outputs["Vector"], lc_n.inputs["Vector"])
                b_col = self._mix_color(
                    nt,
                    "MULTIPLY",
                    1.0,
                    lc_n.outputs["Color"],
                    (float(lc_col[0]), float(lc_col[1]), float(lc_col[2]), 1.0),
                )
                wb1 = nt.nodes.new("ShaderNodeMath")
                wb1.operation = "MULTIPLY"
                nt.links.new(vsep.outputs["Blue"], wb1.inputs[0])
                nt.links.new(r_mul.outputs["Value"], wb1.inputs[1])
                wb = nt.nodes.new("ShaderNodeMath")
                wb.operation = "MULTIPLY"
                wb.use_clamp = True
                nt.links.new(wb1.outputs["Value"], wb.inputs[0])
                nt.links.new(vc_gate.outputs["Value"], wb.inputs[1])
                albedo_sock = self._mix_color(nt, "MIX", wb.outputs["Value"], albedo_sock, b_col)

                # Dark steel panels get realistic lower roughness & subtle metallic sheen
                r_steel = nt.nodes.new("ShaderNodeMix")
                r_steel.data_type = "FLOAT"
                nt.links.new(wb.outputs["Value"], r_steel.inputs["Factor"])
                if rough_sock is not None:
                    nt.links.new(rough_sock, r_steel.inputs[2])
                else:
                    r_steel.inputs[2].default_value = base_rough
                r_steel.inputs[3].default_value = 0.36
                rough_sock = r_steel.outputs[0]

                m_steel = nt.nodes.new("ShaderNodeMix")
                m_steel.data_type = "FLOAT"
                nt.links.new(wb.outputs["Value"], m_steel.inputs["Factor"])
                if metal_sock is not None:
                    nt.links.new(metal_sock, m_steel.inputs[2])
                else:
                    m_steel.inputs[2].default_value = base_metal
                m_steel.inputs[3].default_value = 0.25
                metal_sock = m_steel.outputs[0]

            if mk_img is not None:
                dm_mp = nt.nodes.new("ShaderNodeMapping")
                dm_mp.inputs["Scale"].default_value = (0.018, 0.018, 1.0)
                nt.links.new(geom.outputs["Position"], dm_mp.inputs["Vector"])
                dm_n = nt.nodes.new("ShaderNodeTexImage")
                dm_n.image = mk_img
                nt.links.new(dm_mp.outputs["Vector"], dm_n.inputs["Vector"])
                dm_mr = nt.nodes.new("ShaderNodeMapRange")
                dm_mr.inputs["To Min"].default_value = 0.88
                dm_mr.inputs["To Max"].default_value = 1.05
                nt.links.new(dm_n.outputs["Color"], dm_mr.inputs["Value"])
                albedo_sock = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, dm_mr.outputs["Result"])

        elif ml_kind == 3:
            # M_Buildings_Master vertex-painted roads/bridges/walls (R=LayerB, B=LayerC)
            vcol = nt.nodes.new("ShaderNodeVertexColor")
            vcol.layer_name = "Col"
            vsep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(vcol.outputs["Color"], vsep.inputs["Color"])
            rg_sum = nt.nodes.new("ShaderNodeMath")
            rg_sum.operation = "ADD"
            nt.links.new(vsep.outputs["Red"], rg_sum.inputs[0])
            nt.links.new(vsep.outputs["Green"], rg_sum.inputs[1])
            rgb_sum = nt.nodes.new("ShaderNodeMath")
            rgb_sum.operation = "ADD"
            nt.links.new(rg_sum.outputs["Value"], rgb_sum.inputs[0])
            nt.links.new(vsep.outputs["Blue"], rgb_sum.inputs[1])
            vc_gate = nt.nodes.new("ShaderNodeMath")
            vc_gate.operation = "LESS_THAN"
            nt.links.new(rgb_sum.outputs["Value"], vc_gate.inputs[0])
            vc_gate.inputs[1].default_value = 2.85

            if lb_img is not None:
                lb_n = nt.nodes.new("ShaderNodeTexImage")
                lb_n.image = lb_img
                nt.links.new(uv_sock, lb_n.inputs["Vector"])
                r_col = self._mix_color(
                    nt,
                    "MULTIPLY",
                    1.0,
                    lb_n.outputs["Color"],
                    (float(lb_col[0]), float(lb_col[1]), float(lb_col[2]), 1.0),
                )
                wr = nt.nodes.new("ShaderNodeMath")
                wr.operation = "MULTIPLY"
                nt.links.new(vsep.outputs["Red"], wr.inputs[0])
                nt.links.new(vc_gate.outputs["Value"], wr.inputs[1])
                wr_s = nt.nodes.new("ShaderNodeMath")
                wr_s.operation = "MULTIPLY"
                wr_s.inputs[1].default_value = 0.85
                nt.links.new(wr.outputs["Value"], wr_s.inputs[0])
                albedo_sock = self._mix_color(nt, "MIX", wr_s.outputs["Value"], albedo_sock, r_col)

            if lc_img is not None:
                lc_n = nt.nodes.new("ShaderNodeTexImage")
                lc_n.image = lc_img
                nt.links.new(uv_sock, lc_n.inputs["Vector"])
                b_col = self._mix_color(
                    nt,
                    "MULTIPLY",
                    1.0,
                    lc_n.outputs["Color"],
                    (float(lc_col[0]), float(lc_col[1]), float(lc_col[2]), 1.0),
                )
                wb = nt.nodes.new("ShaderNodeMath")
                wb.operation = "MULTIPLY"
                nt.links.new(vsep.outputs["Blue"], wb.inputs[0])
                nt.links.new(vc_gate.outputs["Value"], wb.inputs[1])
                wb_s = nt.nodes.new("ShaderNodeMath")
                wb_s.operation = "MULTIPLY"
                wb_s.inputs[1].default_value = 0.85
                nt.links.new(wb.outputs["Value"], wb_s.inputs[0])
                albedo_sock = self._mix_color(nt, "MIX", wb_s.outputs["Value"], albedo_sock, b_col)

        elif ml_kind == 4 and mk_img is not None:
            # M_MasterRock Gateway world-space Regional Cliff Color Mask
            reg_uv = self._world_uv_node(nt, geom.outputs["Position"])
            reg_n = nt.nodes.new("ShaderNodeTexImage")
            reg_n.image = mk_img
            reg_n.extension = "EXTEND"
            nt.links.new(reg_uv, reg_n.inputs["Vector"])
            rsep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(reg_n.outputs["Color"], rsep.inputs["Color"])

            rr = nt.nodes.new("ShaderNodeMath")
            rr.operation = "MULTIPLY"
            rr.inputs[1].default_value = 0.24
            nt.links.new(rsep.outputs["Red"], rr.inputs[0])
            albedo_sock = self._mix_color(
                nt,
                "MULTIPLY",
                rr.outputs["Value"],
                albedo_sock,
                (float(lb_col[0]), float(lb_col[1]), float(lb_col[2]), 1.0),
            )

            rg = nt.nodes.new("ShaderNodeMath")
            rg.operation = "MULTIPLY"
            rg.inputs[1].default_value = 0.24
            nt.links.new(rsep.outputs["Green"], rg.inputs[0])
            albedo_sock = self._mix_color(
                nt,
                "MULTIPLY",
                rg.outputs["Value"],
                albedo_sock,
                (float(lc_col[0]), float(lc_col[1]), float(lc_col[2]), 1.0),
            )

        # Organic weathered stone mottling strictly on real rocks/cliffs
        if is_rock:
            rn = nt.nodes.new("ShaderNodeTexNoise")
            rn.inputs["Scale"].default_value = 0.16
            rn.inputs["Detail"].default_value = 5.0
            nt.links.new(geom.outputs["Position"], rn.inputs["Vector"])
            rmr = nt.nodes.new("ShaderNodeMapRange")
            rmr.inputs["To Min"].default_value = 0.88
            rmr.inputs["To Max"].default_value = 1.12
            nt.links.new(rn.outputs["Fac"], rmr.inputs["Value"])
            albedo_sock = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, rmr.outputs["Result"])

        # Upward-facing natural olive-green moss cap on mossy rocks (never snow-white!)
        if m.get("HasMossTop", False):
            nsep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(geom.outputs["Normal"], nsep.inputs["Vector"])

            mn = nt.nodes.new("ShaderNodeTexNoise")
            mn.inputs["Scale"].default_value = 0.24
            mn.inputs["Detail"].default_value = 6.0
            mn.inputs["Roughness"].default_value = 0.65
            nt.links.new(geom.outputs["Position"], mn.inputs["Vector"])

            moss_ramp = nt.nodes.new("ShaderNodeMapRange")
            moss_ramp.interpolation_type = "SMOOTHSTEP"
            moss_ramp.inputs["From Min"].default_value = 0.62
            moss_ramp.inputs["From Max"].default_value = 0.90
            moss_ramp.inputs["To Min"].default_value = 0.0
            moss_ramp.inputs["To Max"].default_value = 0.76
            nt.links.new(nsep.outputs["Z"], moss_ramp.inputs["Value"])

            mn_mr = nt.nodes.new("ShaderNodeMapRange")
            mn_mr.interpolation_type = "SMOOTHSTEP"
            mn_mr.inputs["From Min"].default_value = 0.30
            mn_mr.inputs["From Max"].default_value = 0.72
            mn_mr.inputs["To Min"].default_value = 0.0
            mn_mr.inputs["To Max"].default_value = 1.0
            nt.links.new(mn.outputs["Fac"], mn_mr.inputs["Value"])

            moss_fac = nt.nodes.new("ShaderNodeMath")
            moss_fac.operation = "MULTIPLY"
            nt.links.new(moss_ramp.outputs["Result"], moss_fac.inputs[0])
            nt.links.new(mn_mr.outputs["Result"], moss_fac.inputs[1])

            mc = m.get("MossColor", [0.18, 0.25, 0.10])
            # Normalize UE MossColor safely so even [1,1,1] renders as rich olive moss, never chalk white!
            mc_r = min(0.85, float(mc[0]))
            mc_g = min(0.95, float(mc[1]))
            mc_b = min(0.60, float(mc[2]))
            moss_img = lb_img if (ml_kind == 4 and lb_img is not None) else self.get_tex(11, "sRGB")
            if moss_img is not None:
                m_mp = nt.nodes.new("ShaderNodeMapping")
                m_mp.inputs["Scale"].default_value = (0.32, 0.32, 0.32)
                nt.links.new(geom.outputs["Position"], m_mp.inputs["Vector"])
                m_tn = nt.nodes.new("ShaderNodeTexImage")
                m_tn.image = moss_img
                m_tn.projection = "BOX"
                m_tn.projection_blend = 0.3
                nt.links.new(m_mp.outputs["Vector"], m_tn.inputs["Vector"])
                # Apply olive calibration so moss blends organically into Gateway jungle foliage
                moss_tint = (
                    0.55 * (0.45 + 0.55 * mc_r),
                    0.92 * (0.45 + 0.55 * mc_g),
                    0.38 * (0.45 + 0.55 * mc_b),
                    1.0,
                )
                moss_col = self._mix_color(nt, "MULTIPLY", 1.0, m_tn.outputs["Color"], moss_tint)
            else:
                moss_col = (mc_r * 0.16, mc_g * 0.24, mc_b * 0.08, 1.0)
            albedo_sock = self._mix_color(nt, "MIX", moss_fac.outputs["Value"], albedo_sock, moss_col)

        # Wet coastal rock darkening within +85cm wave splash zone above ocean height
        if is_rock:
            psep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(geom.outputs["Position"], psep.inputs["Vector"])
            rwet = nt.nodes.new("ShaderNodeMapRange")
            rwet.interpolation_type = "SMOOTHSTEP"
            rwet.inputs["From Min"].default_value = self.gw.ocean_z_m + 0.90
            rwet.inputs["From Max"].default_value = self.gw.ocean_z_m - 0.35
            rwet.inputs["To Min"].default_value = 0.0
            rwet.inputs["To Max"].default_value = 1.0
            nt.links.new(psep.outputs["Z"], rwet.inputs["Value"])
            wet_dark = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, (0.62, 0.62, 0.60, 1.0))
            albedo_sock = self._mix_color(nt, "MIX", rwet.outputs["Result"], albedo_sock, wet_dark)
            r_mix_w = nt.nodes.new("ShaderNodeMix")
            r_mix_w.data_type = "FLOAT"
            nt.links.new(rwet.outputs["Result"], r_mix_w.inputs["Factor"])
            if rough_sock is not None:
                nt.links.new(rough_sock, r_mix_w.inputs[2])
            else:
                r_mix_w.inputs[2].default_value = base_rough
            r_mix_w.inputs[3].default_value = 0.26
            rough_sock = r_mix_w.outputs[0]

        # Apply ORM AO gently
        if ao_sock is not None:
            ao_mr = nt.nodes.new("ShaderNodeMapRange")
            ao_mr.inputs["To Min"].default_value = 0.48
            ao_mr.inputs["To Max"].default_value = 1.0
            nt.links.new(ao_sock, ao_mr.inputs["Value"])
            albedo_sock = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, ao_mr.outputs["Result"])

        nt.links.new(albedo_sock, bsdf.inputs["Base Color"])

        if rough_sock is not None:
            r_clamp = nt.nodes.new("ShaderNodeMapRange")
            r_clamp.inputs["To Min"].default_value = 0.14 if not is_foliage else 0.42
            r_clamp.inputs["To Max"].default_value = 0.96
            nt.links.new(rough_sock, r_clamp.inputs["Value"])
            nt.links.new(r_clamp.outputs["Result"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = 0.56 if is_foliage else base_rough

        if metal_sock is not None:
            nt.links.new(metal_sock, bsdf.inputs["Metallic"])
        else:
            bsdf.inputs["Metallic"].default_value = base_metal

        if is_foliage:
            bsdf.inputs["Specular IOR Level"].default_value = 0.28

        # Normal map (UE5 DirectX -> Blender OpenGL Y flip)
        nm_id = int(m.get("NormalTex", INVALID_ID))
        nm_img = self.get_tex(nm_id, "Non-Color")
        if nm_img is not None:
            nm_uv = uv0_sock if m.get("UnscaledNormal", False) else uv_sock
            nm_out = self._add_normal_map(
                nt,
                nm_img,
                nm_uv,
                strength=1.05 if is_rock else (0.55 if is_foliage else 0.78),
                flip_y=True,
            )
            nt.links.new(nm_out, bsdf.inputs["Normal"])

        # Backlit foliage leaf translucency
        surface_sock = bsdf.outputs["BSDF"]
        if is_foliage:
            transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
            warm_leaf = self._mix_color(nt, "MULTIPLY", 1.0, albedo_sock, (1.16, 1.26, 0.72, 1.0))
            nt.links.new(warm_leaf, transl.inputs["Color"])
            mix_f = nt.nodes.new("ShaderNodeMixShader")
            sss_amt = float(m.get("SubsurfaceAmount", 0.30))
            mix_f.inputs["Fac"].default_value = max(0.22, min(0.38, sss_amt if sss_amt > 0.05 else 0.30))
            nt.links.new(bsdf.outputs["BSDF"], mix_f.inputs[1])
            nt.links.new(transl.outputs["BSDF"], mix_f.inputs[2])
            surface_sock = mix_f.outputs["Shader"]

        # Alpha masking / opacity cutout (foliage fronds, fences, road decals)
        op_id = int(m.get("OpacityTex", INVALID_ID))
        op_img = self.get_tex(op_id, "Non-Color", channel_packed=True) if op_id != INVALID_ID else None
        alpha_sock = None
        if use_opacity:
            if op_img is not None:
                op_n = nt.nodes.new("ShaderNodeTexImage")
                op_n.image = op_img
                nt.links.new(uv_sock, op_n.inputs["Vector"])
                alpha_sock = op_n.outputs["Color"]
            elif bc_node is not None and m.get("BaseColorHasAlpha", False):
                alpha_sock = bc_node.outputs["Alpha"]

        if alpha_sock is not None:
            cutoff = max(0.10, min(0.85, float(m.get("AlphaCutoff", 0.333))))
            if blend_mode == 1:
                gt = nt.nodes.new("ShaderNodeMath")
                gt.operation = "GREATER_THAN"
                gt.inputs[1].default_value = cutoff
                nt.links.new(alpha_sock, gt.inputs[0])
                mask_sock = gt.outputs["Value"]
            else:
                mask_sock = alpha_sock
            trans = nt.nodes.new("ShaderNodeBsdfTransparent")
            mix_a = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(mask_sock, mix_a.inputs["Fac"])
            nt.links.new(trans.outputs["BSDF"], mix_a.inputs[1])
            nt.links.new(surface_sock, mix_a.inputs[2])
            surface_sock = mix_a.outputs["Shader"]

        nt.links.new(surface_sock, out.inputs["Surface"])
        self.materials[mat_id] = mat
        return mat

    # -------------------------------------------------------------------------
    # Architectural Dome Glass (Smoky Neutral + Shadow-Ray Transparent)
    # -------------------------------------------------------------------------

    def _build_glass_material(self, nt, out, m: dict[str, Any]) -> None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        uv_s = float(m.get("UvScale", 1.0)) or 1.0
        uv_sock = tc.outputs["UV"]
        if abs(uv_s - 1.0) > 1e-4:
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (uv_s, uv_s, 1.0)
            nt.links.new(uv_sock, mp.inputs["Vector"])
            uv_sock = mp.outputs["Vector"]

        bc_img = self.get_tex(int(m.get("BaseColorTex", INVALID_ID)), "sRGB")
        if bc_img is not None:
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = bc_img
            nt.links.new(uv_sock, tn.inputs["Vector"])
            bw = nt.nodes.new("ShaderNodeRGBToBW")
            nt.links.new(tn.outputs["Color"], bw.inputs["Color"])
            mullion = nt.nodes.new("ShaderNodeMapRange")
            mullion.interpolation_type = "SMOOTHSTEP"
            mullion.inputs["From Min"].default_value = 0.28
            mullion.inputs["From Max"].default_value = 0.62
            mullion.inputs["To Min"].default_value = 0.0
            mullion.inputs["To Max"].default_value = 1.0
            nt.links.new(bw.outputs["Val"], mullion.inputs["Value"])
            mullion_sock = mullion.outputs["Result"]
        else:
            mullion_sock = None

        # Smoky neutral charcoal glass panes + warm-grey structural mullions
        # Keep glass dark & glossy-translucent so the sunlit Dome interior jungle reads cleanly!
        pane_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        if mullion_sock is not None:
            g_col = self._mix_color(
                nt,
                "MIX",
                mullion_sock,
                (0.016, 0.018, 0.017, 1.0),
                (0.135, 0.134, 0.128, 1.0),
            )
            nt.links.new(g_col, pane_bsdf.inputs["Base Color"])
            r_mix = nt.nodes.new("ShaderNodeMix")
            r_mix.data_type = "FLOAT"
            nt.links.new(mullion_sock, r_mix.inputs["Factor"])
            r_mix.inputs[2].default_value = 0.08
            r_mix.inputs[3].default_value = 0.44
            nt.links.new(r_mix.outputs[0], pane_bsdf.inputs["Roughness"])
        else:
            pane_bsdf.inputs["Base Color"].default_value = (0.018, 0.020, 0.019, 1.0)
            pane_bsdf.inputs["Roughness"].default_value = 0.08
        pane_bsdf.inputs["IOR"].default_value = 1.48
        pane_bsdf.inputs["Specular IOR Level"].default_value = 0.36

        # Camera ray transparency reveals lush interior jungle & concrete beam shadows cleanly!
        trans_cam = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans_cam.inputs["Color"].default_value = (0.76, 0.78, 0.76, 1.0)
        mix_cam = nt.nodes.new("ShaderNodeMixShader")
        if mullion_sock is not None:
            op_mr = nt.nodes.new("ShaderNodeMapRange")
            op_mr.inputs["To Min"].default_value = 0.34
            op_mr.inputs["To Max"].default_value = 0.76
            nt.links.new(mullion_sock, op_mr.inputs["Value"])
            nt.links.new(op_mr.outputs["Result"], mix_cam.inputs["Fac"])
        else:
            mix_cam.inputs["Fac"].default_value = 0.38
        nt.links.new(trans_cam.outputs["BSDF"], mix_cam.inputs[1])
        nt.links.new(pane_bsdf.outputs["BSDF"], mix_cam.inputs[2])

        # Shadow rays pass cleanly through glass panes so sunlight illuminates Dome interior jungle!
        # Backfacing exit faces of thick double-pane glass (e.g. MI_Dome_Windows) are pure transparent
        # so camera rays only shade the outer glass surface once without double-attenuating the interior!
        geom_g = nt.nodes.new("ShaderNodeNewGeometry")
        lp = nt.nodes.new("ShaderNodeLightPath")

        trans_back = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans_back.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        mix_bf = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geom_g.outputs["Backfacing"], mix_bf.inputs["Fac"])
        nt.links.new(mix_cam.outputs["Shader"], mix_bf.inputs[1])
        nt.links.new(trans_back.outputs["BSDF"], mix_bf.inputs[2])

        trans_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans_sh.inputs["Color"].default_value = (0.86, 0.88, 0.86, 1.0)
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
        nt.links.new(mix_bf.outputs["Shader"], mix_sh.inputs[1])
        nt.links.new(trans_sh.outputs["BSDF"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    # -------------------------------------------------------------------------
    # Inland Water, Rivers, Lakes, Swamps, Waterfalls, Beach Foam, Mud
    # -------------------------------------------------------------------------

    def _build_water_material(self, nt, out, m: dict[str, Any], water_kind: int) -> None:
        # 2=Lake, 3=Swamp, 4=River, 5=Mud, 6=BeachFoam, 7=Waterfall
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        pos = geom.outputs["Position"]
        tc = nt.nodes.new("ShaderNodeTexCoord")

        if water_kind == 5:  # Mud wallows
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Base Color"].default_value = (0.075, 0.058, 0.040, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.16
            bsdf.inputs["Coat Weight"].default_value = 0.70
            bsdf.inputs["Coat Roughness"].default_value = 0.08
            n_m = nt.nodes.new("ShaderNodeTexNoise")
            n_m.inputs["Scale"].default_value = 1.2
            n_m.inputs["Detail"].default_value = 5.0
            nt.links.new(pos, n_m.inputs["Vector"])
            bmp = nt.nodes.new("ShaderNodeBump")
            bmp.inputs["Strength"].default_value = 0.22
            bmp.inputs["Distance"].default_value = 0.12
            nt.links.new(n_m.outputs["Fac"], bmp.inputs["Height"])
            nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
            return

        if water_kind in (6, 7):  # BeachFoam / Waterfall
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            wf_img = self.get_tex(int(m.get("BaseColorTex", INVALID_ID)), "sRGB") if water_kind == 7 else None

            ns = nt.nodes.new("ShaderNodeTexNoise")
            ns.inputs["Scale"].default_value = 1.6 if water_kind == 7 else 0.35
            ns.inputs["Detail"].default_value = 8.0
            ns.inputs["Roughness"].default_value = 0.65
            nt.links.new(pos, ns.inputs["Vector"])

            if wf_img is not None:
                uv_s = float(m.get("UvScale", 1.0)) or 1.0
                wmp = nt.nodes.new("ShaderNodeMapping")
                wmp.inputs["Scale"].default_value = (uv_s, uv_s, 1.0)
                nt.links.new(tc.outputs["UV"], wmp.inputs["Vector"])
                wtn = nt.nodes.new("ShaderNodeTexImage")
                wtn.image = wf_img
                nt.links.new(wmp.outputs["Vector"], wtn.inputs["Vector"])
                bw = nt.nodes.new("ShaderNodeRGBToBW")
                nt.links.new(wtn.outputs["Color"], bw.inputs["Color"])
                # Lift frothy waterfall spray streaks (matches rt_water.wgsl pow(foam, 0.45))
                pw = nt.nodes.new("ShaderNodeMath")
                pw.operation = "POWER"
                nt.links.new(bw.outputs["Val"], pw.inputs[0])
                pw.inputs[1].default_value = 0.48
                foam_src = pw.outputs["Value"]
            else:
                foam_src = ns.outputs["Fac"]

            col_ramp = nt.nodes.new("ShaderNodeValToRGB")
            cr = col_ramp.color_ramp
            cr.elements[0].position = 0.20
            cr.elements[0].color = (0.10, 0.34, 0.36, 1.0) if water_kind == 7 else (0.70, 0.82, 0.86, 1.0)
            cr.elements[1].position = 0.56
            cr.elements[1].color = (0.88, 0.93, 0.96, 1.0)
            nt.links.new(foam_src, col_ramp.inputs["Fac"])
            nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.28 if water_kind == 7 else 0.38
            bsdf.inputs["IOR"].default_value = 1.333

            wbump = nt.nodes.new("ShaderNodeBump")
            wbump.inputs["Strength"].default_value = 0.32
            wbump.inputs["Distance"].default_value = 0.24
            nt.links.new(ns.outputs["Fac"], wbump.inputs["Height"])
            nt.links.new(wbump.outputs["Normal"], bsdf.inputs["Normal"])

            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.interpolation_type = "SMOOTHSTEP"
            mr.inputs["From Min"].default_value = 0.14 if water_kind == 7 else 0.44
            mr.inputs["From Max"].default_value = 0.54 if water_kind == 7 else 0.78
            mr.inputs["To Min"].default_value = 0.0
            mr.inputs["To Max"].default_value = 0.94 if water_kind == 7 else 0.44
            nt.links.new(foam_src, mr.inputs["Value"])

            trans = nt.nodes.new("ShaderNodeBsdfTransparent")
            mix_s = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(mr.outputs["Result"], mix_s.inputs["Fac"])
            nt.links.new(trans.outputs["BSDF"], mix_s.inputs[1])
            nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[2])

            # Shadow rays pass cleanly through waterfall mist & beach foam
            lp = nt.nodes.new("ShaderNodeLightPath")
            trans_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
            trans_sh.inputs["Color"].default_value = (0.85, 0.90, 0.92, 1.0)
            mix_sh = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
            nt.links.new(mix_s.outputs["Shader"], mix_sh.inputs[1])
            nt.links.new(trans_sh.outputs["BSDF"], mix_sh.inputs[2])
            nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
            return

        # Rivers (4), Lakes (2), Swamps (3): calibrated rich jewel emerald/teal/bayou water optics!
        depth_m = self._seabed_depth_socket(nt, pos)

        if water_kind == 3:  # Swamp & Marsh (rich dark bayou jade-teak matching overview.png)
            shallow_col = (0.011, 0.036, 0.028, 1.0)
            deep_col = (0.0045, 0.020, 0.024, 1.0)
            rough = 0.095
            spec_lvl = 0.26
            clarity_depth = 1.3
            max_trans = 0.42
            bump_s = 0.18
            cam_tint = (0.48, 0.64, 0.54, 1.0)
            shadow_tint = (0.58, 0.78, 0.68, 1.0)
        elif water_kind == 4:  # Jungle Rivers (jewel emerald-teal matching ref_z7_volcano_58_27.png)
            shallow_col = (0.014, 0.115, 0.105, 1.0)
            deep_col = (0.0032, 0.040, 0.054, 1.0)
            rough = 0.070
            spec_lvl = 0.28
            clarity_depth = 2.6
            max_trans = 0.85
            bump_s = 0.32
            cam_tint = (0.60, 0.90, 0.86, 1.0)
            shadow_tint = (0.62, 0.94, 0.90, 1.0)
        else:  # Inland Tropical Lakes (2)
            shallow_col = (0.012, 0.090, 0.096, 1.0)
            deep_col = (0.0032, 0.034, 0.056, 1.0)
            rough = 0.060
            spec_lvl = 0.32
            clarity_depth = 3.0
            max_trans = 0.78
            bump_s = 0.24
            cam_tint = (0.58, 0.88, 0.88, 1.0)
            shadow_tint = (0.60, 0.90, 0.92, 1.0)

        # Depth blend: shallow turquoise/emerald -> deeper jewel teal
        d_fac = nt.nodes.new("ShaderNodeMapRange")
        d_fac.interpolation_type = "SMOOTHSTEP"
        d_fac.inputs["From Min"].default_value = 0.12
        d_fac.inputs["From Max"].default_value = clarity_depth * 1.4
        d_fac.inputs["To Min"].default_value = 0.0
        d_fac.inputs["To Max"].default_value = 1.0
        nt.links.new(depth_m, d_fac.inputs["Value"])

        w_col = self._mix_color(nt, "MIX", d_fac.outputs["Result"], shallow_col, deep_col)

        # Organic duckweed patches on swamp water
        if water_kind == 3:
            dw_n = nt.nodes.new("ShaderNodeTexNoise")
            dw_n.inputs["Scale"].default_value = 0.16
            dw_n.inputs["Detail"].default_value = 6.0
            nt.links.new(pos, dw_n.inputs["Vector"])
            dw_mr = nt.nodes.new("ShaderNodeMapRange")
            dw_mr.interpolation_type = "SMOOTHSTEP"
            dw_mr.inputs["From Min"].default_value = 0.56
            dw_mr.inputs["From Max"].default_value = 0.74
            dw_mr.inputs["To Min"].default_value = 0.0
            dw_mr.inputs["To Max"].default_value = 0.55
            nt.links.new(dw_n.outputs["Fac"], dw_mr.inputs["Value"])
            w_col = self._mix_color(nt, "MIX", dw_mr.outputs["Result"], w_col, (0.042, 0.068, 0.022, 1.0))

        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(w_col, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["IOR"].default_value = 1.333
        bsdf.inputs["Specular IOR Level"].default_value = spec_lvl

        # Multi-scale world-space ripples
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = 0.24
        n1.inputs["Detail"].default_value = 6.0
        n1.inputs["Roughness"].default_value = 0.56
        nt.links.new(pos, n1.inputs["Vector"])

        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = 1.35
        n2.inputs["Detail"].default_value = 5.0
        nt.links.new(pos, n2.inputs["Vector"])

        add_n = nt.nodes.new("ShaderNodeMath")
        add_n.operation = "MULTIPLY_ADD"
        nt.links.new(n2.outputs["Fac"], add_n.inputs[0])
        add_n.inputs[1].default_value = 0.42
        nt.links.new(n1.outputs["Fac"], add_n.inputs[2])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_s
        bump.inputs["Distance"].default_value = 0.22
        nt.links.new(add_n.outputs["Value"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        # Depth-controlled Beer-Lambert surface opacity: clear shallow banks -> deep glossy water!
        op_mr = nt.nodes.new("ShaderNodeMapRange")
        op_mr.interpolation_type = "SMOOTHSTEP"
        op_mr.inputs["From Min"].default_value = 0.02
        op_mr.inputs["From Max"].default_value = clarity_depth
        op_mr.inputs["To Min"].default_value = 1.0 - max_trans
        op_mr.inputs["To Max"].default_value = 0.96
        nt.links.new(depth_m, op_mr.inputs["Value"])

        trans_cam = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans_cam.inputs["Color"].default_value = cam_tint
        mix_cam = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(op_mr.outputs["Result"], mix_cam.inputs["Fac"])
        nt.links.new(trans_cam.outputs["BSDF"], mix_cam.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], mix_cam.inputs[2])

        # Shadow rays pass cleanly through river/lake/swamp water so sunlit pebbles & tree shadows show!
        lp = nt.nodes.new("ShaderNodeLightPath")
        trans_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans_sh.inputs["Color"].default_value = shadow_tint
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
        nt.links.new(mix_cam.outputs["Shader"], mix_sh.inputs[1])
        nt.links.new(trans_sh.outputs["BSDF"], mix_sh.inputs[2])

        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])


# =============================================================================
# 9-Layer UE5 Landscape Terrain Material
# =============================================================================

def build_landscape_material(
    gw: Any,
    mlib: MaterialLibrary,
    name: str,
    w0_png: Path,
    w1_png: Path,
    w2_png: Path,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos_sock = geom.outputs["Position"]
    nrm_sock = geom.outputs["Normal"]
    uv_sock = tc.outputs["UV"]

    def load_w(p: Path):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = mlib.get_path_img(p, "Non-Color", channel_packed=True)
        n.extension = "EXTEND"
        nt.links.new(uv_sock, n.inputs["Vector"])
        return n

    w0_n = load_w(w0_png)
    w1_n = load_w(w1_png)
    w2_n = load_w(w2_png)

    sep0 = nt.nodes.new("ShaderNodeSeparateColor")
    sep1 = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(w0_n.outputs["Color"], sep0.inputs["Color"])
    nt.links.new(w1_n.outputs["Color"], sep1.inputs["Color"])

    w_socks = [
        sep0.outputs["Red"],
        sep0.outputs["Green"],
        sep0.outputs["Blue"],
        w0_n.outputs["Alpha"],
        sep1.outputs["Red"],
        sep1.outputs["Green"],
        sep1.outputs["Blue"],
        w1_n.outputs["Alpha"],
        w2_n.outputs["Color"],
    ]

    layers = gw.ls["Layers"]
    accum_col = None
    accum_w = None

    for idx, layer in enumerate(layers[:9]):
        tiling_m = max(1.0, float(layer.get("TilingCm", 550.0)) * 0.01)
        mp = nt.nodes.new("ShaderNodeMapping")
        inv_t = 1.0 / tiling_m
        mp.inputs["Scale"].default_value = (inv_t, inv_t, inv_t)
        nt.links.new(pos_sock, mp.inputs["Vector"])

        alb_img = mlib.get_tex(int(layer["AlbedoTex"]), "sRGB")
        if alb_img is not None:
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = alb_img
            nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
            col_s = tn.outputs["Color"]
        else:
            rgb = nt.nodes.new("ShaderNodeRGB")
            rgb.outputs["Color"].default_value = (0.24, 0.34, 0.16, 1.0)
            col_s = rgb.outputs["Color"]

        desat = float(layer.get("Desaturation", 0.0))
        if desat > 0.01:
            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Saturation"].default_value = max(0.0, 1.0 - desat)
            nt.links.new(col_s, hsv.inputs["Color"])
            col_s = hsv.outputs["Color"]

        tint = layer.get("TintColor", [1.0, 1.0, 1.0])
        bright = float(layer.get("Brightness", 1.0))
        lname = layer.get("Name", "")
        # Calibrate linear reflectance to match Gateway reference overview & avoid blown-out Rock/Sand!
        if lname == "Rock":
            bright = min(bright, 2.35)
        elif lname == "Dirt":
            bright *= 0.62
        elif lname == "Sand":
            bright *= 0.74
        elif lname == "Highland":
            bright *= 0.78
        tint_rgba = (
            float(tint[0]) * bright,
            float(tint[1]) * bright,
            float(tint[2]) * bright,
            1.0,
        )
        col_s = mlib._mix_color(nt, "MULTIPLY", 1.0, col_s, tint_rgba, clamp_result=True)

        w_s = w_socks[idx]
        scaled = mlib._mix_color(nt, "MULTIPLY", 1.0, col_s, w_s)
        if accum_col is None:
            accum_col = scaled
            accum_w = w_s
        else:
            accum_col = mlib._mix_color(nt, "ADD", 1.0, accum_col, scaled)
            add_w = nt.nodes.new("ShaderNodeMath")
            add_w.operation = "ADD"
            nt.links.new(accum_w, add_w.inputs[0])
            nt.links.new(w_s, add_w.inputs[1])
            accum_w = add_w.outputs["Value"]

    max_w = nt.nodes.new("ShaderNodeMath")
    max_w.operation = "MAXIMUM"
    max_w.inputs[1].default_value = 0.001
    nt.links.new(accum_w, max_w.inputs[0])
    terrain_col = mlib._mix_color(nt, "DIVIDE", 1.0, accum_col, max_w.outputs["Value"], clamp_result=True)

    # Large-scale world-space Macro Variation breaks up texture repetition over kilometers
    macro_img = mlib.get_tex(int(gw.ls.get("MacroVariationTex", INVALID_ID)), "sRGB")
    if macro_img is not None:
        m_mp = nt.nodes.new("ShaderNodeMapping")
        m_mp.inputs["Scale"].default_value = (1.0 / 95.0, 1.0 / 95.0, 1.0)
        nt.links.new(pos_sock, m_mp.inputs["Vector"])
        m_tn = nt.nodes.new("ShaderNodeTexImage")
        m_tn.image = macro_img
        nt.links.new(m_mp.outputs["Vector"], m_tn.inputs["Vector"])
        m_remap = nt.nodes.new("ShaderNodeMapRange")
        m_remap.inputs["To Min"].default_value = 0.80
        m_remap.inputs["To Max"].default_value = 1.16
        nt.links.new(m_tn.outputs["Color"], m_remap.inputs["Value"])
        terrain_col = mlib._mix_color(nt, "MULTIPLY", 1.0, terrain_col, m_remap.outputs["Result"], clamp_result=True)

    # Dual-scale rotated Box-mapped Cliff Rock on steep slopes (normal.z < 0.80)
    cliff_img = mlib.get_tex(int(gw.ls.get("CliffAlbedoTex", INVALID_ID)), "sRGB")
    nsep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(nrm_sock, nsep.inputs["Vector"])

    cliff_fac = nt.nodes.new("ShaderNodeMapRange")
    cliff_fac.interpolation_type = "SMOOTHSTEP"
    cliff_fac.inputs["From Min"].default_value = 0.80
    cliff_fac.inputs["From Max"].default_value = 0.56
    cliff_fac.inputs["To Min"].default_value = 0.0
    cliff_fac.inputs["To Max"].default_value = 1.0
    nt.links.new(nsep.outputs["Z"], cliff_fac.inputs["Value"])

    if cliff_img is not None:
        c_mp1 = nt.nodes.new("ShaderNodeMapping")
        ct1 = 1.0 / max(1.0, float(gw.ls.get("CliffTilingCm", 420.0)) * 0.015)
        c_mp1.inputs["Scale"].default_value = (ct1, ct1, ct1)
        nt.links.new(pos_sock, c_mp1.inputs["Vector"])
        c_tn1 = nt.nodes.new("ShaderNodeTexImage")
        c_tn1.image = cliff_img
        c_tn1.projection = "BOX"
        c_tn1.projection_blend = 0.35
        nt.links.new(c_mp1.outputs["Vector"], c_tn1.inputs["Vector"])

        c_mp2 = nt.nodes.new("ShaderNodeMapping")
        ct2 = ct1 * 0.27
        c_mp2.inputs["Scale"].default_value = (ct2, ct2, ct2)
        c_mp2.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(37.0))
        nt.links.new(pos_sock, c_mp2.inputs["Vector"])
        c_tn2 = nt.nodes.new("ShaderNodeTexImage")
        c_tn2.image = cliff_img
        c_tn2.projection = "BOX"
        c_tn2.projection_blend = 0.35
        nt.links.new(c_mp2.outputs["Vector"], c_tn2.inputs["Vector"])

        c_blend_n = nt.nodes.new("ShaderNodeTexNoise")
        c_blend_n.inputs["Scale"].default_value = 0.08
        c_blend_n.inputs["Detail"].default_value = 3.0
        nt.links.new(pos_sock, c_blend_n.inputs["Vector"])

        c_dual = mlib._mix_color(nt, "MIX", c_blend_n.outputs["Fac"], c_tn1.outputs["Color"], c_tn2.outputs["Color"])
        ctint = gw.ls.get("CliffTint", [1.0, 0.96, 0.88])
        c_col = mlib._mix_color(
            nt,
            "MULTIPLY",
            1.0,
            c_dual,
            (float(ctint[0]) * 0.62, float(ctint[1]) * 0.60, float(ctint[2]) * 0.56, 1.0),
        )
        terrain_col = mlib._mix_color(nt, "MIX", cliff_fac.outputs["Result"], terrain_col, c_col)

    # Wet coastal sand darkening & sheen near OceanHeight (keeps submerged sandbar bright enough for turquoise reef!)
    psep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos_sock, psep.inputs["Vector"])
    wet_fac = nt.nodes.new("ShaderNodeMapRange")
    wet_fac.interpolation_type = "SMOOTHSTEP"
    wet_fac.inputs["From Min"].default_value = gw.ocean_z_m + 1.4
    wet_fac.inputs["From Max"].default_value = gw.ocean_z_m - 0.4
    wet_fac.inputs["To Min"].default_value = 0.0
    wet_fac.inputs["To Max"].default_value = 1.0
    nt.links.new(psep.outputs["Z"], wet_fac.inputs["Value"])

    dark_wet = mlib._mix_color(nt, "MULTIPLY", 1.0, terrain_col, (0.64, 0.62, 0.58, 1.0))
    terrain_col = mlib._mix_color(nt, "MIX", wet_fac.outputs["Result"], terrain_col, dark_wet)
    nt.links.new(terrain_col, bsdf.inputs["Base Color"])

    # Roughness: dry terrain 0.88, cliffs 0.74, wet shoreline 0.20
    r_dry = nt.nodes.new("ShaderNodeMapRange")
    r_dry.inputs["To Min"].default_value = 0.88
    r_dry.inputs["To Max"].default_value = 0.74
    nt.links.new(cliff_fac.outputs["Result"], r_dry.inputs["Value"])

    r_wet = nt.nodes.new("ShaderNodeMix")
    r_wet.data_type = "FLOAT"
    nt.links.new(wet_fac.outputs["Result"], r_wet.inputs["Factor"])
    nt.links.new(r_dry.outputs["Result"], r_wet.inputs[2])
    r_wet.inputs[3].default_value = 0.20
    nt.links.new(r_wet.outputs[0], bsdf.inputs["Roughness"])

    # Multi-scale world-space geological + soil micro-relief bump (100% tile-seamless)
    b_macro = nt.nodes.new("ShaderNodeTexNoise")
    b_macro.inputs["Scale"].default_value = 0.14
    b_macro.inputs["Detail"].default_value = 8.0
    b_macro.inputs["Roughness"].default_value = 0.64
    nt.links.new(pos_sock, b_macro.inputs["Vector"])

    b_micro = nt.nodes.new("ShaderNodeTexNoise")
    b_micro.inputs["Scale"].default_value = 1.35
    b_micro.inputs["Detail"].default_value = 7.0
    b_micro.inputs["Roughness"].default_value = 0.66
    nt.links.new(pos_sock, b_micro.inputs["Vector"])

    b_add = nt.nodes.new("ShaderNodeMath")
    b_add.operation = "MULTIPLY_ADD"
    nt.links.new(b_micro.outputs["Fac"], b_add.inputs[0])
    b_add.inputs[1].default_value = 0.45
    nt.links.new(b_macro.outputs["Fac"], b_add.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.44
    bump.inputs["Distance"].default_value = 0.40
    nt.links.new(b_add.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


# =============================================================================
# Bathymetric Endless Ocean Material (Matching Reference Palette + Cycles RT)
# =============================================================================

def build_ocean_material(gw: Any, mlib: MaterialLibrary) -> bpy.types.Material:
    mat = bpy.data.materials.new(name="Gateway_Endless_Ocean")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    uv_sock = mlib._world_uv_node(nt, pos)
    depth_tex = nt.nodes.new("ShaderNodeTexImage")
    depth_tex.image = mlib.get_path_img(
        mlib.water_maps["ocean_depth_png"],
        colorspace="Non-Color",
        channel_packed=False,
    )
    depth_tex.extension = "EXTEND"
    nt.links.new(uv_sock, depth_tex.inputs["Vector"])

    dsep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(depth_tex.outputs["Color"], dsep.inputs["Color"])
    local_d = dsep.outputs["Red"]    # Local sharp reef/beach depth
    smooth_d = dsep.outputs["Green"] # Wide shelf bathymetry halo
    clarity = dsep.outputs["Blue"]   # Beer-Lambert shallow clarity exp(-0.42 * depth_m)

    # Blend local depth with smooth shelf depth (local dominates in shallows, smooth in deep sea!)
    shelf_blend = nt.nodes.new("ShaderNodeMapRange")
    shelf_blend.interpolation_type = "SMOOTHSTEP"
    shelf_blend.inputs["From Min"].default_value = 0.14
    shelf_blend.inputs["From Max"].default_value = 0.36
    shelf_blend.inputs["To Min"].default_value = 0.0
    shelf_blend.inputs["To Max"].default_value = 0.85
    nt.links.new(local_d, shelf_blend.inputs["Value"])

    eff_depth = nt.nodes.new("ShaderNodeMix")
    eff_depth.data_type = "FLOAT"
    nt.links.new(shelf_blend.outputs["Result"], eff_depth.inputs["Factor"])
    nt.links.new(local_d, eff_depth.inputs[2])
    nt.links.new(smooth_d, eff_depth.inputs[3])

    # Calibrated Caribbean reef aquamarine -> rich marine teal -> deep sapphire-navy matching overview.png!
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.00
    cr.elements[0].color = (0.020, 0.140, 0.132, 1.0)
    cr.elements[1].position = 0.20
    cr.elements[1].color = (0.0042, 0.052, 0.074, 1.0)
    e2 = cr.elements.new(0.46)
    e2.color = (0.0016, 0.017, 0.040, 1.0)
    e3 = cr.elements.new(0.80)
    e3.color = (0.0008, 0.0062, 0.021, 1.0)
    nt.links.new(eff_depth.outputs[0], ramp.inputs["Fac"])

    # Subtle macro deep-ocean current variation (matches rich currents in reference overview!)
    cur_n = nt.nodes.new("ShaderNodeTexNoise")
    cur_n.inputs["Scale"].default_value = 0.00055
    cur_n.inputs["Detail"].default_value = 4.0
    cur_n.inputs["Roughness"].default_value = 0.55
    nt.links.new(pos, cur_n.inputs["Vector"])
    cur_tint = mlib._mix_color(
        nt,
        "MIX",
        cur_n.outputs["Fac"],
        (0.82, 0.86, 0.92, 1.0),
        (1.20, 1.24, 1.18, 1.0),
    )
    ocean_body = mlib._mix_color(nt, "MULTIPLY", 1.0, ramp.outputs["Color"], cur_tint)

    # Organic coastal surf foam along shallow beaches (local_d in 0.01..0.09)
    foam_noise = nt.nodes.new("ShaderNodeTexNoise")
    foam_noise.inputs["Scale"].default_value = 0.18
    foam_noise.inputs["Detail"].default_value = 7.0
    foam_noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(pos, foam_noise.inputs["Vector"])

    shore_mask = nt.nodes.new("ShaderNodeMapRange")
    shore_mask.interpolation_type = "SMOOTHSTEP"
    shore_mask.inputs["From Min"].default_value = 0.09
    shore_mask.inputs["From Max"].default_value = 0.012
    shore_mask.inputs["To Min"].default_value = 0.0
    shore_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(local_d, shore_mask.inputs["Value"])

    foam_mul = nt.nodes.new("ShaderNodeMath")
    foam_mul.operation = "MULTIPLY"
    nt.links.new(shore_mask.outputs["Result"], foam_mul.inputs[0])
    nt.links.new(foam_noise.outputs["Fac"], foam_mul.inputs[1])

    foam_ramp = nt.nodes.new("ShaderNodeMapRange")
    foam_ramp.interpolation_type = "SMOOTHSTEP"
    foam_ramp.inputs["From Min"].default_value = 0.30
    foam_ramp.inputs["From Max"].default_value = 0.62
    foam_ramp.inputs["To Min"].default_value = 0.0
    foam_ramp.inputs["To Max"].default_value = 0.68
    nt.links.new(foam_mul.outputs["Value"], foam_ramp.inputs["Value"])

    water_col = mlib._mix_color(nt, "MIX", foam_ramp.outputs["Result"], ocean_body, (0.86, 0.94, 0.97, 1.0))
    nt.links.new(water_col, bsdf.inputs["Base Color"])
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Specular IOR Level"].default_value = 0.26

    # Roughness: silky rippled sea waves (0.085), rougher over surf foam (0.40)
    r_mix = nt.nodes.new("ShaderNodeMix")
    r_mix.data_type = "FLOAT"
    nt.links.new(foam_ramp.outputs["Result"], r_mix.inputs["Factor"])
    r_mix.inputs[2].default_value = 0.085
    r_mix.inputs[3].default_value = 0.40
    nt.links.new(r_mix.outputs[0], bsdf.inputs["Roughness"])

    # Multi-scale world-space ocean swells + wind chop + ripples (100% tile-seamless!)
    w_macro = nt.nodes.new("ShaderNodeTexNoise")
    w_macro.inputs["Scale"].default_value = 0.012
    w_macro.inputs["Detail"].default_value = 5.0
    w_macro.inputs["Roughness"].default_value = 0.55
    nt.links.new(pos, w_macro.inputs["Vector"])

    w_big = nt.nodes.new("ShaderNodeTexNoise")
    w_big.inputs["Scale"].default_value = 0.068
    w_big.inputs["Detail"].default_value = 6.0
    w_big.inputs["Roughness"].default_value = 0.56
    nt.links.new(pos, w_big.inputs["Vector"])

    w_med = nt.nodes.new("ShaderNodeTexNoise")
    w_med.inputs["Scale"].default_value = 0.36
    w_med.inputs["Detail"].default_value = 5.0
    w_med.inputs["Roughness"].default_value = 0.60
    nt.links.new(pos, w_med.inputs["Vector"])

    w_add0 = nt.nodes.new("ShaderNodeMath")
    w_add0.operation = "MULTIPLY_ADD"
    nt.links.new(w_big.outputs["Fac"], w_add0.inputs[0])
    w_add0.inputs[1].default_value = 0.65
    nt.links.new(w_macro.outputs["Fac"], w_add0.inputs[2])

    w_add2 = nt.nodes.new("ShaderNodeMath")
    w_add2.operation = "MULTIPLY_ADD"
    nt.links.new(w_med.outputs["Fac"], w_add2.inputs[0])
    w_add2.inputs[1].default_value = 0.35
    nt.links.new(w_add0.outputs["Value"], w_add2.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.38
    bump.inputs["Distance"].default_value = 0.45
    nt.links.new(w_add2.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Shallow Beer-Lambert translucency (reveals sunlit reefs, sandbars, mangrove shoals!)
    inv_foam = nt.nodes.new("ShaderNodeMath")
    inv_foam.operation = "SUBTRACT"
    inv_foam.inputs[0].default_value = 1.0
    nt.links.new(foam_ramp.outputs["Result"], inv_foam.inputs[1])

    clar_scaled = nt.nodes.new("ShaderNodeMath")
    clar_scaled.operation = "MULTIPLY"
    nt.links.new(clarity, clar_scaled.inputs[0])
    clar_scaled.inputs[1].default_value = 0.78

    trans_fac = nt.nodes.new("ShaderNodeMath")
    trans_fac.operation = "MULTIPLY"
    trans_fac.use_clamp = True
    nt.links.new(clar_scaled.outputs["Value"], trans_fac.inputs[0])
    nt.links.new(inv_foam.outputs["Value"], trans_fac.inputs[1])

    # Opacity = 1 - trans_fac
    op_fac = nt.nodes.new("ShaderNodeMath")
    op_fac.operation = "SUBTRACT"
    op_fac.use_clamp = True
    op_fac.inputs[0].default_value = 1.0
    nt.links.new(trans_fac.outputs["Value"], op_fac.inputs[1])

    trans_cam = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans_cam.inputs["Color"].default_value = (0.58, 0.92, 0.88, 1.0)
    mix_cam = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(op_fac.outputs["Value"], mix_cam.inputs["Fac"])
    nt.links.new(trans_cam.outputs["BSDF"], mix_cam.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_cam.inputs[2])

    # Shadow rays pass cleanly through coastal shallows so sunlight & mangrove shadows hit seabed!
    lp = nt.nodes.new("ShaderNodeLightPath")
    trans_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans_sh.inputs["Color"].default_value = (0.64, 0.94, 0.92, 1.0)
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(mix_cam.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(trans_sh.outputs["BSDF"], mix_sh.inputs[2])

    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


# =============================================================================
# Physical World Sky Setup (100% Seam-Free Orthographic Lighting)
# =============================================================================

def setup_world_lighting(
    scene: bpy.types.Scene,
    sun_elevation_deg: float,
    sun_azimuth_deg: float,
    sun_size_deg: float = 1.10,
    sun_intensity: float = 1.00,
    sky_strength: float = 0.24,
    air_density: float = 1.05,
    aerosol_density: float = 0.90,
    ozone_density: float = 1.35,
    overcast_factor: float = 0.0,
) -> bpy.types.World:
    """
    Create physically accurate MULTIPLE_SCATTERING world sky aligned exactly to
    Gateway's sun azimuth convention (0=E, 90=S, 180=W, 225=NW casting shadows SE).
    Uses zero camera-relative fog volumes so tile boundaries are 100% seamless.
    """
    world = bpy.data.worlds.new("Gateway_Ortho_World")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = float(sky_strength)

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = True
    sky.sun_size = math.radians(max(0.5, float(sun_size_deg)))
    sky.sun_intensity = float(sun_intensity)
    sky.sun_elevation = math.radians(max(2.0, min(89.0, float(sun_elevation_deg))))
    # Empirically verified conversion: Blender Sky sun_rotation is CW from +Y (North),
    # whereas Gateway azimuth is 0=E, 90=S, 180=W, 225=NW -> rot = (az + 90) % 360.
    sky.sun_rotation = math.radians((float(sun_azimuth_deg) + 90.0) % 360.0)
    sky.altitude = 120.0
    sky.air_density = float(air_density)
    sky.aerosol_density = float(aerosol_density)
    sky.ozone_density = float(ozone_density)

    col_sock = sky.outputs["Color"]
    if overcast_factor > 0.01:
        mix_oc = nt.nodes.new("ShaderNodeMix")
        mix_oc.data_type = "RGBA"
        mix_oc.inputs["Factor"].default_value = max(0.0, min(0.95, float(overcast_factor)))
        nt.links.new(col_sock, mix_oc.inputs[6])
        # Cool-neutral bright overcast cloud dome radiance
        mix_oc.inputs[7].default_value = (13.5, 14.2, 15.6, 1.0)
        col_sock = mix_oc.outputs[2]

    nt.links.new(col_sock, bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world
