"""
High-speed cross-platform Gateway scene loader, vectorized spatial index,
Geometry Nodes FLOAT4X4 hardware instancer, road spline terrain conformation,
and UE5 GrassField (grass_field.bin) procedural grass scatter for Blender Cycles.

Coordinate conversion (exact UE5 LH Z-up cm -> Blender RH Z-up meters):
  p_bl = (p_ue.x * 0.01, -p_ue.y * 0.01, p_ue.z * 0.01)
  M_bl = F @ M_ue_m @ F, where F = diag(1, -1, 1, 1)
"""

from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import math
import mmap
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np

from .shader_library import (
    INVALID_ID,
    MaterialLibrary,
    build_landscape_material,
    build_ocean_material,
    ensure_global_water_maps,
    save_png_np,
)

SPLINE_MESH_BIT = 0x80000000

FLAG_CAST_SHADOW = 1 << 0
FLAG_IS_WATER = 1 << 1
FLAG_IS_FOLIAGE = 1 << 2
FLAG_NEGATIVE_DET = 1 << 3
FLAG_IS_GRASS = 1 << 4

IMSH_MAGIC = b"IMSH"
GRASS_MAGIC = b"IGRF"

IMSH_VTX_DTYPE = np.dtype([
    ("pos", "<f4", (3,)),
    ("nrm", "<f4", (3,)),
    ("tan", "<f4", (4,)),
    ("uv", "<f4", (2,)),
    ("col", "u1", (4,)),
])

INST_DTYPE = np.dtype([
    ("mesh_id", "<u4"),
    ("ov_off", "<u4"),
    ("ov_cnt", "<u2"),
    ("flags", "<u2"),
    ("m", "<f4", (12,)),
])


# =============================================================================
# Cross-Platform Texture Directory Discovery
# =============================================================================

def discover_texture_dirs(scene_dir: Path, explicit_tex_dir: Path | None = None) -> list[Path]:
    """Find exported PNG texture directories automatically across Linux & Windows."""
    dirs: list[Path] = []
    if explicit_tex_dir is not None and explicit_tex_dir.is_dir():
        dirs.append(explicit_tex_dir)

    scene_dir = scene_dir.resolve()
    scene_name = scene_dir.name
    candidates = [
        scene_dir / "textures_png",
        scene_dir.parent.parent / "exported" / f"{scene_name}_open" / "textures",
        scene_dir.parent / "exported" / f"{scene_name}_open" / "textures",
        scene_dir.parent.parent / "exported" / "gateway_open" / "textures",
    ]
    for c in candidates:
        if c.is_dir() and c not in dirs:
            dirs.append(c)
    return dirs


# =============================================================================
# Fast IMSH Header Scanner & GrassField Reader
# =============================================================================

def _read_mesh_header_bounds(path: Path) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Read only the 52-byte IMSH header for fast AABB spatial indexing."""
    try:
        with path.open("rb") as f:
            buf = f.read(52)
    except OSError:
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), INVALID_ID, False
    if len(buf) < 48 or buf[0:4] != IMSH_MAGIC:
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), INVALID_ID, False
    x0, y0, z0, x1, y1, z1, _vc, _ic, _sc, mc = struct.unpack_from("<6f4I", buf, 8)
    mat0 = struct.unpack_from("<I", buf, 48)[0] if (mc > 0 and len(buf) >= 52) else INVALID_ID
    valid = (x0 <= x1) and math.isfinite(x0) and math.isfinite(x1)
    return (
        np.array([x0, y0, z0], dtype=np.float32),
        np.array([x1, y1, z1], dtype=np.float32),
        int(mat0),
        valid,
    )


def _hash32_np(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.uint32, copy=True)
    u ^= u >> np.uint32(16)
    u = (u * np.uint32(0x7FEB352D)) & np.uint32(0xFFFFFFFF)
    u ^= u >> np.uint32(15)
    u = (u * np.uint32(0x846CA68B)) & np.uint32(0xFFFFFFFF)
    u ^= u >> np.uint32(16)
    return u


def _hash21_np(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Deterministic world-space hash matching shaders.wgsl hash21() across tile seams."""
    p0 = np.modf(px * 0.1031)[0]
    p1 = np.modf(py * 0.1031)[0]
    p2 = p0.copy()
    p0 = np.where(p0 < 0.0, p0 + 1.0, p0)
    p1 = np.where(p1 < 0.0, p1 + 1.0, p1)
    p2 = np.where(p2 < 0.0, p2 + 1.0, p2)
    d = p0 * (p1 + 33.33) + p1 * (p2 + 33.33) + p2 * (p0 + 33.33)
    p0 = p0 + d
    p1 = p1 + d
    p2 = p2 + d
    res = np.modf((p0 + p1) * p2)[0]
    return np.where(res < 0.0, res + 1.0, res).astype(np.float32)


class GrassFieldLoader:
    """Memory-mapped reader for lossless UE5 FLandscapeComponentGrassData (grass_field.bin)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        data = self._mm
        if len(data) < 16 or data[0:4] != GRASS_MAGIC:
            raise ValueError(f"Invalid magic in {path}")
        ver, num_types, num_comps = struct.unpack_from("<3I", data, 4)
        if ver != 1:
            raise ValueError(f"Unsupported grass_field.bin version {ver}")

        pos = 16
        self.types: list[dict[str, Any]] = []
        for _ in range(num_types):
            (name_len,) = struct.unpack_from("<I", data, pos)
            pos += 4
            name = data[pos : pos + name_len].decode("utf-8", errors="replace")
            pos += name_len
            total_density, is_stone_only, is_leaf_floor, num_vars = struct.unpack_from("<fBBH", data, pos)
            pos += 8
            varieties = []
            for _ in range(num_vars):
                mesh_id, density, cum_w, min_s, max_s, rad_cm, flags = struct.unpack_from("<I5fI", data, pos)
                pos += 28
                varieties.append({
                    "mesh_id": int(mesh_id),
                    "density": float(density),
                    "cum_weight": float(cum_w),
                    "min_scale": float(min_s),
                    "max_scale": float(max_s),
                    "radius_cm": float(rad_cm),
                    "flags": int(flags),
                })
            self.types.append({
                "name": name,
                "total_density": float(total_density),
                "is_stone_only": bool(is_stone_only),
                "is_leaf_floor": bool(is_leaf_floor),
                "varieties": varieties,
            })

        self.components: list[dict[str, Any]] = []
        for _ in range(num_comps):
            base_gx, base_gy, ox, oy, ww, wh, side, num_layers = struct.unpack_from("<2i4f2I", data, pos)
            pos += 32
            num_el = side * side
            layers = []
            for _ in range(num_layers):
                type_id, seed_hash = struct.unpack_from("<2I", data, pos)
                pos += 8
                layers.append((int(type_id), int(seed_hash), pos, num_el))
                pos += num_el
            self.components.append({
                "base_gx": int(base_gx),
                "base_gy": int(base_gy),
                "origin_x": float(ox),
                "origin_y": float(oy),
                "world_w": float(ww),
                "world_h": float(wh),
                "side": int(side),
                "layers": layers,
            })

    def close(self) -> None:
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            self._file.close()
        except Exception:
            pass

    def generate_block_grass(
        self,
        gw: "GatewaySceneData",
        min_x_ue: float,
        min_y_ue: float,
        max_x_ue: float,
        max_y_ue: float,
        px_cm: float,
        density_scale: float = 0.65,
        max_instances: int = 160000,
    ) -> dict[tuple[int, bool], tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Deterministically scatter UE5 grass instances inside [min_x_ue..max_x_ue] x [min_y_ue..max_y_ue].
        Returns dict mapping (mesh_id, casts_shadow) -> (pos_bl Nx3, col_major_mats Nx16, inst_rand N).
        Automatically skips microscopic grass on coarse overview grids (px_cm > 45 cm/px).
        """
        if density_scale <= 0.0 or px_cm > 45.0:
            return {}

        cell_step = 2 if px_cm > 20.0 else 1
        eff_density = density_scale * (0.35 if px_cm > 20.0 else 1.0)
        small_xy_boost = 1.16 if px_cm <= 12.0 else 1.08
        ocean_z_cm = gw.ocean_z_m * 100.0

        grouped_pos: dict[tuple[int, bool], list[np.ndarray]] = {}
        grouped_mat: dict[tuple[int, bool], list[np.ndarray]] = {}
        grouped_rnd: dict[tuple[int, bool], list[np.ndarray]] = {}
        total_emitted = 0

        for comp in self.components:
            ox = comp["origin_x"]
            oy = comp["origin_y"]
            ww = comp["world_w"]
            wh = comp["world_h"]
            if ox + ww < min_x_ue or ox > max_x_ue or oy + wh < min_y_ue or oy > max_y_ue:
                continue

            side = comp["side"]
            cell_w = ww / side
            cell_h = wh / side
            cell_area_100m2 = (cell_w * cell_h * (cell_step * cell_step)) / 1_000_000.0

            sx0 = max(0, min(side - 1, int(math.floor((min_x_ue - ox) / cell_w)) - cell_step))
            sx1 = max(0, min(side - 1, int(math.ceil((max_x_ue - ox) / cell_w)) + cell_step))
            sy0 = max(0, min(side - 1, int(math.floor((min_y_ue - oy) / cell_h)) - cell_step))
            sy1 = max(0, min(side - 1, int(math.ceil((max_y_ue - oy) / cell_h)) + cell_step))
            sx_arr = np.arange((sx0 // cell_step) * cell_step, sx1 + 1, cell_step, dtype=np.int32)
            sy_arr = np.arange((sy0 // cell_step) * cell_step, sy1 + 1, cell_step, dtype=np.int32)
            if len(sx_arr) == 0 or len(sy_arr) == 0:
                continue

            for type_id, seed_hash, data_off, data_len in comp["layers"]:
                if total_emitted >= max_instances:
                    break
                if type_id >= len(self.types):
                    continue
                ty = self.types[type_id]
                varieties = ty["varieties"]
                if not varieties:
                    continue
                type_rate = ty["total_density"] * cell_area_100m2 * eff_density
                if type_rate <= 1e-5:
                    continue

                w_grid = np.frombuffer(self._mm, dtype=np.uint8, count=data_len, offset=data_off).reshape(side, side)
                sub_w = w_grid[np.ix_(sy_arr, sx_arr)]
                ly_i, lx_i = np.nonzero(sub_w >= 14)
                if len(ly_i) == 0:
                    continue

                w_vals = sub_w[ly_i, lx_i].astype(np.float32)
                sxs = sx_arr[lx_i].astype(np.uint32)
                sys_u = sy_arr[ly_i].astype(np.uint32)

                seed_base = (
                    np.uint32(seed_hash)
                    ^ np.uint32((comp["base_gx"] * 73856093) & 0xFFFFFFFF)
                    ^ np.uint32((comp["base_gy"] * 19349663) & 0xFFFFFFFF)
                )
                h0 = _hash32_np(
                    seed_base
                    ^ ((sxs * np.uint32(374761393) + sys_u * np.uint32(668265263)) & np.uint32(0xFFFFFFFF))
                )
                expected = (w_vals / 255.0) * type_rate
                base_cnt = np.floor(expected).astype(np.int32)
                frac = expected - base_cnt
                extra = ((h0 & np.uint32(0xFFFF)).astype(np.float32) / 65535.0) < frac
                counts = np.minimum(base_cnt + extra.astype(np.int32), 4)
                nonzero = counts > 0
                if not np.any(nonzero):
                    continue

                counts = counts[nonzero]
                sxs = sxs[nonzero]
                sys_u = sys_u[nonzero]
                h0 = h0[nonzero]

                # Expand per-cell counts vectorized
                cell_rep = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
                if total_emitted + len(cell_rep) > max_instances:
                    keep_n = max_instances - total_emitted
                    cell_rep = cell_rep[:keep_n]
                if len(cell_rep) == 0:
                    continue

                # k index within each cell (0..count-1)
                starts = np.cumsum(counts) - counts
                k_arr = (np.arange(len(cell_rep), dtype=np.int32) - starts[cell_rep]).astype(np.uint32)
                h = _hash32_np(h0[cell_rep] ^ ((k_arr + np.uint32(1)) * np.uint32(0x9E3779B9)))
                h2 = _hash32_np(h ^ np.uint32(0x85EBCA6B))

                jx = ((h2 & np.uint32(0xFF)).astype(np.float32) / 255.0 - 0.5) * (cell_step * 1.05)
                jy = (((h2 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.float32) / 255.0 - 0.5) * (cell_step * 1.05)
                u = np.clip((sxs[cell_rep].astype(np.float32) + 0.5 + jx) / side, 0.0, 0.99999)
                v = np.clip((sys_u[cell_rep].astype(np.float32) + 0.5 + jy) / side, 0.0, 0.99999)

                wx = ox + u * ww
                wy = oy + v * wh
                in_rect = (wx >= min_x_ue) & (wx <= max_x_ue) & (wy >= min_y_ue) & (wy <= max_y_ue)
                if not np.any(in_rect):
                    continue
                wx = wx[in_rect]
                wy = wy[in_rect]
                h = h[in_rect]
                h2 = h2[in_rect]

                # Sample terrain height, normal, and landscape holes vectorized
                wz, nx, ny, nz, is_hole = gw.sample_height_normal_hole_vec(wx, wy)
                valid = (~is_hole) & (wz >= ocean_z_cm + 24.0) & (nz >= 0.52)
                if not np.any(valid):
                    continue
                wx = wx[valid]
                wy = wy[valid]
                wz = wz[valid] - 2.0
                nx = nx[valid]
                ny = ny[valid]
                nz = nz[valid]
                h = h[valid]
                h2 = h2[valid]

                # Select variety per instance
                pick = (h & np.uint32(0xFFFF)).astype(np.float32) / 65535.0
                cum_w = np.array([vr["cum_weight"] for vr in varieties], dtype=np.float32)
                v_idx = np.clip(np.searchsorted(cum_w, pick, side="left"), 0, len(varieties) - 1)

                yaw = (((h2 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.float32) / 255.0) * (2.0 * math.pi)
                s_rand = ((h2 >> np.uint32(24)) & np.uint32(0xFF)).astype(np.float32) / 255.0

                # Terrain-aligned up vector in UE space, then convert to Blender RH meters!
                up_x = nx * 0.70
                up_y = ny * 0.70
                up_z = nz * 0.70 + 0.30
                up_len = np.maximum(1e-6, np.sqrt(up_x * up_x + up_y * up_y + up_z * up_z))
                up_x /= up_len
                up_y /= up_len
                up_z /= up_len

                cy = np.cos(yaw)
                sy = np.sin(yaw)
                dot_ru = cy * up_x + sy * up_y
                rx_x = cy - up_x * dot_ru
                rx_y = sy - up_y * dot_ru
                rx_z = -up_z * dot_ru
                rx_len = np.maximum(1e-6, np.sqrt(rx_x * rx_x + rx_y * rx_y + rx_z * rx_z))
                rx_x /= rx_len
                rx_y /= rx_len
                rx_z /= rx_len

                ry_x = up_y * rx_z - up_z * rx_y
                ry_y = up_z * rx_x - up_x * rx_z
                ry_z = up_x * rx_y - up_y * rx_x

                for vi, vr in enumerate(varieties):
                    vmask = v_idx == vi
                    if not np.any(vmask):
                        continue
                    n_v = int(vmask.sum())
                    total_emitted += n_v
                    sc_base = vr["min_scale"] + s_rand[vmask] * (vr["max_scale"] - vr["min_scale"])
                    is_stone = (vr["flags"] & 1) != 0
                    sc_xy = sc_base * (small_xy_boost if (not is_stone and vr["radius_cm"] < 105.0) else 1.0)
                    sc_z = sc_base

                    # UE 3x4 rows -> Blender column-major 4x4 (F @ M_ue @ F).T
                    r00 = rx_x[vmask] * sc_xy
                    r01 = ry_x[vmask] * sc_xy
                    r02 = up_x[vmask] * sc_z
                    tx = wx[vmask] * 0.01

                    r10 = rx_y[vmask] * sc_xy
                    r11 = ry_y[vmask] * sc_xy
                    r12 = up_y[vmask] * sc_z
                    ty_bl = -wy[vmask] * 0.01

                    r20 = rx_z[vmask] * sc_xy
                    r21 = ry_z[vmask] * sc_xy
                    r22 = up_z[vmask] * sc_z
                    tz = wz[vmask] * 0.01

                    # Column-major Blender 4x4: col0=(r00,-r10,r20,0), col1=(-r01,r11,-r21,0),
                    # col2=(r02,-r12,r22,0), col3=(tx,ty_bl,tz,1)
                    mats_col = np.zeros((n_v, 16), dtype=np.float32)
                    mats_col[:, 0] = r00
                    mats_col[:, 1] = -r10
                    mats_col[:, 2] = r20
                    mats_col[:, 4] = -r01
                    mats_col[:, 5] = r11
                    mats_col[:, 6] = -r21
                    mats_col[:, 8] = r02
                    mats_col[:, 9] = -r12
                    mats_col[:, 10] = r22
                    mats_col[:, 12] = tx
                    mats_col[:, 13] = ty_bl
                    mats_col[:, 14] = tz
                    mats_col[:, 15] = 1.0

                    pos_bl = np.stack([tx, ty_bl, tz], axis=-1).astype(np.float32)
                    rnd = _hash21_np(wx[vmask] * 0.0137, wy[vmask] * 0.0173)

                    key = (vr["mesh_id"], not is_stone)
                    grouped_pos.setdefault(key, []).append(pos_bl)
                    grouped_mat.setdefault(key, []).append(mats_col)
                    grouped_rnd.setdefault(key, []).append(rnd)

        out: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for key in grouped_pos:
            out[key] = (
                np.concatenate(grouped_pos[key], axis=0),
                np.concatenate(grouped_mat[key], axis=0),
                np.concatenate(grouped_rnd[key], axis=0),
            )
        return out


# =============================================================================
# GatewaySceneData: Persistent Memory-Mapped Scene Metadata & Spatial Index
# =============================================================================

class GatewaySceneData:
    def __init__(
        self,
        scene_dir: Path,
        tex_dir: Path | None = None,
        enable_grass: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.scene_dir = Path(scene_dir).resolve()
        self.tex_png_dirs = discover_texture_dirs(self.scene_dir, tex_dir)

        self.manifest = json.loads((self.scene_dir / "manifest.json").read_text("utf-8"))
        self.materials = json.loads((self.scene_dir / "materials.json").read_text("utf-8"))
        self.mat_by_id: dict[int, dict[str, Any]] = {int(m["Id"]): m for m in self.materials}

        self.ls = self.manifest["Landscape"]
        self.gw = int(self.ls["GridWidth"])
        self.gh = int(self.ls["GridHeight"])
        self.origin_x = float(self.ls["OriginX"])
        self.origin_y = float(self.ls["OriginY"])
        self.origin_z = float(self.ls["OriginZ"])
        self.scale_x = float(self.ls["ScaleX"])
        self.scale_y = float(self.ls["ScaleY"])
        self.scale_z = float(self.ls["ScaleZ"])
        self.ocean_z_m = float(self.ls["OceanHeight"]) * 0.01

        # Exact square world bounds in UE cm (matches pyramid_manifest.json!)
        wmin = self.manifest["WorldMin"]
        wmax = self.manifest["WorldMax"]
        self.world_min_cm = (float(wmin[0]), float(wmin[1]))
        self.world_max_cm = (float(wmax[0]), float(wmax[1]))
        self.world_z_max_m = float(wmax[2]) * 0.01

        # Exact landscape extents in Blender meters
        self.bl_x_min_m = self.origin_x * 0.01
        self.bl_x_max_m = (self.origin_x + (self.gw - 1) * self.scale_x) * 0.01
        self.bl_y_max_m = -self.origin_y * 0.01
        self.bl_y_min_m = -(self.origin_y + (self.gh - 1) * self.scale_y) * 0.01
        self.world_span_x_m = self.bl_x_max_m - self.bl_x_min_m
        self.world_span_y_m = self.bl_y_max_m - self.bl_y_min_m

        ls_dir = self.scene_dir / "landscape"
        self.hm = np.memmap(ls_dir / "heightmap.u16", dtype="<u2", mode="r", shape=(self.gh, self.gw))
        self.nm = np.memmap(ls_dir / "normals.rg8", dtype=np.uint8, mode="r", shape=(self.gh, self.gw, 2))
        self.holes = np.memmap(ls_dir / "holes.u8", dtype=np.uint8, mode="r", shape=(self.gh, self.gw))
        self.w0 = np.memmap(ls_dir / "weights_0.rgba8", dtype=np.uint8, mode="r", shape=(self.gh, self.gw, 4))
        self.w1 = np.memmap(ls_dir / "weights_1.rgba8", dtype=np.uint8, mode="r", shape=(self.gh, self.gw, 4))
        self.w2 = np.memmap(ls_dir / "weights_2.r8", dtype=np.uint8, mode="r", shape=(self.gh, self.gw))

        self.overrides = np.fromfile(self.scene_dir / "material_overrides.u32", dtype="<u4")
        self.inst = np.memmap(self.scene_dir / "instances.bin", dtype=INST_DTYPE, mode="r")

        # Material classification tables
        self.ground_road_mats: set[int] = set()
        self.no_shadow_decal_mats: set[int] = set()
        self.ocean_mats: set[int] = set()
        self.water_mats: set[int] = set()
        self.foliage_mats: set[int] = set()
        for m in self.materials:
            mid = int(m["Id"])
            p = str(m.get("Path", "")).lower()
            if "dirtroad" in p or "road_gravel" in p:
                self.ground_road_mats.add(mid)
                self.no_shadow_decal_mats.add(mid)
            if (
                "mi_dy_road_decals" in p
                or "mi_dy_roadtrim" in p
                or "mi_decals_ranger" in p
                or "mi_damage_pack" in p
            ):
                self.no_shadow_decal_mats.add(mid)
            wk = int(m.get("WaterKind", 0))
            if wk == 1:
                self.ocean_mats.add(mid)
            elif wk != 0:
                self.water_mats.add(mid)
            if m.get("IsFoliage", False):
                self.foliage_mats.add(mid)

        # Read 52-byte IMSH headers once (parallel + cached in temp dir -> <0.1s warm startup!)
        n_static = int(self.manifest["StaticMeshCount"])
        n_spline = int(self.manifest["SplineMeshCount"])
        sig_raw = f"{self.scene_dir}|{self.manifest.get('ExtractedAtUtc', '')}|{n_static}|{n_spline}"
        sig_hash = hashlib.sha1(sig_raw.encode("utf-8")).hexdigest()[:16]
        hdr_cache_path = Path(tempfile.gettempdir()) / "isle_cycles_cache" / f"headers_{sig_hash}.npz"

        loaded_from_cache = False
        if hdr_cache_path.exists():
            try:
                npz = np.load(hdr_cache_path)
                if len(npz["static_mat0"]) == n_static and len(npz["spline_mat0"]) == n_spline:
                    self.static_bmin = npz["static_bmin"]
                    self.static_bmax = npz["static_bmax"]
                    self.static_mat0 = npz["static_mat0"]
                    self.static_valid = npz["static_valid"]
                    self.spline_bmin = npz["spline_bmin"]
                    self.spline_bmax = npz["spline_bmax"]
                    self.spline_mat0 = npz["spline_mat0"]
                    self.spline_valid = npz["spline_valid"]
                    loaded_from_cache = True
            except Exception:
                loaded_from_cache = False

        if not loaded_from_cache:
            self.static_bmin = np.zeros((n_static, 3), dtype=np.float32)
            self.static_bmax = np.zeros((n_static, 3), dtype=np.float32)
            self.static_mat0 = np.full(n_static, INVALID_ID, dtype=np.uint32)
            self.static_valid = np.zeros(n_static, dtype=bool)
            self.spline_bmin = np.zeros((n_spline, 3), dtype=np.float32)
            self.spline_bmax = np.zeros((n_spline, 3), dtype=np.float32)
            self.spline_mat0 = np.full(n_spline, INVALID_ID, dtype=np.uint32)
            self.spline_valid = np.zeros(n_spline, dtype=bool)

            m_dir = self.scene_dir / "meshes"
            s_dir = self.scene_dir / "splines"
            m_paths = [m_dir / f"m_{i:06d}.bin" for i in range(n_static)]
            s_paths = [s_dir / f"s_{i:06d}.bin" for i in range(n_spline)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                m_res = list(pool.map(_read_mesh_header_bounds, m_paths))
                s_res = list(pool.map(_read_mesh_header_bounds, s_paths))
            for i, (b0, b1, m0, ok) in enumerate(m_res):
                self.static_bmin[i] = b0
                self.static_bmax[i] = b1
                self.static_mat0[i] = m0
                self.static_valid[i] = ok
            for i, (b0, b1, m0, ok) in enumerate(s_res):
                self.spline_bmin[i] = b0
                self.spline_bmax[i] = b1
                self.spline_mat0[i] = m0
                self.spline_valid[i] = ok

            try:
                hdr_cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_npz = hdr_cache_path.with_name(hdr_cache_path.stem + ".tmp.npz")
                np.savez(
                    tmp_npz,
                    static_bmin=self.static_bmin,
                    static_bmax=self.static_bmax,
                    static_mat0=self.static_mat0,
                    static_valid=self.static_valid,
                    spline_bmin=self.spline_bmin,
                    spline_bmax=self.spline_bmax,
                    spline_mat0=self.spline_mat0,
                    spline_valid=self.spline_valid,
                )
                tmp_npz.replace(hdr_cache_path)
            except OSError:
                pass

        # GrassField loader (if enabled & present)
        self.grass_field: GrassFieldLoader | None = None
        gf_path = self.scene_dir / "grass_field.bin"
        if enable_grass and gf_path.exists():
            self.grass_field = GrassFieldLoader(gf_path)

        # Build compact vectorized spatial index for non-grass instances (~2.36M rows, ~40 MB RAM)
        flags = self.inst["flags"]
        non_grass_mask = (flags & FLAG_IS_GRASS) == 0
        self.ng_indices = np.nonzero(non_grass_mask)[0].astype(np.uint32)
        ng_mids = self.inst["mesh_id"][self.ng_indices]
        ng_is_sp = (ng_mids & np.uint32(SPLINE_MESH_BIT)) != 0
        ng_raw = ng_mids & np.uint32(0x7FFFFFFF)

        # Lookup local center & half-extents for every non-grass instance
        n_ng = len(self.ng_indices)
        lc = np.zeros((n_ng, 3), dtype=np.float32)
        lh = np.zeros((n_ng, 3), dtype=np.float32)
        valid = np.zeros(n_ng, dtype=bool)
        st_mask = ~ng_is_sp
        if np.any(st_mask):
            ids = np.minimum(ng_raw[st_mask], max(0, n_static - 1))
            lc[st_mask] = 0.5 * (self.static_bmin[ids] + self.static_bmax[ids])
            lh[st_mask] = 0.5 * (self.static_bmax[ids] - self.static_bmin[ids])
            valid[st_mask] = self.static_valid[ids]
        if np.any(ng_is_sp):
            ids = np.minimum(ng_raw[ng_is_sp], max(0, n_spline - 1))
            lc[ng_is_sp] = 0.5 * (self.spline_bmin[ids] + self.spline_bmax[ids])
            lh[ng_is_sp] = 0.5 * (self.spline_bmax[ids] - self.spline_bmin[ids])
            valid[ng_is_sp] = self.spline_valid[ids]

        # Filter to valid headers before computing world AABBs
        self.ng_indices = self.ng_indices[valid]
        lc = lc[valid]
        lh = lh[valid]
        m_arr = self.inst["m"][self.ng_indices]

        cx = m_arr[:, 0] * lc[:, 0] + m_arr[:, 1] * lc[:, 1] + m_arr[:, 2] * lc[:, 2] + m_arr[:, 3]
        cy = m_arr[:, 4] * lc[:, 0] + m_arr[:, 5] * lc[:, 1] + m_arr[:, 6] * lc[:, 2] + m_arr[:, 7]
        hx = np.abs(m_arr[:, 0]) * lh[:, 0] + np.abs(m_arr[:, 1]) * lh[:, 1] + np.abs(m_arr[:, 2]) * lh[:, 2]
        hy = np.abs(m_arr[:, 4]) * lh[:, 0] + np.abs(m_arr[:, 5]) * lh[:, 1] + np.abs(m_arr[:, 6]) * lh[:, 2]

        self.ng_ax0 = (cx - hx).astype(np.float32)
        self.ng_ax1 = (cx + hx).astype(np.float32)
        self.ng_ay0 = (cy - hy).astype(np.float32)
        self.ng_ay1 = (cy + hy).astype(np.float32)
        self.ng_rad = np.hypot(hx, hy).astype(np.float32)
        self.ng_keep_always = np.zeros(len(self.ng_indices), dtype=bool)

        # Keep track of whether each indexed instance is an UE flat ocean plane (WaterKind==1)
        ng_flags = self.inst["flags"][self.ng_indices]
        ng_mids_v = self.inst["mesh_id"][self.ng_indices]
        ng_is_sp_v = (ng_mids_v & np.uint32(SPLINE_MESH_BIT)) != 0
        ng_raw_v = ng_mids_v & np.uint32(0x7FFFFFFF)
        mat0 = np.where(
            ng_is_sp_v,
            self.spline_mat0[np.minimum(ng_raw_v, max(0, n_spline - 1))],
            self.static_mat0[np.minimum(ng_raw_v, max(0, n_static - 1))],
        )
        # Drop pure UE ocean-tile instances from spatial queries right away (replaced by endless ocean!)
        ocean_lut = np.zeros(max(1, max(self.mat_by_id.keys(), default=0) + 1), dtype=bool)
        for om in self.ocean_mats:
            ocean_lut[om] = True
        is_water_flag = (ng_flags & FLAG_IS_WATER) != 0
        ov_cnt = self.inst["ov_cnt"][self.ng_indices]
        ov_off = self.inst["ov_off"][self.ng_indices]
        has_ov0 = is_water_flag & (ov_cnt > 0) & (ov_off != INVALID_ID) & (ov_off < len(self.overrides))
        eff_mat0 = mat0.copy()
        if np.any(has_ov0):
            ov0_vals = self.overrides[ov_off[has_ov0]]
            valid_ov0 = ov0_vals != INVALID_ID
            idx_ov = np.nonzero(has_ov0)[0][valid_ov0]
            eff_mat0[idx_ov] = ov0_vals[valid_ov0]
        is_ue_ocean = is_water_flag & (eff_mat0 < len(ocean_lut)) & ocean_lut[np.minimum(eff_mat0, len(ocean_lut) - 1)]
        keep_non_ocean = ~is_ue_ocean
        self.ng_indices = self.ng_indices[keep_non_ocean]
        self.ng_ax0 = self.ng_ax0[keep_non_ocean]
        self.ng_ax1 = self.ng_ax1[keep_non_ocean]
        self.ng_ay0 = self.ng_ay0[keep_non_ocean]
        self.ng_ay1 = self.ng_ay1[keep_non_ocean]
        self.ng_rad = self.ng_rad[keep_non_ocean]
        # Never radius-cull water or spline meshes even on coarse overview grids
        self.ng_keep_always = (is_water_flag | ng_is_sp_v)[keep_non_ocean]

        print(
            f"[Scene] Indexed {len(self.ng_indices):,} non-ocean/non-grass instances "
            f"(+{len(self.inst) - len(self.ng_indices):,} grass/ocean) in {time.perf_counter() - t0:.2f}s"
        )

    def close(self) -> None:
        if self.grass_field is not None:
            self.grass_field.close()
            self.grass_field = None

    def landscape_max_z_m(self, min_x_ue: float, min_y_ue: float, max_x_ue: float, max_y_ue: float) -> float:
        gx0 = max(0, min(self.gw - 1, int(math.floor((min_x_ue - self.origin_x) / self.scale_x)) - 1))
        gx1 = max(0, min(self.gw - 1, int(math.ceil((max_x_ue - self.origin_x) / self.scale_x)) + 1))
        gy0 = max(0, min(self.gh - 1, int(math.floor((min_y_ue - self.origin_y) / self.scale_y)) - 1))
        gy1 = max(0, min(self.gh - 1, int(math.ceil((max_y_ue - self.origin_y) / self.scale_y)) + 1))
        step = max(1, max(gx1 - gx0, gy1 - gy0) // 128)
        h_max = float(self.hm[gy0 : gy1 + 1 : step, gx0 : gx1 + 1 : step].max())
        return float((self.origin_z + ((h_max - 32768.0) / 128.0) * self.scale_z) * 0.01)

    def query_instances_ue(
        self,
        min_x_ue: float,
        min_y_ue: float,
        max_x_ue: float,
        max_y_ue: float,
        min_radius_cm: float = 0.0,
    ) -> np.ndarray:
        """Fast vectorized AABB overlap query returning indices into self.inst."""
        mask = (
            (self.ng_ax1 >= min_x_ue)
            & (self.ng_ax0 <= max_x_ue)
            & (self.ng_ay1 >= min_y_ue)
            & (self.ng_ay0 <= max_y_ue)
        )
        if min_radius_cm > 0.0:
            mask &= self.ng_keep_always | (self.ng_rad >= min_radius_cm)
        return self.ng_indices[mask]

    def is_pure_deep_ocean_ue(
        self,
        min_x_ue: float,
        min_y_ue: float,
        max_x_ue: float,
        max_y_ue: float,
        margin_cm: float = 18000.0,
    ) -> bool:
        """True if region + margin is strictly deep ocean (>6m underwater, zero meshes)."""
        zmax = self.landscape_max_z_m(
            min_x_ue - margin_cm,
            min_y_ue - margin_cm,
            max_x_ue + margin_cm,
            max_y_ue + margin_cm,
        )
        if zmax >= self.ocean_z_m - 6.0:
            return False
        hits = self.query_instances_ue(
            min_x_ue - margin_cm,
            min_y_ue - margin_cm,
            max_x_ue + margin_cm,
            max_y_ue + margin_cm,
        )
        return len(hits) == 0

    def sample_height_normal_hole_vec(
        self,
        wx: np.ndarray,
        wy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized bilinear height (cm), normal, and hole flag lookup in UE coordinates."""
        fx = np.clip((wx - self.origin_x) / self.scale_x, 0.0, self.gw - 1.0001)
        fy = np.clip((wy - self.origin_y) / self.scale_y, 0.0, self.gh - 1.0001)
        x0 = fx.astype(np.int32)
        y0 = fy.astype(np.int32)
        x1 = np.minimum(x0 + 1, self.gw - 1)
        y1 = np.minimum(y0 + 1, self.gh - 1)
        tx = fx - x0
        ty = fy - y0

        def _h_cm(yy, xx):
            h16 = self.hm[yy, xx].astype(np.float64)
            return (self.origin_z + ((h16 - 32768.0) / 128.0) * self.scale_z).astype(np.float32)

        z00 = _h_cm(y0, x0)
        z10 = _h_cm(y0, x1)
        z01 = _h_cm(y1, x0)
        z11 = _h_cm(y1, x1)
        wz = (z00 * (1.0 - tx) + z10 * tx) * (1.0 - ty) + (z01 * (1.0 - tx) + z11 * tx) * ty

        nm_raw = self.nm[y0, x0]
        nx = nm_raw[:, 0].astype(np.float32) * (2.0 / 255.0) - 1.0
        ny = nm_raw[:, 1].astype(np.float32) * (2.0 / 255.0) - 1.0
        nz = np.sqrt(np.maximum(0.001, 1.0 - nx * nx - ny * ny))

        xr = np.clip(np.rint((wx - self.origin_x) / self.scale_x).astype(np.int32), 0, self.gw - 1)
        yr = np.clip(np.rint((wy - self.origin_y) / self.scale_y).astype(np.int32), 0, self.gh - 1)
        is_hole = self.holes[yr, xr] > 127
        return wz, nx, ny, nz, is_hole

    def primary_mat_for_instance(self, raw_mesh_id: int, is_spline: bool, eff_ov: tuple[int, ...]) -> int:
        if eff_ov and eff_ov[0] != INVALID_ID:
            return eff_ov[0]
        if is_spline:
            if raw_mesh_id < len(self.spline_mat0):
                return int(self.spline_mat0[raw_mesh_id])
        else:
            if raw_mesh_id < len(self.static_mat0):
                return int(self.static_mat0[raw_mesh_id])
        return INVALID_ID


# =============================================================================
# Collections & Reusable Geometry Nodes Instancer Setup
# =============================================================================

def reset_blender_scene() -> None:
    """Release persistent Cycles GPU caches and reset Blender cleanly between macro-blocks."""
    try:
        if bpy.context.scene is not None:
            bpy.context.scene.render.use_persistent_data = False
    except Exception:
        pass
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gc.collect()


def create_project_collections(scene: bpy.types.Scene) -> dict[str, bpy.types.Collection]:
    """Create the clean standard collection hierarchy for rendering and .blend inspection."""
    names = ("Terrain", "Ocean", "Structures", "Foliage", "Water", "Lighting", "Camera_Ortho", "_Prototypes")
    cols: dict[str, bpy.types.Collection] = {}
    for name in names:
        col = bpy.data.collections.new(name)
        scene.collection.children.link(col)
        cols[name] = col
    cols["_Prototypes"].hide_viewport = True
    cols["_Prototypes"].hide_render = True
    return cols


def get_or_create_instancer_ng() -> bpy.types.NodeTree:
    """Create one shared Geometry Nodes tree that instances a Prototype object with FLOAT4X4 transforms."""
    name = "Isle_GN_Instancer"
    existing = bpy.data.node_groups.get(name)
    if existing is not None:
        return existing

    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Prototype", in_out="INPUT", socket_type="NodeSocketObject")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.inputs["As Instance"].default_value = True
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    na_xf = ng.nodes.new("GeometryNodeInputNamedAttribute")
    na_xf.data_type = "FLOAT4X4"
    na_xf.inputs["Name"].default_value = "inst_xform"
    sit = ng.nodes.new("GeometryNodeSetInstanceTransform")

    ng.links.new(gi.outputs["Prototype"], oi.inputs["Object"])
    ng.links.new(gi.outputs["Geometry"], iop.inputs["Points"])
    ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    ng.links.new(iop.outputs["Instances"], sit.inputs["Instances"])
    ng.links.new(na_xf.outputs["Attribute"], sit.inputs["Transform"])
    ng.links.new(sit.outputs["Instances"], go.inputs["Geometry"])
    return ng


# =============================================================================
# Watertight Terrain Patch & Endless Ocean Builders
# =============================================================================

def create_terrain_patch_for_bounds(
    gw: GatewaySceneData,
    mlib: MaterialLibrary,
    terrain_col: bpy.types.Collection,
    min_x_ue: float,
    min_y_ue: float,
    max_x_ue: float,
    max_y_ue: float,
    step: int,
    cache_dir: Path,
    tag: str = "block",
) -> bpy.types.Object | None:
    """Build exact watertight landscape mesh + cropped biome weightmap PNGs covering UE rect."""
    step = max(1, int(step))
    gx0 = max(0, min(gw.gw - 1, int(math.floor((min_x_ue - gw.origin_x) / gw.scale_x)) - step))
    gx1 = max(0, min(gw.gw - 1, int(math.ceil((max_x_ue - gw.origin_x) / gw.scale_x)) + step))
    gy0 = max(0, min(gw.gh - 1, int(math.floor((min_y_ue - gw.origin_y) / gw.scale_y)) - step))
    gy1 = max(0, min(gw.gh - 1, int(math.ceil((max_y_ue - gw.origin_y) / gw.scale_y)) + step))

    # Snap grid indices to multiples of `step` so adjacent macro-blocks have 100% identical vertices!
    gx0 = (gx0 // step) * step
    gy0 = (gy0 // step) * step
    gx1 = min(gw.gw - 1, ((gx1 + step - 1) // step) * step)
    gy1 = min(gw.gh - 1, ((gy1 + step - 1) // step) * step)
    if gx1 <= gx0 or gy1 <= gy0:
        return None

    xs = np.arange(gx0, gx1, step, dtype=np.int32)
    if xs[-1] != gx1:
        xs = np.append(xs, gx1)
    ys = np.arange(gy0, gy1, step, dtype=np.int32)
    if ys[-1] != gy1:
        ys = np.append(ys, gy1)

    # Export cropped weightmap PNGs aligned with exact texel centers for seamless borders
    w_side_x = min(2048, gx1 - gx0 + 1)
    w_side_y = min(2048, gy1 - gy0 + 1)
    wxs = np.linspace(gx0, gx1, w_side_x).astype(np.int32)
    wys = np.linspace(gy0, gy1, w_side_y).astype(np.int32)

    w_dir = cache_dir / "weightmaps"
    p0 = w_dir / f"{tag}_w0.png"
    p1 = w_dir / f"{tag}_w1.png"
    p2 = w_dir / f"{tag}_w2.png"
    save_png_np(p0, gw.w0[np.ix_(wys, wxs)])
    save_png_np(p1, gw.w1[np.ix_(wys, wxs)])
    save_png_np(p2, gw.w2[np.ix_(wys, wxs)])

    mat = build_landscape_material(gw, mlib, f"Landscape_{tag}", p0, p1, p2)

    # Split large terrain patches into watertight <=768x768 chunks (~1.1M tris max per BLAS)
    # so Cycles HIPRT/OptiX BLAS scratch buffers never overflow GPU VRAM!
    max_chunk = 768
    created_objs: list[bpy.types.Object] = []
    chunk_id = 0
    for y_start in range(0, len(ys) - 1, max_chunk):
        y_end = min(len(ys) - 1, y_start + max_chunk)
        ys_c = ys[y_start : y_end + 1]
        ny = len(ys_c)
        for x_start in range(0, len(xs) - 1, max_chunk):
            x_end = min(len(xs) - 1, x_start + max_chunk)
            xs_c = xs[x_start : x_end + 1]
            nx = len(xs_c)

            h16 = gw.hm[np.ix_(ys_c, xs_c)].astype(np.float32)
            z_m = (gw.origin_z + ((h16 - 32768.0) / 128.0) * gw.scale_z) * 0.01
            x_m = (gw.origin_x + xs_c.astype(np.float32) * gw.scale_x) * 0.01
            y_m = -((gw.origin_y + ys_c.astype(np.float32) * gw.scale_y) * 0.01)

            xx, yy = np.meshgrid(x_m, y_m)
            verts = np.stack([xx, yy, z_m], axis=-1).reshape(-1, 3)

            h_mask = gw.holes[np.ix_(ys_c, xs_c)] > 127
            all_hole = h_mask[:-1, :-1] & h_mask[:-1, 1:] & h_mask[1:, :-1] & h_mask[1:, 1:]
            ky, kx = np.nonzero(~all_hole)
            if len(ky) == 0:
                continue

            i00 = ky * nx + kx
            i10 = i00 + 1
            i01 = (ky + 1) * nx + kx
            i11 = i01 + 1
            faces = np.stack([i00, i01, i11, i10], axis=-1).astype(np.int32)
            n_faces = len(faces)

            cname = f"Gateway_Terrain_{tag}" if (len(xs) - 1 <= max_chunk and len(ys) - 1 <= max_chunk) else f"Gateway_Terrain_{tag}_{chunk_id}"
            chunk_id += 1
            mesh = bpy.data.meshes.new(cname)
            mesh.vertices.add(len(verts))
            mesh.vertices.foreach_set("co", verts.ravel())
            mesh.loops.add(n_faces * 4)
            mesh.loops.foreach_set("vertex_index", faces.ravel())
            mesh.polygons.add(n_faces)
            mesh.polygons.foreach_set("loop_start", np.arange(0, n_faces * 4, 4, dtype=np.int32))
            mesh.polygons.foreach_set("loop_total", np.full(n_faces, 4, dtype=np.int32))
            mesh.polygons.foreach_set("use_smooth", np.ones(n_faces, dtype=bool))

            u_arr = ((xs_c - gx0).astype(np.float32) / max(1.0, float(gx1 - gx0))) * ((w_side_x - 1.0) / w_side_x) + (0.5 / w_side_x)
            v_arr = 1.0 - (
                ((ys_c - gy0).astype(np.float32) / max(1.0, float(gy1 - gy0))) * ((w_side_y - 1.0) / w_side_y) + (0.5 / w_side_y)
            )
            uu, vv = np.meshgrid(u_arr, v_arr)
            uv_v = np.stack([uu, vv], axis=-1).reshape(-1, 2)
            uv_layer = mesh.uv_layers.new(name="UVMap")
            uv_layer.data.foreach_set("uv", uv_v[faces.ravel()].ravel())
            mesh.update()

            mesh.materials.append(mat)
            obj = bpy.data.objects.new(cname, mesh)
            terrain_col.objects.link(obj)
            created_objs.append(obj)

    return created_objs[0] if created_objs else None


def create_ocean_plane(
    gw: GatewaySceneData,
    mlib: MaterialLibrary,
    ocean_col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create the seamless bathymetric ocean plane spanning the full world + generous margin."""
    cx = 0.5 * (gw.bl_x_min_m + gw.bl_x_max_m)
    cy = 0.5 * (gw.bl_y_min_m + gw.bl_y_max_m)
    span = max(gw.world_span_x_m, gw.world_span_y_m) + 12000.0
    half = span * 0.5

    mesh = bpy.data.meshes.new("Gateway_Ocean_Mesh")
    # Place the endless ocean plane at UE5's native wk=1 ocean mesh Z (~202.04 m, 6 cm below
    # Landscape OceanHeight 202.10 m) so sea-level swamps (wk=3, 202.08..202.10 m) and low
    # tidal river mouths (wk=4, 202.07+ m) sit cleanly above it without z-fighting or occlusion.
    ocean_plane_z = gw.ocean_z_m - 0.06
    verts = np.array(
        [
            [cx - half, cy - half, ocean_plane_z],
            [cx + half, cy - half, ocean_plane_z],
            [cx + half, cy + half, ocean_plane_z],
            [cx - half, cy + half, ocean_plane_z],
        ],
        dtype=np.float32,
    )
    mesh.vertices.add(4)
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(4)
    mesh.loops.foreach_set("vertex_index", np.array([0, 1, 2, 3], dtype=np.int32))
    mesh.polygons.add(1)
    mesh.polygons.foreach_set("loop_start", np.array([0], dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.array([4], dtype=np.int32))
    mesh.update()

    mesh.materials.append(build_ocean_material(gw, mlib))
    obj = bpy.data.objects.new("Gateway_Endless_Ocean", mesh)
    # Keep visible_shadow=True so Cycles evaluates the ocean Is Shadow Ray branch
    # for noise-free sun-aligned underwater caustics on reefs and shallow beaches.
    obj.visible_shadow = True
    ocean_col.objects.link(obj)
    return obj


# =============================================================================
# IMSH Mesh Loader (with Ground Road Conformation)
# =============================================================================

def _conform_road_positions_ue(
    gw: GatewaySceneData,
    raw_spline_id: int,
    pos_ue: np.ndarray,
    inst_m: np.ndarray,
) -> np.ndarray:
    """
    Drape ground road spline vertices smoothly onto the landscape surface (+3.5cm lift)
    so dirt/gravel roads never slice into hillsides or z-fight at intersections, while
    leaving deep-buried abandoned splines (<-3.5m) and elevated bridge approaches (>+2.6m) intact.
    """
    m = inst_m.astype(np.float64)
    m3 = np.array(
        [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]],
        dtype=np.float64,
    )
    det = float(np.linalg.det(m3))
    if not math.isfinite(det) or abs(det) < 1e-10:
        return pos_ue
    inv_m3 = np.linalg.inv(m3)
    t = np.array([m[3], m[7], m[11]], dtype=np.float64)

    w = pos_ue.astype(np.float64) @ m3.T + t
    ls_z, _nx, _ny, ls_nz, is_hole = gw.sample_height_normal_hole_vec(
        w[:, 0].astype(np.float32),
        w[:, 1].astype(np.float32),
    )
    dz = w[:, 2] - ls_z.astype(np.float64)
    if float(np.median(dz)) < -350.0:
        return pos_ue

    blend = np.where(
        is_hole | (dz >= 360.0),
        0.0,
        np.where(dz <= 260.0, 1.0, 1.0 - ((dz - 260.0) / 100.0) ** 2 * (3.0 - 2.0 * ((dz - 260.0) / 100.0))),
    )
    if not np.any(blend > 1e-4):
        return pos_ue

    h = ((raw_spline_id * 2654435761) & 0xFFFFFFFF) ^ ((raw_spline_id * 2246822519) & 0xFFFFFFFF)
    micro_cm = ((h & 0xFF) / 255.0) * 1.5
    slope_lift = (1.0 - np.clip(ls_nz.astype(np.float64), 0.25, 1.0)) * 22.0
    target_z = ls_z.astype(np.float64) + 3.5 + slope_lift + micro_cm
    w[:, 2] = w[:, 2] + (target_z - w[:, 2]) * blend
    local_new = (w - t) @ inv_m3.T
    return local_new.astype(np.float32)


def load_imsh_mesh(
    gw: GatewaySceneData,
    mlib: MaterialLibrary,
    raw_mesh_id: int,
    is_spline: bool,
    eff_mat_ids: tuple[int, ...],
    cache: dict[tuple[bool, int, tuple[int, ...]], bpy.types.Mesh | None],
    conform_inst_m: np.ndarray | None = None,
) -> bpy.types.Mesh | None:
    key = (is_spline, raw_mesh_id, eff_mat_ids)
    if conform_inst_m is None and key in cache:
        return cache[key]

    path = (
        gw.scene_dir / "splines" / f"s_{raw_mesh_id:06d}.bin"
        if is_spline
        else gw.scene_dir / "meshes" / f"m_{raw_mesh_id:06d}.bin"
    )
    if not path.exists():
        if conform_inst_m is None:
            cache[key] = None
        return None

    data = path.read_bytes()
    if len(data) < 48:
        if conform_inst_m is None:
            cache[key] = None
        return None
    magic, _ver, _x0, _y0, _z0, _x1, _y1, _z1, vc, ic, sc, mc = struct.unpack_from("<4sI6f4I", data, 0)
    if magic != IMSH_MAGIC or vc == 0 or ic < 3:
        if conform_inst_m is None:
            cache[key] = None
        return None

    off = 48
    default_mats = struct.unpack_from(f"<{mc}I", data, off)
    off += mc * 4
    sections = [struct.unpack_from("<4I", data, off + i * 16) for i in range(sc)]
    off += sc * 16
    verts = np.frombuffer(data, dtype=IMSH_VTX_DTYPE, count=vc, offset=off)
    off += vc * 52
    indices = np.frombuffer(data, dtype="<u4", count=ic, offset=off)

    slot_mats = list(default_mats)
    for si, ov_id in enumerate(eff_mat_ids):
        if si < len(slot_mats) and ov_id != INVALID_ID:
            slot_mats[si] = ov_id

    kept_tris = []
    kept_slot_idx = []
    used_mat_slots: list[int] = []
    slot_to_local: dict[int, int] = {}

    for mat_slot, first_idx, idx_cnt, _flags in sections:
        if idx_cnt < 3 or first_idx + idx_cnt > ic:
            continue
        mid = slot_mats[mat_slot] if mat_slot < len(slot_mats) else INVALID_ID
        m_info = gw.mat_by_id.get(mid)
        if m_info is not None:
            if m_info.get("SkipRender", False):
                continue
            if int(m_info.get("WaterKind", 0)) == 1:
                continue
        if mid not in slot_to_local:
            slot_to_local[mid] = len(used_mat_slots)
            used_mat_slots.append(mid)
        local_slot = slot_to_local[mid]
        tri_cnt = idx_cnt // 3
        tri_arr = indices[first_idx : first_idx + tri_cnt * 3].reshape(-1, 3)
        valid = (
            (tri_arr[:, 0] != tri_arr[:, 1])
            & (tri_arr[:, 1] != tri_arr[:, 2])
            & (tri_arr[:, 0] != tri_arr[:, 2])
            & (tri_arr[:, 0] < vc)
            & (tri_arr[:, 1] < vc)
            & (tri_arr[:, 2] < vc)
        )
        tri_arr = tri_arr[valid]
        if len(tri_arr) == 0:
            continue
        kept_tris.append(tri_arr)
        kept_slot_idx.append(np.full(len(tri_arr), local_slot, dtype=np.int32))

    if not kept_tris:
        if conform_inst_m is None:
            cache[key] = None
        return None

    all_tris = np.concatenate(kept_tris, axis=0)
    all_slots = np.concatenate(kept_slot_idx, axis=0)
    n_tris = len(all_tris)

    pos_ue = np.nan_to_num(verts["pos"], nan=0.0, posinf=0.0, neginf=0.0)
    if conform_inst_m is not None:
        pos_ue = _conform_road_positions_ue(gw, raw_mesh_id, pos_ue, conform_inst_m)

    pos = np.empty((vc, 3), dtype=np.float32)
    pos[:, 0] = pos_ue[:, 0] * 0.01
    pos[:, 1] = -pos_ue[:, 1] * 0.01
    pos[:, 2] = pos_ue[:, 2] * 0.01

    prefix = "s" if is_spline else "m"
    mesh = bpy.data.meshes.new(f"{prefix}_{raw_mesh_id:06d}")
    mesh.vertices.add(vc)
    mesh.vertices.foreach_set("co", pos.ravel())
    mesh.loops.add(n_tris * 3)
    mesh.loops.foreach_set("vertex_index", all_tris.ravel().astype(np.int32))
    mesh.polygons.add(n_tris)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_tris * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_tris, 3, dtype=np.int32))
    mesh.polygons.foreach_set("material_index", all_slots)
    mesh.polygons.foreach_set("use_smooth", np.ones(n_tris, dtype=bool))

    uv_v = np.empty((vc, 2), dtype=np.float32)
    uv_v[:, 0] = np.nan_to_num(verts["uv"][:, 0], nan=0.0)
    uv_v[:, 1] = 1.0 - np.nan_to_num(verts["uv"][:, 1], nan=0.0)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", uv_v[all_tris.ravel()].ravel())

    col_u8 = verts["col"]
    if np.any(col_u8 != 255):
        col_f = col_u8.astype(np.float32) * (1.0 / 255.0)
        ca = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
        ca.data.foreach_set("color", col_f[all_tris.ravel()].ravel())

    mesh.update()
    for mid in used_mat_slots:
        mesh.materials.append(mlib.get_material(mid))

    if conform_inst_m is None:
        cache[key] = mesh
    return mesh


# =============================================================================
# Fast Vectorized Block Scene Assembler (Terrain + Ocean + GN Instanced Meshes)
# =============================================================================

def _instances_to_blender_col_major(m_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert Nx12 UE5 row-major affine transforms (in cm) into:
      - pos_bl: Nx3 Blender translations in meters
      - mats_col: Nx16 column-major Blender 4x4 FLOAT4X4 matrices
      - inst_rand: N deterministic world-space floats in [0, 1)
    """
    n = len(m_arr)
    tx = m_arr[:, 3] * 0.01
    ty = -m_arr[:, 7] * 0.01
    tz = m_arr[:, 11] * 0.01

    mats_col = np.zeros((n, 16), dtype=np.float32)
    # Row-major F @ M @ F has columns:
    # col0 = ( m0, -m4,  m8, 0)
    # col1 = (-m1,  m5, -m9, 0)
    # col2 = ( m2, -m6, m10, 0)
    # col3 = ( tx,  ty,  tz, 1)
    mats_col[:, 0] = m_arr[:, 0]
    mats_col[:, 1] = -m_arr[:, 4]
    mats_col[:, 2] = m_arr[:, 8]
    mats_col[:, 4] = -m_arr[:, 1]
    mats_col[:, 5] = m_arr[:, 5]
    mats_col[:, 6] = -m_arr[:, 9]
    mats_col[:, 8] = m_arr[:, 2]
    mats_col[:, 9] = -m_arr[:, 6]
    mats_col[:, 10] = m_arr[:, 10]
    mats_col[:, 12] = tx
    mats_col[:, 13] = ty
    mats_col[:, 14] = tz
    mats_col[:, 15] = 1.0

    pos_bl = np.stack([tx, ty, tz], axis=-1).astype(np.float32)
    inst_rand = _hash21_np(m_arr[:, 3] * 0.0137, m_arr[:, 7] * 0.0173)
    return pos_bl, mats_col, inst_rand


def _emit_gn_instancer(
    name: str,
    bmesh: bpy.types.Mesh,
    pos_bl: np.ndarray,
    mats_col: np.ndarray,
    inst_rand: np.ndarray,
    target_col: bpy.types.Collection,
    proto_col: bpy.types.Collection,
    inst_ng: bpy.types.NodeTree,
    casts_shadow: bool,
) -> bpy.types.Object:
    """Create a Geometry Nodes FLOAT4X4 instancer object referencing a hidden prototype."""
    proto = bpy.data.objects.new(f"Proto_{name}", bmesh)
    proto.hide_viewport = True
    proto.hide_render = True
    proto_col.objects.link(proto)

    em_mesh = bpy.data.meshes.new(f"Pts_{name}")
    n = len(pos_bl)
    em_mesh.vertices.add(n)
    em_mesh.vertices.foreach_set("co", np.ascontiguousarray(pos_bl, dtype=np.float32).ravel())
    xa = em_mesh.attributes.new(name="inst_xform", type="FLOAT4X4", domain="POINT")
    xa.data.foreach_set("value", np.ascontiguousarray(mats_col, dtype=np.float32).ravel())
    ra = em_mesh.attributes.new(name="inst_rand", type="FLOAT", domain="POINT")
    ra.data.foreach_set("value", np.ascontiguousarray(inst_rand, dtype=np.float32).ravel())

    em_obj = bpy.data.objects.new(name, em_mesh)
    em_obj.visible_shadow = casts_shadow
    target_col.objects.link(em_obj)

    mod = em_obj.modifiers.new("IsleInstancer", "NODES")
    mod.node_group = inst_ng
    # Set the Prototype object input socket (Blender 5.3+ properties.inputs API + 4.x/5.0 fallback)
    for item in inst_ng.interface.items_tree:
        if item.in_out == "INPUT" and item.name == "Prototype":
            if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
                getattr(mod.properties.inputs, item.identifier).value = proto
            else:
                mod[item.identifier] = proto
            break
    return em_obj


def populate_block_scene(
    scene: bpy.types.Scene,
    gw: GatewaySceneData,
    cache_dir: Path,
    min_x_ue: float,
    min_y_ue: float,
    max_x_ue: float,
    max_y_ue: float,
    shadow_pad_m: float,
    px_cm: float,
    enable_grass: bool = True,
    terrain_step: int | None = None,
    block_tag: str = "block",
) -> dict[str, Any]:
    """
    Build a complete, self-contained Cycles scene for a macro-block [min_x_ue..max_x_ue]
    expanded by shadow_pad_m for seamless cross-tile shadows and multi-bounce GI.
    """
    t0 = time.perf_counter()
    cols = create_project_collections(scene)
    water_maps = ensure_global_water_maps(gw, cache_dir)
    mlib = MaterialLibrary(gw, gw.tex_png_dirs, cache_dir, water_maps)
    inst_ng = get_or_create_instancer_ng()

    pad_cm = max(0.0, float(shadow_pad_m)) * 100.0
    px0 = max(gw.world_min_cm[0], min_x_ue - pad_cm)
    py0 = max(gw.world_min_cm[1], min_y_ue - pad_cm)
    px1 = min(gw.world_max_cm[0], max_x_ue + pad_cm)
    py1 = min(gw.world_max_cm[1], max_y_ue + pad_cm)

    # Choose optimal terrain resolution automatically: full 1.5m res (step=1) for detailed tiles,
    # decimated step=2..8 for wide overview tiles (matching pixel footprint & keeping BLAS lean!)
    if terrain_step is None:
        span_m = max(px1 - px0, py1 - py0) * 0.01
        if span_m > 9000.0:
            terrain_step = 8
        elif span_m > 4200.0:
            terrain_step = 4
        elif span_m > 2200.0:
            terrain_step = 2
        else:
            terrain_step = 1

    # 1. Endless bathymetric ocean
    create_ocean_plane(gw, mlib, cols["Ocean"])

    # 2. Watertight terrain patch (skip only if entirely deep seabed)
    has_land_or_shallow = gw.landscape_max_z_m(px0, py0, px1, py1) >= (gw.ocean_z_m - 12.0)
    if has_land_or_shallow:
        create_terrain_patch_for_bounds(
            gw,
            mlib,
            cols["Terrain"],
            px0,
            py0,
            px1,
            py1,
            step=terrain_step,
            cache_dir=cache_dir,
            tag=block_tag,
        )

    # 3. Query & group non-grass instances overlapping padded block bounds.
    # On coarse wide-map overviews (>150 cm/px), skip sub-pixel pebbles/bushes (<0.4px) while
    # keeping 100% of all water, splines, trees, cliffs, boulders, Dome, and buildings!
    if px_cm > 350.0:
        min_rad_cm = 260.0
    elif px_cm > 150.0:
        min_rad_cm = 110.0
    else:
        min_rad_cm = 0.0
    sel_idx = gw.query_instances_ue(px0, py0, px1, py1, min_radius_cm=min_rad_cm)

    mesh_cache: dict[tuple[bool, int, tuple[int, ...]], bpy.types.Mesh | None] = {}
    # Group by (is_spline, raw_mesh_id, eff_ov, category, casts_shadow)
    groups: dict[tuple[bool, int, tuple[int, ...], str, bool], list[int]] = {}
    road_singletons: list[tuple[int, int, tuple[int, ...]]] = []

    ov_len = len(gw.overrides)
    if len(sel_idx) > 0:
        sub_mids = gw.inst["mesh_id"][sel_idx]
        sub_ov_off = gw.inst["ov_off"][sel_idx]
        sub_ov_cnt = gw.inst["ov_cnt"][sel_idx]
        sub_flags = gw.inst["flags"][sel_idx]

        for local_i in range(len(sel_idx)):
            rec_i = int(sel_idx[local_i])
            raw_m = int(sub_mids[local_i])
            is_sp = bool(raw_m & SPLINE_MESH_BIT)
            mid = raw_m & ~SPLINE_MESH_BIT
            ov_c = int(sub_ov_cnt[local_i])
            ov_o = int(sub_ov_off[local_i])
            if ov_c > 0 and ov_o != INVALID_ID and ov_o + ov_c <= ov_len:
                eff_ov = tuple(int(x) for x in gw.overrides[ov_o : ov_o + ov_c])
            else:
                eff_ov = ()

            fl = int(sub_flags[local_i])
            p_mat = gw.primary_mat_for_instance(mid, is_sp, eff_ov)
            if p_mat in gw.ocean_mats:
                continue

            if is_sp and p_mat in gw.ground_road_mats:
                road_singletons.append((rec_i, mid, eff_ov))
                continue

            if (fl & FLAG_IS_WATER) != 0 or p_mat in gw.water_mats:
                cat = "Water"
            elif (fl & FLAG_IS_FOLIAGE) != 0 or p_mat in gw.foliage_mats:
                cat = "Foliage"
            else:
                cat = "Structures"

            # Keep visible_shadow=True on rivers/lakes/swamps so shadow-ray caustics project
            # cleanly onto sunlit riverbeds and lake shallows (and vanish under tree shadows).
            if cat == "Water":
                casts_shadow = True
            else:
                casts_shadow = bool(fl & FLAG_CAST_SHADOW) and (p_mat not in gw.no_shadow_decal_mats)
            gkey = (is_sp, mid, eff_ov, cat, casts_shadow)
            groups.setdefault(gkey, []).append(rec_i)

    placed_instances = 0
    gn_emitters = 0
    singleton_objs = 0

    # Place conformed ground road splines cleanly (never cast floating shadows!)
    for rec_i, sid, eff_ov in road_singletons:
        rec_m = gw.inst["m"][rec_i]
        bmesh = load_imsh_mesh(gw, mlib, sid, True, eff_ov, mesh_cache, conform_inst_m=rec_m)
        if bmesh is None:
            continue
        mat4 = mathutils.Matrix((
            (float(rec_m[0]), -float(rec_m[1]), float(rec_m[2]), float(rec_m[3]) * 0.01),
            (-float(rec_m[4]), float(rec_m[5]), -float(rec_m[6]), -float(rec_m[7]) * 0.01),
            (float(rec_m[8]), -float(rec_m[9]), float(rec_m[10]), float(rec_m[11]) * 0.01),
            (0.0, 0.0, 0.0, 1.0),
        ))
        obj = bpy.data.objects.new(f"Road_s_{sid:06d}", bmesh)
        obj.matrix_world = mat4
        obj.visible_shadow = False
        cols["Structures"].objects.link(obj)
        placed_instances += 1
        singleton_objs += 1

    # Place grouped static/spline meshes (singletons directly, repeated >=2 via GN FLOAT4X4!)
    for (is_sp, mid, eff_ov, cat, casts_shadow), rec_list in groups.items():
        bmesh = load_imsh_mesh(gw, mlib, mid, is_sp, eff_ov, mesh_cache)
        if bmesh is None:
            continue
        target_col = cols[cat]
        prefix = "s" if is_sp else "m"
        n_inst = len(rec_list)

        if n_inst == 1:
            rec_m = gw.inst["m"][rec_list[0]]
            mat4 = mathutils.Matrix((
                (float(rec_m[0]), -float(rec_m[1]), float(rec_m[2]), float(rec_m[3]) * 0.01),
                (-float(rec_m[4]), float(rec_m[5]), -float(rec_m[6]), -float(rec_m[7]) * 0.01),
                (float(rec_m[8]), -float(rec_m[9]), float(rec_m[10]), float(rec_m[11]) * 0.01),
                (0.0, 0.0, 0.0, 1.0),
            ))
            obj = bpy.data.objects.new(f"{cat}_{prefix}_{mid:06d}_{singleton_objs}", bmesh)
            obj.matrix_world = mat4
            obj.visible_shadow = casts_shadow
            rnd_val = float(_hash21_np(np.array([rec_m[3] * 0.0137]), np.array([rec_m[7] * 0.0173]))[0])
            obj["inst_rand"] = rnd_val
            target_col.objects.link(obj)
            placed_instances += 1
            singleton_objs += 1
        else:
            m_arr = gw.inst["m"][np.array(rec_list, dtype=np.int64)]
            pos_bl, mats_col, inst_rand = _instances_to_blender_col_major(m_arr)
            sh_tag = "sh" if casts_shadow else "nosh"
            em_name = f"GN_{cat}_{prefix}_{mid:06d}_{sh_tag}_{gn_emitters}"
            _emit_gn_instancer(
                em_name,
                bmesh,
                pos_bl,
                mats_col,
                inst_rand,
                target_col,
                cols["_Prototypes"],
                inst_ng,
                casts_shadow,
            )
            placed_instances += n_inst
            gn_emitters += 1

    # 4. High-zoom procedural UE5 GrassField scatter (or fallback to baked FLAG_IS_GRASS instances)
    grass_count = 0
    if enable_grass and px_cm <= 45.0:
        g_pad_cm = 1800.0  # 18 m grass shadow border
        if gw.grass_field is not None:
            grass_groups = gw.grass_field.generate_block_grass(
                gw,
                min_x_ue - g_pad_cm,
                min_y_ue - g_pad_cm,
                max_x_ue + g_pad_cm,
                max_y_ue + g_pad_cm,
                px_cm=px_cm,
            )
            for (g_mid, g_shadow), (g_pos, g_mats, g_rnd) in grass_groups.items():
                bmesh = load_imsh_mesh(gw, mlib, g_mid, False, (), mesh_cache)
                if bmesh is None:
                    continue
                em_name = f"GN_Grass_m_{g_mid:06d}_{gn_emitters}"
                _emit_gn_instancer(
                    em_name,
                    bmesh,
                    g_pos,
                    g_mats,
                    g_rnd,
                    cols["Foliage"],
                    cols["_Prototypes"],
                    inst_ng,
                    casts_shadow=g_shadow,
                )
                grass_count += len(g_pos)
                gn_emitters += 1
        else:
            # Fallback when grass_field.bin is absent: query baked FLAG_IS_GRASS instances in instances.bin
            gx0_b = min_x_ue - g_pad_cm
            gy0_b = min_y_ue - g_pad_cm
            gx1_b = max_x_ue + g_pad_cm
            gy1_b = max_y_ue + g_pad_cm
            all_flags = gw.inst["flags"]
            is_g = (all_flags & FLAG_IS_GRASS) != 0
            g_idx_all = np.nonzero(is_g)[0]
            if len(g_idx_all) > 0:
                gm = gw.inst["m"][g_idx_all]
                in_g = (
                    (gm[:, 3] >= gx0_b)
                    & (gm[:, 3] <= gx1_b)
                    & (gm[:, 7] >= gy0_b)
                    & (gm[:, 7] <= gy1_b)
                )
                g_sel = g_idx_all[in_g]
                if len(g_sel) > 160000:
                    stride = max(1, len(g_sel) // 160000)
                    g_sel = g_sel[::stride]
                if len(g_sel) > 0:
                    g_mids = gw.inst["mesh_id"][g_sel] & np.uint32(0x7FFFFFFF)
                    g_mats_all = gw.inst["m"][g_sel]
                    for uniq_mid in np.unique(g_mids):
                        um = g_mids == uniq_mid
                        bmesh = load_imsh_mesh(gw, mlib, int(uniq_mid), False, (), mesh_cache)
                        if bmesh is None:
                            continue
                        g_pos, g_mats, g_rnd = _instances_to_blender_col_major(g_mats_all[um])
                        em_name = f"GN_BakedGrass_m_{int(uniq_mid):06d}_{gn_emitters}"
                        _emit_gn_instancer(
                            em_name,
                            bmesh,
                            g_pos,
                            g_mats,
                            g_rnd,
                            cols["Foliage"],
                            cols["_Prototypes"],
                            inst_ng,
                            casts_shadow=True,
                        )
                        grass_count += len(g_pos)
                        gn_emitters += 1

    elapsed = time.perf_counter() - t0
    stats = {
        "collections": cols,
        "placed_instances": placed_instances,
        "grass_instances": grass_count,
        "gn_emitters": gn_emitters,
        "singletons": singleton_objs,
        "unique_meshes": len(mesh_cache),
        "materials": len(mlib.materials),
        "textures": len(mlib.images),
        "terrain_step": terrain_step,
        "build_s": elapsed,
    }
    mesh_cache.clear()
    gc.collect()
    print(
        f"[Block {block_tag}] Built in {elapsed:.2f}s: {placed_instances:,} meshes + "
        f"{grass_count:,} grass ({gn_emitters:,} GN instancers, {singleton_objs:,} singletons, "
        f"{stats['unique_meshes']:,} unique meshes, {stats['materials']:,} mats, "
        f"{stats['textures']:,} tex, terrain step={terrain_step})"
    )
    return stats
