#!/usr/bin/env python3
"""
Zero-dependency Python 3 reader & converter for IsleMapExtractor scene and collision bundles.
Public domain (The Unlicense). Uses only the Python standard library (mmap, struct, json, zlib).

Covers every extracted binary format:
  - Scene bundle: manifest.json, materials.json, meshes/m_*.bin (IMSH), splines/s_*.bin (IMSH),
    textures/t_*.tex (ITEX), instances.bin, material_overrides.u32, landscape/*, grass_field.bin (IGRF)
  - Collision bundle: manifest.json, meshes.bin (ICLM), instances.bin

CLI examples:
  python3 isle_scene.py info extracted/gateway
  python3 isle_scene.py height extracted/gateway 120800 164200
  python3 isle_scene.py tex-to-png extracted/gateway/textures/t_000000.tex t_000000.png
  python3 isle_scene.py mesh-to-obj extracted/gateway/meshes/m_000004.bin m_000004.obj
  python3 isle_scene.py collision-info extracted/gateway_collision
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

INVALID_ID = 0xFFFFFFFF
SPLINE_MESH_BIT = 0x80000000

FLAG_CAST_SHADOW = 1 << 0
FLAG_IS_WATER = 1 << 1
FLAG_IS_FOLIAGE = 1 << 2
FLAG_NEGATIVE_DET = 1 << 3
FLAG_IS_GRASS = 1 << 4

IMSH_MAGIC = b"IMSH"
ITEX_MAGIC = b"ITEX"
IGRF_MAGIC = b"IGRF"
ICLM_MAGIC = b"ICLM"

_IMSH_HDR = struct.Struct("<4sI6f4I")       # 48 B
_IMSH_SEC = struct.Struct("<4I")            # 16 B
_IMSH_VTX = struct.Struct("<12f4B")         # 52 B
_ITEX_HDR = struct.Struct("<4s5I")          # 24 B
_INST_REC = struct.Struct("<IIHH12f")       # 60 B
_ICLM_HDR = struct.Struct("<IBBH7f2I")      # 44 B
_CINST_REC = struct.Struct("<IHBBfI12f")    # 64 B


@dataclass
class ImshSection:
    material_slot: int
    first_index: int
    index_count: int
    flags: int


@dataclass
class ImshMesh:
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    default_mat_ids: Tuple[int, ...]
    sections: List[ImshSection]
    # Each vertex tuple: (px, py, pz, nx, ny, nz, tx, ty, tz, tw, u, v, r, g, b, a)
    vertices: List[Tuple]
    indices: Tuple[int, ...]


@dataclass
class ItexTexture:
    width: int
    height: int
    is_srgb: bool
    channels: int
    rgba: bytes


@dataclass
class SceneInstance:
    index: int
    mesh_id: int
    is_spline: bool
    override_offset: int
    override_count: int
    flags: int
    matrix: Tuple[float, ...]  # 12 floats: r00..r03, r10..r13, r20..r23

    @property
    def pos_ue_cm(self) -> Tuple[float, float, float]:
        m = self.matrix
        return (m[3], m[7], m[11])


@dataclass
class CollisionMesh:
    id: int
    flags: int
    slope_behavior: int
    water_kind: int
    slope_angle_deg: float
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    verts: Tuple[float, ...]    # flat x, y, z floats (UE cm)
    indices: Tuple[int, ...]    # flat i0, i1, i2 ints


@dataclass
class CollisionInstance:
    index: int
    mesh_id: int
    flags: int
    slope_behavior: int
    water_kind: int
    slope_angle_deg: float
    matrix: Tuple[float, ...]   # 12 floats


# ---------------------------------------------------------------------------
# Standalone file readers
# ---------------------------------------------------------------------------

def read_imsh(path: str | Path) -> ImshMesh:
    data = Path(path).read_bytes()
    magic, ver, x0, y0, z0, x1, y1, z1, vc, ic, sc, mc = _IMSH_HDR.unpack_from(data, 0)
    if magic != IMSH_MAGIC or ver != 1:
        raise ValueError(f"Unsupported IMSH file {path}: magic={magic!r}, version={ver}")
    off = 48
    default_mats = struct.unpack_from(f"<{mc}I", data, off)
    off += mc * 4
    sections = [ImshSection(*_IMSH_SEC.unpack_from(data, off + i * 16)) for i in range(sc)]
    off += sc * 16
    verts = list(_IMSH_VTX.iter_unpack(memoryview(data)[off : off + vc * 52]))
    off += vc * 52
    indices = struct.unpack_from(f"<{ic}I", data, off)
    return ImshMesh((x0, y0, z0), (x1, y1, z1), default_mats, sections, verts, indices)


def read_itex(path: str | Path) -> ItexTexture:
    data = Path(path).read_bytes()
    magic, ver, w, h, is_srgb, ch = _ITEX_HDR.unpack_from(data, 0)
    if magic != ITEX_MAGIC or ver != 1:
        raise ValueError(f"Unsupported ITEX file {path}: magic={magic!r}, version={ver}")
    return ItexTexture(w, h, bool(is_srgb), ch, data[24 : 24 + w * h * ch])


def read_grass_field(path: str | Path) -> dict:
    data = Path(path).read_bytes()
    magic, ver, ntypes, ncomps = struct.unpack_from("<4s3I", data, 0)
    if magic != IGRF_MAGIC or ver != 1:
        raise ValueError(f"Unsupported IGRF file {path}: magic={magic!r}, version={ver}")
    off = 16
    types = []
    for tid in range(ntypes):
        (nlen,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off : off + nlen].decode("utf-8")
        off += nlen
        tot_dens, is_stone, is_leaf, nvars = struct.unpack_from("<fBBH", data, off)
        off += 8
        varieties = []
        for _ in range(nvars):
            mid, d10, cw, smin, smax, rad, flags = struct.unpack_from("<I5fI", data, off)
            off += 28
            varieties.append({
                "mesh_id": mid,
                "density_per_10m2": d10,
                "cum_weight": cw,
                "min_scale": smin,
                "max_scale": smax,
                "radius_cm": rad,
                "flags": flags,
            })
        types.append({
            "id": tid,
            "name": name,
            "total_density": tot_dens,
            "is_stone_only": bool(is_stone),
            "is_leaf_floor": bool(is_leaf),
            "varieties": varieties,
        })
    components = []
    for _ in range(ncomps):
        bgx, bgy, ox, oy, w, h, side, nlayers = struct.unpack_from("<2i4f2I", data, off)
        off += 32
        layers = []
        nbytes = side * side
        for _ in range(nlayers):
            tid, sh = struct.unpack_from("<2I", data, off)
            off += 8
            weights = data[off : off + nbytes]
            off += nbytes
            layers.append({"type_id": tid, "seed_hash": sh, "weights": weights})
        components.append({
            "base_grid_x": bgx,
            "base_grid_y": bgy,
            "origin_cm": (ox, oy),
            "size_cm": (w, h),
            "side": side,
            "layers": layers,
        })
    return {"version": ver, "types": types, "components": components}


# ---------------------------------------------------------------------------
# Scene & Collision Bundle Classes (mmap-backed for instant load)
# ---------------------------------------------------------------------------

class SceneBundle:
    """Memory-mapped reader for an extracted IsleMapExtractor scene directory."""

    def __init__(self, scene_dir: str | Path) -> None:
        self.dir = Path(scene_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text("utf-8"))
        mat_path = self.dir / "materials.json"
        self.materials = json.loads(mat_path.read_text("utf-8")) if mat_path.exists() else []
        self._ls = self.manifest["Landscape"]
        self.grid_w = int(self._ls["GridWidth"])
        self.grid_h = int(self._ls["GridHeight"])

        self._fhs: List = []
        self._hm = self._mmap(self.dir / "landscape" / "heightmap.u16")
        self._nm = self._mmap(self.dir / "landscape" / "normals.rg8")
        self._hl = self._mmap(self.dir / "landscape" / "holes.u8")
        self._w0 = self._mmap(self.dir / "landscape" / "weights_0.rgba8")
        self._w1 = self._mmap(self.dir / "landscape" / "weights_1.rgba8")
        self._w2 = self._mmap(self.dir / "landscape" / "weights_2.r8")
        self._inst = self._mmap(self.dir / "instances.bin")
        ov_path = self.dir / "material_overrides.u32"
        self._ov = self._mmap(ov_path) if ov_path.exists() and ov_path.stat().st_size > 0 else None

    def _mmap(self, path: Path) -> mmap.mmap:
        fh = open(path, "rb")
        self._fhs.append(fh)
        return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        for attr in ("_hm", "_nm", "_hl", "_w0", "_w1", "_w2", "_inst", "_ov"):
            mm = getattr(self, attr, None)
            if mm is not None:
                mm.close()
                setattr(self, attr, None)
        for fh in self._fhs:
            fh.close()
        self._fhs.clear()

    def __enter__(self) -> "SceneBundle":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def instance_count(self) -> int:
        return len(self._inst) // 60

    def sample_landscape(self, world_x_cm: float, world_y_cm: float) -> dict:
        """Sample terrain elevation (UE cm), unit normal, hole flag, and 9 biome weights."""
        ls = self._ls
        gx = max(0, min(self.grid_w - 1, round((world_x_cm - ls["OriginX"]) / ls["ScaleX"])))
        gy = max(0, min(self.grid_h - 1, round((world_y_cm - ls["OriginY"]) / ls["ScaleY"])))
        idx = gy * self.grid_w + gx

        (h16,) = struct.unpack_from("<H", self._hm, idx * 2)
        z_cm = ls["OriginZ"] + ((h16 - 32768.0) / 128.0) * ls["ScaleZ"]

        nx = self._nm[idx * 2] * (2.0 / 255.0) - 1.0
        ny = self._nm[idx * 2 + 1] * (2.0 / 255.0) - 1.0
        nz = math.sqrt(max(0.0001, 1.0 - nx * nx - ny * ny))

        hole = self._hl[idx] > 127
        w_vals = (
            self._w0[idx * 4], self._w0[idx * 4 + 1], self._w0[idx * 4 + 2], self._w0[idx * 4 + 3],
            self._w1[idx * 4], self._w1[idx * 4 + 1], self._w1[idx * 4 + 2], self._w1[idx * 4 + 3],
            self._w2[idx],
        )
        layers = [layer["Name"] for layer in ls.get("Layers", [])]
        weights = {
            (layers[i] if i < len(layers) else f"Layer{i}"): w_vals[i] / 255.0
            for i in range(9)
        }
        return {
            "grid_xy": (gx, gy),
            "z_cm": z_cm,
            "z_m": z_cm * 0.01,
            "normal": (nx, ny, nz),
            "is_hole": hole,
            "weights": weights,
        }

    def get_material_overrides(self, offset: int, count: int) -> Tuple[int, ...]:
        if self._ov is None or count == 0 or offset == INVALID_ID:
            return ()
        return struct.unpack_from(f"<{count}I", self._ov, offset * 4)

    def iter_instances(
        self,
        include_grass: bool = True,
        bounds_xy_cm: Optional[Tuple[float, float, float, float]] = None,
    ) -> Iterator[SceneInstance]:
        n = self.instance_count
        bx0 = by0 = bx1 = by1 = 0.0
        if bounds_xy_cm is not None:
            bx0, by0, bx1, by1 = bounds_xy_cm
        mv = memoryview(self._inst)
        for i in range(n):
            raw_mid, ov_off, ov_cnt, flags, *mat = _INST_REC.unpack_from(mv, i * 60)
            if not include_grass and (flags & FLAG_IS_GRASS):
                continue
            if bounds_xy_cm is not None and not (bx0 <= mat[3] <= bx1 and by0 <= mat[7] <= by1):
                continue
            is_spline = bool(raw_mid & SPLINE_MESH_BIT)
            yield SceneInstance(i, raw_mid & ~SPLINE_MESH_BIT, is_spline, ov_off, ov_cnt, flags, tuple(mat))

    def read_mesh(self, mesh_id: int, is_spline: bool = False) -> ImshMesh:
        if is_spline:
            return read_imsh(self.dir / "splines" / f"s_{mesh_id:06d}.bin")
        return read_imsh(self.dir / "meshes" / f"m_{mesh_id:06d}.bin")

    def read_texture(self, tex_id: int) -> ItexTexture:
        return read_itex(self.dir / "textures" / f"t_{tex_id:06d}.tex")


class CollisionBundle:
    """Reader for an extracted IsleMapExtractor collision directory."""

    def __init__(self, col_dir: str | Path) -> None:
        self.dir = Path(col_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text("utf-8"))
        self._inst_fh = open(self.dir / "instances.bin", "rb")
        self._inst_mm = mmap.mmap(self._inst_fh.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        self._inst_mm.close()
        self._inst_fh.close()

    def __enter__(self) -> "CollisionBundle":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def instance_count(self) -> int:
        return len(self._inst_mm) // 64

    def read_meshes(self) -> List[CollisionMesh]:
        data = (self.dir / "meshes.bin").read_bytes()
        magic, ver, count = struct.unpack_from("<4sII", data, 0)
        if magic != ICLM_MAGIC or ver != 1:
            raise ValueError(f"Unsupported ICLM file: magic={magic!r}, version={ver}")
        off = 12
        out: List[CollisionMesh] = []
        for mid in range(count):
            flags, sb, wk, _pad, sa, x0, y0, z0, x1, y1, z1, vc, tc = _ICLM_HDR.unpack_from(data, off)
            off += 44
            verts = struct.unpack_from(f"<{vc * 3}f", data, off)
            off += vc * 12
            idxs = struct.unpack_from(f"<{tc * 3}I", data, off)
            off += tc * 12
            out.append(CollisionMesh(mid, flags, sb, wk, sa, (x0, y0, z0), (x1, y1, z1), verts, idxs))
        return out

    def iter_instances(
        self,
        bounds_xy_cm: Optional[Tuple[float, float, float, float]] = None,
    ) -> Iterator[CollisionInstance]:
        mv = memoryview(self._inst_mm)
        for i in range(self.instance_count):
            mid, flags, sb, wk, sa, _res, *mat = _CINST_REC.unpack_from(mv, i * 64)
            if bounds_xy_cm is not None:
                bx0, by0, bx1, by1 = bounds_xy_cm
                if not (bx0 <= mat[3] <= bx1 and by0 <= mat[7] <= by1):
                    continue
            yield CollisionInstance(i, mid, flags, sb, wk, sa, tuple(mat))


# ---------------------------------------------------------------------------
# Zero-dependency PNG & OBJ export helpers
# ---------------------------------------------------------------------------

def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)


def write_png_rgba(path: str | Path, width: int, height: int, rgba: bytes) -> None:
    stride = width * 4
    rows = b"".join(b"\x00" + rgba[y * stride : (y + 1) * stride] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(rows, 1)) + _png_chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def write_mesh_obj(path: str | Path, mesh: ImshMesh, gltf_yup_meters: bool = True) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Exported by isle_scene.py\n")
        for v in mesh.vertices:
            x, y, z = (v[0] * 0.01, v[2] * 0.01, v[1] * 0.01) if gltf_yup_meters else (v[0], v[1], v[2])
            f.write(f"v {x:.6g} {y:.6g} {z:.6g}\n")
        for v in mesh.vertices:
            f.write(f"vt {v[10]:.6g} {1.0 - v[11]:.6g}\n")
        for v in mesh.vertices:
            nx, ny, nz = (v[3], v[5], v[4]) if gltf_yup_meters else (v[3], v[4], v[5])
            f.write(f"vn {nx:.6g} {ny:.6g} {nz:.6g}\n")
        for si, sec in enumerate(mesh.sections):
            f.write(f"g section_{si}\n")
            end = min(len(mesh.indices), sec.first_index + sec.index_count)
            for i in range(sec.first_index, end - 2, 3):
                a, b, c = mesh.indices[i] + 1, mesh.indices[i + 1] + 1, mesh.indices[i + 2] + 1
                f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")


def _main(argv: List[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 1
    cmd = argv[1]
    if cmd == "info":
        with SceneBundle(argv[2]) as sc:
            print(json.dumps({
                "map": sc.manifest["MapPath"],
                "grid": [sc.grid_w, sc.grid_h],
                "static_meshes": sc.manifest["StaticMeshCount"],
                "spline_meshes": sc.manifest["SplineMeshCount"],
                "materials": sc.manifest["MaterialCount"],
                "textures": sc.manifest["TextureCount"],
                "instances": sc.instance_count,
            }, indent=2))
    elif cmd == "height" and len(argv) >= 5:
        with SceneBundle(argv[2]) as sc:
            print(json.dumps(sc.sample_landscape(float(argv[3]), float(argv[4])), indent=2))
    elif cmd == "tex-to-png" and len(argv) >= 4:
        tex = read_itex(argv[2])
        write_png_rgba(argv[3], tex.width, tex.height, tex.rgba)
        print(f"Wrote {argv[3]} ({tex.width}x{tex.height}, srgb={tex.is_srgb})")
    elif cmd == "mesh-to-obj" and len(argv) >= 4:
        mesh = read_imsh(argv[2])
        write_mesh_obj(argv[3], mesh)
        print(f"Wrote {argv[3]} ({len(mesh.vertices)} verts, {len(mesh.indices) // 3} tris)")
    elif cmd == "collision-info":
        with CollisionBundle(argv[2]) as cb:
            meshes = cb.read_meshes()
            print(json.dumps({
                "map": cb.manifest["MapPath"],
                "collision_meshes": len(meshes),
                "collision_instances": cb.instance_count,
                "total_mesh_tris": sum(len(m.indices) // 3 for m in meshes),
            }, indent=2))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
