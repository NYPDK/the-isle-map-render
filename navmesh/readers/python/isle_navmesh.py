#!/usr/bin/env python3
"""
Standalone, zero-dependency Python 3 reader & A* router for The Isle NavMesh (`INVM` v1).
Uses `mmap` + `struct` from the Python standard library only, so opening a 700 MB
Gateway `navmesh.bin` takes a few milliseconds and uses minimal RAM.

Public domain (The Unlicense). Copy freely into any bot, backend, or tool.

Example CLI usage:
    python3 isle_navmesh.py info output/gateway_navmesh/navmesh.bin
    python3 isle_navmesh.py query output/gateway_navmesh/navmesh.bin 118500 135000
    python3 isle_navmesh.py route output/gateway_navmesh/navmesh.bin 120800 164200 114800 108000 normal
"""

from __future__ import annotations

import heapq
import math
import mmap
import struct
import sys
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

NAVMESH_MAGIC = 0x4D564E49  # "INVM"
NAVMESH_VERSION = 1

HEADER_STRUCT = struct.Struct("<II8fII5f5I")  # 88 bytes
TILE_STRUCT = struct.Struct("<II")           # 8 bytes
POLY_STRUCT = struct.Struct("<10fIHBB")      # 48 bytes
PORTAL_STRUCT = struct.Struct("<I6f")        # 28 bytes

AREA_NAMES = {
    0: "Unwalkable",
    1: "Land",
    2: "WaterShallow",
    3: "WaterDeep",
    4: "Ocean",
}

WATER_COSTS = {
    "avoid": {1: 1.0, 2: 14.0, 3: 45.0, 4: 80.0},
    "normal": {1: 1.0, 2: 1.15, 3: 1.65, 4: 2.6},
    "follow": {1: 25.0, 2: 1.08, 3: 1.0, 4: 1.35},
}


@dataclass(frozen=True)
class NavMeshHeader:
    magic: int
    version: int
    origin_x: float
    origin_y: float
    world_size_x: float
    world_size_y: float
    ocean_height: float
    cell_size_cm: float
    cell_height_cm: float
    tile_world_size_cm: float
    tiles_x: int
    tiles_y: int
    max_slope_deg: float
    walkable_floor_z: float
    agent_radius_cm: float
    agent_height_cm: float
    max_step_height_cm: float
    poly_count: int
    portal_count: int
    overview_w: int
    overview_h: int
    reserved: int


@dataclass(frozen=True)
class NavPoly:
    poly_id: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    z00: float
    z10: float
    z11: float
    z01: float
    z_min: float
    z_max: float
    portal_start: int
    portal_count: int
    area: int

    @property
    def area_name(self) -> str:
        return AREA_NAMES.get(self.area, "Unwalkable")

    @property
    def is_water(self) -> bool:
        return self.area in (2, 3, 4)

    def contains_xy(self, x: float, y: float) -> bool:
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y

    def sample_z(self, x: float, y: float) -> float:
        tx = 0.5 if self.max_x <= self.min_x else max(0.0, min(1.0, (x - self.min_x) / (self.max_x - self.min_x)))
        ty = 0.5 if self.max_y <= self.min_y else max(0.0, min(1.0, (y - self.min_y) / (self.max_y - self.min_y)))
        zt = self.z00 + (self.z10 - self.z00) * tx
        zb = self.z01 + (self.z11 - self.z01) * tx
        return zt + (zb - zt) * ty

    def closest_point(self, x: float, y: float) -> Tuple[float, float, float, float]:
        cx = max(self.min_x, min(self.max_x, x))
        cy = max(self.min_y, min(self.max_y, y))
        dx = x - cx
        dy = y - cy
        return (cx, cy, self.sample_z(cx, cy), dx * dx + dy * dy)


@dataclass(frozen=True)
class NavPortal:
    target_poly: int
    ax: float
    ay: float
    az: float
    bx: float
    by: float
    bz: float

    def midpoint(self) -> Tuple[float, float, float]:
        return (0.5 * (self.ax + self.bx), 0.5 * (self.ay + self.by), 0.5 * (self.az + self.bz))


class NavMesh:
    """Memory-mapped reader for INVM v1 navmesh.bin files."""

    def __init__(self, path: str):
        self._file = open(path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        hdr = NavMeshHeader(*HEADER_STRUCT.unpack_from(self._mm, 0))
        if hdr.magic != NAVMESH_MAGIC:
            raise ValueError(f"Invalid navmesh magic {hdr.magic:#x} (expected {NAVMESH_MAGIC:#x})")
        if hdr.version != NAVMESH_VERSION:
            raise ValueError(f"Unsupported navmesh version {hdr.version} (expected {NAVMESH_VERSION})")
        self.header = hdr
        self._tiles_off = HEADER_STRUCT.size
        tile_count = hdr.tiles_x * hdr.tiles_y
        self._polys_off = self._tiles_off + tile_count * TILE_STRUCT.size
        self._portals_off = self._polys_off + hdr.poly_count * POLY_STRUCT.size
        self._overview_off = self._portals_off + hdr.portal_count * PORTAL_STRUCT.size

    def close(self) -> None:
        self._mm.close()
        self._file.close()

    def __enter__(self) -> "NavMesh":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def world_to_tile(self, x_cm: float, y_cm: float) -> Tuple[int, int]:
        tx = int(math.floor((x_cm - self.header.origin_x) / self.header.tile_world_size_cm))
        ty = int(math.floor((y_cm - self.header.origin_y) / self.header.tile_world_size_cm))
        return tx, ty

    def tile_poly_range(self, tx: int, ty: int) -> Tuple[int, int]:
        if tx < 0 or ty < 0 or tx >= self.header.tiles_x or ty >= self.header.tiles_y:
            return 0, 0
        off = self._tiles_off + (ty * self.header.tiles_x + tx) * TILE_STRUCT.size
        start, count = TILE_STRUCT.unpack_from(self._mm, off)
        return start, start + count

    def get_poly(self, poly_id: int) -> NavPoly:
        off = self._polys_off + poly_id * POLY_STRUCT.size
        vals = POLY_STRUCT.unpack_from(self._mm, off)
        return NavPoly(
            poly_id=poly_id,
            min_x=vals[0], min_y=vals[1], max_x=vals[2], max_y=vals[3],
            z00=vals[4], z10=vals[5], z11=vals[6], z01=vals[7],
            z_min=vals[8], z_max=vals[9],
            portal_start=vals[10], portal_count=vals[11], area=vals[12],
        )

    def iter_tile_polys(self, tx: int, ty: int) -> Iterator[NavPoly]:
        s, e = self.tile_poly_range(tx, ty)
        for pid in range(s, e):
            yield self.get_poly(pid)

    def get_portals(self, poly: NavPoly) -> List[NavPortal]:
        out: List[NavPortal] = []
        base = self._portals_off + poly.portal_start * PORTAL_STRUCT.size
        for i in range(poly.portal_count):
            vals = PORTAL_STRUCT.unpack_from(self._mm, base + i * PORTAL_STRUCT.size)
            out.append(NavPortal(*vals))
        return out

    def query_layers(self, x_cm: float, y_cm: float) -> List[Tuple[float, NavPoly]]:
        """Returns all navigable vertical layers (z_cm, NavPoly) at (x_cm, y_cm), sorted bottom-to-top."""
        tx, ty = self.world_to_tile(x_cm, y_cm)
        hits: List[Tuple[float, NavPoly]] = []
        for p in self.iter_tile_polys(tx, ty):
            if p.contains_xy(x_cm, y_cm):
                hits.append((p.sample_z(x_cm, y_cm), p))
        hits.sort(key=lambda item: item[0])
        return hits

    def find_nearest_poly(
        self,
        x_cm: float,
        y_cm: float,
        mode: str = "normal",
        max_radius_cm: float = 80_000.0,
    ) -> Optional[Tuple[int, Tuple[float, float, float]]]:
        costs = WATER_COSTS.get(mode, WATER_COSTS["normal"])
        cx, cy = self.world_to_tile(x_cm, y_cm)
        max_ring = max(1, int(math.ceil(max_radius_cm / self.header.tile_world_size_cm)))
        max_d2 = max_radius_cm * max_radius_cm
        best = None  # (pid, (px, py, pz), d2, tie_cost)

        for ring in range(max_ring + 1):
            if best is not None and ring > 1:
                min_d = (ring - 1) * self.header.tile_world_size_cm
                if min_d * min_d > best[2]:
                    break
            y0, y1 = max(0, cy - ring), min(self.header.tiles_y - 1, cy + ring)
            x0, x1 = max(0, cx - ring), min(self.header.tiles_x - 1, cx + ring)
            for ty in range(y0, y1 + 1):
                for tx in range(x0, x1 + 1):
                    if ring > 0 and cx - ring < tx < cx + ring and cy - ring < ty < cy + ring:
                        continue
                    for p in self.iter_tile_polys(tx, ty):
                        px, py, pz, d2 = p.closest_point(x_cm, y_cm)
                        if d2 > max_d2:
                            continue
                        tie = costs.get(p.area, 1e9)
                        if best is None:
                            best = (p.poly_id, (px, py, pz), d2, tie)
                        elif d2 < 1.0 and best[2] < 1.0:
                            if abs(tie - best[3]) > 1e-3:
                                if tie < best[3]:
                                    best = (p.poly_id, (px, py, pz), d2, tie)
                            elif pz > best[1][2]:
                                best = (p.poly_id, (px, py, pz), d2, tie)
                        elif d2 < best[2]:
                            best = (p.poly_id, (px, py, pz), d2, tie)
        return None if best is None else (best[0], best[1])

    def find_route(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        mode: str = "normal",
        max_expansions: int = 500_000,
    ) -> Optional[List[Tuple[float, float, float, str]]]:
        """Reference A* router returning waypoints [(x_cm, y_cm, z_cm, area_name), ...]."""
        s_hit = self.find_nearest_poly(start_xy[0], start_xy[1], mode)
        g_hit = self.find_nearest_poly(goal_xy[0], goal_xy[1], mode)
        if s_hit is None or g_hit is None:
            return None
        sp, spt = s_hit
        gp, gpt = g_hit
        costs = WATER_COSTS.get(mode, WATER_COSTS["normal"])
        trans_pen = 1000.0 if mode in ("avoid", "follow") else 20.0

        if sp == gp:
            aname = self.get_poly(sp).area_name
            return [(spt[0], spt[1], spt[2], aname), (gpt[0], gpt[1], gpt[2], aname)]

        g_score = {sp: 0.0}
        parent = {}
        entry_pt = {sp: spt}
        h0 = math.hypot(gpt[0] - spt[0], gpt[1] - spt[1])
        heap = [(h0, 0.0, sp)]
        expansions = 0

        while heap and expansions < max_expansions:
            _f, cur_g, cur = heapq.heappop(heap)
            if cur_g > g_score.get(cur, 1e30) + 1e-2:
                continue
            if cur == gp:
                pts: List[Tuple[float, float, float, str]] = []
                node = gp
                pts.append((gpt[0], gpt[1], gpt[2], self.get_poly(gp).area_name))
                while node in parent:
                    prev, cross = parent[node]
                    pts.append((cross[0], cross[1], cross[2], self.get_poly(node).area_name))
                    node = prev
                pts.append((spt[0], spt[1], spt[2], self.get_poly(sp).area_name))
                pts.reverse()
                return pts

            expansions += 1
            cur_p = self.get_poly(cur)
            cur_c = costs.get(cur_p.area, 1e9)
            cur_w = cur_p.is_water
            cpos = entry_pt[cur]

            for prt in self.get_portals(cur_p):
                nxt = prt.target_poly
                nxt_p = self.get_poly(nxt)
                cross = prt.midpoint()
                step = max(1.0, math.hypot(cross[0] - cpos[0], cross[1] - cpos[1]))
                nxt_c = costs.get(nxt_p.area, 1e9)
                pen = trans_pen if cur_w != nxt_p.is_water else 0.0
                ng = cur_g + step * 0.5 * (cur_c + nxt_c) + pen
                if ng < g_score.get(nxt, 1e30) - 1e-2:
                    g_score[nxt] = ng
                    parent[nxt] = (cur, cross)
                    entry_pt[nxt] = cross
                    nh = math.hypot(gpt[0] - cross[0], gpt[1] - cross[1])
                    heapq.heappush(heap, (ng + nh, ng, nxt))
        return None


def _main() -> None:
    if len(sys.argv) < 3:
        print("Usage:")
        print("  isle_navmesh.py info <navmesh.bin>")
        print("  isle_navmesh.py query <navmesh.bin> <x_cm> <y_cm>")
        print("  isle_navmesh.py route <navmesh.bin> <x0_cm> <y0_cm> <x1_cm> <y1_cm> [avoid|normal|follow]")
        sys.exit(1)

    cmd, path = sys.argv[1], sys.argv[2]
    with NavMesh(path) as nav:
        h = nav.header
        if cmd == "info":
            print(f"INVM v{h.version} | {h.tiles_x}x{h.tiles_y} tiles ({h.tile_world_size_cm*0.01:.0f}m)")
            print(f"Polygons: {h.poly_count:,} | Portals: {h.portal_count:,}")
            print(f"Agent: slope<={h.max_slope_deg:.2f} deg, R={h.agent_radius_cm:.0f}cm, H={h.agent_height_cm:.0f}cm, step<={h.max_step_height_cm:.0f}cm")
        elif cmd == "query":
            x, y = float(sys.argv[3]), float(sys.argv[4])
            layers = nav.query_layers(x, y)
            print(f"Layers at ({x:.0f}cm, {y:.0f}cm): {len(layers)}")
            for z, p in layers:
                print(f"  poly={p.poly_id} area={p.area_name} z={z*0.01:.2f}m portals={p.portal_count}")
        elif cmd == "route":
            x0, y0, x1, y1 = map(float, sys.argv[3:7])
            mode = sys.argv[7] if len(sys.argv) > 7 else "normal"
            pts = nav.find_route((x0, y0), (x1, y1), mode)
            if not pts:
                print("No route found")
                sys.exit(2)
            dist_cm = sum(
                math.sqrt((b[0]-a[0])**2 + (b[1]-a[1])**2 + (b[2]-a[2])**2)
                for a, b in zip(pts, pts[1:])
            )
            print(f"Route ({mode}): {dist_cm*0.01:.1f} m, {len(pts)} waypoints, z_range=[{min(p[2] for p in pts)*0.01:.1f}m..{max(p[2] for p in pts)*0.01:.1f}m]")
        else:
            raise SystemExit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    _main()
