/**
 * Standalone, zero-dependency ES module reader & A* router for The Isle NavMesh (`INVM` v1).
 * Works in both Node.js (using Buffer / ArrayBuffer) and Web Browsers (using fetch().arrayBuffer()).
 *
 * Public domain (The Unlicense). Copy freely into any web map, Discord bot, or backend.
 *
 * Example (Node.js):
 *   node isle_navmesh.mjs info output/gateway_navmesh/navmesh.bin
 *   node isle_navmesh.mjs query output/gateway_navmesh/navmesh.bin 118500 135000
 *   node isle_navmesh.mjs route output/gateway_navmesh/navmesh.bin 120800 164200 114800 108000 normal
 */

export const NAVMESH_MAGIC = 0x4d564e49; // "INVM"
export const NAVMESH_VERSION = 1;
export const HEADER_BYTES = 88;
export const TILE_BYTES = 8;
export const POLY_BYTES = 48;
export const PORTAL_BYTES = 28;

export const AREA_NAMES = ["Unwalkable", "Land", "WaterShallow", "WaterDeep", "Ocean"];

export const WATER_COSTS = {
  avoid: [Infinity, 1.0, 14.0, 45.0, 80.0],
  normal: [Infinity, 1.0, 1.15, 1.65, 2.6],
  follow: [Infinity, 25.0, 1.08, 1.0, 1.35],
};

class MinHeap {
  constructor() {
    this.items = [];
  }
  get size() {
    return this.items.length;
  }
  push(item) {
    const a = this.items;
    a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].f <= a[i].f) break;
      const tmp = a[p];
      a[p] = a[i];
      a[i] = tmp;
      i = p;
    }
  }
  pop() {
    const a = this.items;
    if (a.length === 0) return null;
    const top = a[0];
    const last = a.pop();
    if (a.length > 0) {
      a[0] = last;
      let i = 0;
      const n = a.length;
      while (true) {
        let s = i;
        const l = i * 2 + 1;
        const r = l + 1;
        if (l < n && a[l].f < a[s].f) s = l;
        if (r < n && a[r].f < a[s].f) s = r;
        if (s === i) break;
        const tmp = a[i];
        a[i] = a[s];
        a[s] = tmp;
        i = s;
      }
    }
    return top;
  }
}

export class NavMesh {
  /**
   * @param {ArrayBuffer} buffer Raw bytes of `navmesh.bin`
   * @param {number} [byteOffset=0]
   * @param {number} [byteLength=buffer.byteLength]
   */
  constructor(buffer, byteOffset = 0, byteLength = buffer.byteLength) {
    this.dv = new DataView(buffer, byteOffset, byteLength);
    const dv = this.dv;
    const magic = dv.getUint32(0, true);
    const version = dv.getUint32(4, true);
    if (magic !== NAVMESH_MAGIC) {
      throw new Error(`Invalid navmesh magic 0x${magic.toString(16)} (expected 0x${NAVMESH_MAGIC.toString(16)})`);
    }
    if (version !== NAVMESH_VERSION) {
      throw new Error(`Unsupported navmesh version ${version} (expected ${NAVMESH_VERSION})`);
    }
    this.header = {
      magic,
      version,
      originX: dv.getFloat32(8, true),
      originY: dv.getFloat32(12, true),
      worldSizeX: dv.getFloat32(16, true),
      worldSizeY: dv.getFloat32(20, true),
      oceanHeight: dv.getFloat32(24, true),
      cellSizeCm: dv.getFloat32(28, true),
      cellHeightCm: dv.getFloat32(32, true),
      tileWorldSizeCm: dv.getFloat32(36, true),
      tilesX: dv.getUint32(40, true),
      tilesY: dv.getUint32(44, true),
      maxSlopeDeg: dv.getFloat32(48, true),
      walkableFloorZ: dv.getFloat32(52, true),
      agentRadiusCm: dv.getFloat32(56, true),
      agentHeightCm: dv.getFloat32(60, true),
      maxStepHeightCm: dv.getFloat32(64, true),
      polyCount: dv.getUint32(68, true),
      portalCount: dv.getUint32(72, true),
      overviewW: dv.getUint32(76, true),
      overviewH: dv.getUint32(80, true),
    };
    const tileCount = this.header.tilesX * this.header.tilesY;
    this.tilesOff = HEADER_BYTES;
    this.polysOff = this.tilesOff + tileCount * TILE_BYTES;
    this.portalsOff = this.polysOff + this.header.polyCount * POLY_BYTES;
    this.overviewOff = this.portalsOff + this.header.portalCount * PORTAL_BYTES;
  }

  worldToTile(xCm, yCm) {
    const h = this.header;
    return [
      Math.floor((xCm - h.originX) / h.tileWorldSizeCm),
      Math.floor((yCm - h.originY) / h.tileWorldSizeCm),
    ];
  }

  tilePolyRange(tx, ty) {
    const h = this.header;
    if (tx < 0 || ty < 0 || tx >= h.tilesX || ty >= h.tilesY) return [0, 0];
    const off = this.tilesOff + (ty * h.tilesX + tx) * TILE_BYTES;
    const start = this.dv.getUint32(off, true);
    const count = this.dv.getUint32(off + 4, true);
    return [start, start + count];
  }

  getPoly(polyId) {
    const dv = this.dv;
    const o = this.polysOff + polyId * POLY_BYTES;
    const area = dv.getUint8(o + 46);
    return {
      polyId,
      minX: dv.getFloat32(o, true),
      minY: dv.getFloat32(o + 4, true),
      maxX: dv.getFloat32(o + 8, true),
      maxY: dv.getFloat32(o + 12, true),
      zCorners: [
        dv.getFloat32(o + 16, true),
        dv.getFloat32(o + 20, true),
        dv.getFloat32(o + 24, true),
        dv.getFloat32(o + 28, true),
      ],
      zMin: dv.getFloat32(o + 32, true),
      zMax: dv.getFloat32(o + 36, true),
      portalStart: dv.getUint32(o + 40, true),
      portalCount: dv.getUint16(o + 44, true),
      area,
      areaName: AREA_NAMES[area] ?? "Unwalkable",
      isWater: area >= 2 && area <= 4,
    };
  }

  sampleZ(poly, xCm, yCm) {
    const tx = poly.maxX > poly.minX ? Math.max(0, Math.min(1, (xCm - poly.minX) / (poly.maxX - poly.minX))) : 0.5;
    const ty = poly.maxY > poly.minY ? Math.max(0, Math.min(1, (yCm - poly.minY) / (poly.maxY - poly.minY))) : 0.5;
    const zt = poly.zCorners[0] + (poly.zCorners[1] - poly.zCorners[0]) * tx;
    const zb = poly.zCorners[3] + (poly.zCorners[2] - poly.zCorners[3]) * tx;
    return zt + (zb - zt) * ty;
  }

  getPortals(poly) {
    const dv = this.dv;
    const out = new Array(poly.portalCount);
    let o = this.portalsOff + poly.portalStart * PORTAL_BYTES;
    for (let i = 0; i < poly.portalCount; i++, o += PORTAL_BYTES) {
      out[i] = {
        targetPoly: dv.getUint32(o, true),
        ax: dv.getFloat32(o + 4, true),
        ay: dv.getFloat32(o + 8, true),
        az: dv.getFloat32(o + 12, true),
        bx: dv.getFloat32(o + 16, true),
        by: dv.getFloat32(o + 20, true),
        bz: dv.getFloat32(o + 24, true),
      };
    }
    return out;
  }

  /** Returns all vertical layers [{ zCm, poly }] at (xCm, yCm), sorted bottom-to-top. */
  queryLayers(xCm, yCm) {
    const [tx, ty] = this.worldToTile(xCm, yCm);
    const [s, e] = this.tilePolyRange(tx, ty);
    const hits = [];
    for (let pid = s; pid < e; pid++) {
      const poly = this.getPoly(pid);
      if (xCm >= poly.minX && xCm <= poly.maxX && yCm >= poly.minY && yCm <= poly.maxY) {
        hits.push({ zCm: this.sampleZ(poly, xCm, yCm), poly });
      }
    }
    hits.sort((a, b) => a.zCm - b.zCm);
    return hits;
  }

  findNearestPoly(xCm, yCm, mode = "normal", maxRadiusCm = 80000) {
    const costs = WATER_COSTS[mode] ?? WATER_COSTS.normal;
    const [cx, cy] = this.worldToTile(xCm, yCm);
    const maxRing = Math.max(1, Math.ceil(maxRadiusCm / this.header.tileWorldSizeCm));
    const maxD2 = maxRadiusCm * maxRadiusCm;
    let best = null;

    for (let ring = 0; ring <= maxRing; ring++) {
      if (best && ring > 1) {
        const minD = (ring - 1) * this.header.tileWorldSizeCm;
        if (minD * minD > best.d2) break;
      }
      const y0 = Math.max(0, cy - ring);
      const y1 = Math.min(this.header.tilesY - 1, cy + ring);
      const x0 = Math.max(0, cx - ring);
      const x1 = Math.min(this.header.tilesX - 1, cx + ring);
      for (let ty = y0; ty <= y1; ty++) {
        for (let tx = x0; tx <= x1; tx++) {
          if (ring > 0 && tx > cx - ring && tx < cx + ring && ty > cy - ring && ty < cy + ring) continue;
          const [s, e] = this.tilePolyRange(tx, ty);
          for (let pid = s; pid < e; pid++) {
            const p = this.getPoly(pid);
            const px = Math.max(p.minX, Math.min(p.maxX, xCm));
            const py = Math.max(p.minY, Math.min(p.maxY, yCm));
            const dx = xCm - px;
            const dy = yCm - py;
            const d2 = dx * dx + dy * dy;
            if (d2 > maxD2) continue;
            const pz = this.sampleZ(p, px, py);
            const tie = costs[p.area] ?? Infinity;
            const better =
              !best ||
              (d2 < 1 && best.d2 < 1
                ? Math.abs(tie - best.tie) > 1e-3
                  ? tie < best.tie
                  : pz > best.pt[2]
                : d2 < best.d2);
            if (better) best = { polyId: pid, pt: [px, py, pz], d2, tie };
          }
        }
      }
    }
    return best;
  }

  findRoute(startXy, goalXy, mode = "normal", maxExpansions = 500000) {
    const sHit = this.findNearestPoly(startXy[0], startXy[1], mode);
    const gHit = this.findNearestPoly(goalXy[0], goalXy[1], mode);
    if (!sHit || !gHit) return null;

    const sp = sHit.polyId;
    const gp = gHit.polyId;
    const spt = sHit.pt;
    const gpt = gHit.pt;
    const costs = WATER_COSTS[mode] ?? WATER_COSTS.normal;
    const transPen = mode === "normal" ? 20.0 : 1000.0;

    if (sp === gp) {
      const a = this.getPoly(sp).areaName;
      return [
        { x: spt[0], y: spt[1], z: spt[2], areaName: a },
        { x: gpt[0], y: gpt[1], z: gpt[2], areaName: a },
      ];
    }

    const gScore = new Map([[sp, 0]]);
    const parent = new Map();
    const entryPt = new Map([[sp, spt]]);
    const heap = new MinHeap();
    heap.push({ f: Math.hypot(gpt[0] - spt[0], gpt[1] - spt[1]), g: 0, poly: sp });
    let expansions = 0;

    while (heap.size > 0 && expansions < maxExpansions) {
      const cur = heap.pop();
      if (cur.g > (gScore.get(cur.poly) ?? Infinity) + 1e-2) continue;
      if (cur.poly === gp) {
        const pts = [{ x: gpt[0], y: gpt[1], z: gpt[2], areaName: this.getPoly(gp).areaName }];
        let node = gp;
        while (parent.has(node)) {
          const { prev, cross } = parent.get(node);
          pts.push({ x: cross[0], y: cross[1], z: cross[2], areaName: this.getPoly(node).areaName });
          node = prev;
        }
        pts.push({ x: spt[0], y: spt[1], z: spt[2], areaName: this.getPoly(sp).areaName });
        pts.reverse();
        return pts;
      }

      expansions++;
      const curP = this.getPoly(cur.poly);
      const curC = costs[curP.area] ?? Infinity;
      const cpos = entryPt.get(cur.poly);

      for (const prt of this.getPortals(curP)) {
        const nxt = prt.targetPoly;
        const nxtP = this.getPoly(nxt);
        const cross = [0.5 * (prt.ax + prt.bx), 0.5 * (prt.ay + prt.by), 0.5 * (prt.az + prt.bz)];
        const step = Math.max(1.0, Math.hypot(cross[0] - cpos[0], cross[1] - cpos[1]));
        const nxtC = costs[nxtP.area] ?? Infinity;
        const pen = curP.isWater !== nxtP.isWater ? transPen : 0.0;
        const ng = cur.g + step * 0.5 * (curC + nxtC) + pen;
        if (ng < (gScore.get(nxt) ?? Infinity) - 1e-2) {
          gScore.set(nxt, ng);
          parent.set(nxt, { prev: cur.poly, cross });
          entryPt.set(nxt, cross);
          const nh = Math.hypot(gpt[0] - cross[0], gpt[1] - cross[1]);
          heap.push({ f: ng + nh, g: ng, poly: nxt });
        }
      }
    }
    return null;
  }
}

// Optional Node.js CLI entry point
if (typeof process !== "undefined" && process.argv && process.argv[1]?.endsWith("isle_navmesh.mjs")) {
  const fs = await import("node:fs");
  const [cmd, path, ...rest] = process.argv.slice(2);
  if (!cmd || !path) {
    console.log("Usage: node isle_navmesh.mjs <info|query|route> <navmesh.bin> [...]");
    process.exit(1);
  }
  const buf = fs.readFileSync(path);
  const nav = new NavMesh(buf.buffer, buf.byteOffset, buf.byteLength);
  if (cmd === "info") {
    const h = nav.header;
    console.log(`INVM v${h.version} | ${h.tilesX}x${h.tilesY} tiles | ${h.polyCount} polys | ${h.portalCount} portals`);
  } else if (cmd === "query") {
    const x = Number(rest[0]);
    const y = Number(rest[1]);
    const layers = nav.queryLayers(x, y);
    console.log(`Layers at (${x}cm, ${y}cm): ${layers.length}`);
    for (const l of layers) {
      console.log(`  poly=${l.poly.polyId} area=${l.poly.areaName} z=${(l.zCm * 0.01).toFixed(2)}m portals=${l.poly.portalCount}`);
    }
  } else if (cmd === "route") {
    const [x0, y0, x1, y1] = rest.slice(0, 4).map(Number);
    const mode = rest[4] ?? "normal";
    const pts = nav.findRoute([x0, y0], [x1, y1], mode);
    if (!pts) {
      console.log("No route found");
      process.exit(2);
    }
    let distCm = 0;
    let zMin = Infinity;
    let zMax = -Infinity;
    for (let i = 0; i < pts.length; i++) {
      zMin = Math.min(zMin, pts[i].z);
      zMax = Math.max(zMax, pts[i].z);
      if (i > 0) {
        distCm += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y, pts[i].z - pts[i - 1].z);
      }
    }
    console.log(`Route (${mode}): ${(distCm * 0.01).toFixed(1)} m, ${pts.length} waypoints, z_range=[${(zMin * 0.01).toFixed(1)}m..${(zMax * 0.01).toFixed(1)}m]`);
  }
}
