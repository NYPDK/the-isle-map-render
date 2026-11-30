/**
 * Zero-dependency JavaScript ES module (Node.js & Browser) reader for IsleMapExtractor
 * scene and collision binary formats (IMSH, ITEX, IGRF, ICLM, landscape, instances).
 * Public domain (The Unlicense).
 *
 * Browser usage:
 *   const buf = await (await fetch('m_000004.bin')).arrayBuffer();
 *   const mesh = parseImsh(buf);
 *
 * Node CLI usage:
 *   node isle_scene.mjs info extracted/gateway
 *   node isle_scene.mjs mesh extracted/gateway/meshes/m_000004.bin
 *   node isle_scene.mjs collision extracted/gateway_collision
 */

export const INVALID_ID = 0xffffffff;
export const SPLINE_MESH_BIT = 0x80000000;

export const FLAG_CAST_SHADOW = 1 << 0;
export const FLAG_IS_WATER = 1 << 1;
export const FLAG_IS_FOLIAGE = 1 << 2;
export const FLAG_NEGATIVE_DET = 1 << 3;
export const FLAG_IS_GRASS = 1 << 4;

function toView(buf) {
  if (buf instanceof DataView) return buf;
  if (ArrayBuffer.isView(buf)) return new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  return new DataView(buf);
}

function readAscii4(dv, off) {
  return String.fromCharCode(
    dv.getUint8(off),
    dv.getUint8(off + 1),
    dv.getUint8(off + 2),
    dv.getUint8(off + 3),
  );
}

/** Parse an IMSH v1 static or spline mesh (.bin). */
export function parseImsh(buffer) {
  const dv = toView(buffer);
  const magic = readAscii4(dv, 0);
  const version = dv.getUint32(4, true);
  if (magic !== "IMSH" || version !== 1) {
    throw new Error(`Invalid IMSH file: magic=${magic}, version=${version}`);
  }
  const bboxMin = [dv.getFloat32(8, true), dv.getFloat32(12, true), dv.getFloat32(16, true)];
  const bboxMax = [dv.getFloat32(20, true), dv.getFloat32(24, true), dv.getFloat32(28, true)];
  const vertexCount = dv.getUint32(32, true);
  const indexCount = dv.getUint32(36, true);
  const sectionCount = dv.getUint32(40, true);
  const materialCount = dv.getUint32(44, true);

  let off = 48;
  const defaultMatIds = new Uint32Array(materialCount);
  for (let i = 0; i < materialCount; i++, off += 4) defaultMatIds[i] = dv.getUint32(off, true);

  const sections = [];
  for (let i = 0; i < sectionCount; i++, off += 16) {
    sections.push({
      materialSlot: dv.getUint32(off, true),
      firstIndex: dv.getUint32(off + 4, true),
      indexCount: dv.getUint32(off + 8, true),
      flags: dv.getUint32(off + 12, true),
    });
  }

  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const tangents = new Float32Array(vertexCount * 4);
  const uvs = new Float32Array(vertexCount * 2);
  const colors = new Uint8Array(vertexCount * 4);

  for (let i = 0; i < vertexCount; i++, off += 52) {
    positions[i * 3] = dv.getFloat32(off, true);
    positions[i * 3 + 1] = dv.getFloat32(off + 4, true);
    positions[i * 3 + 2] = dv.getFloat32(off + 8, true);
    normals[i * 3] = dv.getFloat32(off + 12, true);
    normals[i * 3 + 1] = dv.getFloat32(off + 16, true);
    normals[i * 3 + 2] = dv.getFloat32(off + 20, true);
    tangents[i * 4] = dv.getFloat32(off + 24, true);
    tangents[i * 4 + 1] = dv.getFloat32(off + 28, true);
    tangents[i * 4 + 2] = dv.getFloat32(off + 32, true);
    tangents[i * 4 + 3] = dv.getFloat32(off + 36, true);
    uvs[i * 2] = dv.getFloat32(off + 40, true);
    uvs[i * 2 + 1] = dv.getFloat32(off + 44, true);
    colors[i * 4] = dv.getUint8(off + 48);
    colors[i * 4 + 1] = dv.getUint8(off + 49);
    colors[i * 4 + 2] = dv.getUint8(off + 50);
    colors[i * 4 + 3] = dv.getUint8(off + 51);
  }

  const indices = new Uint32Array(indexCount);
  for (let i = 0; i < indexCount; i++, off += 4) indices[i] = dv.getUint32(off, true);

  return { bboxMin, bboxMax, vertexCount, indexCount, defaultMatIds, sections, positions, normals, tangents, uvs, colors, indices };
}

/** Parse an ITEX v1 texture (.tex). */
export function parseItex(buffer) {
  const dv = toView(buffer);
  const magic = readAscii4(dv, 0);
  const version = dv.getUint32(4, true);
  if (magic !== "ITEX" || version !== 1) {
    throw new Error(`Invalid ITEX file: magic=${magic}, version=${version}`);
  }
  const width = dv.getUint32(8, true);
  const height = dv.getUint32(12, true);
  const isSrgb = dv.getUint32(16, true) !== 0;
  const channels = dv.getUint32(20, true);
  const rgba = new Uint8Array(dv.buffer, dv.byteOffset + 24, width * height * channels);
  return { width, height, isSrgb, channels, rgba };
}

/** Read a single 60-byte InstanceRecordBin from instances.bin at record index `i`. */
export function readSceneInstance(buffer, index) {
  const dv = toView(buffer);
  const off = index * 60;
  const rawMeshId = dv.getUint32(off, true);
  const isSpline = (rawMeshId & SPLINE_MESH_BIT) !== 0;
  const meshId = (rawMeshId & ~SPLINE_MESH_BIT) >>> 0;
  const overrideOffset = dv.getUint32(off + 4, true);
  const overrideCount = dv.getUint16(off + 8, true);
  const flags = dv.getUint16(off + 10, true);
  const matrix = new Float32Array(12);
  for (let k = 0; k < 12; k++) matrix[k] = dv.getFloat32(off + 12 + k * 4, true);
  return { index, meshId, isSpline, overrideOffset, overrideCount, flags, matrix };
}

/** Sample landscape height (UE cm) from heightmap.u16 buffer + manifest.Landscape. */
export function sampleHeightCm(heightmapBuf, landscapeManifest, worldXCm, worldYCm) {
  const dv = toView(heightmapBuf);
  const gw = landscapeManifest.GridWidth;
  const gh = landscapeManifest.GridHeight;
  const gx = Math.max(0, Math.min(gw - 1, Math.round((worldXCm - landscapeManifest.OriginX) / landscapeManifest.ScaleX)));
  const gy = Math.max(0, Math.min(gh - 1, Math.round((worldYCm - landscapeManifest.OriginY) / landscapeManifest.ScaleY)));
  const h16 = dv.getUint16((gy * gw + gx) * 2, true);
  return landscapeManifest.OriginZ + ((h16 - 32768.0) / 128.0) * landscapeManifest.ScaleZ;
}

/** Parse an ICLM v1 collision meshes.bin file. */
export function parseIclm(buffer) {
  const dv = toView(buffer);
  const magic = readAscii4(dv, 0);
  const version = dv.getUint32(4, true);
  if (magic !== "ICLM" || version !== 1) {
    throw new Error(`Invalid ICLM file: magic=${magic}, version=${version}`);
  }
  const count = dv.getUint32(8, true);
  let off = 12;
  const meshes = [];
  for (let id = 0; id < count; id++) {
    const flags = dv.getUint32(off, true);
    const slopeBehavior = dv.getUint8(off + 4);
    const waterKind = dv.getUint8(off + 5);
    const slopeAngleDeg = dv.getFloat32(off + 8, true);
    const bboxMin = [dv.getFloat32(off + 12, true), dv.getFloat32(off + 16, true), dv.getFloat32(off + 20, true)];
    const bboxMax = [dv.getFloat32(off + 24, true), dv.getFloat32(off + 28, true), dv.getFloat32(off + 32, true)];
    const vCount = dv.getUint32(off + 36, true);
    const tCount = dv.getUint32(off + 40, true);
    off += 44;
    const verts = new Float32Array(vCount * 3);
    for (let i = 0; i < verts.length; i++, off += 4) verts[i] = dv.getFloat32(off, true);
    const indices = new Uint32Array(tCount * 3);
    for (let i = 0; i < indices.length; i++, off += 4) indices[i] = dv.getUint32(off, true);
    meshes.push({ id, flags, slopeBehavior, waterKind, slopeAngleDeg, bboxMin, bboxMax, verts, indices });
  }
  return meshes;
}

/** Read a single 64-byte CollisionInstanceBin from collision instances.bin at record index `i`. */
export function readCollisionInstance(buffer, index) {
  const dv = toView(buffer);
  const off = index * 64;
  const meshId = dv.getUint32(off, true);
  const flags = dv.getUint16(off + 4, true);
  const slopeBehavior = dv.getUint8(off + 6);
  const waterKind = dv.getUint8(off + 7);
  const slopeAngleDeg = dv.getFloat32(off + 8, true);
  const matrix = new Float32Array(12);
  for (let k = 0; k < 12; k++) matrix[k] = dv.getFloat32(off + 16 + k * 4, true);
  return { index, meshId, flags, slopeBehavior, waterKind, slopeAngleDeg, matrix };
}

/** Parse an IGRF v1 grass_field.bin file. */
export function parseIgrf(buffer) {
  const dv = toView(buffer);
  const magic = readAscii4(dv, 0);
  const version = dv.getUint32(4, true);
  if (magic !== "IGRF" || version !== 1) {
    throw new Error(`Invalid IGRF file: magic=${magic}, version=${version}`);
  }
  const typeCount = dv.getUint32(8, true);
  const compCount = dv.getUint32(12, true);
  const decoder = new TextDecoder("utf-8");
  let off = 16;

  const types = [];
  for (let ti = 0; ti < typeCount; ti++) {
    const nlen = dv.getUint32(off, true);
    off += 4;
    const name = decoder.decode(new Uint8Array(dv.buffer, dv.byteOffset + off, nlen));
    off += nlen;
    const totalDensity = dv.getFloat32(off, true);
    const isStoneOnly = dv.getUint8(off + 4) !== 0;
    const isLeafFloor = dv.getUint8(off + 5) !== 0;
    const varCount = dv.getUint16(off + 6, true);
    off += 8;
    const varieties = [];
    for (let vi = 0; vi < varCount; vi++, off += 28) {
      varieties.push({
        meshId: dv.getUint32(off, true),
        densityPer10m2: dv.getFloat32(off + 4, true),
        cumWeight: dv.getFloat32(off + 8, true),
        minScale: dv.getFloat32(off + 12, true),
        maxScale: dv.getFloat32(off + 16, true),
        radiusCm: dv.getFloat32(off + 20, true),
        flags: dv.getUint32(off + 24, true),
      });
    }
    types.push({ id: ti, name, totalDensity, isStoneOnly, isLeafFloor, varieties });
  }

  const components = [];
  for (let ci = 0; ci < compCount; ci++) {
    const baseGridX = dv.getInt32(off, true);
    const baseGridY = dv.getInt32(off + 4, true);
    const originX = dv.getFloat32(off + 8, true);
    const originY = dv.getFloat32(off + 12, true);
    const worldW = dv.getFloat32(off + 16, true);
    const worldH = dv.getFloat32(off + 20, true);
    const side = dv.getUint32(off + 24, true);
    const layerCount = dv.getUint32(off + 28, true);
    off += 32;
    const layers = [];
    const nbytes = side * side;
    for (let li = 0; li < layerCount; li++) {
      const typeId = dv.getUint32(off, true);
      const seedHash = dv.getUint32(off + 4, true);
      off += 8;
      const weights = new Uint8Array(dv.buffer, dv.byteOffset + off, nbytes);
      off += nbytes;
      layers.push({ typeId, seedHash, weights });
    }
    components.push({ baseGridX, baseGridY, originX, originY, worldW, worldH, side, layers });
  }
  return { version, types, components };
}

/** Convert a parsed IMSH mesh to Wavefront OBJ text (glTF Y-up meters by default). */
export function imshToObj(mesh, gltfYUpMeters = true) {
  const lines = ["# Exported by isle_scene.mjs"];
  for (let i = 0; i < mesh.vertexCount; i++) {
    const x = mesh.positions[i * 3];
    const y = mesh.positions[i * 3 + 1];
    const z = mesh.positions[i * 3 + 2];
    lines.push(gltfYUpMeters ? `v ${x * 0.01} ${z * 0.01} ${y * 0.01}` : `v ${x} ${y} ${z}`);
  }
  for (let i = 0; i < mesh.vertexCount; i++) {
    lines.push(`vt ${mesh.uvs[i * 2]} ${1 - mesh.uvs[i * 2 + 1]}`);
  }
  for (let i = 0; i < mesh.vertexCount; i++) {
    const nx = mesh.normals[i * 3];
    const ny = mesh.normals[i * 3 + 1];
    const nz = mesh.normals[i * 3 + 2];
    lines.push(gltfYUpMeters ? `vn ${nx} ${nz} ${ny}` : `vn ${nx} ${ny} ${nz}`);
  }
  for (let si = 0; si < mesh.sections.length; si++) {
    const s = mesh.sections[si];
    lines.push(`g section_${si}`);
    const end = Math.min(mesh.indexCount, s.firstIndex + s.indexCount);
    for (let i = s.firstIndex; i + 2 < end; i += 3) {
      const a = mesh.indices[i] + 1;
      const b = mesh.indices[i + 1] + 1;
      const c = mesh.indices[i + 2] + 1;
      lines.push(`f ${a}/${a}/${a} ${b}/${b}/${b} ${c}/${c}/${c}`);
    }
  }
  return lines.join("\n") + "\n";
}

// Node.js CLI entry point
if (typeof process !== "undefined" && process.argv && process.argv[1]) {
  const { pathToFileURL } = await import("node:url");
  const path = await import("node:path");
  if (import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
    const fs = await import("node:fs");
    const [, , cmd, target] = process.argv;
    if (!cmd || !target) {
      console.log("Usage: node isle_scene.mjs <info|mesh|tex|grass|collision> <path>");
      process.exit(1);
    }
    if (cmd === "info") {
      const m = JSON.parse(fs.readFileSync(path.join(target, "manifest.json"), "utf8"));
      const hm = fs.readFileSync(path.join(target, "landscape", "heightmap.u16"));
      const sampleZ = sampleHeightCm(hm, m.Landscape, 120800, 164200);
      const instStat = fs.statSync(path.join(target, "instances.bin"));
      console.log(JSON.stringify({
        map: m.MapPath,
        staticMeshes: m.StaticMeshCount,
        splineMeshes: m.SplineMeshCount,
        textures: m.TextureCount,
        instances: Math.floor(instStat.size / 60),
        sampleZ_1208m_1642m_meters: Number((sampleZ * 0.01).toFixed(2)),
      }, null, 2));
    } else if (cmd === "mesh") {
      const mesh = parseImsh(fs.readFileSync(target));
      console.log(JSON.stringify({
        vertexCount: mesh.vertexCount,
        triangleCount: mesh.indexCount / 3,
        sections: mesh.sections.length,
        bboxMin: mesh.bboxMin,
        bboxMax: mesh.bboxMax,
      }, null, 2));
    } else if (cmd === "tex") {
      const tex = parseItex(fs.readFileSync(target));
      console.log(JSON.stringify({ width: tex.width, height: tex.height, isSrgb: tex.isSrgb, bytes: tex.rgba.byteLength }, null, 2));
    } else if (cmd === "grass") {
      const gf = parseIgrf(fs.readFileSync(target));
      console.log(JSON.stringify({ version: gf.version, types: gf.types.length, components: gf.components.length }, null, 2));
    } else if (cmd === "collision") {
      const meshes = parseIclm(fs.readFileSync(path.join(target, "meshes.bin")));
      const instBuf = fs.readFileSync(path.join(target, "instances.bin"));
      const instCount = Math.floor(instBuf.byteLength / 64);
      const first = instCount > 0 ? readCollisionInstance(instBuf, 0) : null;
      console.log(JSON.stringify({
        collisionMeshes: meshes.length,
        collisionInstances: instCount,
        firstInstanceMeshId: first ? first.meshId : null,
      }, null, 2));
    }
  }
}
