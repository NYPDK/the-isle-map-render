# IsleMapExtractor Open Format Specification

All files produced by `IsleMapExtractor` are either standard JSON, standard open formats (PNG, glTF 2.0 `.glb`, Wavefront `.obj`/`.mtl`, CSV, JSONL) when exported with `export-open` / `export-collision-open`, or simple, unencrypted, little-endian flat binary files documented byte-for-byte below.

Zero-dependency public-domain reference readers for all binary formats are included in [`readers/`](readers/):

- **Python 3** (stdlib only): [`readers/python/isle_scene.py`](readers/python/isle_scene.py)
- **JavaScript (Node.js & Browser ES module)**: [`readers/js/isle_scene.mjs`](readers/js/isle_scene.mjs)
- **C99 / C++11 single-header**: [`readers/c/isle_scene.h`](readers/c/isle_scene.h)

---

## 1. Exporting Directly to Standard Open Formats

You do **not** need Unreal Engine, game `.pak` files, AES keys, or `.usmap` mappings to convert an already-extracted bundle into standard formats:

```bash
# Export an entire scene bundle to PNGs, glTF 2.0 (.glb), CSV, and JSON:
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/gateway_open --no-grass

# Export a specific region (e.g. a tunnel) as a single self-contained textured 3D scene.glb + PNGs:
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/tunnel_open \
  --bounds "100000,100000,140000,170000" --no-grass --scene-glb --embed-textures

# Export collision geometry to .glb / .obj + CSV + world-space collision_scene.glb:
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-collision-open \
  --in extracted/gateway_collision --out exported/tunnel_collision_open \
  --bounds "100000,100000,140000,170000" --baked

# Or emit open formats automatically right after extraction:
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract \
  --out extracted/gateway --open-out exported/gateway_open --no-grass
```

### Standard Formats Produced by `export-open`

| Extracted Binary | Standard Open Output |
|---|---|
| `textures/t_NNNNNN.tex` | `textures/t_NNNNNN.png` (lossless RGBA8 PNG) + `textures.json` |
| `meshes/m_NNNNNN.bin` | `meshes/m_NNNNNN.glb` (glTF 2.0) or `.obj`+`.mtl` + `meshes.json` |
| `splines/s_NNNNNN.bin` | `splines/s_NNNNNN.glb` (glTF 2.0) or `.obj`+`.mtl` + `splines.json` |
| `landscape/heightmap.u16` | `landscape/heightmap.png` (lossless 16-bit grayscale PNG) |
| `landscape/normals.rg8` | `landscape/normals.png` (8-bit RGB normal map PNG with reconstructed Z) |
| `landscape/holes.u8` | `landscape/holes.png` (8-bit grayscale PNG; 255 = hole/tunnel mouth) |
| `landscape/weights_*.rgba8/r8` | `landscape/weights/<idx>_<Biome>.png` (9 individual 8-bit grayscale PNGs) |
| `landscape/*` (3D mesh) | `landscape/terrain.glb` or `landscape/terrain.obj` (hole quads omitted) |
| `instances.bin` + `material_overrides.u32` | `instances.csv` or `instances.jsonl` (decomposed TRS + 3x4 affine + overrides) |
| `grass_field.bin` | `grass_field/grass_field.json` + `grass_field/weights/<id>_<Type>.png` |
| Assembled region (`--scene-glb`) | `scene.glb` (terrain + deduplicated meshes + placed nodes + embedded PNGs) |
| `gateway_collision/meshes.bin` + `instances.bin` | `meshes/c_NNNNNN.glb`/`.obj`, `meshes.json`, `instances.csv`/`.jsonl`, `collision_scene.glb`/`.obj` |

### Coordinate Systems (`--coords`)

All raw extracted binaries store **Unreal Engine 5 left-handed Z-up centimeters** (`+X` East, `+Y` South, `+Z` Up). Open exports default to `gltf-meters` so `terrain.glb`, `scene.glb`, `collision_scene.glb`, and `navmesh.glb` (from `isle-navmesh export`) align to the exact millimeter in Blender, Three.js, Unity, Godot, and Unreal:

| `--coords` | Mapping from UE5 `(x, y, z)` cm | Handedness / Up |
|---|---|---|
| `gltf-meters` (default) | `(x * 0.01, z * 0.01, y * 0.01)` | Right-handed, `+Y` Up, meters |
| `ue-meters` | `(x * 0.01, y * 0.01, z * 0.01)` | Left-handed (UE), `+Z` Up, meters |
| `ue-cm` | `(x, y, z)` | Left-handed (UE), `+Z` Up, centimeters |

For 3x4 affine matrices `p' = A * p + t`, swapping Y and Z gives `A_gltf = S * A_ue * S` (swap rows 1 & 2 and columns 1 & 2) and `t_gltf = 0.01 * S * t_ue`. Because UE `IMSH` triangles are wound clockwise in left-handed space, swapping Y and Z automatically produces right-handed counter-clockwise outward-facing triangles in `gltf-meters`.

---

## 2. Scene Bundle Directory Layout (`extracted/<map>/`)

```
extracted/<map>/
  manifest.json            # World bounds, asset counts, landscape metadata, stats
  materials.json           # Array of PBR / multi-layer material definitions
  meshes.json              # Optional catalog mapping static mesh ID -> UE asset path
  textures.json            # Optional catalog mapping texture ID -> UE asset path
  instances.bin            # Flat array of 60-byte InstanceRecordBin structs
  material_overrides.u32   # Flat array of uint32 material ID overrides
  grass_field.bin          # Procedural UE5 grass scatter density field ("IGRF" v1)
  meshes/
    m_000000.bin ...       # Static mesh binaries ("IMSH" v1)
  splines/
    s_000000.bin ...       # Pre-baked spline mesh binaries ("IMSH" v1)
  textures/
    t_000000.tex ...       # Decoded RGBA8 textures ("ITEX" v1)
  landscape/
    heightmap.u16          # W*H little-endian uint16 heights
    normals.rg8            # W*H*2 uint8 XY normal pairs
    holes.u8               # W*H uint8 visibility hole mask
    weights_0.rgba8        # W*H*4 uint8 biome weights (layers 0..3)
    weights_1.rgba8        # W*H*4 uint8 biome weights (layers 4..7)
    weights_2.r8           # W*H uint8 biome weight (layer 8)
```

All binary integers and IEEE-754 floats are **little-endian**. `0xFFFFFFFF` (`4294967295`) denotes an invalid / unset ID.

---

## 3. Binary Format Layouts (Scene Bundle)

### 3.1 Static & Spline Meshes (`IMSH` v1: `meshes/m_NNNNNN.bin`, `splines/s_NNNNNN.bin`)

Header (48 bytes):

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | `"IMSH"` (`0x48534D49` LE) |
| 4 | 4 | `u32` | `version` | `1` |
| 8 | 12 | `f32[3]` | `bbox_min` | Local-space AABB min `(x, y, z)` in UE cm |
| 20 | 12 | `f32[3]` | `bbox_max` | Local-space AABB max `(x, y, z)` in UE cm |
| 32 | 4 | `u32` | `vertex_count` | Number of 52-byte vertices |
| 36 | 4 | `u32` | `index_count` | Number of `u32` triangle indices (`3 * triangles`) |
| 40 | 4 | `u32` | `section_count` | Number of 16-byte material sections |
| 44 | 4 | `u32` | `material_count` | Number of default material slot IDs |

Immediately following the 48-byte header:
1. `default_mat_ids`: `u32[material_count]` (indices into `materials.json`, or `0xFFFFFFFF`)
2. `sections`: `MeshSectionBin[section_count]` (16 bytes each):
   - `u32 material_slot` (index into `default_mat_ids` or per-instance overrides)
   - `u32 first_index`
   - `u32 index_count`
   - `u32 flags` (bit 0 = `cast_shadow`)
3. `vertices`: `MeshVertexBin[vertex_count]` (52 bytes each, tightly packed):
   - `f32 pos[3]` (bytes `0..12`, UE cm)
   - `f32 normal[3]` (bytes `12..24`)
   - `f32 tangent[4]` (bytes `24..40`, `xyz` tangent + `w` bitangent sign)
   - `f32 uv[2]` (bytes `40..48`, `V=0` top)
   - `u8 color[4]` (bytes `48..52`, RGBA8 vertex color)
4. `indices`: `u32[index_count]` (triangle list, clockwise front-facing in UE left-handed space)

### 3.2 Textures (`ITEX` v1: `textures/t_NNNNNN.tex`)

Header (24 bytes):

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | `"ITEX"` (`0x58455449` LE) |
| 4 | 4 | `u32` | `version` | `1` |
| 8 | 4 | `u32` | `width` | Pixel width |
| 12 | 4 | `u32` | `height` | Pixel height |
| 16 | 4 | `u32` | `is_srgb` | `1` = sRGB albedo, `0` = linear (normal/ORM/mask) |
| 20 | 4 | `u32` | `channels` | Always `4` (RGBA8) |
| 24 | `W*H*4` | `u8[]` | `pixels` | Row-major top-to-bottom RGBA8 |

### 3.3 Scene Instances (`instances.bin` & `material_overrides.u32`)

`instances.bin` is a headerless packed array of `manifest.InstanceCount` records, **60 bytes** each:

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | `u32` | `mesh_id` | If bit 31 (`0x80000000`) is set: spline mesh `s_{id & 0x7FFFFFFF:06}.bin`; else static mesh `m_{id:06}.bin` |
| 4 | 4 | `u32` | `override_offset` | Element index into `material_overrides.u32`, or `0xFFFFFFFF` if none |
| 8 | 2 | `u16` | `override_count` | Number of consecutive `u32` material IDs at `override_offset` |
| 10 | 2 | `u16` | `flags` | Bit 0: `CastShadow`, Bit 1: `IsWater`, Bit 2: `IsFoliage`, Bit 3: `NegativeDet`, Bit 4: `IsGrass` |
| 12 | 16 | `f32[4]` | `r00, r01, r02, r03` | Row 0 of 3x4 affine matrix (`world_x = r00*x + r01*y + r02*z + r03`) |
| 28 | 16 | `f32[4]` | `r10, r11, r12, r13` | Row 1 (`world_y = r10*x + r11*y + r12*z + r13`) |
| 44 | 16 | `f32[4]` | `r20, r21, r22, r23` | Row 2 (`world_z = r20*x + r21*y + r22*z + r23`) |

`material_overrides.u32` is a flat array of `u32` material IDs (each an index into `materials.json`, or `0xFFFFFFFF` to keep the mesh default for that slot).

### 3.4 Landscape Grids (`landscape/*`)

Dimensions `W = manifest.Landscape.GridWidth`, `H = manifest.Landscape.GridHeight` (for Gateway: `8129 x 8129`). Row-major `index = gy * W + gx`.

- **`heightmap.u16`**: `W * H` little-endian `u16` values (`h16`). World position in UE cm:
  - `world_x = OriginX + gx * ScaleX`
  - `world_y = OriginY + gy * ScaleY`
  - `world_z = OriginZ + ((h16 - 32768.0) / 128.0) * ScaleZ`
- **`normals.rg8`**: `W * H * 2` `u8` pairs `(bx, by)`. Unit surface normal in UE space:
  - `nx = bx * (2.0 / 255.0) - 1.0`
  - `ny = by * (2.0 / 255.0) - 1.0`
  - `nz = sqrt(max(0.0001, 1.0 - nx*nx - ny*ny))`
- **`holes.u8`**: `W * H` `u8` values. Values `> 127` (typically `255`) indicate landscape visibility holes (tunnel portals / caves).
- **`weights_0.rgba8`, `weights_1.rgba8`, `weights_2.r8`**: 9 biome weight channels (`0..255`), matching `manifest.Landscape.Layers[0..8]`:
  - `weights_0`: `R=Sand (0)`, `G=Grassland (1)`, `B=Dirt (2)`, `A=Forest (3)`
  - `weights_1`: `R=Jungle (4)`, `G=Rock (5)`, `B=Highland (6)`, `A=Redwoods (7)`
  - `weights_2`: `R=ForestDry (8)`

### 3.5 Grass Density Field (`IGRF` v1: `grass_field.bin`)

Header (16 bytes):
- `char[4] magic = "IGRF"` (`0x46524749` LE)
- `u32 version = 1`
- `u32 type_count`
- `u32 component_count`

Followed by `type_count` grass type records:
- `u32 name_len`, `u8[name_len]` UTF-8 name
- `f32 total_density` (instances per 10 m^2)
- `u8 is_stone_only`, `u8 is_leaf_floor`, `u16 variety_count`
- `variety_count` variety records (28 bytes each):
  - `u32 mesh_id`, `f32 density_per_10m2`, `f32 cum_weight`, `f32 min_scale`, `f32 max_scale`, `f32 radius_cm`, `u32 flags` (bit 0 = stone, bit 1 = cast_shadow, bit 2 = foliage, bit 3 = align_to_surface)

Followed by `component_count` landscape component blocks:
- `i32 base_grid_x`, `i32 base_grid_y` (origin inside the `W x H` landscape grid)
- `f32 origin_x`, `f32 origin_y`, `f32 world_w`, `f32 world_h` (UE cm)
- `u32 side` (grid resolution per side, e.g. `255`), `u32 layer_count`
- `layer_count` layers: `u32 type_id`, `u32 seed_hash`, `u8[side * side]` density weights (`0..255`)

---

## 4. Binary Format Layouts (Collision Bundle: `extracted/<map>_collision/`)

### 4.1 Collision Meshes (`ICLM` v1: `meshes.bin`)

File header (12 bytes):
- `char[4] magic = "ICLM"` (`0x4D4C4349` LE)
- `u32 version = 1`
- `u32 mesh_count`

Followed by `mesh_count` variable-length records, each starting with a **44-byte header**:

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | `u32` | `flags` | Bit 0: `is_water`, Bit 1: `simple_agggeom`, Bit 2: `complex_trimesh`, Bit 3: `primitive_volume` |
| 4 | 1 | `u8` | `slope_behavior` | `0=Default`, `1=Increase`, `2=Decrease`, `3=Unwalkable` |
| 5 | 1 | `u8` | `water_kind` | `0=None`, `1=Ocean`, `2=Lake`, `3=Swamp`, `4=River`, `5=Mud` |
| 6 | 2 | `u16` | `pad` | `0` |
| 8 | 4 | `f32` | `slope_angle_deg` | Walkable slope override angle in degrees |
| 12 | 12 | `f32[3]` | `bbox_min` | Local AABB min (UE cm) |
| 24 | 12 | `f32[3]` | `bbox_max` | Local AABB max (UE cm) |
| 36 | 4 | `u32` | `vertex_count` | Number of `f32[3]` vertices |
| 40 | 4 | `u32` | `triangle_count` | Number of `u32[3]` triangles |

Immediately followed by `f32[vertex_count * 3]` vertices and `u32[triangle_count * 3]` triangle indices.

### 4.2 Collision Instances (`instances.bin`)

Headerless flat array of `manifest.TotalInstanceCount` records, **64 bytes** each:

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | `u32` | `mesh_id` | Index into `meshes.bin` |
| 4 | 2 | `u16` | `flags` | Bit 0: `negative_det`, Bit 1: `is_water`, Bit 2: `is_blocking_volume` |
| 6 | 1 | `u8` | `slope_behavior` | `0=Default`, `1=Increase`, `2=Decrease`, `3=Unwalkable` |
| 7 | 1 | `u8` | `water_kind` | `0=Solid`, `1=Ocean`, `2=Lake`, `3=Swamp`, `4=River`, `5=Mud` |
| 8 | 4 | `f32` | `slope_angle_deg` | Instance-level walkable slope override (degrees) |
| 12 | 4 | `u32` | `reserved` | `0` |
| 16 | 48 | `f32[12]` | `r00..r23` | Row-major 3x4 affine matrix (`world = A * local + t`, UE cm) |

---

## 5. Materials Metadata (`materials.json`)

Standard JSON array indexed by `Id` (`0 .. MaterialCount - 1`). Key enums:
- `BlendMode`: `0=Opaque`, `1=Masked`, `2=Translucent`, `3=Additive`
- `WaterKind`: `0=None`, `1=Ocean`, `2=Lake`, `3=Swamp`, `4=River`, `5=Mud`, `6=BeachFoam`, `7=Waterfall`
- `OrmLayout`: `0=None`, `1=ORM`, `2=RMA`, `3=ROM`, `4=RSM`, `5=MRA`, `6=MRO`, `7=SRM`, `8=HRM`, `9=MRH`, `10=SHR`, `11=MRS`
- Texture IDs (`BaseColorTex`, `NormalTex`, `OrmTex`, `OpacityTex`, `EmissiveTex`, `LayerBTex`, `LayerCTex`, `MaskTex`): index into `textures/t_NNNNNN.tex` (or `.png` in open exports), or `4294967295` if unused.
