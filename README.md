# The Isle Map Render

Extracts **The Isle (Evrima: Gateway)** directly from Unreal Engine 5.6 game files, renders a top-down, hardware ray-traced **23.6-gigapixel** (`153,600 × 153,600`, `7.94 cm/px`) JPEG XL tile pyramid (`z0`-`z7`), and opens it in a native Vulkan desktop viewer.

## Components

- `extractor/` (C# / .NET 10): Reads `.pak`/`.utoc`/`.ucas` archives via [CUE4Parse](https://github.com/FabianFG/CUE4Parse) and exports terrain, meshes, splines, materials, textures, grass density maps, and Pawn collision geometry, plus offline conversion (`export-open`, `export-collision-open`) to standard PNG, glTF 2.0 `.glb`, Wavefront `.obj`/`.mtl`, CSV, JSONL, and JSON.
- `renderer/` (Rust / Vulkan): Orthographic tile renderer with hardware ray-traced soft shadows and 1-bounce GI (`--no-rt` for raster fallback), ACES Filmic tonemapping, and pure-Rust JPEG XL encoding (`~4 GB` total).
- `navmesh/` (Rust): 3D multi-layer NavMesh builder (including underground tunnels), Bidirectional A* pathfinder tuned to the worst-case non-climbing playable dinosaur (`<=44.77°` slope, `88 cm` radius, `344 cm` height, `<=36 cm` step) with `Avoid Water`, `Normal`, and `Follow Water` routing, and open exporters (`.glb`, `.obj`/`.mtl`, `.geojson`, `.json`).
- `viewer/` (Rust / Vulkan): Native slippy-tile desktop viewer with async JXL streaming, NavMesh overlay, point-to-point water-aware routing, coordinate grid, minimap, landmark presets, and distance ruler.

## Requirements

- Local installation of *The Isle* (Evrima), its AES key, and a `.usmap` mappings file (only needed for initial extraction; open-format conversions and NavMesh builds run offline)
- .NET 10 SDK
- Rust toolchain (2024 edition)
- Vulkan 1.3 GPU (hardware ray tracing requires `VK_KHR_ray_query` + `VK_KHR_ray_tracing_position_fetch`)

## Quick Start

### 1. Setup
```bash
git clone https://github.com/FabianFG/CUE4Parse.git vendor/CUE4Parse
cp MapAES/keys_and_mappings.example.json MapAES/keys_and_mappings.json
```
Edit `MapAES/keys_and_mappings.json` with your game path, AES key, and `.usmap` filename placed in `MapAES/`.

### 2. Extract and Export Open Formats
```bash
# 1. Extract fast binary scene cache + UE asset catalogs from game paks
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract --out extracted/gateway
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-grass-field --out extracted/gateway

# 2. Convert extracted binaries to standard open formats (PNG, glTF 2.0 .glb / .obj, CSV/JSONL) - offline, no game files needed:
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/gateway_open

# Or export a cropped 3D region (e.g. a tunnel) as a single self-contained textured scene.glb:
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/tunnel_open \
  --bounds "100000,100000,140000,170000" --no-grass --scene-glb --embed-textures
```
Helpful flags: `--no-grass` (smaller `instances.csv`), `--mesh-format obj`, `--instance-format jsonl`, `--only landscape,textures`, `--coords gltf-meters|ue-meters|ue-cm`, or `--open-out <dir>` on `extract`.
See [extractor/FORMAT.md](extractor/FORMAT.md) for the full binary specification (`IMSH`, `ITEX`, `IGRF`, `ICLM`, landscape grids, instances) and zero-dependency reference readers in Python, JavaScript (Node/Browser), and C/C++ under `extractor/readers/`.

### 3. Render
```bash
cargo build --release --manifest-path renderer/Cargo.toml

# 4K preview
./renderer/target/release/isle-map-render --scene extracted/gateway --out output/preview --preview 4096

# Full z0-z7 pyramid (75x75 @ 2048px, JPEG XL)
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/gateway_z7 \
  --grid 75 --tile-size 2048 --format jxl --pyramid \
  --sun-samples 8 --gi-samples 16 --encode-threads 10
```
Helpful flags: `--resume`, `--build-pyramid`, `--tiles "x0,y0..x1,y1"`, `--no-rt`.

### 4. Build and Export NavMesh (Optional)
```bash
# Extract UE5 Pawn collision geometry
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract-collision --out extracted/gateway_collision

# Optional: convert collision geometry to standard .glb/.obj + CSV (add --bounds ... --baked for a merged region mesh)
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-collision-open \
  --in extracted/gateway_collision --out exported/gateway_collision_open

# Build 3D multi-layer NavMesh
cargo build --release --manifest-path navmesh/Cargo.toml
./navmesh/target/release/isle-navmesh build \
  --scene extracted/gateway --collision extracted/gateway_collision --out output/gateway_navmesh

# Export NavMesh to standard open formats (glb, obj, geojson, or json; add --no-ocean to exclude coastal ocean)
mkdir -p exported/gateway_navmesh
./navmesh/target/release/isle-navmesh export --navmesh output/gateway_navmesh/navmesh.bin \
  --format glb --out exported/gateway_navmesh/navmesh_full.glb
./navmesh/target/release/isle-navmesh export --navmesh output/gateway_navmesh/navmesh.bin \
  --format json --out exported/gateway_navmesh/navmesh_full.json

# Query a route as JSON from the CLI
./navmesh/target/release/isle-navmesh route --navmesh output/gateway_navmesh/navmesh.bin \
  --from "120800,164200" --to "114800,108000" --json
```
See [navmesh/FORMAT.md](navmesh/FORMAT.md) for the open binary specification (`INVM` v1) and zero-dependency reference readers in Python, JavaScript (Node/Browser), and C/C++ under `navmesh/readers/`.

### 5. View
```bash
cargo build --release --manifest-path viewer/Cargo.toml
./viewer/target/release/isle-map-viewer output/gateway_z7
```
Controls: drag/`WASD` pan, scroll/`+`/`-` zoom, `N` NavMesh overlay, `P` / `Shift+Click` point-to-point route (`Avoid` / `Normal` / `Follow` water), right-click/`M` ruler, `G` grid, `H` HUD, `F` fullscreen, `R` reset, `F5` reload, `Ctrl+S` PNG snapshot.

## Disclaimer & License

Source code only; no copyrighted game assets, AES keys, `.usmap` files, or rendered maps are included. Released into the public domain under [The Unlicense](LICENSE).
