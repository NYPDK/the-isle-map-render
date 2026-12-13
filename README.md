# The Isle Map Render & Studio

Extracts **The Isle (Evrima: Gateway)** directly from Unreal Engine 5.6 game files, renders top-down, hardware ray-traced orthographic map pyramids (up to **23.6 gigapixels**, `153,600 x 153,600`, `7.94 cm/px`, JPEG XL or PNG `z0`-`z7`) with our custom native Rust Vulkan RT engine, builds a 3D multi-layer NavMesh, and brings the entire workflow into **The Isle Map Studio**, a self-contained cross-platform (Linux & Windows) GPU desktop application.

## Components

- `renderer/` (Rust / `wgpu` Hardware Ray Tracing): Custom native orthographic (`-Z`) Vulkan/DX12/Metal path-traced map renderer (`isle-map-render`). Features:
  - Hardware `ray_query` area-sun soft shadows, 1-bounce cosine-hemisphere colored GI, 4-pass À-Trous edge-stopping denoiser, 4x MSAA, procedural UE5 grass scatter, and Khronos PBR Neutral filmic tonemapping.
  - **Photorealistic Hardware RT Water (`rt_water.wgsl`)**: 6-band Nyquist-filtered directional trochoidal ocean swells, cross-chop, wind wavelets, and capillary micro-ripples; true optical Snell's law refraction (`IOR 1.333`) with dry-shore guard and prismatic RGB dispersion; real hardware ray-traced reflections of overhanging trees, cliffs, boulders, and the Sanctuary Dome; dual-scale Voronoi `F2-F1` sunlit underwater caustics occluded by real RT shadows; exposure-gated lacy shoreline swash foam and curving shoaling surf arcs; wind-patched mirror lakes, flowing jungle rivers, mirror-dark tannin bayou swamps with matte duckweed, and alpha-blended waterfalls.
  - Double-buffered async GPU pipeline, pure-Rust multi-threaded JPEG XL / PNG encoding, on-the-fly mip pyramid builder, lighting presets (`reference`, `golden_hour`, `dramatic`, `overcast`), and live `@@ISLE_EVENT@@` JSON-lines streaming.
- `viewer/` (Rust / `wgpu` + `egui` + `winit`): **The Isle Map Studio** (`isle-map-studio`, with `isle-map-viewer` CLI alias). Unified cross-platform desktop application featuring:
  - GPU-accelerated slippy-tile pyramid viewer (`z0`-`z7`, JXL & PNG), NavMesh overlay, water-aware route planner, coordinate grid, landmarks, minimap, and distance ruler.
  - **Live Tile Rendering Spectacle**: drives `isle-map-render` directly, animates the active tile and macro-block on the map canvas, drops completed tiles in live at full resolution, and includes Follow Tile camera, telemetry pill, live console, and 4K preview mode.
  - Integrated **Extract & Export** runner and in-process **NavMesh Studio** with instant map overlay reload.
- `extractor/` (C# / .NET 10): Cross-platform (Linux, Windows, macOS) UE5 `.pak`/`.utoc`/`.ucas` extractor powered by [CUE4Parse](https://github.com/FabianFG/CUE4Parse). Exports terrain, meshes, splines, materials, textures, grass density fields, and Pawn collision geometry, plus offline open-format conversion (`export-open`, `export-collision-open`) to standard PNG, glTF 2.0 `.glb`, Wavefront `.obj`/`.mtl`, CSV, JSONL, and JSON.
- `navmesh/` (Rust): 3D multi-layer NavMesh builder (including underground tunnels), Bidirectional A* pathfinder tuned to the worst-case non-climbing playable dinosaur (`<=44.77°` slope, `88 cm` radius, `344 cm` height, `<=36 cm` step) with `Avoid Water`, `Normal`, and `Follow Water` routing, and open exporters (`.glb`, `.obj`/`.mtl`, `.geojson`, `.json`).
- `scripts/`: One-command native build and portable bundle scripts for Linux (`scripts/build-linux.sh`) and Windows (`scripts/build-windows.ps1`).

## Requirements

- **OS:** Linux (`x86_64` / `arm64`) or Windows 10/11 (`x64` / `arm64`)
- **GPU:** Discrete GPU with Vulkan 1.3 ray query support (NVIDIA RTX, AMD Radeon RX 6000/7000/9000, Intel Arc) for hardware RT rendering (`--no-rt` raster fallback available)
- **Rust toolchain** (2024 edition) for `isle-map-studio`, `isle-map-render`, and `isle-navmesh`
- **.NET 10 SDK** (optional; only needed to build/run `extractor/` for UE5 extraction or offline open-format export)
- Local installation of *The Isle* (Evrima), its AES key, and a `.usmap` mappings file (only needed for initial extraction; rendering, open-format conversions, NavMesh builds, and viewing run offline)

## Quick Start

### 1. Setup (Optional, for Game Extraction)

Clone CUE4Parse and configure your local game path, AES key, and `.usmap` filename:

```bash
git clone https://github.com/FabianFG/CUE4Parse.git vendor/CUE4Parse
cp MapAES/keys_and_mappings.example.json MapAES/keys_and_mappings.json
```

Edit `MapAES/keys_and_mappings.json` with your game directory (for example `/path/to/steamapps/common/The Isle` on Linux or `C:/Program Files (x86)/Steam/steamapps/common/The Isle` on Windows), AES hex key, and `.usmap` filename placed in `MapAES/`.

### 2. One-Command Native Build & Portable Bundle

Assemble a single self-contained portable folder containing `isle-map-studio`, `isle-map-render`, `isle-navmesh`, `MapAES/` template, and (when `.NET 10` and `vendor/CUE4Parse` are available) `extractor/`:

**Linux:**
```bash
./scripts/build-linux.sh
# Launches from dist/linux/
./dist/linux/isle-map-studio
```
Optional flags: `--skip-extractor`, `--self-contained` (bundles the .NET runtime with `extractor/`), `--out <dir>`.

**Windows (PowerShell):**
```powershell
.\scripts\build-windows.ps1
# Launches from dist\windows\
.\dist\windows\isle-map-studio.exe
```
Optional parameters: `-SkipExtractor`, `-SelfContained`, `-OutDir <dir>`, `-Arch x64|arm64`.

### 3. Launch The Isle Map Studio

You can also build and launch directly from the repository:

```bash
cargo build --release --manifest-path renderer/Cargo.toml
cargo build --release --manifest-path viewer/Cargo.toml
./viewer/target/release/isle-map-studio [optional-map-dir]
```

Optional CLI flags: `--cache-mb 2048`, `--decode-threads 6`, `--navmesh <path>`, `--tab map|render|extract|navmesh`.

Studio workspace tabs (press `Tab` or `H` to collapse the left Inspector for full-screen map browsing):
- **Map & Nav**: Auto-detects maps in `output/*`, browses `z0`-`z7` JXL/PNG pyramids, toggles NavMesh overlay (`N`), plans water-aware routes (`P` / `Shift+Click`, `Avoid` / `Normal` / `Follow`), landmarks, minimap, grid (`G`), ruler (`M` / right-click), fullscreen (`F`), reset (`R`), reload (`F5`), PNG snapshot (`Ctrl+S`).
- **RT Render**: Auto-detects `isle-map-render` and discrete RT GPUs (`--list-devices`), configures grid size, tile resolution (`1024`/`2048`/`4096`), sun/GI ray samples, lighting preset or custom sun/exposure/saturation, JXL/PNG output, grass density, and optional map sub-range picking. Watches tiles drop onto the GPU canvas live as they render, builds mip pyramids, or renders a quick 4K preview PNG.
- **Extract & Export**: Runs `IsleMapExtractor` commands with live progress log.
- **NavMesh Studio**: Builds 3D NavMeshes in-process via the linked `isle_navmesh` crate, exports open formats, and hot-reloads into the map overlay.

## Headless CLI Workflows

### Extract & Export Open Formats

```bash
# 1. Extract binary scene cache + UE asset catalogs from game paks
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract --out extracted/gateway
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-grass-field --out extracted/gateway

# 2. Convert extracted binaries to standard open formats (PNG, glTF 2.0 .glb / .obj, CSV/JSONL) - offline
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/gateway_open

# Or export a cropped 3D region (e.g. a tunnel) as a single textured scene.glb
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/tunnel_open \
  --bounds "100000,100000,140000,170000" --no-grass --scene-glb --embed-textures
```

Helpful flags: `--no-grass`, `--mesh-format obj`, `--instance-format jsonl`, `--only landscape,textures`, `--coords gltf-meters|ue-meters|ue-cm`, or `--open-out <dir>` on `extract`.
See [extractor/FORMAT.md](extractor/FORMAT.md) for the binary specification (`IMSH`, `ITEX`, `IGRF`, `ICLM`, landscape grids, instances) and zero-dependency reference readers in Python, JavaScript, and C/C++ under `extractor/readers/`.

### Render Orthographic Tiles with Native Vulkan RT

```bash
# List detected discrete GPUs and hardware RT capability (JSONL)
./renderer/target/release/isle-map-render --list-devices

# Fast 4096x4096 whole-island preview PNG
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/gateway_preview \
  --preview 4096 --preset reference

# High-zoom z7 tile range (e.g. NE Coast 2x2 at 75x75 grid, 2048px JXL)
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/gateway_z7 \
  --grid 75 --tile-size 2048 --pyramid --format jxl \
  --preset reference --tiles "66,7..67,8" --resume --events-jsonl

# Full 23.6 GP z0..z7 pyramid (75x75 @ 2048px, hardware RT, parallel JXL encoding)
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/gateway_z7 \
  --grid 75 --tile-size 2048 --pyramid --format jxl --resume
```

Helpful `isle-map-render` flags: `--preset reference|golden_hour|dramatic|overcast`, `--style realistic|topographic|unlit`, `--sun-elevation <deg>`, `--sun-azimuth <deg>`, `--exposure <val>`, `--saturation <val>`, `--sun-samples 8`, `--gi-samples 16`, `--grass-density 1.0`, `--no-grass`, `--no-rt`, `--device auto|<id>`, `--build-pyramid`, `--resume`.

### Build & Export 3D NavMesh

```bash
# Extract UE5 Pawn collision geometry
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract-collision --out extracted/gateway_collision

# Optional: convert collision geometry to .glb/.obj + CSV (add --bounds ... --baked for a merged region)
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-collision-open \
  --in extracted/gateway_collision --out exported/gateway_collision_open

# Build 3D multi-layer NavMesh
cargo build --release --manifest-path navmesh/Cargo.toml
./navmesh/target/release/isle-navmesh build \
  --scene extracted/gateway --collision extracted/gateway_collision --out output/gateway_navmesh

# Export NavMesh to standard open formats (glb, obj, geojson, or json; add --no-ocean to exclude ocean)
mkdir -p exported/gateway_navmesh
./navmesh/target/release/isle-navmesh export --navmesh output/gateway_navmesh/navmesh.bin \
  --format glb --out exported/gateway_navmesh/navmesh_full.glb
./navmesh/target/release/isle-navmesh export --navmesh output/gateway_navmesh/navmesh.bin \
  --format json --out exported/gateway_navmesh/navmesh_full.json

# Query a route as JSON from the CLI
./navmesh/target/release/isle-navmesh route --navmesh output/gateway_navmesh/navmesh.bin \
  --from "120800,164200" --to "114800,108000" --json
```

See [navmesh/FORMAT.md](navmesh/FORMAT.md) for the open binary specification (`INVM` v1) and zero-dependency reference readers in Python, JavaScript, and C/C++ under `navmesh/readers/`.

## Disclaimer & License

Source code only; no copyrighted game assets, AES keys, `.usmap` files, or rendered maps are included. Released into the public domain under [The Unlicense](LICENSE).
