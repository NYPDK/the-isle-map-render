# The Isle Map Render & Studio

Extracts **The Isle (Evrima: Gateway)** directly from Unreal Engine 5.6 game files, renders top-down, full ray-traced Blender Cycles orthographic map pyramids (up to **23.6 gigapixels**, `153,600 x 153,600`, `7.94 cm/px`, PNG or JPEG XL `z0`-`z7`), builds a 3D multi-layer NavMesh, and brings the entire workflow into **The Isle Map Studio**, a native cross-platform (Linux & Windows) GPU desktop application.

## Components

- `viewer/` (Rust / `wgpu` + `egui` + `winit`): **The Isle Map Studio** (`isle-map-studio`, with `isle-map-viewer` CLI alias). Unified cross-platform desktop application featuring:
  - GPU-accelerated slippy-tile pyramid viewer (`z0`-`z7`, PNG & JXL), NavMesh overlay, water-aware route planner, coordinate grid, landmarks, minimap, and distance ruler.
  - **Live Tile Rendering Spectacle**: drives `blender_renderer/render_tiles.py` in real time, animates the active tile and macro-block on the map canvas, drops completed tiles in live at full resolution, and includes Follow Tile camera, telemetry pill, and live console.
  - Native pure-Rust JPEG XL encoder (`jxl-encoder`) and parallel linear-space mip pyramid + `overview.png` builder.
  - Integrated **Extract & Export** runner and in-process **NavMesh Studio** with instant map overlay reload.
- `blender_renderer/` (Python / Blender 5.x Cycles): Strictly orthographic top-down (`-Z`) ray-traced tile renderer (`render_tiles.py`) and `.blend` project builder (`build_project.py`). Features automatic discrete-GPU selection (`OPTIX > CUDA > HIP > ONEAPI > METAL > CPU`, disabling integrated GPUs without modifying saved Blender user preferences), macro-block persistent-data streaming (`+240 m` shadow/GI padding for seamless tile borders and `< 8 GB` peak RAM), deep-ocean adaptive fast path, Geometry Nodes instancing, procedural grass scatter, Beer-Lambert coastal/river/swamp water, backlit foliage translucency, and calibrated AgX lighting presets (`reference`, `golden_hour`, `dramatic`, `overcast`).
- `extractor/` (C# / .NET 10): Cross-platform (Linux, Windows, macOS) UE5 `.pak`/`.utoc`/`.ucas` extractor powered by [CUE4Parse](https://github.com/FabianFG/CUE4Parse). Exports terrain, meshes, splines, materials, textures, grass density fields, and Pawn collision geometry, plus offline open-format conversion (`export-open`, `export-collision-open`) to standard PNG, glTF 2.0 `.glb`, Wavefront `.obj`/`.mtl`, CSV, JSONL, and JSON.
- `navmesh/` (Rust): 3D multi-layer NavMesh builder (including underground tunnels), Bidirectional A* pathfinder tuned to the worst-case non-climbing playable dinosaur (`<=44.77°` slope, `88 cm` radius, `344 cm` height, `<=36 cm` step) with `Avoid Water`, `Normal`, and `Follow Water` routing, and open exporters (`.glb`, `.obj`/`.mtl`, `.geojson`, `.json`).
- `scripts/`: One-command native build and portable bundle scripts for Linux (`scripts/build-linux.sh`) and Windows (`scripts/build-windows.ps1`).

## Requirements

- **OS:** Linux (`x86_64` / `arm64`) or Windows 10/11 (`x64` / `arm64`)
- **Rust toolchain** (2024 edition) for `isle-map-studio` and `isle-navmesh`
- **Blender 5.x** with a discrete GPU (NVIDIA OptiX/CUDA, AMD HIP, Intel oneAPI, Apple Metal, or CPU fallback) for Cycles orthographic rendering
- **.NET 10 SDK** (optional; only needed to build/run `extractor/` for UE5 extraction or offline open-format export)
- Local installation of *The Isle* (Evrima), its AES key, and a `.usmap` mappings file (only needed for initial extraction; Cycles rendering, open-format conversions, NavMesh builds, and viewing run offline)

## Quick Start

### 1. Setup (Optional, for Game Extraction)

Clone CUE4Parse and configure your local game path, AES key, and `.usmap` filename:

```bash
git clone https://github.com/FabianFG/CUE4Parse.git vendor/CUE4Parse
cp MapAES/keys_and_mappings.example.json MapAES/keys_and_mappings.json
```

Edit `MapAES/keys_and_mappings.json` with your game directory (for example `/path/to/steamapps/common/The Isle` on Linux or `C:/Program Files (x86)/Steam/steamapps/common/The Isle` on Windows), AES hex key, and `.usmap` filename placed in `MapAES/`.

### 2. One-Command Native Build & Portable Bundle

Assemble a single self-contained portable folder containing `isle-map-studio`, `isle-navmesh`, `blender_renderer/` scripts, `MapAES/` template, and (when `.NET 10` and `vendor/CUE4Parse` are available) `extractor/`:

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
cargo build --release --manifest-path viewer/Cargo.toml
./viewer/target/release/isle-map-studio [optional-map-dir]
```

Optional CLI flags: `--cache-mb 2048`, `--decode-threads 6`, `--navmesh <path>`, `--tab map|cycles|extract|navmesh`.

Studio workspace tabs (press `Tab` or `H` to collapse the left Inspector for full-screen map browsing):
- **Map & Nav**: Auto-detects maps in `output/*`, browses `z0`-`z7` PNG/JXL pyramids, toggles NavMesh overlay (`N`), plans water-aware routes (`P` / `Shift+Click`, `Avoid` / `Normal` / `Follow`), landmarks, minimap, grid (`G`), ruler (`M` / right-click), fullscreen (`F`), reset (`R`), reload (`F5`), PNG snapshot (`Ctrl+S`).
- **Cycles Render**: Auto-detects Blender and probes discrete GPUs (`--list-devices`), configures grid size, tile resolution, sample count, lighting preset or custom sun/exposure, PNG or native Rust JXL output, and optional map sub-range selection. Watches tiles render live onto the GPU canvas, builds the `z0..z{max}` mip pyramid + `overview.png` natively in Rust, or generates and opens `gateway_ortho.blend` in Blender GUI.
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

### Render Orthographic Tiles with Blender Cycles

`blender_renderer/` automatically configures your discrete GPU in session preferences and disables integrated GPUs without modifying saved Blender preferences. Do **not** pass `--cycles-device` on the Blender command line.

```bash
# List detected Cycles GPU devices (JSONL)
blender -b --factory-startup --python-exit-code 1 \
  --python blender_renderer/render_tiles.py -- --list-devices

# Fast 2x2 full-island orthographic overview
blender -b --factory-startup --python-exit-code 1 \
  --python blender_renderer/render_tiles.py -- \
  --scene extracted/gateway --out output/gateway_preview \
  --grid 2 --tile-size 1024 --samples 48 --preset reference

# High-zoom z7 tile range (e.g. Dome 2x2 at 75x75 grid)
blender -b --factory-startup --python-exit-code 1 \
  --python blender_renderer/render_tiles.py -- \
  --scene extracted/gateway --out output/gateway_cycles \
  --grid 75 --tile-size 2048 --samples 64 --preset reference \
  --tiles "34,43..35,44" --resume --events-jsonl

# Generate a ready-to-open Blender .blend project (generated on demand, gitignored)
blender -b --factory-startup --python-exit-code 1 \
  --python blender_renderer/build_project.py -- \
  --scene extracted/gateway --out blender_renderer/gateway_ortho.blend \
  --region dome --preset reference
```

Helpful `render_tiles.py` flags: `--preset reference|golden_hour|dramatic|overcast`, `--sun-elevation <deg>`, `--sun-azimuth <deg>`, `--exposure <ev>`, `--block-size 4`, `--shadow-pad 240`, `--ocean-samples 16`, `--grass` / `--no-grass`, `--device auto|cpu|<id>`, `--save-blend <path>`, `--resume`.
Named regions for `build_project.py`: `full`, `dome`, `volcano`, `waterfalls`, `delta`, `dockyard`, `highlands`, `dam` (or custom `--bounds "x0,y0,x1,y1"` in UE cm).
To build `z0..z{max-1}` mip levels, `overview.png`, or transcode to JPEG XL, open the output folder in **The Isle Map Studio** and click **Build Pyramid & Overview**.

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

Source code only; no copyrighted game assets, AES keys, `.usmap` files, generated `.blend` scenes, or rendered maps are included. Released into the public domain under [The Unlicense](LICENSE).
