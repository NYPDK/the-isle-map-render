# The Isle Map Render

A pure-C# and pure-Rust pipeline for turning **The Isle (Evrima — Gateway, UE 5.6)** game files into a seamless, hardware ray-traced **`153,600 × 153,600` px (`23.6` gigapixel, `7.94 cm/px`)** orthographic satellite map pyramid (`z0`–`z7`) and exploring it in a native Vulkan desktop viewer.

## How It Works

1. **Extractor (`extractor/` — C# / .NET 10):** Reads Unreal Engine 5.6 `.pak`/`.utoc`/`.ucas` archives directly via [CUE4Parse](https://github.com/FabianFG/CUE4Parse) (no native Windows DLLs required). Exports the stitched `8129 × 8129` landscape heightmap/weightmaps, all World Partition gameplay cells (skipping HLOD proxies), meshes, road/river splines, PBR materials, textures, and lossless `ULandscapeGrassType` density maps (`grass_field.bin`).
2. **Renderer (`renderer/` — Rust / Vulkan):** Renders the map top-down with a zero-distortion orthographic camera across a `75 × 75` grid of `2048 × 2048` tiles (`z7`) and automatically generates upper zoom levels (`z6`–`z0`) plus `overview.png`. Uses `4×` MSAA G-buffers, hardware Vulkan ray tracing (`VK_KHR_ray_query`) for 8-ray soft area-sun shadows and 16-ray 1-bounce colored diffuse GI, a 4-pass seamless À-Trous denoiser (`32 px` guard band), UE5 ACES Filmic tonemapping, bathymetric tropical water, terrain-conformed road splines, and pure-Rust JPEG XL compression (`~4 GB` total on disk).
3. **Viewer (`viewer/` — Rust / Vulkan):** Native desktop slippy-tile viewer (`winit` + `wgpu` + `egui`) that streams JPEG XL tiles asynchronously into a bounded VRAM cache with smooth kinetic panning/zooming, landmark fly-to presets, an interactive minimap, coordinate grid, and distance/bearing ruler.

## Prerequisites

- **A legal local installation of The Isle (Evrima)** plus its AES key and `.usmap` mappings file
- **.NET 10 SDK** (for `extractor/`)
- **Rust toolchain** (2024 edition, for `renderer/` and `viewer/`)
- **Vulkan 1.3 GPU** (hardware ray tracing requires `VK_KHR_ray_query` + `VK_KHR_ray_tracing_position_fetch`; pass `--no-rt` to fall back to raster shadow maps)

## Setup

### 1. Clone CUE4Parse
The C# extractor references an upstream checkout of CUE4Parse under `vendor/CUE4Parse`:

```bash
git clone https://github.com/FabianFG/CUE4Parse.git vendor/CUE4Parse
```

*(Tested against commit `9537d2c0c9a13159462294771b7965a5dbce3f56`.)*

### 2. Configure Game Path, AES Key & Mappings
Copy the example config and fill in your local game install directory, AES key, and `.usmap` filename (placed in `MapAES/`):

```bash
cp MapAES/keys_and_mappings.example.json MapAES/keys_and_mappings.json
```

`MapAES/` (except the example template) is gitignored so keys and game mappings are never committed.

## Usage

### Stage 1 — Extract Scene
```bash
# List available maps
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- list-maps

# Extract Gateway into extracted/gateway/
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract --out extracted/gateway
```

### Stage 2 — Render Tile Pyramid
```bash
cargo build --release --manifest-path renderer/Cargo.toml

# Quick 4K whole-island preview
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/preview --preview 4096

# Full 7.94 cm/px pyramid (75x75 @ 2048px, z0..z7, JPEG XL)
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/gateway_z7 \
  --grid 75 --tile-size 2048 --format jxl --pyramid \
  --sun-samples 8 --gi-samples 16 --encode-threads 10
```

Useful flags: `--resume` (skip already-rendered tiles), `--build-pyramid` (rebuild `z6`–`z0` + `overview.png` from existing leaf tiles), `--tiles "x0,y0..x1,y1"` (render a subset), `--no-rt` (raster fallback without hardware ray tracing).

### Stage 3 — Explore in the Viewer
```bash
cargo build --release --manifest-path viewer/Cargo.toml
./viewer/target/release/isle-map-viewer output/gateway_z7
```

| Input | Action |
| :--- | :--- |
| **Left-drag / `WASD` / Arrows** | Pan map |
| **Scroll / `+` `-` / Double-click** | Zoom toward cursor |
| **Right-click / `M`** | Distance & compass bearing ruler |
| **`G`** | Toggle world-meter coordinate grid |
| **`H` / `Tab`** | Toggle HUD |
| **`F` / `F11`** | Fullscreen |
| **`R` / `Home`** | Reset view to full island |
| **`F5`** | Reload tiles from disk |
| **`Ctrl+S`** | Save lossless PNG snapshot |
| **`Esc`** | Clear ruler / exit |

## Project Layout

```text
extractor/   C# UE 5.6 pak/World Partition/landscape/material extractor
renderer/    Rust Vulkan hardware ray-traced tile & pyramid renderer
viewer/      Rust Vulkan slippy-tile desktop map viewer
MapAES/      Local config template (real keys/mappings are gitignored)
```

## Disclaimer

This repository contains source code only. No copyrighted game assets, textures, maps, AES keys, `.usmap` files, or rendered outputs from *The Isle* are included. You must supply your own legitimately owned copy of the game.
