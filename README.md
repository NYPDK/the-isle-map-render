# The Isle Map Render

Extracts **The Isle (Evrima: Gateway)** directly from Unreal Engine 5.6 game files, renders a top-down, hardware ray-traced **23.6-gigapixel** (`153,600 × 153,600`, `7.94 cm/px`) JPEG XL tile pyramid (`z0`-`z7`), and opens it in a native Vulkan desktop viewer.

## Components

- `extractor/` (C# / .NET 10): Reads `.pak`/`.utoc`/`.ucas` archives via [CUE4Parse](https://github.com/FabianFG/CUE4Parse) and exports terrain, meshes, splines, materials, textures, grass density maps, and Pawn collision geometry.
- `renderer/` (Rust / Vulkan): Orthographic tile renderer with hardware ray-traced soft shadows and 1-bounce GI (`--no-rt` for raster fallback), ACES Filmic tonemapping, and pure-Rust JPEG XL encoding (`~4 GB` total).
- `navmesh/` (Rust): 3D multi-layer NavMesh builder and Bidirectional A* pathfinder tuned to the worst-case non-climbing playable dinosaur (`<=44.77°` slope, `88 cm` radius, `344 cm` height, `<=36 cm` step) with `Avoid Water`, `Normal`, and `Follow Water` routing.
- `viewer/` (Rust / Vulkan): Native slippy-tile desktop viewer with async JXL streaming, NavMesh overlay, point-to-point water-aware routing, coordinate grid, minimap, landmark presets, and distance ruler.

## Requirements

- Local installation of *The Isle* (Evrima), its AES key, and a `.usmap` mappings file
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

### 2. Extract
```bash
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract --out extracted/gateway
```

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

### 4. Build NavMesh (Optional)
```bash
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract-collision --out extracted/gateway_collision
cargo run --release --manifest-path navmesh/Cargo.toml -- build \
  --scene extracted/gateway --collision extracted/gateway_collision --out output/gateway_navmesh
```

### 5. View
```bash
cargo build --release --manifest-path viewer/Cargo.toml
./viewer/target/release/isle-map-viewer output/gateway_z7
```
Controls: drag/`WASD` pan, scroll/`+`/`-` zoom, `N` NavMesh overlay, `P` / `Shift+Click` point-to-point route (`Avoid` / `Normal` / `Follow` water), right-click/`M` ruler, `G` grid, `H` HUD, `F` fullscreen, `R` reset, `F5` reload, `Ctrl+S` PNG snapshot.

## Disclaimer & License

Source code only; no copyrighted game assets, AES keys, `.usmap` files, or rendered maps are included. Released into the public domain under [The Unlicense](LICENSE).
