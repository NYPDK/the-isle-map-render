# The Isle Map Studio guide

[Download Studio](https://github.com/NYPDK/the-isle-map-render/releases/latest) · [Quick start](../README.md) · [Working in Studio](#working-in-studio) · [Build from source](#building-from-source) · [Command line](#command-line)

## Portable apps

The release targets are **Linux x86-64** and **Windows 10/11 x64**. Both single-file apps contain Studio, the renderer, navigation tools, the extractor and its .NET 10 runtime. The Windows launcher unpacks its tools into a temporary folder for the session. It does not install anything or require administrator rights.

1. Save the AppImage or EXE in a writable folder. On Linux, enable execution with `chmod +x IsleMapStudio-x86_64.AppImage`. If FUSE is unavailable, use `./IsleMapStudio-x86_64.AppImage --appimage-extract-and-run`.
2. Open Studio. It creates `IsleMapStudio-data/` next to the app, with folders for setup, scenes, maps and exports. Move that folder with the app to carry your work. You can replace either executable without touching it.
3. For game extraction, copy the example in `IsleMapStudio-data/MapAES/` to `keys_and_mappings.json` and configure the game directory, AES key and local `.usmap` file. You can also choose an existing setup file in **Extract**. Game files, keys and maps stay outside the packages.
4. To check the bundled tools without starting the GUI or rendering, run either launcher with `--check-package` and check for exit code 0.

Studio uses the system graphics driver. Rendering requires a discrete GPU, with Vulkan ray queries for ray-traced lighting. Turn off ray tracing for raster rendering. Viewing existing maps and working with extracted scenes do not require an installed copy of the game.

## Working in Studio

[Explore](#explore-a-map) · [Extract](#extract-a-scene) · [Render](#render-an-image-or-map-tiles) · [Lighting and styles](#lighting-and-styles) · [Depth maps](#export-a-depth-map)

If Studio finds a saved map, it opens in **Explore**. Otherwise, choose **Create map from game files** to get started. With a scene already available, choose **Render scene**. You can also drop a scene folder or its `manifest.json` onto Studio to open Render without starting a job.

![Start screen with options to create, open or render a map](screenshots/start.webp)

### Explore a map

Drop a saved map folder, map manifest, PNG or JPEG XL image onto Studio, or choose **Open map** (`Ctrl+O`). Use **Pan** to drag the map and scroll to zoom. Jump to a landmark to see it up close. When part of the island is offscreen, the minimap shows your current view in yellow if there is room. Press `R` to fit the whole island. The fitted view adjusts to window and panel size changes.

![Explore showing Gateway, map tools and landmarks](screenshots/explore.webp)

<details>
<summary>Measure a distance across the reservoir</summary>

Jump to **Dam**, choose **Measure** (`M`) and click two points. The line below measures 436.5 meters across the water. Choose **Pan** or press `M` again to clear it.

![A yellow line between two shores near the dam reads 436.5 m](screenshots/measure.webp)

</details>

<details>
<summary>Build a navigation mesh and plan a route</summary>

After **Extract all**, choose **Use in Navigation**. Check the scene and collision folders, then choose **Build navigation mesh**. Studio loads the mesh when it finishes. Use **Export** to save a mesh in another format.

![Navigation showing the scene, collision and output folders for a Gateway mesh](screenshots/navigation.webp)

Back in **Explore**, press `N` to show walkable areas. Choose **Route** (`P`) and click the start and end points. You can also hold `Shift` and click to place a point.

</details>

Click a workspace again or press `Tab` to collapse the side panel. Use **View** for grid (`G`), fullscreen (`F`), snapshots (`Ctrl+S`) and reload (`F5`). Press `H` to hide and restore the interface.

### Extract a scene

1. In **Extract**, choose your local `keys_and_mappings.json` under **Game setup**. The [setup instructions](#portable-apps) explain how to prepare this file.
2. Check **Save to** and the collision folder shown below it. The default scene goes in `extracted/gateway/` and includes `grass_field.bin`. Collision goes in `extracted/gateway_collision/`. Choosing a custom scene folder such as `island/` also sets the sibling folder `island_collision/`. Choose a new name to keep previous data.
3. Click **Extract all** once. Studio runs **Scene**, **Grass** and **Collision** in order. **Stop extraction** cancels the remaining stages. Stopping or failing can leave partial files. Check **Show log** for details.
4. Choose **Continue to Render** or **Use in Navigation**. Both workspaces pick up the completed folders automatically when idle.

![Extract all with one game setup file and the paired output folders](screenshots/extract.webp)

For an optional conversion to GLB or OBJ, choose **Export** in the Extract panel and select **Scene** or **Collision**. These conversions work offline with existing data.

When running a bundle inside the project’s `dist` folder, Studio can use the project’s setup and scene if those inputs are missing from the bundle.

### Find files and folders

Click a file or folder field to open the picker. Hover over a field to see its full path. It filters files for the task, accepts pasted paths and lets you create output folders. You can select a scene or map by its manifest. The navigation export picker adds the selected extension and checks before accepting an existing filename.

Use **Scan folder** to search the current folder and its subfolders. Single-click a folder or paste its path to **Scan selected folder** instead. Results are specific to the field, including extracted scenes, collision data, map outputs, navigation meshes, game setup files and tools. Destination pickers look for previous outputs of the same kind. Matches with the same name stay separate. Review the folder and modification time, hover for the full path, then choose one result and click **Use selection**. You can filter by any part of the relative path. **Stop** keeps partial results and **Back to folders** restores your previous selection. Scans skip linked subfolders and stop at 500 matches.

### Render an image or map tiles

In **Render**, choose **4K image** for a single color PNG or **Map tiles** for a zoomable map. Tiles default to **Large** (38 × 38 tiles). Choose **Ultra** (75 × 75) for maximum detail.

![Render with a 4K image selected and the scene and save folders visible](screenshots/render.webp)

To render a smaller region, choose **Select area** and drag across the map. The blue box snaps to tile boundaries and shows the count as you drag. Here, the box covers 25 tiles around the Dome.

![Map tiles set to Large with a blue rectangle labeled 25 tiles selected over the Dome](screenshots/select-tiles.webp)

Release the mouse to confirm the area. Check the tile count above **Render map tiles**, or choose **Use whole map** to clear the selection. **Advanced settings** contains the device, sampling, grass and tile options for the selected output.

### Lighting and styles

Choose **Render** and an extracted scene. Turn on **Live preview** for a 512 × 512 crop around the center of the map. Pan to change the area. Preview starts with raster lighting. Choose **Ray trace this preview** to check long shadows and reflections on a compatible GPU. The preview switch leaves the final render quality unchanged.

Choose **Lighting** to start with Daylight, Golden hour, Dramatic, Overcast, Blue hour, Moonlight or Storm clouds. **Edit lighting** adjusts the current preset. The Dockyard below is in Daylight. Try Moonlight with a low light angle and a little mist for a night harbor. Reset returns to the selected preset.

![Daylight controls for light direction, intensity, softness, clouds and mist beside the Dockyard](screenshots/lighting.webp)

Choose **Style** for Realistic, Topographic, Flat color, Silver noir, Cyanotype, Parchment or Travel poster. **Edit style & save** lets you adjust warmth, contrast, shadows, midtones, highlights and poster levels. Palette mix controls how much of the original color remains.

Enter a name and choose **Save**. Your colors and lighting appear together at the top of **Style**. Use a new name to save a variation.

<details>
<summary>See the color controls and style name field</summary>

![Style editor with three color swatches and a style name field beside the South Delta](screenshots/style-editor.webp)

</details>

Saved styles live in `IsleMapStudio-data/styles/` next to the portable app or `styles/` in a source checkout. Copy the `style-*.json` files between machines and reopen Studio. Styles leave your scene, output folder choice and quality settings alone.

The preview shows loading stages and elapsed time. **Restart** appears after 10 seconds. If the renderer sends no update for 90 seconds, Studio offers a retry. Adjustments reuse the worker and only the newest pending change is rendered. Closing the preview, leaving Render or starting an export releases it. Depth maps use geometry alone.

### Render progress

Extraction progress shows **Scene**, **Grass** and **Collision**. Other jobs show preparation, processing and finishing. Counts and percentages describe the named stage. Studio estimates the time for remaining tiles after enough examples have finished saving. It groups tiles by scene density, ignores reused tiles and accounts for overlapping work. You may see only elapsed time while it samples the first forest or coastline. Saving, building zoom levels and creating the overview stay visible afterward. Stages with no known total show activity and elapsed time. Extraction and navigation progress indicators stay above the sidebar while you scroll.

### Rendering while using the desktop

**Follow tile** keeps a 2×2 group in view while the yellow outline tracks the tile being rendered. The camera pans when rendering moves to the next group. Tiles that finish saving later appear in place without moving the camera.

Studio starts the renderer at lower priority on Linux and Windows. It paces ray tracing in short batches. For 2048 px ray-traced tiles, CPU preparation, GPU work, readback and up to two encoders can overlap. The renderer drains the previous readback before replacing shadow geometry. Fresh runs keep zoom levels already built during rendering.

**Quality** controls ray samples for both images and tiles. **Fine** keeps the original 8 shadow and 16 indirect light samples per pixel. **Balanced** uses 6 and 12. **Fast** uses 4 and 8. Lower settings can show more noise in foliage and soft shadows. The output resolution stays the same.

Studio uses separate default tile folders for changes in style, lighting, grass and quality. When the default destination has an older render, the new folder ends in `_v4`. **Reuse existing tiles** requires matching settings. For a custom destination, choose an empty folder to keep the old map. A full render with tile reuse off replaces the existing tiles.

### Export a depth map

1. Open **Render** and choose **Depth map**.
2. Choose **2K**, **4K** (default), **8K**, **16K** or **32K**. Studio shows the exact pixel dimensions. Check **Scene** and **Save to**.
3. Select **Export depth map**. Studio opens the finished image. It saves a separate file such as `depth_4096.png` and replaces a previous depth export of the same size in that folder.

The Dome's bright roof and the individual treetops around it show how depth works. Higher surfaces appear brighter. The dark winding line to the left is the river.

![Studio displaying the Dome, forest canopy and river in a grayscale Gateway depth map with 8K selected](screenshots/depth-map.webp)

Each pixel records the first surface seen from directly above. Treetops, roofs, glass and water surfaces can hide the terrain. Cutouts in foliage let the surface below show through. The depth pass uses scene geometry and opacity masks without lighting or shadows. It requires a discrete GPU and does not use hardware ray tracing.

The PNG stores 16-bit grayscale samples. A single linear scale spans the image, with 0 for missing data, 1 for the lowest surface and 65535 for the highest. A completely flat surface is white. Studio displays an 8-bit copy and preserves the original file.

For **16K** (16384 × 16384) and **32K** (32768 × 32768), Studio displays a 4K preview. Use the exported PNG for full resolution. The renderer temporarily stores strips in the output folder while calculating the height range. Allow **2 GiB** of free space for 16K or **7 GiB** for 32K, including the new PNG.

For other tools, the PNG `SurfaceDepth` text chunk holds JSON with `bounds_cm` (min X, min Y, max X, max Y), `min_z_cm`, `max_z_cm` and `no_data`. For nonzero samples, recover world height using `z_cm = min_z_cm + (sample - 1) * (max_z_cm - min_z_cm) / 65534`.

## Building from source

| Location | Contents |
| --- | --- |
| `viewer/src/app/` | Desktop window, input, frame loop and background jobs |
| `viewer/src/studio_ui/` | Start screen, workspace panels, shared controls and UI tests |
| `viewer/src/canvas/` | Camera, GPU map drawing, overlays and viewer shader |
| `viewer/src/tools_runner/` | Extraction queue, offline exports and navigation jobs |
| `viewer/assets/` | Embedded SVG artwork |
| `renderer/src/` | Renderer and its `shaders/` directory |
| `shared/` | Lighting and styles shared by Studio and the renderer |
| `navmesh/` | Navigation library, command line tools and readers |
| `extractor/` | .NET project, application code in `src/`, inspection tools in `diagnostics/` and reference readers in `readers/` |
| `scripts/` | Builds and portable packaging |
| `docs/` | Guide and screenshots |

### 1. Set up the checkout

Install Rust with 2024 edition support and the .NET 10 SDK. To build the extractor, use the [CUE4Parse](https://github.com/FabianFG/CUE4Parse) checkout under `vendor/`. If missing, run

```bash
git clone https://github.com/FabianFG/CUE4Parse.git vendor/CUE4Parse
```

For extraction from a source checkout, use `MapAES/keys_and_mappings.example.json` as the template for your local `MapAES/keys_and_mappings.json`.

### 2. Build both release targets

Use a Linux x86-64 host with MinGW-w64, ImageMagick 7, ICU, appimagetool and NSIS with the amd64 Unicode stubs and System plugin. The release script requires both targets and always includes the self-contained extractor.

```bash
rustup target add x86_64-pc-windows-gnu
./scripts/build-portable.sh
(cd dist/portable && sha256sum -c SHA256SUMS)
```

The script builds the two targets in sequence, checks the Linux helpers and writes only `IsleMapStudio-x86_64.AppImage`, `IsleMapStudio-x64.exe` and `SHA256SUMS` into `dist/portable/`. Set `APPIMAGETOOL`, `APPIMAGE_RUNTIME`, `MAKENSIS` or `NSISDIR` for tools outside the default paths. For broader Linux compatibility, build on the oldest supported distribution or set `LINUX_LIBC_DIR` to a matching directory containing the linker names `libc.so` and `libm.so`. Set `ICU_DIR` and `ICU_LICENSE` to bundle ICU from that baseline.

The older `scripts/build-linux.sh` and `scripts/build-windows.ps1` produce unpacked development folders and replace their destination. Use a fresh destination for those scripts if you have existing maps or settings.

### 3. Launch The Isle Map Studio

To build and launch directly from the repository, run these commands from the project root.

```bash
cargo build --release --manifest-path renderer/Cargo.toml
cargo build --release --manifest-path viewer/Cargo.toml
./viewer/target/release/isle-map-studio
```

Studio accepts `--cache-mb 2048`, `--decode-threads 2`, `--navmesh <path>` and `--tab map|render|extract|navmesh`.

## Command line

Run these examples from the project root after [building from source](#building-from-source).

### Extract scenes and export assets

The command line keeps the individual passes available. Studio’s **Extract all** runs the following three commands in sequence.

```bash
# 1. Extract binary scene cache + UE asset catalogs from game paks
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract --out extracted/gateway
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-grass-field --out extracted/gateway
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- extract-collision --out extracted/gateway_collision

# 2. Convert extracted binaries to standard open formats (PNG, glTF 2.0 .glb / .obj, CSV/JSONL) - offline
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/gateway_open

# Or export a cropped 3D region (e.g. a tunnel) as a single textured scene.glb
dotnet run -c Release --project extractor/IsleMapExtractor.csproj -- export-open \
  --in extracted/gateway --out exported/tunnel_open \
  --bounds "100000,100000,140000,170000" --no-grass --scene-glb --embed-textures
```

Other extraction options include `--no-grass`, `--mesh-format obj`, `--instance-format jsonl`, `--only landscape,textures`, `--coords gltf-meters|ue-meters|ue-cm`, or `--open-out <dir>` on `extract`.
See [extractor/FORMAT.md](../extractor/FORMAT.md) for the binary specification (`IMSH`, `ITEX`, `IGRF`, `ICLM`, landscape grids, instances) and zero-dependency reference readers in Python, JavaScript, and C/C++ under `extractor/readers/`.

### Render images and map tiles

```bash
# List detected discrete GPUs and hardware RT capability (JSONL)
./renderer/target/release/isle-map-render --list-devices

# Fast 4096x4096 whole-island preview PNG
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/gateway_preview \
  --preview 4096 --preset reference

# Whole-map surface depth PNG. Choose 2048, 4096, 8192, 16384 or 32768 pixels.
# Use --bounds land for a tighter crop.
./renderer/target/release/isle-map-render \
  --scene extracted/gateway --out output/gateway_z7 \
  --depth-map 16384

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

Other rendering options include `--preset reference|golden_hour|dramatic|overcast|blue_hour|moonlight|storm`, `--style realistic|topographic|unlit|noir|cyanotype|parchment|poster`, `--look <saved-style-JSON>`, `--sun-elevation <deg>`, `--sun-azimuth <deg>`, `--exposure <val>`, `--saturation <val>`, `--sun-samples 8`, `--gi-samples 16`, `--grass-density 1.0`, `--no-grass`, `--no-rt`, `--device auto|<id>`, `--build-pyramid`, `--resume`.

### Build and export a navigation mesh

```bash
# Only if collision was not already extracted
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

See [navmesh/FORMAT.md](../navmesh/FORMAT.md) for the open binary specification (`INVM` v1) and zero-dependency reference readers in Python, JavaScript, and C/C++ under `navmesh/readers/`.
