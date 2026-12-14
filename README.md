# The Isle Map Studio

Create and explore top-down maps of Gateway in **The Isle: Evrima**. Render a 4K image, build a zoomable map, or export a 16-bit depth map that includes treetops, buildings, and water.

## Download

[**Windows x64 · EXE**](https://github.com/NYPDK/the-isle-map-render/releases/latest/download/IsleMapStudio-x64.exe) · [**Linux x86-64 · AppImage**](https://github.com/NYPDK/the-isle-map-render/releases/latest/download/IsleMapStudio-x86_64.AppImage) · [Release notes and checksums](https://github.com/NYPDK/the-isle-map-render/releases/latest)

Save the app in a writable folder and run it. On Linux, make it executable first with `chmod +x IsleMapStudio-x86_64.AppImage`. Both downloads include the required tools and .NET runtime.

Studio keeps your work in `IsleMapStudio-data/` beside the app. To update, replace the executable and keep that folder.

## Make your first map

Already have a map? Choose **Open map** and select its folder or image.

1. **Extract** a scene from your local game installation. Under **Game setup**, choose your `keys_and_mappings.json`. The [setup guide](GUIDE.md#portable-apps) explains how to create one.
2. **Render** a **4K image** for a quick first look. Turn on **Live preview** to try lighting and colors before rendering. Save a favorite combination under **Edit style & save**.
3. For a zoomable map, switch to **Map tiles**. The default **Large** size uses 38 × 38 tiles. Choose **Ultra** for more detail or **Select area** to render just one region.
4. **Explore** the result, measure distances, and plan routes with a navigation mesh.

Rendering requires a discrete GPU. Ray tracing is optional. Game files, keys, mappings, and finished maps are not included.

[Studio guide](GUIDE.md) · [Build from source](GUIDE.md#building-from-source) · [Command line](GUIDE.md#command-line) · [License](LICENSE)
