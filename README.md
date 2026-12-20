# The Isle Map Studio

Create and explore top-down maps of Gateway in **The Isle: Evrima**. Zoom from the whole island down to individual buildings, measure a crossing, or plan a route around water.

[**Download for Windows x64**](https://github.com/NYPDK/the-isle-map-render/releases/latest/download/IsleMapStudio-x64.exe) · [**Download for Linux x86-64**](https://github.com/NYPDK/the-isle-map-render/releases/latest/download/IsleMapStudio-x86_64.AppImage) · [Release notes and checksums](https://github.com/NYPDK/the-isle-map-render/releases/latest)

![Studio’s Explore workspace zoomed in on the Dome, with the current view outlined on the island minimap](docs/screenshots/dome.webp)

## Open Studio

Save the app in a writable folder. On Windows 10 or 11, run the EXE. On Linux, run `chmod +x IsleMapStudio-x86_64.AppImage` first. Both downloads include the renderer, extractor, navigation tools and .NET runtime.

**Updating from an earlier version?** Replace the app and keep the `IsleMapStudio-data/` folder beside it. Your maps, scenes, settings and styles live there.

## Choose where to start

- **Have a map?** Drop a map folder, PNG or JPEG XL image onto Studio, or press `Ctrl+O`. Scroll to zoom, drag to pan and press `R` to fit the island.
- **Have an extracted scene?** Drop its folder or `manifest.json` onto Studio to open **Render**.
- **Starting from game files?** Choose **Create map from game files** and follow the steps below.

### Make your first map

1. [Set up your game files](docs/GUIDE.md#portable-apps) with your local game installation, AES key and matching `.usmap` file.
2. Choose your setup file and destination, then click **Extract all**. Studio prepares the scene, grass and collision data in one run.
3. Choose **Continue to Render** and **Render 4K image**. Studio opens the finished PNG in **Explore**.

![The Render workspace showing the South Delta and the settings for a 4K image](docs/screenshots/render.webp)

## Go further

| Goal | Where to start |
| --- | --- |
| Build a zoomable map | [Render map tiles](docs/GUIDE.md#render-an-image-or-map-tiles) for the whole island or a selected area. |
| Adjust the look | [Preview lighting and styles](docs/GUIDE.md#lighting-and-styles) and save a preset. |
| Export surface heights | [Save a 16-bit depth map](docs/GUIDE.md#export-a-depth-map) at up to 32K resolution. |
| Measure distances or plan routes | [Explore a map](docs/GUIDE.md#explore-a-map) with the ruler and navigation tools. |

Rendering requires a discrete GPU. Ray tracing is optional. The downloads exclude game files, keys, mappings and finished maps.

[Illustrated guide](docs/GUIDE.md) · [Build from source](docs/GUIDE.md#building-from-source) · [Command line](docs/GUIDE.md#command-line) · [License](LICENSE)
