using System.Text.Json;
using CUE4Parse.Encryption.Aes;
using CUE4Parse.FileProvider;
using CUE4Parse.MappingsProvider.Usmap;
using CUE4Parse.UE4.Objects.Core.Misc;
using CUE4Parse.UE4.Versions;
using Serilog;

namespace IsleMapExtractor;

internal static class Program
{
    private const string DefaultConfigPath = "MapAES/keys_and_mappings.json";
    private const string DefaultMapPath = "TheIsle/Content/TheIsle/Maps/Game/Gateway/Gateway.umap";
    private const string DefaultOutDir = "extracted/gateway";

    private static readonly bool ReportProgress =
        Environment.GetEnvironmentVariable("ISLE_STUDIO_PROGRESS") == "1";

    internal static void Progress(string name, int completed = 0, int total = 0, int step = 2)
    {
        if (!ReportProgress || (total > 0 && completed != total &&
            completed % Math.Max(1, total / 200) != 0)) return;
        Console.WriteLine("@@ISLE_PROGRESS@@ " + JsonSerializer.Serialize(new { name, completed, total, step }));
    }

    public static int Main(string[] args)
    {
        Log.Logger = new LoggerConfiguration()
            .MinimumLevel.Error()
            .WriteTo.Console()
            .CreateLogger();

        var mode = args.Length > 0 ? args[0].ToLowerInvariant() : "help";
        if (mode is "help" or "-h" or "--help")
        {
            PrintHelp();
            return 0;
        }

        // Offline open-format conversion commands (no UE5 game paks, AES key, or .usmap needed)
        if (mode == "export-open")
        {
            return OpenFormatExporter.ExportSceneOpen(ParseOpenExportOptions(args));
        }
        if (mode == "export-collision-open")
        {
            return OpenFormatExporter.ExportCollisionOpen(ParseCollisionOpenOptions(args));
        }

        var configPath = GetArg(args, "--config") ?? DefaultConfigPath;
        var mapPath = GetArg(args, "--map") ?? DefaultMapPath;
        var outDir = GetArg(args, "--out") ?? DefaultOutDir;
        var openOutDir = GetArg(args, "--open-out");
        var maxTexSize = int.TryParse(GetArg(args, "--max-tex-size"), out var mts) ? mts : 1024;
        var landscapeTexSize = int.TryParse(GetArg(args, "--landscape-tex-size"), out var lts) ? lts : 2048;
        var maxCells = int.TryParse(GetArg(args, "--max-cells"), out var mc) ? mc : -1;
        var includeGrass = !HasFlag(args, "--no-grass");

        ExtractorConfig cfg;
        try
        {
            cfg = LoadConfig(configPath);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException
            or ArgumentException or JsonException or KeyNotFoundException or InvalidOperationException)
        {
            // Avoid dumping the setup file, paths or a runtime stack trace into Studio.
            var reason = error switch
            {
                FileNotFoundException f when f.FileName == Path.GetFullPath(NormalizeUserPath(configPath))
                    => "Setup file missing. Choose your keys_and_mappings.json in Game setup.",
                FileNotFoundException => "Mappings file missing. Check the .usmap location in Game setup.",
                DirectoryNotFoundException => "Game files missing. Check the game directory in Game setup.",
                IOException or UnauthorizedAccessException => "Cannot read Game setup. Check file access.",
                _ => "Invalid Game setup. Check gameDir, aesKey.hex and usmap.file."
            };
            Console.Error.WriteLine(reason);
            return 2;
        }
        Progress("Opening game files", step: 1);
        using var provider = CreateProvider(cfg);
        Progress("Loading map", step: 1);
        Console.WriteLine($"[Provider] Mounted {provider.Files.Count:N0} files from UE 5.6 paks.");

        int rc = mode switch
        {
            "list-maps" => ListMaps(provider),
            "inspect-deep" => DeepInspector.Run(provider, mapPath),
            "probe-detail" => DetailProbe.Run(provider, mapPath),
            "audit-quality" => QualityAudit.Run(provider, mapPath),
            "audit-quality2" => QualityAudit2.Run(provider),
            "probe-ls-mat" => LandscapeMatProbe.Run(provider),
            "probe-roads" => LandscapeMatProbe.ProbeRoads(provider),
            "probe-splines" => LandscapeMatProbe.ProbeSplines(provider, mapPath),
            "probe-grass" => LandscapeMatProbe.ProbeGrass(provider, mapPath),
            "rebuild-grass" => LandscapeExtractor.RebuildGrassOnly(provider, mapPath, outDir),
            "export-grass-field" => LandscapeExtractor.ExportGrassFieldOnly(provider, mapPath, outDir),
            "patch-ls-rock" => LandscapeMatProbe.PatchVolcanoRock(provider, outDir),
            "patch-nanite" => AssetRegistry.UpgradeNaniteMeshesInPlace(provider, outDir),
            "probe-collision" => CollisionExtractor.Probe(provider, mapPath),
            "extract-collision" => CollisionExtractor.Extract(provider, mapPath, outDir, maxCells),
            "extract" => new WorldExtractor(provider, mapPath, outDir, maxTexSize, landscapeTexSize, maxCells, includeGrass).Extract(),
            _ => throw new ArgumentException($"Unknown mode '{mode}'. Run with --help.")
        };

        if (rc == 0 && !string.IsNullOrWhiteSpace(openOutDir))
        {
            if (mode == "extract")
            {
                var openOpts = ParseOpenExportOptions(args);
                openOpts.InputDir = outDir;
                openOpts.OutputDir = openOutDir;
                rc = OpenFormatExporter.ExportSceneOpen(openOpts);
            }
            else if (mode == "extract-collision")
            {
                var colOpts = ParseCollisionOpenOptions(args);
                colOpts.InputDir = outDir;
                colOpts.OutputDir = openOutDir;
                rc = OpenFormatExporter.ExportCollisionOpen(colOpts);
            }
        }

        return rc;
    }

    private static OpenExportOptions ParseOpenExportOptions(string[] args)
    {
        var onlyRaw = GetArg(args, "--only");
        HashSet<string>? only = null;
        if (!string.IsNullOrWhiteSpace(onlyRaw))
        {
            only = new HashSet<string>(
                onlyRaw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                StringComparer.OrdinalIgnoreCase);
        }

        var opts = new OpenExportOptions
        {
            InputDir = GetArg(args, "--in") ?? DefaultOutDir,
            OutputDir = GetArg(args, "--out") ?? "exported/gateway_open",
            MeshFormat = GetArg(args, "--mesh-format") ?? "glb",
            InstanceFormat = GetArg(args, "--instance-format") ?? "csv",
            Coords = OpenFormatExporter.ParseCoordSpace(GetArg(args, "--coords")),
            BoundsXyCm = OpenFormatExporter.ParseBounds(GetArg(args, "--bounds")),
            IncludeGrassInstances = !HasFlag(args, "--no-grass"),
            TerrainStep = int.TryParse(GetArg(args, "--terrain-step"), out var ts) ? ts : 0,
            ExportSceneGlb = HasFlag(args, "--scene-glb") || (only != null && only.Contains("scene")),
            EmbedTexturesInGlb = HasFlag(args, "--embed-textures"),
            AllAssets = HasFlag(args, "--all-assets"),
            OnlySections = only,
        };
        return opts;
    }

    private static CollisionOpenExportOptions ParseCollisionOpenOptions(string[] args)
    {
        return new CollisionOpenExportOptions
        {
            InputDir = GetArg(args, "--in") ?? "extracted/gateway_collision",
            OutputDir = GetArg(args, "--out") ?? "exported/gateway_collision_open",
            MeshFormat = GetArg(args, "--mesh-format") ?? "glb",
            InstanceFormat = GetArg(args, "--instance-format") ?? "csv",
            Coords = OpenFormatExporter.ParseCoordSpace(GetArg(args, "--coords")),
            BoundsXyCm = OpenFormatExporter.ParseBounds(GetArg(args, "--bounds")),
            SolidOnly = HasFlag(args, "--solid-only"),
            WaterOnly = HasFlag(args, "--water-only"),
            ExportBakedScene = HasFlag(args, "--baked"),
            ExportIndividualMeshes = !HasFlag(args, "--no-individual-meshes"),
        };
    }

    private static int ListMaps(DefaultFileProvider provider)
    {
        var umaps = provider.Files.Keys
            .Where(k => k.EndsWith(".umap", StringComparison.OrdinalIgnoreCase) &&
                        !k.Contains("_Generated_", StringComparison.OrdinalIgnoreCase))
            .OrderBy(k => k, StringComparer.OrdinalIgnoreCase)
            .ToList();

        Console.WriteLine($"Top-level .umap files ({umaps.Count}):");
        foreach (var m in umaps) Console.WriteLine($"  {m}");
        return 0;
    }

    private static DefaultFileProvider CreateProvider(ExtractorConfig cfg)
    {
        var provider = new DefaultFileProvider(
            cfg.PaksDir,
            SearchOption.TopDirectoryOnly,
            new VersionContainer(EGame.GAME_UE5_6),
            StringComparer.OrdinalIgnoreCase);

        provider.MappingsContainer = new FileUsmapTypeMappingsProvider(cfg.UsmapPath);
        provider.ReadNaniteData = true;
        provider.Initialize();
        provider.SubmitKey(new FGuid(), new FAesKey(cfg.AesKeyHex));
        provider.PostMount();
        return provider;
    }

    private static string NormalizeUserPath(string raw)
    {
        var expanded = Environment.ExpandEnvironmentVariables(raw.Trim());
        if (expanded.StartsWith("~/", StringComparison.Ordinal) || expanded.StartsWith("~\\", StringComparison.Ordinal))
        {
            var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrEmpty(home))
                expanded = Path.Combine(home, expanded[2..]);
        }
        return expanded
            .Replace('\\', Path.DirectorySeparatorChar)
            .Replace('/', Path.DirectorySeparatorChar);
    }

    private static ExtractorConfig LoadConfig(string configPath)
    {
        var fullConfigPath = Path.GetFullPath(NormalizeUserPath(configPath));
        if (!File.Exists(fullConfigPath))
            throw new FileNotFoundException($"Extractor config not found: {fullConfigPath}. Copy MapAES/keys_and_mappings.example.json to MapAES/keys_and_mappings.json and configure it.", fullConfigPath);

        var configDir = Path.GetDirectoryName(fullConfigPath)!;
        using var doc = JsonDocument.Parse(File.ReadAllText(fullConfigPath));
        var root = doc.RootElement;
        static string RequiredString(JsonElement obj, string key)
        {
            var value = obj.GetProperty(key).GetString();
            return string.IsNullOrWhiteSpace(value) ? throw new JsonException() : value.Trim();
        }
        var gameDir = NormalizeUserPath(RequiredString(root, "gameDir"));
        var aesHex = RequiredString(root.GetProperty("aesKey"), "hex");
        var usmapFile = NormalizeUserPath(RequiredString(root.GetProperty("usmap"), "file"));
        var usmapPath = Path.GetFullPath(Path.Combine(configDir, usmapFile));
        if (!File.Exists(usmapPath))
            throw new FileNotFoundException($"UE mappings (.usmap) file not found: {usmapPath}", usmapPath);

        var paksDir = Path.Combine(gameDir, "TheIsle", "Content", "Paks");
        if (!Directory.Exists(paksDir))
        {
            if (Directory.Exists(gameDir) &&
                (Directory.EnumerateFiles(gameDir, "*.pak").Any() || Directory.EnumerateFiles(gameDir, "*.utoc").Any()))
            {
                paksDir = gameDir;
            }
            else
            {
                throw new DirectoryNotFoundException(
                    $"Game Paks directory not found at '{paksDir}' (or directly in '{gameDir}'). Check gameDir in {fullConfigPath}.");
            }
        }

        return new ExtractorConfig(gameDir, paksDir, aesHex, usmapPath);
    }

    private static string? GetArg(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == flag) return args[i + 1];
        return null;
    }

    private static bool HasFlag(string[] args, string flag) => args.Any(a => a == flag);

    private static void PrintHelp()
    {
        Console.WriteLine("IsleMapExtractor (Pure C# + CUE4Parse)");
        Console.WriteLine("Usage: IsleMapExtractor <command> [options]");
        Console.WriteLine("Commands:");
        Console.WriteLine("  list-maps              List available maps in the game paks");
        Console.WriteLine("  inspect-deep           Inspect landscape, water, data layers, and FastGeo");
        Console.WriteLine("  extract                Extract full map scene bundle for native RT rendering and export");
        Console.WriteLine("  patch-nanite           Upgrade coarse Nanite fallback meshes in an extracted bundle in-place");
        Console.WriteLine("  extract-collision      Extract UE5 Pawn collision geometry bundle for NavMesh");
        Console.WriteLine("  export-open            Convert an extracted scene bundle to open formats (PNG, GLB/OBJ, CSV/JSONL)");
        Console.WriteLine("  export-collision-open  Convert an extracted collision bundle to open formats (GLB/OBJ, CSV/JSONL)");
        Console.WriteLine("Extract Options:");
        Console.WriteLine("  --config <path>        Path to keys_and_mappings.json (default: MapAES/keys_and_mappings.json)");
        Console.WriteLine("  --map <path>           Game map path (default: Gateway.umap)");
        Console.WriteLine("  --out <dir>            Output directory (default: extracted/gateway)");
        Console.WriteLine("  --open-out <dir>       Also emit standard open formats into <dir> right after extraction");
        Console.WriteLine("  --max-tex-size <px>    Max decoded prop/foliage texture dimension (default: 1024)");
        Console.WriteLine("  --landscape-tex-size   Max decoded landscape texture dimension (default: 2048)");
        Console.WriteLine("  --max-cells <n>        Limit World Partition cells (for smoke testing)");
        Console.WriteLine("  --no-grass             Skip procedural LandscapeGrassType ground-cover scatter");
        Console.WriteLine("Open-Export Options (offline, no game files needed):");
        Console.WriteLine("  --in <dir>             Input extracted bundle dir (default: extracted/gateway or extracted/gateway_collision)");
        Console.WriteLine("  --out <dir>            Output open-format directory");
        Console.WriteLine("  --only <list>          Comma-separated sections: landscape,textures,meshes,splines,instances,grass,scene");
        Console.WriteLine("  --mesh-format <fmt>    glb (default, glTF 2.0) or obj (Wavefront OBJ+MTL)");
        Console.WriteLine("  --instance-format <f>  csv (default) or jsonl");
        Console.WriteLine("  --coords <space>       gltf-meters (default, Y-up m), ue-meters (Z-up m), or ue-cm (Z-up cm)");
        Console.WriteLine("  --bounds <box>         Crop XY in UE cm: \"min_x,min_y,max_x,max_y\" (also filters referenced assets)");
        Console.WriteLine("  --no-grass             Exclude procedural grass clutter instances");
        Console.WriteLine("  --terrain-step <n>     Grid stride for terrain 3D mesh (default: 1 for cropped <=1024, 8 for full island)");
        Console.WriteLine("  --scene-glb            Build an assembled 3D scene.glb (terrain + placed meshes; pair with --bounds --no-grass)");
        Console.WriteLine("  --embed-textures       Embed PNG baseColor textures inside exported .glb files");
        Console.WriteLine("  --all-assets           With --bounds, export all meshes/textures instead of only referenced ones");
        Console.WriteLine("  --solid-only           (export-collision-open) Export only solid Pawn-blocking collision");
        Console.WriteLine("  --water-only           (export-collision-open) Export only water collision volumes");
        Console.WriteLine("  --baked                (export-collision-open) Export world-space merged collision_scene.glb/.obj");
        Console.WriteLine("  --no-individual-meshes (export-collision-open) Skip per-mesh c_NNNNNN files");
    }

    private sealed record ExtractorConfig(string GameDir, string PaksDir, string AesKeyHex, string UsmapPath);
}
