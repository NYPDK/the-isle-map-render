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

        var configPath = GetArg(args, "--config") ?? DefaultConfigPath;
        var mapPath = GetArg(args, "--map") ?? DefaultMapPath;
        var outDir = GetArg(args, "--out") ?? DefaultOutDir;
        var maxTexSize = int.TryParse(GetArg(args, "--max-tex-size"), out var mts) ? mts : 1024;
        var landscapeTexSize = int.TryParse(GetArg(args, "--landscape-tex-size"), out var lts) ? lts : 2048;
        var maxCells = int.TryParse(GetArg(args, "--max-cells"), out var mc) ? mc : -1;
        var includeGrass = !HasFlag(args, "--no-grass");

        var cfg = LoadConfig(configPath);
        using var provider = CreateProvider(cfg);
        Console.WriteLine($"[Provider] Mounted {provider.Files.Count:N0} files from UE 5.6 paks.");

        return mode switch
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
            "probe-collision" => CollisionExtractor.Probe(provider, mapPath),
            "extract-collision" => CollisionExtractor.Extract(provider, mapPath, outDir, maxCells),
            "extract" => new WorldExtractor(provider, mapPath, outDir, maxTexSize, landscapeTexSize, maxCells, includeGrass).Extract(),
            _ => throw new ArgumentException($"Unknown mode '{mode}'. Run with --help.")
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
        provider.Initialize();
        provider.SubmitKey(new FGuid(), new FAesKey(cfg.AesKeyHex));
        provider.PostMount();
        return provider;
    }

    private static ExtractorConfig LoadConfig(string configPath)
    {
        var fullConfigPath = Path.GetFullPath(configPath);
        var configDir = Path.GetDirectoryName(fullConfigPath)!;
        using var doc = JsonDocument.Parse(File.ReadAllText(fullConfigPath));
        var root = doc.RootElement;
        var gameDir = root.GetProperty("gameDir").GetString()!;
        var aesHex = root.GetProperty("aesKey").GetProperty("hex").GetString()!;
        var usmapFile = root.GetProperty("usmap").GetProperty("file").GetString()!;
        var usmapPath = Path.Combine(configDir, usmapFile);
        var paksDir = Path.Combine(gameDir, "TheIsle", "Content", "Paks");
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
        Console.WriteLine("  extract                Extract full map scene bundle for the Rust renderer");
        Console.WriteLine("Options:");
        Console.WriteLine("  --config <path>        Path to keys_and_mappings.json (default: MapAES/keys_and_mappings.json)");
        Console.WriteLine("  --map <path>           Game map path (default: Gateway.umap)");
        Console.WriteLine("  --out <dir>            Output directory (default: extracted/gateway)");
        Console.WriteLine("  --max-tex-size <px>    Max decoded prop/foliage texture dimension (default: 1024)");
        Console.WriteLine("  --landscape-tex-size   Max decoded landscape texture dimension (default: 2048)");
        Console.WriteLine("  --max-cells <n>        Limit World Partition cells (for smoke testing)");
        Console.WriteLine("  --no-grass             Skip procedural LandscapeGrassType ground-cover scatter");
    }

    private sealed record ExtractorConfig(string GameDir, string PaksDir, string AesKeyHex, string UsmapPath);
}
