using System.Text.Json;
using CUE4Parse.Encryption.Aes;
using CUE4Parse.FileProvider;
using CUE4Parse.MappingsProvider.Usmap;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Actor;
using CUE4Parse.UE4.Assets.Exports.Component;
using CUE4Parse.UE4.Assets.Exports.Component.Landscape;
using CUE4Parse.UE4.Assets.Exports.Component.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.FastGeoStreaming;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.Assets.Objects;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.Core.Misc;
using CUE4Parse.UE4.Objects.Engine;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse.UE4.Versions;
using Serilog;

namespace IsleMapExtractor;

internal static class DeepInspector
{
    public static int Run(DefaultFileProvider provider, string mapPath)
    {
        var pkg = provider.LoadPackage(mapPath);
        var exports = pkg.GetExports().ToList();
        var world = exports.OfType<UWorld>().First();
        var level = world.PersistentLevel!.Load<ULevel>()!;

        // 1. LANDSCAPE BOUNDS, LAYERS, AND MATERIAL
        Console.WriteLine("=== 1. LANDSCAPE ===");
        var proxies = exports.OfType<ALandscapeProxy>().ToList();
        Console.WriteLine($"LandscapeProxies: {proxies.Count}");
        var layerCounts = new Dictionary<string, int>();
        var matPaths = new HashSet<string>();
        double minX = double.MaxValue, minY = double.MaxValue, minZ = double.MaxValue;
        double maxX = double.MinValue, maxY = double.MinValue, maxZ = double.MinValue;
        int minSecX = int.MaxValue, minSecY = int.MaxValue, maxSecX = int.MinValue, maxSecY = int.MinValue;
        FVector? proxyScale = null;
        FVector? proxyLoc0 = null;
        int totalComps = 0;

        foreach (var proxy in proxies)
        {
            var root = proxy.GetOrDefault<FPackageIndex?>("RootComponent")?.Load<USceneComponent>();
            var loc = root?.RelativeLocation ?? FVector.ZeroVector;
            var scale = root?.RelativeScale3D ?? FVector.OneVector;
            proxyScale ??= scale;
            proxyLoc0 ??= loc;
            if (proxy.LandscapeMaterial != null)
                matPaths.Add(proxy.LandscapeMaterial.ResolvedObject?.GetPathName() ?? proxy.LandscapeMaterial.Name);

            foreach (var compRef in proxy.LandscapeComponents)
            {
                if (!compRef.TryLoad<ULandscapeComponent>(out var comp)) continue;
                totalComps++;
                minSecX = Math.Min(minSecX, comp.SectionBaseX);
                minSecY = Math.Min(minSecY, comp.SectionBaseY);
                maxSecX = Math.Max(maxSecX, comp.SectionBaseX + comp.ComponentSizeQuads);
                maxSecY = Math.Max(maxSecY, comp.SectionBaseY + comp.ComponentSizeQuads);

                var cLoc = loc + comp.RelativeLocation;
                var b = comp.CachedLocalBox;
                // In UE landscape, component world pos = proxy loc + (SectionBaseX * scale.X, SectionBaseY * scale.Y, 0)
                // Let's also print one component's RelativeLocation vs SectionBaseX to be 100% sure!
                if (totalComps <= 3)
                {
                    Console.WriteLine($"  Sample proxy '{proxy.Name}' loc={loc} scale={scale} | comp '{comp.Name}' sec=({comp.SectionBaseX},{comp.SectionBaseY}) relLoc={comp.RelativeLocation} localBox={b}");
                }

                double wx0 = loc.X + comp.RelativeLocation.X * scale.X + b.Min.X * scale.X;
                double wy0 = loc.Y + comp.RelativeLocation.Y * scale.Y + b.Min.Y * scale.Y;
                double wz0 = loc.Z + comp.RelativeLocation.Z * scale.Z + b.Min.Z * scale.Z;
                double wx1 = loc.X + comp.RelativeLocation.X * scale.X + b.Max.X * scale.X;
                double wy1 = loc.Y + comp.RelativeLocation.Y * scale.Y + b.Max.Y * scale.Y;
                double wz1 = loc.Z + comp.RelativeLocation.Z * scale.Z + b.Max.Z * scale.Z;

                minX = Math.Min(minX, Math.Min(wx0, wx1));
                minY = Math.Min(minY, Math.Min(wy0, wy1));
                minZ = Math.Min(minZ, Math.Min(wz0, wz1));
                maxX = Math.Max(maxX, Math.Max(wx0, wx1));
                maxY = Math.Max(maxY, Math.Max(wy0, wy1));
                maxZ = Math.Max(maxZ, Math.Max(wz0, wz1));

                foreach (var alloc in comp.GetWeightmapLayerAllocations())
                {
                    var li = alloc.LayerInfo?.Load<ULandscapeLayerInfoObject>();
                    var name = li?.LayerName.Text ?? alloc.LayerInfo?.Name ?? "null";
                    layerCounts[name] = layerCounts.GetValueOrDefault(name) + 1;
                }
            }
        }

        Console.WriteLine($"Total LandscapeComponents: {totalComps}");
        Console.WriteLine($"Section quad range: X=[{minSecX}..{maxSecX}] ({maxSecX - minSecX}), Y=[{minSecY}..{maxSecY}] ({maxSecY - minSecY})");
        Console.WriteLine($"Landscape proxy scale: {proxyScale}");
        Console.WriteLine($"World bounds (cm): X=[{minX:F0}..{maxX:F0}] ({(maxX - minX) / 100000.0:F2} km), Y=[{minY:F0}..{maxY:F0}] ({(maxY - minY) / 100000.0:F2} km), Z=[{minZ:F0}..{maxZ:F0}]");
        Console.WriteLine($"Landscape materials ({matPaths.Count}):");
        foreach (var m in matPaths) Console.WriteLine($"  {m}");
        Console.WriteLine($"Landscape weightmap layers ({layerCounts.Count}):");
        foreach (var kv in layerCounts.OrderByDescending(x => x.Value))
            Console.WriteLine($"  {kv.Value,5} comps  {kv.Key}");

        // Inspect the master landscape material & textures!
        var firstMatRef = proxies.Select(p => p.LandscapeMaterial).FirstOrDefault(m => m != null);
        if (firstMatRef?.TryLoad<UMaterialInterface>(out var lMat) == true)
        {
            Console.WriteLine($"\nInspecting Landscape Material chain starting at: {lMat.GetPathName()} ({lMat.ExportType})");
            UMaterialInterface? cur = lMat;
            int depth = 0;
            while (cur != null && depth < 10)
            {
                Console.WriteLine($"  [{depth}] {cur.ExportType}: {cur.GetPathName()}");
                if (cur is UMaterialInstanceConstant mi)
                {
                    Console.WriteLine($"      TexParams ({mi.TextureParameterValues.Length}):");
                    foreach (var tp in mi.TextureParameterValues.Take(60))
                        Console.WriteLine($"        {tp.Name} => {tp.ParameterValue?.ResolvedObject?.GetPathName() ?? tp.ParameterValue?.Name}");
                    Console.WriteLine($"      ScalarParams ({mi.ScalarParameterValues.Length}):");
                    foreach (var sp in mi.ScalarParameterValues.Take(40))
                        Console.WriteLine($"        {sp.Name} = {sp.ParameterValue}");
                    Console.WriteLine($"      VectorParams ({mi.VectorParameterValues.Length}):");
                    foreach (var vp in mi.VectorParameterValues.Take(30))
                        Console.WriteLine($"        {vp.Name} = {vp.ParameterValue}");
                    cur = mi.Parent?.Load<UMaterialInterface>();
                }
                else if (cur is UMaterialInstance miBase)
                {
                    cur = miBase.Parent?.Load<UMaterialInterface>();
                }
                else
                {
                    if (cur is UMaterial um)
                    {
                        Console.WriteLine($"      UMaterial ReferencedTextures: {um.ReferencedTextures?.Count ?? 0}");
                        foreach (var rt in (um.ReferencedTextures ?? []).Take(40))
                            Console.WriteLine($"        {rt?.ResolvedObject?.GetPathName() ?? rt?.Name}");
                    }
                    break;
                }
                depth++;
            }
        }

        // 2. WATER / OCEAN / RIVERS / LAKES / MUD / BEACHES
        Console.WriteLine("\n=== 2. WATER / OCEAN / RIVERS / LAKES ===");
        var waterActorClasses = new[] { "BP_AquaticSurfaceOcean_C", "BP_FlowmapRiverSystem_C", "BP_AquaticSurface_Lake_C", "BP_AquaticSurface_Lake_Swamp_C", "BP_AquaticSurface_Mud_C", "BP_BeachSpline_C" };
        foreach (var targetCls in waterActorClasses)
        {
            var matching = level.Actors
                .Select(a => a?.Load())
                .Where(a => a != null && a.ExportType == targetCls)
                .ToList();
            Console.WriteLine($"  {targetCls}: {matching.Count} actors");
            var sample = matching.FirstOrDefault();
            if (sample != null)
            {
                var root = sample.GetOrDefault<FPackageIndex?>("RootComponent")?.Load<USceneComponent>();
                Console.WriteLine($"    Sample '{sample.Name}' rootLoc={root?.RelativeLocation} rootScale={root?.RelativeScale3D}");
                // Find all components owned by this actor in exports
                var ownedComps = exports.Where(e => e.Outer?.Name == sample.Name).ToList();
                Console.WriteLine($"    Owned exports ({ownedComps.Count}):");
                foreach (var oc in ownedComps.Take(12))
                {
                    if (oc is UStaticMeshComponent smc)
                    {
                        var vis = smc.GetOrDefault("bVisible", true);
                        var hid = smc.GetOrDefault("bHiddenInGame", false);
                        Console.WriteLine($"      {oc.ExportType} '{oc.Name}' mesh={smc.GetStaticMesh()?.Name} loc={smc.RelativeLocation} scale={smc.RelativeScale3D} vis={vis} hid={hid} mats={smc.OverrideMaterials.Length}");
                    }
                    else
                    {
                        Console.WriteLine($"      {oc.ExportType} '{oc.Name}'");
                    }
                }
            }
        }

        // 3. DATA LAYERS ON NON-HLOD CELLS
        Console.WriteLine("\n=== 3. WORLD PARTITION DATA LAYERS ===");
        var dlCounts = new Dictionary<string, int>();
        var nonHlodCells = new List<string>();
        foreach (var e in exports)
        {
            if (!e.ExportType.Contains("WorldPartitionRuntimeLevelStreamingCell", StringComparison.OrdinalIgnoreCase)) continue;
            if (e.GetOrDefault("bIsHLOD", false)) continue;

            string dlKey = "(none)";
            if (e.TryGetValue(out FStructFallback dlStruct, "DataLayers"))
            {
                if (dlStruct.TryGetValue(out FName[] dls, "DataLayers") && dls.Length > 0)
                    dlKey = string.Join(",", dls.Select(x => x.Text));
                else
                    dlKey = string.Join(",", dlStruct.Properties.Select(p => $"{p.Name}={p.Tag?.GenericValue}"));
            }
            dlCounts[dlKey] = dlCounts.GetValueOrDefault(dlKey) + 1;

            var lsObj = e.GetOrDefault<FPackageIndex?>("LevelStreaming")?.Load();
            if (lsObj != null && lsObj.TryGetValue(out FSoftObjectPath wa, "WorldAsset"))
                nonHlodCells.Add(wa.AssetPathName.Text);
        }
        foreach (var kv in dlCounts.OrderByDescending(x => x.Value))
            Console.WriteLine($"  {kv.Value,5} cells  DataLayer: {kv.Key}");

        // Check WorldDataLayers actor in PersistentLevel!
        var wdl = exports.FirstOrDefault(e => e.ExportType == "WorldDataLayers");
        if (wdl != null)
        {
            Console.WriteLine("WorldDataLayers properties:");
            foreach (var p in wdl.Properties)
                Console.WriteLine($"  {p.Name} = {p.Tag?.GenericValue}");
            if (wdl.TryGetValue(out FPackageIndex[] dlInsts, "DataLayerInstances"))
            {
                foreach (var dli in dlInsts)
                {
                    var obj = dli?.Load();
                    if (obj == null) continue;
                    var asset = obj.GetOrDefault<FPackageIndex?>("DataLayerAsset")?.Load();
                    var initState = obj.GetOrDefault<object?>("InitialRuntimeState");
                    var isRuntime = obj.GetOrDefault("bIsRuntime", true);
                    Console.WriteLine($"  DataLayerInstance '{obj.Name}' asset='{asset?.Name}' initState={initState} isRuntime={isRuntime}");
                }
            }
        }

        // 4. FASTGEO VERIFICATION ON 50 SAMPLED CELLS
        Console.WriteLine("\n=== 4. FASTGEO & PACKED LEVEL ACTORS SAMPLE (50 cells) ===");
        int fgContainers = 0, fgStatic = 0, fgIsm = 0, fgIsmInstances = 0, fgHlod = 0, fgErrors = 0;
        int plaActors = 0, plaComps = 0;
        var sampleStep = Math.Max(1, nonHlodCells.Count / 50);
        for (int i = 0; i < nonHlodCells.Count; i += sampleStep)
        {
            var p = NormalizePackagePath(nonHlodCells[i]);
            if (!provider.TryLoadPackage(p, out var cellPkg)) continue;
            foreach (var exp in cellPkg.GetExports())
            {
                if (exp is UFastGeoContainer fg)
                {
                    fgContainers++;
                    foreach (var cl in fg.ComponentClusters ?? [])
                    {
                        fgStatic += cl.StaticMeshComponents.Length;
                        fgIsm += cl.InstancedStaticMeshComponents.Length;
                        foreach (var ism in cl.InstancedStaticMeshComponents)
                            fgIsmInstances += ism.PerInstanceSMData?.Length ?? 0;
                    }
                    fgHlod += fg.HLODs?.Length ?? 0;
                }
                else if (exp.ExportType.Contains("FastGeo", StringComparison.OrdinalIgnoreCase))
                {
                    fgErrors++;
                }

                if (exp.ExportType.StartsWith("BPP_PLA_", StringComparison.OrdinalIgnoreCase))
                {
                    plaActors++;
                    var comps = cellPkg.GetExports().Where(x => x.Outer?.Name == exp.Name).ToList();
                    plaComps += comps.Count;
                    if (plaActors <= 3)
                    {
                        Console.WriteLine($"  PLA actor: {exp.ExportType} '{exp.Name}' owned exports in cell: {comps.Count}");
                        foreach (var c in comps.Take(5))
                            Console.WriteLine($"    {c.ExportType} '{c.Name}'");
                    }
                }
            }
        }
        Console.WriteLine($"FastGeo in 50 cells: containers={fgContainers}, staticMeshes={fgStatic}, ismComps={fgIsm}, ismInstances={fgIsmInstances:N0}, hlodClusters={fgHlod}, parseFallbacks={fgErrors}");
        Console.WriteLine($"PLA actors in 50 cells: {plaActors} (owned cell exports: {plaComps})");

        return 0;
    }

    private static string NormalizePackagePath(string raw)
    {
        var p = raw;
        var dot = p.IndexOf('.');
        if (dot > 0 && !p.EndsWith(".umap", StringComparison.OrdinalIgnoreCase) && !p.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase))
            p = p[..dot];
        if (p.StartsWith("/Game/", StringComparison.OrdinalIgnoreCase))
            p = "TheIsle/Content/" + p["/Game/".Length..];
        if (!p.EndsWith(".umap", StringComparison.OrdinalIgnoreCase) && !p.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase))
            p += ".umap";
        return p;
    }
}
