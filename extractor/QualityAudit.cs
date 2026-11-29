using CUE4Parse.FileProvider;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Actor;
using CUE4Parse.UE4.Assets.Exports.Component;
using CUE4Parse.UE4.Assets.Exports.Component.Landscape;
using CUE4Parse.UE4.Assets.Exports.Component.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.FastGeoStreaming;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse_Conversion.Dto;
using CUE4Parse_Conversion.Options;

namespace IsleMapExtractor;

internal static class QualityAudit
{
    public static int Run(DefaultFileProvider provider, string mapPath)
    {
        Console.WriteLine("=== 1. PERSISTENT LEVEL: DUPLICATES, LANDSCAPE NANITE, SKY/FOG, LAYERS ===");
        var mainPkg = provider.LoadPackage(mapPath);
        var mainExports = mainPkg.GetExports().ToList();

        // 1a. All unique landscape layer names across ALL components!
        var layerCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var lsNaniteTypes = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var exp in mainExports)
        {
            if (exp is ULandscapeComponent lc)
            {
                foreach (var alloc in lc.GetWeightmapLayerAllocations())
                {
                    var li = alloc.LayerInfo?.Load<ULandscapeLayerInfoObject>();
                    var name = li?.LayerName.Text ?? alloc.LayerInfo?.Name ?? "<null>";
                    layerCounts[name] = layerCounts.GetValueOrDefault(name) + 1;
                }
            }
            if (exp is UStaticMeshComponent smc)
            {
                var outerType = smc.Outer?.Load()?.ExportType ?? "<null>";
                if (exp.ExportType.Contains("Landscape", StringComparison.OrdinalIgnoreCase) ||
                    outerType.Contains("Landscape", StringComparison.OrdinalIgnoreCase) ||
                    outerType.Contains("Sky", StringComparison.OrdinalIgnoreCase) ||
                    outerType.Contains("Fog", StringComparison.OrdinalIgnoreCase) ||
                    outerType.Contains("UDS", StringComparison.OrdinalIgnoreCase) ||
                    outerType.Contains("Aquatic", StringComparison.OrdinalIgnoreCase))
                {
                    var key = $"{exp.ExportType} (outer={outerType})";
                    lsNaniteTypes[key] = lsNaniteTypes.GetValueOrDefault(key) + 1;
                }
            }
        }

        Console.WriteLine($"All Landscape Layer names across all components ({layerCounts.Count}):");
        foreach (var kv in layerCounts.OrderByDescending(k => k.Value))
            Console.WriteLine($"  {kv.Key,-32} : {kv.Value} allocations");

        Console.WriteLine("\nSpecial UStaticMeshComponent types in PersistentLevel:");
        foreach (var kv in lsNaniteTypes.OrderByDescending(k => k.Value))
            Console.WriteLine($"  {kv.Key,-70} : {kv.Value}");

        // 1b. Inspect why UDS_K / Fog / LandscapeNanite / Water appeared multiple times!
        var cellPaths = new List<string>();
        foreach (var e in mainExports)
        {
            if (!e.ExportType.Contains("WorldPartitionRuntimeLevelStreamingCell", StringComparison.OrdinalIgnoreCase)) continue;
            if (e.GetOrDefault("bIsHLOD", false)) continue;
            var lsObj = e.GetOrDefault<FPackageIndex?>("LevelStreaming")?.Load();
            if (lsObj != null && lsObj.TryGetValue(out FSoftObjectPath wa, "WorldAsset"))
                cellPaths.Add(wa.AssetPathName.Text);
        }
        var dupCells = cellPaths.GroupBy(x => x, StringComparer.OrdinalIgnoreCase).Where(g => g.Count() > 1).ToList();
        Console.WriteLine($"\nWP cellPaths total={cellPaths.Count}, duplicate paths={dupCells.Count}");

        // Inspect all actors in PersistentLevel whose class ends with _C and have SCS ISM/StaticMesh
        Console.WriteLine("\nPersistentLevel Blueprint actors with Sky/Fog/Aquatic/Landscape/Dome/Bounds:");
        foreach (var exp in mainExports)
        {
            var cls = exp.ExportType;
            if (cls.Contains("Ultra_Dynamic", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Sky", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Fog", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Aquatic", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("WorldBounds", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Flowmap", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("BeachSpline", StringComparison.OrdinalIgnoreCase))
            {
                if (exp is not UActorComponent)
                    Console.WriteLine($"  Actor {cls} '{exp.Name}' hidden={exp.GetOrDefault("bHidden", false)}");
            }
        }

        // Check BP_AquaticSurface* blueprints for baked ISM instances in SCS!
        foreach (var bpName in new[] { "BP_AquaticSurfaceOcean_C", "BP_AquaticSurface_Lake_C", "BP_AquaticSurface_Lake_Swamp_C", "BP_AquaticSurface_Mud_C" })
        {
            var actor = mainExports.FirstOrDefault(e => e.ExportType == bpName);
            if (actor?.Class?.TryLoad<UStruct>(out var bpClass) == true && bpClass.Owner != null)
            {
                Console.WriteLine($"\nBP class {bpName} exports in {bpClass.Owner.Name}:");
                foreach (var be in bpClass.Owner.GetExports())
                {
                    if (be is UInstancedStaticMeshComponent ism)
                        Console.WriteLine($"  ISM '{be.Name}' insts={ism.GetInstances()?.Length ?? 0} mesh={ism.GetStaticMesh()?.Name}");
                    else if (be is UStaticMeshComponent smc)
                        Console.WriteLine($"  SMC '{be.Name}' mesh={smc.GetStaticMesh()?.Name}");
                }
            }
        }

        // Check what actors inside Gateway.umap own UDS_K, Global_Volumetric_Fog, and LandscapeNaniteComponent
        Console.WriteLine("\nExports in PersistentLevel referencing UDS_K / Fog / WorldBounds:");
        foreach (var exp in mainExports.OfType<UStaticMeshComponent>())
        {
            var mats = string.Join(",", exp.OverrideMaterials.Select(m => m?.Name ?? "null"));
            var sm = exp.GetStaticMesh()?.Name ?? "null";
            if (mats.Contains("UDS", StringComparison.OrdinalIgnoreCase) ||
                mats.Contains("Fog", StringComparison.OrdinalIgnoreCase) ||
                mats.Contains("WorldBounds", StringComparison.OrdinalIgnoreCase) ||
                sm.Contains("Sky", StringComparison.OrdinalIgnoreCase) ||
                sm.Contains("UDS", StringComparison.OrdinalIgnoreCase) ||
                exp.Name.Contains("Sky", StringComparison.OrdinalIgnoreCase) ||
                exp.Name.Contains("Fog", StringComparison.OrdinalIgnoreCase))
            {
                Console.WriteLine($"  {exp.ExportType} '{exp.Name}' outer='{exp.Outer?.Name}' ({exp.Outer?.Load()?.ExportType}) sm={sm} mats=[{mats}]");
            }
        }

        // Check a few WP cells to see if LandscapeNaniteComponent / UDS_K / BP_AquaticSurface appear in cells too!
        Console.WriteLine("\nChecking WP cells for BP_AquaticSurface / UDS / LandscapeNanite / FastGeo water...");
        int cellWaterBps = 0, cellLsNanite = 0, cellUds = 0;
        var cellBpTypes = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < cellPaths.Count; i++)
        {
            var norm = NormalizeMapPath(cellPaths[i]);
            if (!provider.TryLoadPackage(norm, out var cp)) continue;
            foreach (var e in cp.GetExports())
            {
                var t = e.ExportType;
                if (t.Contains("LandscapeNanite", StringComparison.OrdinalIgnoreCase)) cellLsNanite++;
                if (t.Contains("Ultra_Dynamic", StringComparison.OrdinalIgnoreCase) || t.Contains("UDS", StringComparison.OrdinalIgnoreCase)) cellUds++;
                if (t.Contains("Aquatic", StringComparison.OrdinalIgnoreCase) || t.Contains("Flowmap", StringComparison.OrdinalIgnoreCase) || t.Contains("BeachSpline", StringComparison.OrdinalIgnoreCase))
                {
                    cellWaterBps++;
                    cellBpTypes[t] = cellBpTypes.GetValueOrDefault(t) + 1;
                }
            }
        }
        Console.WriteLine($"Across all {cellPaths.Count} WP cells: LandscapeNanite={cellLsNanite}, UDS={cellUds}, WaterBPs={cellWaterBps}");
        foreach (var kv in cellBpTypes.OrderByDescending(k => k.Value))
            Console.WriteLine($"  cell BP {kv.Key}: {kv.Value}");

        // 2. Inspect exact material parameters on key Rock, Cliff, Dome, Foliage, Waterfall, Water materials!
        Console.WriteLine("\n=== 2. KEY MATERIAL PARAMETER AUDIT ===");
        var keyMatPaths = new[]
        {
            "/Game/TheIsle/Maps/Developer/Biomes2Assets/Rocks/Rock_Pack/Material/MI/Low/MI_Rock_Sharp",
            "/Game/TheIsle/Art/Nature/Rocks/BeachCliffs/Materials/MI_Cliff_360",
            "/Game/TheIsle/Art/Nature/Rocks/Tropic/Materials/MI_Rock_Sharp_02_Grey",
            "/Game/TheIsle/Art/Nature/Rocks/Tropic/Materials/MI_Rock_Sharp_02_Grey_Mossy",
            "/Game/TheIsle/Art/Nature/Rocks/Tropic/Materials/MI_Rock_Sharp_02_Grey_Large_Shoreline",
            "/Game/TheIsle/Art/Human/Structures/Dome/Materials/MI_Dome_Exterior_Kit",
            "/Game/TheIsle/Art/Human/Structures/Dome/Materials/MI_Dome_Modular_Kit",
            "/Game/TheIsle/Art/Human/Structures/Dome/Materials/MI_Metal_Wall",
            "/Game/TheIsle/Art/Human/Structures/Dome/Materials/MI_Metal_Grooved",
            "/Game/TheIsle/Art/Human/Structures/Dome/Materials/MI_Smooth_Painted_Wall_EXT",
            "/Game/TheIsle/Art/Human/Structures/Dockyard/Structure/Materials/MI_Trim_Metal_003_DN",
            "/Game/TheIsle/Art/Human/Structures/Dockyard/Glass/Materials/MI_Window_Reinforced_Trims",
            "/Game/TheIsle/Art/Human/Structures/Dockyard/Glass/Materials/MI_Window_Trims",
            "/Game/TheIsle/Art/Nature/Foliage/Redwoods/Trees/Redwood/Materials/MI_Redwood_Atlas",
            "/Game/TheIsle/Maps/Developer/Biomes2Assets/Foliage/Trees/MI_AcaciaKoa_Young_Atlas",
            "/Game/TheIsle/Art/Nature/Foliage/Jungle/Trees/Symphonia/Materials/old/MI_Symphonia_Branch",
            "/Game/TheIsle/Maps/Developer/Biomes2Assets/Foliage/Bushes/MI_JungleBush",
            "/Game/TheIsle/Maps/Developer/Biomes2Assets/Foliage/Grass/MTL_TRF_PlantsGrass_Dry",
            "/Game/TheIsle/Art/Nature/Foliage/Swamp/GroundCoverage/SwampPalm/Materials/MI_SwampGroundFoliage",
            "/Game/TheIsle/Art/Nature/Liquid/Materials/MI_Waterfall_Medium",
            "/Game/TheIsle/Maps/Developer/Biomes2Assets/Other/Water/MI_Water_Blue_Island",
            "/Game/TheIsle/Maps/Developer/Biomes2Assets/Other/Water/MI_Water_Blue_River_Island",
        };
        foreach (var mp in keyMatPaths)
            InspectMaterialFull(provider, mp);

        // Also find ALL Dome roof meshes/materials in the paks!
        Console.WriteLine("\n=== 3. DOME ROOF ASSETS IN PAKS ===");
        var domeAssets = provider.Files.Keys
            .Where(k => k.Contains("/Dome/", StringComparison.OrdinalIgnoreCase) &&
                        (k.Contains("Roof", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("Ceiling", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("Glass", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("Top", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("Canopy", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("Dome", StringComparison.OrdinalIgnoreCase)) &&
                        k.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase))
            .OrderBy(k => k)
            .ToList();
        Console.WriteLine($"Dome roof/glass/dome uassets ({domeAssets.Count}), showing up to 40:");
        foreach (var d in domeAssets.Take(40)) Console.WriteLine($"  {d}");

        // 4. Nanite vs LOD0 triangle count audit on key Gateway meshes!
        Console.WriteLine("\n=== 4. NANITE VS LOD0 FALLBACK AUDIT ===");
        var meshKeywords = new[] { "SM_Rock_Sharp", "SM_Cliff", "SM_Redwood", "SM_Dome", "SM_Acacia", "SM_Symphonia", "SM_Overhang", "SM_UniversalBigRock", "SM_Banyan" };
        var sampleMeshes = provider.Files.Keys
            .Where(k => k.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase) &&
                        meshKeywords.Any(kw => k.Contains(kw, StringComparison.OrdinalIgnoreCase)))
            .OrderBy(k => k)
            .Take(35)
            .ToList();

        var normalOpts = new ExportOptions(naniteMeshFormat: ENaniteMeshFormat.NoNanite, meshQuality: EMeshQuality.Highest);
        var naniteOpts = new ExportOptions(naniteMeshFormat: ENaniteMeshFormat.NaniteOnly, meshQuality: EMeshQuality.Highest);
        foreach (var sp in sampleMeshes)
        {
            if (!provider.TryLoadPackage(sp, out var p)) continue;
            var sm = p.GetExports().OfType<UStaticMesh>().FirstOrDefault();
            if (sm == null) continue;
            bool hasNanite = sm.RenderData?.NaniteResources is { PageStreamingStates.Length: > 0 };
            int lod0Tris = 0, lodCount = sm.RenderData?.LODs?.Length ?? 0;
            try
            {
                using var nd = new StaticMeshDto(sm, normalOpts);
                if (nd.LODs.Count > 0) lod0Tris = nd.LODs[0].Indices.Length / 3;
            }
            catch { }
            int naniteTris = 0;
            if (hasNanite)
            {
                try
                {
                    using var nan = new StaticMeshDto(sm, naniteOpts);
                    if (nan.LODs.Count > 0) naniteTris = nan.LODs[0].Indices.Length / 3;
                }
                catch { }
            }
            var matNames = string.Join(", ", sm.StaticMaterials.Select(m => m.MaterialInterface?.Name ?? "null"));
            Console.WriteLine($"  {sm.Name,-42} LODs={lodCount} LOD0={lod0Tris,7:N0} tris | Nanite={(hasNanite ? naniteTris.ToString("N0") : "no"),9} | mats=[{matNames}]");
        }

        // 5. Texture parameter name histogram across 250 random MI_ assets in TheIsle/Content!
        Console.WriteLine("\n=== 5. TEXTURE PARAMETER NAME HISTOGRAM (300 MI_ assets) ===");
        var texParamHist = new Dictionary<string, (int Count, string SampleTex)>(StringComparer.OrdinalIgnoreCase);
        var scalarParamHist = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var vecParamHist = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var miFiles = provider.Files.Keys
            .Where(k => k.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase) &&
                        (k.Contains("/MI_", StringComparison.OrdinalIgnoreCase) || k.Contains("/M_", StringComparison.OrdinalIgnoreCase)))
            .Take(300)
            .ToList();
        foreach (var mf in miFiles)
        {
            if (!provider.TryLoadPackage(mf, out var p)) continue;
            foreach (var mic in p.GetExports().OfType<UMaterialInstanceConstant>())
            {
                foreach (var tp in mic.TextureParameterValues)
                {
                    var tn = tp.ParameterValue?.Name ?? "null";
                    if (texParamHist.TryGetValue(tp.Name, out var cur))
                        texParamHist[tp.Name] = (cur.Count + 1, cur.SampleTex);
                    else
                        texParamHist[tp.Name] = (1, tn);
                }
                foreach (var sp in mic.ScalarParameterValues)
                    scalarParamHist[sp.Name] = scalarParamHist.GetValueOrDefault(sp.Name) + 1;
                foreach (var vp in mic.VectorParameterValues)
                    vecParamHist[vp.Name] = vecParamHist.GetValueOrDefault(vp.Name) + 1;
            }
        }
        Console.WriteLine("Top 40 TextureParameter names:");
        foreach (var kv in texParamHist.OrderByDescending(k => k.Value.Count).Take(40))
            Console.WriteLine($"  {kv.Key,-38} : {kv.Value.Count,4} (e.g. {kv.Value.SampleTex})");
        Console.WriteLine("Top 30 ScalarParameter names:");
        foreach (var kv in scalarParamHist.OrderByDescending(k => k.Value).Take(30))
            Console.WriteLine($"  {kv.Key,-38} : {kv.Value,4}");
        Console.WriteLine("Top 25 VectorParameter names:");
        foreach (var kv in vecParamHist.OrderByDescending(k => k.Value).Take(25))
            Console.WriteLine($"  {kv.Key,-38} : {kv.Value,4}");

        return 0;
    }

    private static void InspectMaterialFull(DefaultFileProvider provider, string gamePath)
    {
        var pkgPath = gamePath.StartsWith("/Game/") ? "TheIsle/Content/" + gamePath["/Game/".Length..] + ".uasset" : gamePath;
        if (!provider.TryLoadPackage(pkgPath, out var pkg))
        {
            Console.WriteLine($"\n[MISSING] {gamePath}");
            return;
        }
        var mat = pkg.GetExports().OfType<UMaterialInterface>().FirstOrDefault();
        if (mat == null) return;

        Console.WriteLine($"\n--- {mat.GetPathName()} ({mat.ExportType}) ---");
        UMaterialInterface? cur = mat;
        int depth = 0;
        while (cur != null && depth < 8)
        {
            Console.WriteLine($"  [L{depth}] {cur.GetPathName()} ({cur.ExportType})");
            if (cur is UMaterialInstanceConstant mic)
            {
                if (mic.BasePropertyOverrides != null)
                    Console.WriteLine($"    Overrides: Blend={mic.BasePropertyOverrides.bOverride_BlendMode}:{mic.BasePropertyOverrides.BlendMode}, TwoSided={mic.BasePropertyOverrides.bOverride_TwoSided}:{mic.BasePropertyOverrides.TwoSided}");
                foreach (var tp in mic.TextureParameterValues)
                    Console.WriteLine($"    Tex  '{tp.Name}' => {tp.ParameterValue?.ResolvedObject?.GetPathName()}");
                foreach (var sp in mic.ScalarParameterValues)
                    Console.WriteLine($"    Scl  '{sp.Name}' = {sp.ParameterValue}");
                foreach (var vp in mic.VectorParameterValues)
                    Console.WriteLine($"    Vec  '{vp.Name}' = {vp.ParameterValue}");
                cur = mic.Parent?.Load<UMaterialInterface>();
            }
            else if (cur is UMaterial um)
            {
                Console.WriteLine($"    Master: Blend={um.BlendMode}, TwoSided={um.TwoSided}, RefTexs={um.ReferencedTextures.Count}");
                break;
            }
            else break;
            depth++;
        }
    }

    private static string NormalizeMapPath(string raw)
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
