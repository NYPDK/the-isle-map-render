using CUE4Parse.FileProvider;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Actor;
using CUE4Parse.UE4.Assets.Exports.Component;
using CUE4Parse.UE4.Assets.Exports.Component.Landscape;
using CUE4Parse.UE4.Assets.Exports.Component.SplineMesh;
using CUE4Parse.UE4.Assets.Exports.Component.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Objects;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.Engine;
using CUE4Parse.UE4.Objects.UObject;

namespace IsleMapExtractor;

internal static class DetailProbe
{
    public static int Run(DefaultFileProvider provider, string mapPath)
    {
        var pkg = provider.LoadPackage(mapPath);
        var exports = pkg.GetExports().ToList();
        var world = exports.OfType<UWorld>().First();
        var level = world.PersistentLevel!.Load<ULevel>()!;

        // A. Full landscape material parameters & all 90 referenced textures
        Console.WriteLine("=== A. LANDSCAPE MATERIAL FULL PARAMS ===");
        var proxy0 = exports.OfType<ALandscapeProxy>().First();
        if (proxy0.LandscapeMaterial?.TryLoad<UMaterialInstanceConstant>(out var lmi) == true)
        {
            Console.WriteLine($"MI: {lmi.GetPathName()}");
            Console.WriteLine("All TextureParameters:");
            foreach (var tp in lmi.TextureParameterValues)
                Console.WriteLine($"  {tp.Name} => {tp.ParameterValue?.ResolvedObject?.GetPathName()}");
            Console.WriteLine("All ScalarParameters:");
            foreach (var sp in lmi.ScalarParameterValues)
                Console.WriteLine($"  {sp.Name} = {sp.ParameterValue}");
            Console.WriteLine("All VectorParameters:");
            foreach (var vp in lmi.VectorParameterValues)
                Console.WriteLine($"  {vp.Name} = {vp.ParameterValue}");

            if (lmi.Parent?.TryLoad<UMaterial>(out var master) == true)
            {
                Console.WriteLine($"\nMaster Material: {master.GetPathName()} (ReferencedTextures={master.ReferencedTextures.Count})");
                for (int i = 0; i < master.ReferencedTextures.Count; i++)
                    Console.WriteLine($"  [{i}] {master.ReferencedTextures[i]?.ResolvedObject?.GetPathName()}");
            }
        }

        // B. Inspect River, Lake, Swamp, Mud, BeachSpline, Ocean components & properties in detail
        Console.WriteLine("\n=== B. WATER / RIVER / MUD / BEACH DETAILS ===");
        InspectActorSample(exports, level, "BP_AquaticSurfaceOcean_C");
        InspectActorSample(exports, level, "BP_FlowmapRiverSystem_C");
        InspectActorSample(exports, level, "BP_AquaticSurface_Lake_C");
        InspectActorSample(exports, level, "BP_AquaticSurface_Mud_C");
        InspectActorSample(exports, level, "BP_BeachSpline_C");

        // C. Check Blueprint actor SCS for BPP_PLA_DinosaurTransportationArea_Dressed_C and BP_EdiblePlantsSpawnable_C
        Console.WriteLine("\n=== C. BLUEPRINT / PLA DETAILS ===");
        var plaAssets = provider.Files.Keys
            .Where(k => k.Contains("BPP_PLA_", StringComparison.OrdinalIgnoreCase) && k.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase))
            .OrderBy(k => k)
            .ToList();
        Console.WriteLine($"Found {plaAssets.Count} BPP_PLA_* assets in paks. Sample 5:");
        foreach (var pa in plaAssets.Take(5)) Console.WriteLine($"  {pa}");
        if (plaAssets.Count > 0 && provider.TryLoadPackage(plaAssets[0], out var plaPkg))
        {
            Console.WriteLine($"Exports inside {plaAssets[0]}:");
            foreach (var e in plaPkg.GetExports())
            {
                if (e is UInstancedStaticMeshComponent ism)
                    Console.WriteLine($"  {e.ExportType} '{e.Name}' mesh={ism.GetStaticMesh()?.Name} instances={ism.PerInstanceSMData?.Length ?? 0} loc={ism.RelativeLocation}");
                else if (e is UStaticMeshComponent smc)
                    Console.WriteLine($"  {e.ExportType} '{e.Name}' mesh={smc.GetStaticMesh()?.Name} loc={smc.RelativeLocation}");
                else
                    Console.WriteLine($"  {e.ExportType} '{e.Name}'");
            }
        }

        // Also check one cell containing a BPP_PLA_* actor to see whether its ISMs are inside the cell or inherited from the BP!
        var cellPackages = exports
            .Where(e => e.ExportType.Contains("WorldPartitionRuntimeLevelStreamingCell", StringComparison.OrdinalIgnoreCase) && !e.GetOrDefault("bIsHLOD", false))
            .Select(e => e.GetOrDefault<FPackageIndex?>("LevelStreaming")?.Load())
            .Where(ls => ls != null && ls.TryGetValue(out FSoftObjectPath _, "WorldAsset"))
            .Select(ls => ls!.GetOrDefault<FSoftObjectPath>("WorldAsset").AssetPathName.Text)
            .ToList();

        int foundPlaInCells = 0;
        for (int i = 0; i < cellPackages.Count && foundPlaInCells < 3; i += 7)
        {
            var cp = NormalizePackagePath(cellPackages[i]);
            if (!provider.TryLoadPackage(cp, out var cPkg)) continue;
            var cExps = cPkg.GetExports().ToList();
            foreach (var e in cExps)
            {
                if (e.ExportType.StartsWith("BPP_PLA_", StringComparison.OrdinalIgnoreCase) || e.ExportType.StartsWith("BP_", StringComparison.OrdinalIgnoreCase))
                {
                    if (e.ExportType.StartsWith("BPP_PLA_", StringComparison.OrdinalIgnoreCase))
                    {
                        foundPlaInCells++;
                        var owned = cExps.Where(x => x.Outer?.Name == e.Name).ToList();
                        Console.WriteLine($"\nCell PLA instance: {e.ExportType} '{e.Name}' in {cp}, owned in cell={owned.Count}");
                        foreach (var p in e.Properties.Take(10))
                            Console.WriteLine($"  prop {p.Name} = {p.Tag?.GenericValue}");
                        foreach (var oc in owned.Take(10))
                        {
                            if (oc is UInstancedStaticMeshComponent ism)
                                Console.WriteLine($"  owned {oc.ExportType} '{oc.Name}' mesh={ism.GetStaticMesh()?.Name} insts={ism.PerInstanceSMData?.Length ?? 0} loc={ism.RelativeLocation}");
                            else if (oc is USceneComponent sc)
                                Console.WriteLine($"  owned {oc.ExportType} '{oc.Name}' loc={sc.RelativeLocation} rot={sc.RelativeRotation} scale={sc.RelativeScale3D}");
                        }
                    }
                }
            }
        }

        // D. Check Landscape GrassTypes!
        Console.WriteLine("\n=== D. LANDSCAPE GRASS TYPES ===");
        var lcWithGrass = exports.OfType<ULandscapeComponent>().FirstOrDefault(c => c.GetOrDefault<FPackageIndex[]>("GrassTypes", []).Length > 0);
        if (lcWithGrass != null)
        {
            var gts = lcWithGrass.GetOrDefault<FPackageIndex[]>("GrassTypes", []);
            Console.WriteLine($"Sample component '{lcWithGrass.Name}' has {gts.Length} GrassTypes, GrassData.NumElements={lcWithGrass.GrassData?.NumElements}:");
            foreach (var gt in gts.Take(10))
            {
                var gtObj = gt?.Load();
                if (gtObj == null) continue;
                var varieties = gtObj.GetOrDefault<FStructFallback[]>("GrassVarieties", []);
                var firstMesh = varieties.FirstOrDefault()?.GetOrDefault<FPackageIndex?>("GrassMesh")?.Name;
                var density = varieties.FirstOrDefault()?.GetOrDefault<FStructFallback?>("GrassDensity")?.GetOrDefault("Default", 0f);
                Console.WriteLine($"  GrassType '{gtObj.Name}': varieties={varieties.Length}, firstMesh={firstMesh}");
            }
        }

        return 0;
    }

    private static void InspectActorSample(List<UObject> exports, ULevel level, string clsName)
    {
        var actor = level.Actors.Select(a => a?.Load()).FirstOrDefault(a => a != null && a.ExportType == clsName);
        if (actor == null) return;
        Console.WriteLine($"\n--- {clsName} '{actor.Name}' (Template={actor.Template?.Name}, Class={actor.Class?.Name}) ---");
        foreach (var p in actor.Properties.Take(20))
            Console.WriteLine($"  actor prop {p.Name} = {p.Tag?.GenericValue}");

        var owned = exports.Where(e => e.Outer?.Name == actor.Name).ToList();
        foreach (var oc in owned)
        {
            if (oc is UInstancedStaticMeshComponent ism)
            {
                Console.WriteLine($"  ISM '{oc.Name}': mesh={ism.GetStaticMesh()?.ResolvedObject?.GetPathName()} count={ism.PerInstanceSMData?.Length ?? 0} ovMats=[{string.Join(",", ism.OverrideMaterials.Select(m => m?.ResolvedObject?.GetPathName()))}]");
                foreach (var p in ism.Properties)
                    Console.WriteLine($"    ism prop {p.Name} = {p.Tag?.GenericValue}");
                if (ism.PerInstanceSMData is { Length: > 0 })
                    Console.WriteLine($"    inst[0] loc={ism.PerInstanceSMData[0].TransformData.Translation} rot={ism.PerInstanceSMData[0].TransformData.Rotation} scale={ism.PerInstanceSMData[0].TransformData.Scale3D}");
            }
            else if (oc is USplineMeshComponent spm)
            {
                Console.WriteLine($"  SplineMesh '{oc.Name}': StaticMesh={spm.GetStaticMesh()?.ResolvedObject?.GetPathName()} Template={spm.Template?.GetPathName()} ovMats=[{string.Join(",", spm.OverrideMaterials.Select(m => m?.ResolvedObject?.GetPathName()))}]");
                foreach (var p in spm.Properties)
                    Console.WriteLine($"    prop {p.Name} = {p.Tag?.GenericValue}");
            }
            else if (oc is UStaticMeshComponent smc)
            {
                Console.WriteLine($"  StaticMesh '{oc.Name}': mesh={smc.GetStaticMesh()?.ResolvedObject?.GetPathName()} Template={smc.Template?.GetPathName()} vis={smc.GetOrDefault("bVisible", true)} hid={smc.GetOrDefault("bHiddenInGame", false)} ovMats=[{string.Join(",", smc.OverrideMaterials.Select(m => m?.ResolvedObject?.GetPathName()))}]");
            }
            else if (oc.ExportType == "SplineComponent")
            {
                Console.WriteLine($"  SplineComponent '{oc.Name}': props={string.Join(", ", oc.Properties.Select(p => p.Name))}");
            }
        }

        // Also check the Blueprint CDO / template for PlaneOverWater or spline mesh defaults!
        if (actor.Class?.TryLoad<UStruct>(out var bpClass) == true)
        {
            var bpPkg = bpClass.Owner;
            if (bpPkg != null)
            {
                Console.WriteLine($"  BP package '{bpPkg.Name}' mesh components:");
                foreach (var be in bpPkg.GetExports())
                {
                    if (be is UStaticMeshComponent bsmc)
                        Console.WriteLine($"    BP {be.ExportType} '{be.Name}' mesh={bsmc.GetStaticMesh()?.ResolvedObject?.GetPathName()} mats=[{string.Join(",", bsmc.OverrideMaterials.Select(m => m?.ResolvedObject?.GetPathName()))}]");
                }
            }
        }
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
