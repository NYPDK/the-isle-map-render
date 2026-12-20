using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using CUE4Parse.FileProvider;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Actor;
using CUE4Parse.UE4.Assets.Exports.Component;
using CUE4Parse.UE4.Assets.Exports.Component.SplineMesh;
using CUE4Parse.UE4.Assets.Exports.Component.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.FastGeoStreaming;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.Engine;
using CUE4Parse.UE4.Objects.UObject;

namespace IsleMapExtractor;

public sealed class WorldExtractor
{
    private readonly DefaultFileProvider _provider;
    private readonly string _mapPath;
    private readonly string _outDir;
    private readonly int _maxTexSize;
    private readonly int _landscapeTexSize;
    private readonly int _maxCells;
    private readonly bool _includeGrass;

    private readonly Dictionary<string, ulong> _stats = new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<BpScsTemplateComp>> _bpScsCache = new(StringComparer.OrdinalIgnoreCase);

    private FileStream? _instFs;
    private BinaryWriter? _instBw;
    private FileStream? _ovFs;
    private BinaryWriter? _ovBw;
    private ulong _instanceCount;
    private ulong _overrideCount;

    private static readonly string[] IgnoredMeshSubstrings =
    [
        "SM_InsideBox",
        "SM_River_PlaneUnder",
        "SM_River_Volume",
        "EditorCube",
        "EditorSphere",
        "EditorPlane",
        "EditorCylinder",
        "EditorCone",
        "S_Actor",
        "Collision",
        "BlockingVolume",
        "Trigger",
        "PostProcess",
        "KillZ",
        "CameraBlock",
        "AudioBox",
        "NavLink",
        "Debug",
        "Placeholder"
    ];

    public WorldExtractor(
        DefaultFileProvider provider,
        string mapPath,
        string outDir,
        int maxTexSize = 1024,
        int landscapeTexSize = 2048,
        int maxCells = -1,
        bool includeGrass = true)
    {
        _provider = provider;
        _mapPath = mapPath;
        _outDir = outDir;
        _maxTexSize = maxTexSize;
        _landscapeTexSize = landscapeTexSize;
        _maxCells = maxCells;
        _includeGrass = includeGrass;
    }

    public int Extract()
    {
        var sw = Stopwatch.StartNew();
        Directory.CreateDirectory(_outDir);

        var registry = new AssetRegistry(_provider, _outDir, _maxTexSize, _landscapeTexSize);

        _instFs = new FileStream(Path.Combine(_outDir, "instances.bin"), FileMode.Create, FileAccess.Write, FileShare.None, 262144);
        _instBw = new BinaryWriter(_instFs);
        _ovFs = new FileStream(Path.Combine(_outDir, "material_overrides.u32"), FileMode.Create, FileAccess.Write, FileShare.None, 131072);
        _ovBw = new BinaryWriter(_ovFs);

        try
        {
            Console.WriteLine($"[Extract] Loading persistent map: {_mapPath}");
            var mainPkg = _provider.LoadPackage(_mapPath);
            var mainExports = mainPkg.GetExports().ToList();

            // 1. Extract full stitched landscape (8129x8129) + biome textures + optional grass
            var landscapeManifest = LandscapeExtractor.Extract(
                _provider, mainExports, registry, _outDir, _includeGrass, EmitInstance,
                out var worldMin, out var worldMax, out var landMin, out var landMax, out var grassEmitted);
            IncStat("grass_instances", grassEmitted);

            // 2. Collect all non-HLOD World Partition cell paths BEFORE discarding mainPkg exports
            var cellPaths = new List<string>();
            int hlodSkipped = 0;
            foreach (var e in mainExports)
            {
                if (!e.ExportType.Contains("WorldPartitionRuntimeLevelStreamingCell", StringComparison.OrdinalIgnoreCase))
                    continue;
                if (e.GetOrDefault("bIsHLOD", false))
                {
                    hlodSkipped++;
                    continue;
                }
                var lsObj = e.GetOrDefault<FPackageIndex?>("LevelStreaming")?.Load();
                if (lsObj != null && lsObj.TryGetValue(out FSoftObjectPath wa, "WorldAsset"))
                    cellPaths.Add(wa.AssetPathName.Text);
            }
            IncStat("wp_cells_total", (ulong)cellPaths.Count);
            IncStat("wp_hlod_cells_skipped", (ulong)hlodSkipped);
            Console.WriteLine($"[Extract] World Partition: {cellPaths.Count:N0} gameplay cells ({hlodSkipped:N0} HLOD cells skipped).");

            // 3. Extract PersistentLevel actors (Ocean, Lakes, Swamps, Rivers, Mud, Beaches, static/BP props; skipping WorldPartitionHLOD)
            Program.Progress("Collecting water and structures");
            Console.WriteLine("[Extract] Processing PersistentLevel (water bodies, rivers, mud, beaches, persistent props)...");
            ExtractExportsFromPackage(mainExports, registry, isPersistentLevel: true);

            // Release main map exports from memory before iterating thousands of cells
            mainExports.Clear();
            mainPkg = null!;
            registry.ClearTransientCaches();
            GC.Collect(2, GCCollectionMode.Forced, true);

            // 4. Stream through all non-HLOD World Partition cells
            int targetCells = _maxCells > 0 ? Math.Min(_maxCells, cellPaths.Count) : cellPaths.Count;
            Console.WriteLine($"[Extract] Streaming {targetCells:N0} World Partition cells...");
            int cellsProcessed = 0;
            int cellsFailed = 0;

            for (int i = 0; i < targetCells; i++)
            {
                Program.Progress("Processing map cells", i, targetCells);
                var normPath = NormalizeMapPath(cellPaths[i]);
                try
                {
                    if (_provider.TryLoadPackage(normPath, out var cellPkg))
                    {
                        var cellExports = cellPkg.GetExports().ToList();
                        ExtractExportsFromPackage(cellExports, registry, isPersistentLevel: false);
                        cellsProcessed++;
                    }
                    else
                    {
                        cellsFailed++;
                    }
                }
                catch
                {
                    cellsFailed++;
                }

                if ((i + 1) % 250 == 0 || i + 1 == targetCells)
                {
                    registry.ClearTransientCaches();
                    var memMb = GC.GetTotalMemory(false) / (1024.0 * 1024.0);
                    Console.WriteLine(
                        $"  [{i + 1,4}/{targetCells}] {100.0 * (i + 1) / targetCells,5:F1}% | " +
                        $"insts={_instanceCount:N0} | meshes={registry.StaticMeshCount:N0} | splines={registry.SplineMeshCount:N0} | " +
                        $"mats={registry.MaterialCount:N0} | tex={registry.TextureCount:N0} | heap={memMb:F0} MB | {sw.Elapsed:mm\\:ss}");
                    if (memMb > 1200.0)
                    {
                        GC.Collect(2, GCCollectionMode.Optimized, false);
                    }
                }
            }

            Program.Progress("Saving scene data", step: 3);
            IncStat("wp_cells_processed", (ulong)cellsProcessed);
            IncStat("wp_cells_failed", (ulong)cellsFailed);
            IncStat("nanite_fallbacks", registry.NaniteFallbackUsed);
            IncStat("failed_meshes", registry.FailedMeshes);
            IncStat("failed_textures", registry.FailedTextures);

            _instBw.Flush();
            _ovBw.Flush();

            // 5. Write materials.json, meshes.json, textures.json & manifest.json
            var jsonOpts = new JsonSerializerOptions { WriteIndented = true };
            File.WriteAllText(
                Path.Combine(_outDir, "materials.json"),
                JsonSerializer.Serialize(registry.Materials, jsonOpts));
            File.WriteAllText(
                Path.Combine(_outDir, "meshes.json"),
                JsonSerializer.Serialize(registry.GetMeshCatalog(), jsonOpts));
            File.WriteAllText(
                Path.Combine(_outDir, "textures.json"),
                JsonSerializer.Serialize(registry.GetTextureCatalog(), jsonOpts));

            var manifest = new SceneManifestJson
            {
                FormatVersion = SceneConstants.FormatVersion,
                MapPath = _mapPath,
                ExtractedAtUtc = DateTime.UtcNow.ToString("O"),
                WorldMin = [worldMin.X, worldMin.Y, worldMin.Z],
                WorldMax = [worldMax.X, worldMax.Y, worldMax.Z],
                LandMin = [landMin.X, landMin.Y, landMin.Z],
                LandMax = [landMax.X, landMax.Y, landMax.Z],
                StaticMeshCount = registry.StaticMeshCount,
                SplineMeshCount = registry.SplineMeshCount,
                MaterialCount = registry.MaterialCount,
                TextureCount = registry.TextureCount,
                InstanceCount = _instanceCount,
                MaterialOverrideCount = _overrideCount,
                Landscape = landscapeManifest,
                Stats = _stats
            };

            File.WriteAllText(
                Path.Combine(_outDir, "manifest.json"),
                JsonSerializer.Serialize(manifest, jsonOpts));

            Console.WriteLine($"\n[Extract] DONE in {sw.Elapsed:hh\\:mm\\:ss}!");
            Console.WriteLine($"  Instances:     {_instanceCount:N0}");
            Console.WriteLine($"  StaticMeshes:  {registry.StaticMeshCount:N0} (Nanite fallbacks: {registry.NaniteFallbackUsed:N0})");
            Console.WriteLine($"  SplineMeshes:  {registry.SplineMeshCount:N0}");
            Console.WriteLine($"  Materials:     {registry.MaterialCount:N0}");
            Console.WriteLine($"  Textures:      {registry.TextureCount:N0}");
            foreach (var kv in _stats.OrderBy(k => k.Key))
                Console.WriteLine($"  stat.{kv.Key}: {kv.Value:N0}");
            return 0;
        }
        finally
        {
            _instBw?.Dispose();
            _instFs?.Dispose();
            _ovBw?.Dispose();
            _ovFs?.Dispose();
        }
    }

    private void ExtractExportsFromPackage(List<UObject> exports, AssetRegistry registry, bool isPersistentLevel)
    {
        // Build quick map of HLOD & non-renderable actor names (Landscape proxies, Sky, Fog, WorldBounds)
        var skippedActors = new HashSet<string>(StringComparer.Ordinal);
        var actorWaterKinds = new Dictionary<string, WaterKind>(StringComparer.Ordinal);
        var instantiatedTemplatesByActor = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);

        foreach (var exp in exports)
        {
            var cls = exp.ExportType;
            if (cls.Contains("HLOD", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("LandscapeStreamingProxy", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("LandscapeNanite", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("LandscapeMeshProxy", StringComparison.OrdinalIgnoreCase) ||
                cls.Equals("Landscape", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Ultra_Dynamic_Sky", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Ultra_Dynamic_Weather", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("WorldBounds", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("SkySphere", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("VolumetricCloud", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("HallucinationFog", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("WeatherBlock", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("WaterTileInclusion", StringComparison.OrdinalIgnoreCase))
            {
                skippedActors.Add(exp.Name);
            }
            else if (cls == "BP_AquaticSurfaceOcean_C") actorWaterKinds[exp.Name] = WaterKind.Ocean;
            else if (cls == "BP_AquaticSurface_Lake_C") actorWaterKinds[exp.Name] = WaterKind.Lake;
            else if (cls == "BP_AquaticSurface_Lake_Swamp_C") actorWaterKinds[exp.Name] = WaterKind.Swamp;
            else if (cls == "BP_FlowmapRiverSystem_C") actorWaterKinds[exp.Name] = WaterKind.River;
            else if (cls == "BP_AquaticSurface_Mud_C") actorWaterKinds[exp.Name] = WaterKind.Mud;
            else if (cls == "BP_BeachSpline_C") actorWaterKinds[exp.Name] = WaterKind.BeachFoam;

            // Track which template components already exist as serialized exports under each actor
            if (exp is UActorComponent && exp.Outer != null)
            {
                var outerName = exp.Outer.Name.Text;
                if (!instantiatedTemplatesByActor.TryGetValue(outerName, out var set))
                {
                    set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    instantiatedTemplatesByActor[outerName] = set;
                }
                set.Add(exp.Name);
                if (exp.Template != null) set.Add(exp.Template.Name.Text);
            }
        }

        // Cache computed world transforms per USceneComponent in this package
        var worldTfCache = new Dictionary<UObject, (FTransform Tf, Affine3D Mat)>();

        // 1. Extract FastGeoContainers (UE 5.6 primary static & instanced geometry store!)
        foreach (var exp in exports)
        {
            if (exp is not UFastGeoContainer fg) continue;
            IncStat("fastgeo_containers", 1);

            foreach (var cluster in fg.ComponentClusters ?? [])
            {
                // Static meshes inside FastGeo
                foreach (var smc in cluster.StaticMeshComponents)
                {
                    if (!smc.bVisible) continue;
                    var pDesc = smc.SceneProxyDesc?.PrimitiveSceneProxyDesc;
                    if (pDesc != null && (pDesc.bIsHidden || !pDesc.bRenderInMainPass || pDesc.bOwnerNoSee || pDesc.bVisibleInSceneCaptureOnly))
                        continue;

                    var smIdx = smc.SceneProxyDesc?.StaticMeshSceneProxyDesc?.StaticMesh;
                    if (smIdx == null || smIdx.IsNull) continue;
                    var sm = smIdx.Load<UStaticMesh>();
                    if (sm == null || IsIgnoredMesh(sm.GetPathName())) continue;

                    if (!registry.TryRegisterStaticMesh(sm, out var reg)) continue;
                    var worldMat = Affine3D.FromFTransform(smc.WorldTransform);
                    if (!worldMat.IsFiniteAndNonDegenerate()) continue;

                    var (ovOff, ovCnt, ovFoliage, ovWater, ovAllSkip) = WriteMaterialOverrides(smc.OverrideMaterials, registry, WaterKind.None);
                    if (ovAllSkip || (ovCnt == 0 && reg.AllSkipRender)) continue;
                    bool isWater = reg.HasWaterMat || ovWater;
                    if (!isWater && IsAbsurdSkyScale(worldMat)) continue;
                    bool castShadow = !isWater && (pDesc?.CastShadow ?? true);
                    EmitMeshInstance(reg.Id, ovOff, ovCnt, worldMat, castShadow, isWater, !isWater && (reg.HasFoliageMat || ovFoliage));
                    IncStat("fastgeo_static_instances", 1);
                }

                // Instanced static meshes inside FastGeo
                foreach (var ismc in cluster.InstancedStaticMeshComponents)
                {
                    if (!ismc.bVisible || ismc.PerInstanceSMData is not { Length: > 0 }) continue;
                    var pDesc = ismc.SceneProxyDesc?.PrimitiveSceneProxyDesc;
                    if (pDesc != null && (pDesc.bIsHidden || !pDesc.bRenderInMainPass || pDesc.bOwnerNoSee || pDesc.bVisibleInSceneCaptureOnly))
                        continue;

                    var smIdx = ismc.SceneProxyDesc?.StaticMeshSceneProxyDesc?.StaticMesh;
                    if (smIdx == null || smIdx.IsNull) continue;
                    var sm = smIdx.Load<UStaticMesh>();
                    if (sm == null || IsIgnoredMesh(sm.GetPathName())) continue;

                    if (!registry.TryRegisterStaticMesh(sm, out var reg)) continue;
                    var compWorld = Affine3D.FromFTransform(ismc.WorldTransform);
                    var (ovOff, ovCnt, ovFoliage, ovWater, ovAllSkip) = WriteMaterialOverrides(ismc.OverrideMaterials, registry, WaterKind.None);
                    if (ovAllSkip || (ovCnt == 0 && reg.AllSkipRender)) continue;
                    bool isWater = reg.HasWaterMat || ovWater;
                    bool castShadow = !isWater && (pDesc?.CastShadow ?? true);

                    foreach (var inst in ismc.PerInstanceSMData)
                    {
                        var instLocal = Affine3D.FromFTransform(inst.TransformData);
                        var worldMat = Affine3D.Multiply(compWorld, instLocal);
                        if (!worldMat.IsFiniteAndNonDegenerate()) continue;
                        if (!isWater && IsAbsurdSkyScale(worldMat)) continue;
                        EmitMeshInstance(reg.Id, ovOff, ovCnt, worldMat, castShadow, isWater, !isWater && (reg.HasFoliageMat || ovFoliage));
                        IncStat("fastgeo_ism_instances", 1);
                    }
                }
            }
            // Deliberately skip fg.HLODs!
        }

        // 2. Extract regular UStaticMeshComponent, UInstancedStaticMeshComponent, USplineMeshComponent
        foreach (var exp in exports)
        {
            if (exp is not UStaticMeshComponent smc) continue;
            if (exp.ExportType.Contains("HLOD", StringComparison.OrdinalIgnoreCase) ||
                exp.ExportType.Contains("LandscapeNanite", StringComparison.OrdinalIgnoreCase) ||
                exp.ExportType.Contains("LandscapeMeshProxy", StringComparison.OrdinalIgnoreCase))
                continue;
            var outerName = exp.Outer?.Name.Text;
            if (outerName != null && skippedActors.Contains(outerName)) continue;

            // Check actor-level visibility & water kind
            WaterKind forcedWater = WaterKind.None;
            if (outerName != null && actorWaterKinds.TryGetValue(outerName, out var wk))
                forcedWater = wk;

            if (exp.Outer != null && exp.Outer.TryLoad<UObject>(out var ownerActor))
            {
                if (ownerActor is ALandscapeProxy) continue;
                if (ownerActor.GetOrDefault("bHidden", false) && forcedWater == WaterKind.None)
                    continue;
            }

            // Skip River under-planes & trigger volumes & postprocess boxes explicitly
            if (forcedWater == WaterKind.River && (exp.Name.Contains("PostProcess", StringComparison.OrdinalIgnoreCase) || exp.Name.Contains("-16") || exp.Name.Contains("-20")))
                continue;

            // Component visibility check (respecting Template inheritance!)
            if (!IsComponentVisible(smc, forcedWater)) continue;

            // Resolve StaticMesh walking Template chain!
            var mesh = ResolveStaticMesh(smc);
            if (mesh == null) continue;
            var meshPath = mesh.GetPathName();
            if (IsIgnoredMesh(meshPath)) continue;

            // Resolve OverrideMaterials walking Template chain
            var ovMats = ResolveOverrideMaterials(smc);
            bool castShadow = ResolveBoolProp(smc, "CastShadow", forcedWater == WaterKind.None);
            if (forcedWater != WaterKind.None) castShadow = false;

            var compWorld = ComputeComponentWorldTransform(smc, worldTfCache);

            if (smc is UInstancedStaticMeshComponent ismc)
            {
                var instances = ismc.GetInstances();
                if (instances == null || instances.Length == 0) continue;
                if (!registry.TryRegisterStaticMesh(mesh, out var reg)) continue;

                var (ovOff, ovCnt, ovFoliage, ovWater, ovAllSkip) = WriteMaterialOverrides(ovMats, registry, forcedWater);
                if (ovAllSkip || (ovCnt == 0 && reg.AllSkipRender)) continue;
                bool isWater = forcedWater != WaterKind.None || reg.HasWaterMat || ovWater;
                if (isWater) castShadow = false;
                bool isFoliage = !isWater && (reg.HasFoliageMat || ovFoliage || exp.ExportType.Contains("Foliage", StringComparison.OrdinalIgnoreCase));

                foreach (var inst in instances)
                {
                    var instLocal = Affine3D.FromFTransform(inst.TransformData);
                    var worldMat = Affine3D.Multiply(compWorld, instLocal);
                    if (!worldMat.IsFiniteAndNonDegenerate()) continue;
                    if (!isWater && IsAbsurdSkyScale(worldMat)) continue;
                    EmitMeshInstance(reg.Id, ovOff, ovCnt, worldMat, castShadow, isWater, isFoliage);
                }

                string statKey = forcedWater != WaterKind.None
                    ? $"water_{forcedWater.ToString().ToLowerInvariant()}_instances"
                    : (exp.ExportType.Contains("Foliage", StringComparison.OrdinalIgnoreCase) ? "foliage_ism_instances" : "ism_instances");
                IncStat(statKey, (ulong)instances.Length);
            }
            else if (smc is USplineMeshComponent splineComp)
            {
                if (!compWorld.IsFiniteAndNonDegenerate()) continue;
                var (ovOff, ovCnt, ovFoliage, ovWater, ovAllSkip) = WriteMaterialOverrides(ovMats, registry, forcedWater);
                if (ovAllSkip) continue;
                if (!registry.TryRegisterSplineMesh(splineComp, mesh, forcedWater, out var splineMeshId, out var sFoliage, out var sWater))
                    continue;

                bool isWater = forcedWater != WaterKind.None || sWater || ovWater;
                bool isRoadDecal = meshPath.Contains("Dirt_Road", StringComparison.OrdinalIgnoreCase)
                    || (ovMats?.Any(m => m != null && (m.Name.Contains("DirtRoad", StringComparison.OrdinalIgnoreCase) || m.Name.Contains("Road_Gravel", StringComparison.OrdinalIgnoreCase))) ?? false);
                if (isWater || isRoadDecal) castShadow = false;
                bool isFoliage = !isWater && (sFoliage || ovFoliage);
                EmitMeshInstance(splineMeshId, ovOff, ovCnt, compWorld, castShadow, isWater, isFoliage);
                IncStat(forcedWater != WaterKind.None ? $"water_{forcedWater.ToString().ToLowerInvariant()}_splines" : "spline_meshes", 1);
            }
            else
            {
                if (!compWorld.IsFiniteAndNonDegenerate()) continue;
                if (!registry.TryRegisterStaticMesh(mesh, out var reg)) continue;

                var (ovOff, ovCnt, ovFoliage, ovWater, ovAllSkip) = WriteMaterialOverrides(ovMats, registry, forcedWater);
                if (ovAllSkip || (ovCnt == 0 && reg.AllSkipRender)) continue;
                bool isWater = forcedWater != WaterKind.None || reg.HasWaterMat || ovWater;
                if (!isWater && IsAbsurdSkyScale(compWorld)) continue;
                if (isWater) castShadow = false;
                bool isFoliage = !isWater && (reg.HasFoliageMat || ovFoliage);
                EmitMeshInstance(reg.Id, ovOff, ovCnt, compWorld, castShadow, isWater, isFoliage);
                IncStat(forcedWater != WaterKind.None ? $"water_{forcedWater.ToString().ToLowerInvariant()}_meshes" : "static_mesh_components", 1);
            }
        }

        // 3. Blueprint / Packed Level Actor (BPP_PLA_*_C, BP_*_C) SCS template expansion!
        // Catches any BP actors whose SimpleConstructionScript StaticMesh/ISM components weren't serialized into the cell.
        foreach (var exp in exports)
        {
            if (exp is UActorComponent || exp is UWorld || exp is ULevel) continue;
            var cls = exp.ExportType;
            if (!cls.EndsWith("_C", StringComparison.Ordinal)) continue;
            if (skippedActors.Contains(exp.Name)) continue;
            if (actorWaterKinds.ContainsKey(exp.Name)) continue; // Already handled above
            if (exp.GetOrDefault("bHidden", false)) continue;

            // Skip known non-visual gameplay BPs and level script actors
            if (cls.Contains("Sound", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("AmbZone", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Audio", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("SpawnBounds", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("AIZone", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Thermal", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Music", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("PoolManager", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Sky", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Cloud", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Weather", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("Fog", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("RiverPP", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("FluidController", StringComparison.OrdinalIgnoreCase) ||
                cls.Contains("WorldBounds", StringComparison.OrdinalIgnoreCase) ||
                cls.StartsWith("Gateway", StringComparison.OrdinalIgnoreCase))
                continue;

            var scsComps = GetBlueprintScsComponents(exp);
            if (scsComps.Count == 0) continue;

            var rootComp = exp.GetOrDefault<FPackageIndex?>("RootComponent")?.Load<USceneComponent>();
            var actorWorld = rootComp != null ? ComputeComponentWorldTransform(rootComp, worldTfCache) : Affine3D.Identity;
            if (!actorWorld.IsFiniteAndNonDegenerate()) continue;

            instantiatedTemplatesByActor.TryGetValue(exp.Name, out var alreadyInCell);

            foreach (var tmpl in scsComps)
            {
                if (alreadyInCell != null &&
                    (alreadyInCell.Contains(tmpl.TemplateName) || alreadyInCell.Contains(tmpl.VarName)))
                    continue; // Already serialized as an export in the cell!

                if (!registry.TryRegisterStaticMesh(tmpl.Mesh, out var reg)) continue;
                var compWorld = Affine3D.Multiply(actorWorld, tmpl.RelativeToRoot);
                var (ovOff, ovCnt, ovFoliage, ovWater, ovAllSkip) = WriteMaterialOverrides(tmpl.OverrideMaterials, registry, WaterKind.None);
                if (ovAllSkip || (ovCnt == 0 && reg.AllSkipRender)) continue;
                bool isWater = reg.HasWaterMat || ovWater;
                bool isFoliage = !isWater && (reg.HasFoliageMat || ovFoliage);
                bool castShadow = !isWater && tmpl.CastShadow;

                if (tmpl.InstanceTransforms is { Length: > 0 } instTfs)
                {
                    foreach (var itf in instTfs)
                    {
                        var wm = Affine3D.Multiply(compWorld, itf);
                        if (!wm.IsFiniteAndNonDegenerate()) continue;
                        if (!isWater && IsAbsurdSkyScale(wm)) continue;
                        EmitMeshInstance(reg.Id, ovOff, ovCnt, wm, castShadow, isWater, isFoliage);
                        IncStat("bp_scs_ism_instances", 1);
                    }
                }
                else
                {
                    if (!compWorld.IsFiniteAndNonDegenerate()) continue;
                    if (!isWater && IsAbsurdSkyScale(compWorld)) continue;
                    EmitMeshInstance(reg.Id, ovOff, ovCnt, compWorld, castShadow, isWater, isFoliage);
                    IncStat("bp_scs_static_instances", 1);
                }
            }
        }
    }

    private sealed record BpScsTemplateComp(
        string TemplateName,
        string VarName,
        UStaticMesh Mesh,
        FPackageIndex?[] OverrideMaterials,
        Affine3D RelativeToRoot,
        Affine3D[]? InstanceTransforms,
        bool CastShadow);

    private List<BpScsTemplateComp> GetBlueprintScsComponents(UObject actor)
    {
        var clsKey = actor.Class?.GetPathName() ?? actor.ExportType;
        if (_bpScsCache.TryGetValue(clsKey, out var cached))
            return cached;

        var list = new List<BpScsTemplateComp>();
        try
        {
            if (actor.Class?.TryLoad<UStruct>(out var bpClass) == true && bpClass.Owner != null)
            {
                // CRITICAL: Never treat the map .umap package itself (e.g. LevelScriptActor Gateway_C) as a Blueprint SCS package!
                if (ReferenceEquals(bpClass.Owner, actor.Owner) ||
                    bpClass.Owner.Name.EndsWith(".umap", StringComparison.OrdinalIgnoreCase) ||
                    bpClass.Owner.Name.Equals(actor.Owner?.Name, StringComparison.OrdinalIgnoreCase))
                {
                    _bpScsCache[clsKey] = list;
                    return list;
                }

                var bpExports = bpClass.Owner.GetExports().ToList();
                var compToParent = new Dictionary<UObject, USceneComponent>();
                var compToVarName = new Dictionary<UObject, string>();
                var scsTemplates = new HashSet<UObject>();

                // Parse SCS_Node hierarchy for parent/child relative transforms & valid SCS component templates
                var scsNodes = bpExports.Where(e => e.ExportType == "SCS_Node").ToList();
                foreach (var node in scsNodes)
                {
                    var varName = node.GetOrDefault<FName>("InternalVariableName").Text;
                    var compTmpl = node.GetOrDefault<FPackageIndex?>("ComponentTemplate")?.Load<USceneComponent>();
                    if (compTmpl != null)
                    {
                        scsTemplates.Add(compTmpl);
                        if (!string.IsNullOrEmpty(varName))
                            compToVarName[compTmpl] = varName;
                    }
                }

                // Wire child SCS_Node -> parent ComponentTemplate
                foreach (var node in scsNodes)
                {
                    var parentComp = node.GetOrDefault<FPackageIndex?>("ComponentTemplate")?.Load<USceneComponent>();
                    if (parentComp == null) continue;
                    var childNodes = node.GetOrDefault<FPackageIndex?[]>("ChildNodes", []);
                    foreach (var cnRef in childNodes)
                    {
                        var cn = cnRef?.Load();
                        var childComp = cn?.GetOrDefault<FPackageIndex?>("ComponentTemplate")?.Load<USceneComponent>();
                        if (childComp != null)
                            compToParent[childComp] = parentComp;
                    }
                }

                foreach (var be in bpExports)
                {
                    if (be is not UStaticMeshComponent smc) continue;
                    // Only expand true SCS template components (never stray map/CDO components)
                    if (scsTemplates.Count > 0 && !scsTemplates.Contains(smc)) continue;
                    if (be.ExportType.Contains("HLOD", StringComparison.OrdinalIgnoreCase) ||
                        be.ExportType.Contains("Landscape", StringComparison.OrdinalIgnoreCase)) continue;
                    if (!IsComponentVisible(smc, WaterKind.None)) continue;

                    var sm = ResolveStaticMesh(smc);
                    if (sm == null || IsIgnoredMesh(sm.GetPathName())) continue;

                    // Compute relative transform up to root within the BP
                    var chain = new List<USceneComponent>();
                    USceneComponent? cur = smc;
                    var guard = new HashSet<UObject>();
                    while (cur != null && guard.Add(cur))
                    {
                        chain.Add(cur);
                        if (compToParent.TryGetValue(cur, out var p)) cur = p;
                        else cur = cur.AttachParent?.Load<USceneComponent>();
                    }
                    // Exclude the actor's DefaultSceneRoot itself (since actorWorld already applies RootComponent's transform)
                    var rel = Affine3D.Identity;
                    for (int i = chain.Count - 1; i >= 0; i--)
                    {
                        var c = chain[i];
                        if (i == chain.Count - 1 && (c.Name.StartsWith("DefaultSceneRoot", StringComparison.OrdinalIgnoreCase) || c.Name == "Root"))
                            continue;
                        rel = Affine3D.Multiply(rel, Affine3D.FromFTransform(c.GetRelativeTransform()));
                    }

                    Affine3D[]? instTfs = null;
                    if (smc is UInstancedStaticMeshComponent ismc)
                    {
                        var insts = ismc.GetInstances();
                        if (insts == null || insts.Length == 0) continue;
                        instTfs = new Affine3D[insts.Length];
                        for (int k = 0; k < insts.Length; k++)
                            instTfs[k] = Affine3D.FromFTransform(insts[k].TransformData);
                    }

                    var varName = compToVarName.TryGetValue(smc, out var vn) ? vn : smc.Name.Replace("_GEN_VARIABLE", "");
                    list.Add(new BpScsTemplateComp(
                        smc.Name,
                        varName,
                        sm,
                        ResolveOverrideMaterials(smc),
                        rel,
                        instTfs,
                        ResolveBoolProp(smc, "CastShadow", true)));
                }
            }
        }
        catch
        {
            // Ignore malformed blueprint packages
        }

        _bpScsCache[clsKey] = list;
        return list;
    }

    private Affine3D ComputeComponentWorldTransform(USceneComponent comp, Dictionary<UObject, (FTransform Tf, Affine3D Mat)> cache)
    {
        if (cache.TryGetValue(comp, out var cached)) return cached.Mat;

        var chain = new List<USceneComponent>();
        USceneComponent? cur = comp;
        var visited = new HashSet<UObject>();
        while (cur != null && visited.Add(cur))
        {
            chain.Add(cur);
            cur = cur.AttachParent?.Load<USceneComponent>();
        }

        var worldTf = FTransform.Identity;
        var worldMat = Affine3D.Identity;
        for (int i = chain.Count - 1; i >= 0; i--)
        {
            var c = chain[i];
            if (cache.TryGetValue(c, out var cWorld))
            {
                worldTf = cWorld.Tf;
                worldMat = cWorld.Mat;
                continue;
            }

            var localTf = c.GetRelativeTransform();
            localTf.Rotation.Normalize();
            var localMat = Affine3D.FromFTransform(localTf);

            bool absLoc = c.GetOrDefault("bAbsoluteLocation", false);
            bool absRot = c.GetOrDefault("bAbsoluteRotation", false);
            bool absScale = c.GetOrDefault("bAbsoluteScale", false);

            if (!absLoc && !absRot && !absScale)
            {
                // Standard Unreal composition: child applied first, then parent
                worldMat = Affine3D.Multiply(worldMat, localMat);
                worldTf = localTf * worldTf;
                worldTf.Rotation.Normalize();
            }
            else
            {
                // Exact Unreal Engine USceneComponent::CalcNewComponentToWorld_GeneralCase:
                // Start from standard composed transform, then replace any absolute component(s)
                var composed = localTf * worldTf;
                if (absLoc) composed.Translation = localTf.Translation;
                if (absRot) composed.Rotation = localTf.Rotation;
                if (absScale) composed.Scale3D = localTf.Scale3D;
                composed.Rotation.Normalize();
                worldTf = composed;
                worldMat = Affine3D.FromFTransform(worldTf);
            }

            cache[c] = (worldTf, worldMat);
        }
        return worldMat;
    }

    private (uint Offset, ushort Count, bool HasFoliage, bool HasWater, bool AllSkipRender) WriteMaterialOverrides(
        FPackageIndex?[]? overrides,
        AssetRegistry registry,
        WaterKind forcedWater)
    {
        if (overrides == null || overrides.Length == 0)
            return (SceneConstants.InvalidId, 0, false, forcedWater != WaterKind.None, false);

        bool anyNonNull = false;
        var matIds = new uint[overrides.Length];
        bool hasFoliage = false;
        bool hasWater = forcedWater != WaterKind.None;
        int validCount = 0;
        int skipCount = 0;

        for (int i = 0; i < overrides.Length; i++)
        {
            var mRef = overrides[i];
            if (mRef != null && !mRef.IsNull && mRef.TryLoad<UMaterialInterface>(out var matObj))
            {
                var id = registry.RegisterMaterial(matObj, forcedWater);
                matIds[i] = id;
                if (id != SceneConstants.InvalidId)
                {
                    anyNonNull = true;
                    validCount++;
                    var entry = registry.Materials[(int)id];
                    if (entry.SkipRender) skipCount++;
                    if (entry.IsFoliage) hasFoliage = true;
                    if (entry.WaterKind != 0) hasWater = true;
                }
            }
            else
            {
                matIds[i] = SceneConstants.InvalidId;
            }
        }

        bool allSkip = validCount > 0 && skipCount == validCount;
        if (!anyNonNull) return (SceneConstants.InvalidId, 0, false, hasWater, false);

        uint offset = (uint)_overrideCount;
        foreach (var id in matIds) _ovBw!.Write(id);
        _overrideCount += (ulong)matIds.Length;
        return (offset, (ushort)Math.Min(matIds.Length, ushort.MaxValue), hasFoliage, hasWater, allSkip);
    }

    private static bool IsAbsurdSkyScale(in Affine3D m)
    {
        double sx2 = m.M00 * m.M00 + m.M10 * m.M10 + m.M20 * m.M20;
        double sy2 = m.M01 * m.M01 + m.M11 * m.M11 + m.M21 * m.M21;
        return sx2 > 1e8 || sy2 > 1e8; // scale factor > 10,000x (sky domes / volumetric fog boxes)
    }

    private void EmitMeshInstance(
        uint meshId,
        uint overrideOffset,
        ushort overrideCount,
        in Affine3D world,
        bool castShadow,
        bool isWater,
        bool isFoliage)
    {
        ushort flags = 0;
        if (castShadow) flags |= SceneConstants.FlagCastShadow;
        if (isWater) flags |= SceneConstants.FlagIsWater;
        if (isFoliage) flags |= SceneConstants.FlagIsFoliage;
        if (world.Determinant3x3() < 0.0) flags |= SceneConstants.FlagNegativeDet;

        EmitInstance(new InstanceRecordBin
        {
            MeshId = meshId,
            OverrideOffset = overrideOffset,
            OverrideCount = overrideCount,
            Flags = flags,
            R00 = (float)world.M00, R01 = (float)world.M01, R02 = (float)world.M02, R03 = (float)world.M03,
            R10 = (float)world.M10, R11 = (float)world.M11, R12 = (float)world.M12, R13 = (float)world.M13,
            R20 = (float)world.M20, R21 = (float)world.M21, R22 = (float)world.M22, R23 = (float)world.M23,
        });
    }

    private void EmitInstance(InstanceRecordBin rec)
    {
        var span = MemoryMarshal.CreateReadOnlySpan(ref rec, 1);
        _instBw!.Write(MemoryMarshal.AsBytes(span));
        _instanceCount++;
    }

    private static UStaticMesh? ResolveStaticMesh(UStaticMeshComponent comp)
    {
        UObject? cur = comp;
        for (int i = 0; i < 8 && cur != null; i++)
        {
            if (cur is UStaticMeshComponent smc)
            {
                var idx = smc.GetStaticMesh();
                if (!idx.IsNull && idx.TryLoad<UStaticMesh>(out var m))
                    return m;
            }
            cur = cur.Template?.Load();
        }
        return null;
    }

    private static FPackageIndex?[] ResolveOverrideMaterials(UStaticMeshComponent comp)
    {
        if (comp.OverrideMaterials is { Length: > 0 } direct && direct.Any(x => x != null && !x.IsNull))
            return direct;

        UObject? cur = comp.Template?.Load();
        for (int i = 0; i < 6 && cur != null; i++)
        {
            if (cur is UStaticMeshComponent smc && smc.OverrideMaterials is { Length: > 0 } tmplMats && tmplMats.Any(x => x != null && !x.IsNull))
                return tmplMats;
            cur = cur.Template?.Load();
        }
        return comp.OverrideMaterials ?? [];
    }

    private static bool IsComponentVisible(UStaticMeshComponent comp, WaterKind forcedWater)
    {
        bool vis = ResolveBoolProp(comp, "bVisible", true);
        bool hidden = ResolveBoolProp(comp, "bHiddenInGame", false);
        bool renderMain = ResolveBoolProp(comp, "bRenderInMainPass", true);
        bool ownerNoSee = ResolveBoolProp(comp, "bOwnerNoSee", false);
        bool captureOnly = ResolveBoolProp(comp, "bVisibleInSceneCaptureOnly", false);
        if (!vis || hidden || !renderMain || ownerNoSee || captureOnly)
            return false;
        return true;
    }

    private static bool ResolveBoolProp(UObject obj, string prop, bool defaultVal)
    {
        UObject? cur = obj;
        for (int i = 0; i < 6 && cur != null; i++)
        {
            if (cur.TryGetValue(out bool v, prop)) return v;
            cur = cur.Template?.Load();
        }
        return defaultVal;
    }

    private static bool IsIgnoredMesh(string path)
    {
        foreach (var kw in IgnoredMeshSubstrings)
            if (path.Contains(kw, StringComparison.OrdinalIgnoreCase))
                return true;
        return false;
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

    private void IncStat(string key, ulong delta)
    {
        if (delta == 0) return;
        _stats[key] = _stats.GetValueOrDefault(key) + delta;
    }
}
