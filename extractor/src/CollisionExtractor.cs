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
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using CUE4Parse.UE4.Assets.Objects;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.Engine;
using CUE4Parse.UE4.Objects.PhysicsEngine;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse_Conversion;
using CUE4Parse_Conversion.Dto;
using CUE4Parse_Conversion.Options;

namespace IsleMapExtractor;

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public struct CollisionInstanceBin
{
    public uint MeshId;
    public ushort Flags;         // bit 0 = negative_det, bit 1 = is_water, bit 2 = is_blocking_volume
    public byte SlopeBehavior;   // 0=Default, 1=Increase, 2=Decrease, 3=Unwalkable
    public byte WaterKind;       // 0=Solid, 1=Ocean, 2=Lake, 3=Swamp, 4=River, 5=Mud
    public float SlopeAngleDeg;
    public uint Reserved;
    public float R00, R01, R02, R03;
    public float R10, R11, R12, R13;
    public float R20, R21, R22, R23;
}

public static class CollisionExtractor
{
    public const uint CollisionMeshMagic = 0x4D4C4349; // "ICLM"
    public const uint CollisionFormatVersion = 1;

    private static readonly ExportOptions NormalMeshOpts = new(
        naniteMeshFormat: ENaniteMeshFormat.NoNanite,
        meshQuality: EMeshQuality.Highest);

    private static readonly ExportOptions NaniteMeshOpts = new(
        naniteMeshFormat: ENaniteMeshFormat.NaniteOnly,
        meshQuality: EMeshQuality.Highest);

    private static readonly HashSet<string> NonBlockingProfiles = new(StringComparer.OrdinalIgnoreCase)
    {
        "NoCollision",
        "OverlapAll",
        "OverlapAllDynamic",
        "IgnoreOnlyPawn",
        "OverlapOnlyPawn",
        "Trigger",
        "UI",
        "WaterBodyCollision",
        "SpecialFoliage",
        "OverlapOnlyBody",
        "StasisOverlaps",
        "ObstacleDetection",
        "CharacterMesh",
        "Ragdoll",
        "Spectator",
        "InterpActor",
    };

    private static readonly HashSet<string> BlockingProfiles = new(StringComparer.OrdinalIgnoreCase)
    {
        "BlockAll",
        "BlockAllDynamic",
        "InvisibleWall",
        "InvisibleWallDynamic",
        "BlockingVolume",
        "StaticMeshComponent",
        "Foliage",
        "Pawn",
        "PhysicsActor",
        "Destructible",
        "Vehicle",
        "CharacterCamera",
        "TinyCollision",
        "SmallCollision",
        "MediumCollision",
        "LargeCollision",
        "SpecialPhysicsActor",
    };

    private static readonly string[] AlwaysSkippedMeshSubstrings =
    [
        "SM_InsideBox",
        "SM_River_PlaneUnder",
        "SM_River_Volume",
        "SM_Ocean_Upper",
        "1M_Cube",
        "SplineEditorMesh",
        "EditorCube",
        "EditorSphere",
        "EditorPlane",
        "EditorCylinder",
        "EditorCone",
        "S_Actor",
        "Trigger",
        "PostProcess",
        "CameraBlock",
        "AudioBox",
        "NavLink",
        "Debug",
        "Placeholder",
        "Dirt_Road",
        "Road_Gravel",
    ];

    public static int Probe(DefaultFileProvider provider, string mapPath)
    {
        var sw = Stopwatch.StartNew();
        Console.WriteLine($"[CollisionProbe] Auditing water & spline components across {mapPath}...");
        var mainPkg = provider.LoadPackage(mapPath);
        var mainExports = mainPkg.GetExports().ToList();

        var cellPaths = new List<string>();
        foreach (var e in mainExports)
        {
            if (!e.ExportType.Contains("WorldPartitionRuntimeLevelStreamingCell", StringComparison.OrdinalIgnoreCase))
                continue;
            if (e.GetOrDefault("bIsHLOD", false)) continue;
            var lsObj = e.GetOrDefault<FPackageIndex?>("LevelStreaming")?.Load();
            if (lsObj != null && lsObj.TryGetValue(out FSoftObjectPath wa, "WorldAsset"))
                cellPaths.Add(wa.AssetPathName.Text);
        }

        var waterCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        var splineCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        var nearSpot = new List<string>();

        void ScanExports(List<UObject> exports, string src)
        {
            var actorClasses = new Dictionary<string, string>(StringComparer.Ordinal);
            var actorHidden = new Dictionary<string, bool>(StringComparer.Ordinal);
            foreach (var exp in exports)
            {
                if (exp is not UActorComponent)
                {
                    actorClasses[exp.Name] = exp.ExportType;
                    if (exp.GetOrDefault("bHidden", false)) actorHidden[exp.Name] = true;
                }
            }

            foreach (var exp in exports)
            {
                if (exp is not UStaticMeshComponent smc) continue;
                var outerName = exp.Outer?.Name.Text ?? "";
                var outerCls = actorClasses.GetValueOrDefault(outerName, exp.Outer?.Load()?.ExportType ?? "?");
                var mesh = ResolveStaticMeshProbe(smc);
                if (mesh == null) continue;
                var meshPath = mesh.GetPathName();
                var meshShort = mesh.Name;

                bool hasWaterPhys = smc.TryGetValue(out FStructFallback biDirect, "BodyInstance")
                    && biDirect.TryGetValue(out FPackageIndex pm, "PhysMaterialOverride")
                    && pm.Name.Contains("Water", StringComparison.OrdinalIgnoreCase);
                string physName = (smc.TryGetValue(out FStructFallback bi2, "BodyInstance") && bi2.TryGetValue(out FPackageIndex pm2, "PhysMaterialOverride"))
                    ? pm2.Name : "-";

                bool isWaterActor = outerCls is "BP_AquaticSurfaceOcean_C" or "BP_AquaticSurface_Lake_C" or "BP_AquaticSurface_Lake_Swamp_C"
                    or "BP_FlowmapRiverSystem_C" or "BP_AquaticSurface_Mud_C" or "BP_BeachSpline_C";
                bool isWaterMesh = meshPath.Contains("AquaticSurface", StringComparison.OrdinalIgnoreCase)
                    || meshPath.Contains("SM_Surface_1x1", StringComparison.OrdinalIgnoreCase)
                    || meshPath.Contains("FlowmapRiver", StringComparison.OrdinalIgnoreCase);

                bool isSpline = smc is USplineMeshComponent;
                if (!isSpline && !isWaterActor && !isWaterMesh && !hasWaterPhys) continue;

                bool hid = smc.GetOrDefault("bHiddenInGame", false);
                bool vis = smc.GetOrDefault("bVisible", true);
                bool actHid = actorHidden.GetValueOrDefault(outerName, false);
                var prof = smc.TryGetValue(out FStructFallback bi3, "BodyInstance")
                    ? bi3.GetOrDefault<FName>("CollisionProfileName").Text : "-";
                if (string.IsNullOrEmpty(prof)) prof = "-";

                var key = $"{(isSpline ? "SPLINE" : smc is UInstancedStaticMeshComponent ? "ISM" : "SMC")} | cls={outerCls} | mesh={meshShort} | prof={prof} | phys={physName} | hid={hid} vis={vis} actHid={actHid}";

                if (isWaterActor || isWaterMesh || hasWaterPhys)
                    waterCounts[key] = waterCounts.GetValueOrDefault(key) + 1;
                if (isSpline)
                    splineCounts[key] = splineCounts.GetValueOrDefault(key) + 1;

                var loc = smc.GetOrDefault("RelativeLocation", FVector.ZeroVector);
                if (loc.X >= 150000 && loc.X <= 170000 && loc.Y >= -90000 && loc.Y <= -70000)
                {
                    nearSpot.Add($"[{src}] {key} | name={exp.Name} | outer={outerName} | loc=({loc.X:F0},{loc.Y:F0},{loc.Z:F0})");
                }
            }
        }

        ScanExports(mainExports, "Persistent");
        for (int i = 0; i < cellPaths.Count; i++)
        {
            var norm = NormalizeMapPath(cellPaths[i]);
            if (provider.TryLoadPackage(norm, out var pkg))
                ScanExports(pkg.GetExports().ToList(), $"cell#{i}");
            if ((i + 1) % 2000 == 0)
                Console.WriteLine($"  scanned {i + 1}/{cellPaths.Count} cells ({sw.Elapsed:mm\\:ss})");
        }

        Console.WriteLine($"\n=== WATER-MATCHED COMPONENTS ({waterCounts.Values.Sum()} total) ===");
        foreach (var kv in waterCounts.OrderByDescending(k => k.Value))
            Console.WriteLine($"  {kv.Value,6}x  {kv.Key}");

        Console.WriteLine($"\n=== ALL SPLINE COMPONENTS ({splineCounts.Values.Sum()} total) ===");
        foreach (var kv in splineCounts.OrderByDescending(k => k.Value).Take(50))
            Console.WriteLine($"  {kv.Value,6}x  {kv.Key}");

        Console.WriteLine($"\n=== NEAR (1500..1700m, -900..-700m) ({nearSpot.Count} hits) ===");
        foreach (var line in nearSpot.Take(30))
            Console.WriteLine($"  {line}");

        return 0;
    }

    private static UStaticMesh? ResolveStaticMeshProbe(UStaticMeshComponent comp)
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

    public static int Extract(DefaultFileProvider provider, string mapPath, string outDir, int maxCells = -1)
    {
        var sw = Stopwatch.StartNew();
        Directory.CreateDirectory(outDir);

        var ctx = new ExtractContext(provider, outDir);
        try
        {
            Console.WriteLine($"[Collision] Loading persistent map: {mapPath}");
            var mainPkg = provider.LoadPackage(mapPath);
            var mainExports = mainPkg.GetExports().ToList();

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
            ctx.IncStat("wp_cells_total", (ulong)cellPaths.Count);
            ctx.IncStat("wp_hlod_cells_skipped", (ulong)hlodSkipped);
            Console.WriteLine($"[Collision] World Partition: {cellPaths.Count:N0} gameplay cells ({hlodSkipped:N0} HLOD skipped).");

            Program.Progress("Collecting water and structures");
            Console.WriteLine("[Collision] Processing PersistentLevel (water bodies, persistent props, volumes)...");
            ctx.ExtractExports(mainExports, isPersistentLevel: true);

            mainExports.Clear();
            mainPkg = null!;
            GC.Collect(2, GCCollectionMode.Forced, true);

            int targetCells = maxCells > 0 ? Math.Min(maxCells, cellPaths.Count) : cellPaths.Count;
            Console.WriteLine($"[Collision] Streaming {targetCells:N0} World Partition cells...");
            int cellsProcessed = 0, cellsFailed = 0;

            for (int i = 0; i < targetCells; i++)
            {
                Program.Progress("Processing map cells", i, targetCells);
                var normPath = NormalizeMapPath(cellPaths[i]);
                try
                {
                    if (provider.TryLoadPackage(normPath, out var cellPkg))
                    {
                        ctx.ExtractExports(cellPkg.GetExports().ToList(), isPersistentLevel: false);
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
                    var memMb = GC.GetTotalMemory(false) / (1024.0 * 1024.0);
                    Console.WriteLine(
                        $"  [{i + 1,4}/{targetCells}] {100.0 * (i + 1) / targetCells,5:F1}% | " +
                        $"meshes={ctx.MeshCount:N0} | solid_insts={ctx.SolidInstanceCount:N0} | water_insts={ctx.WaterInstanceCount:N0} | " +
                        $"heap={memMb:F0} MB | {sw.Elapsed:mm\\:ss}");
                    if (memMb > 1200.0)
                        GC.Collect(2, GCCollectionMode.Optimized, false);
                }
            }

            Program.Progress("Saving scene data", step: 3);
            ctx.IncStat("wp_cells_processed", (ulong)cellsProcessed);
            ctx.IncStat("wp_cells_failed", (ulong)cellsFailed);
            ctx.FinalizeFiles(mapPath, sw.Elapsed);
            return 0;
        }
        finally
        {
            ctx.Dispose();
        }
    }

    private sealed class CollisionMeshData
    {
        public uint Id;
        public uint Flags; // bit 0 = is_water, bit 1 = simple_agggeom, bit 2 = complex_trimesh, bit 3 = primitive_volume
        public byte SlopeBehavior;
        public byte WaterKind;
        public float SlopeAngleDeg;
        public float MinX, MinY, MinZ;
        public float MaxX, MaxY, MaxZ;
        public float[] Verts = [];   // 3 floats per vertex
        public uint[] Indices = [];  // 3 uints per triangle
        public bool DefaultBlocksPawn;
    }

    private sealed record BpScsCollisionComp(
        string TemplateName,
        string VarName,
        uint MeshId,
        byte SlopeBehavior,
        float SlopeAngleDeg,
        Affine3D RelativeToRoot,
        Affine3D[]? InstanceTransforms);

    private sealed class ExtractContext : IDisposable
    {
        private readonly DefaultFileProvider _provider;
        private readonly string _outDir;
        private readonly FileStream _instFs;
        private readonly BinaryWriter _instBw;

        private readonly List<CollisionMeshData> _meshes = [];
        private readonly Dictionary<string, CollisionMeshData?> _solidMeshCache = new(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<string, CollisionMeshData?> _waterMeshCache = new(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<string, List<BpScsCollisionComp>> _bpScsCache = new(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<string, ulong> _stats = new(StringComparer.Ordinal);

        private uint _unitBoxMeshId = uint.MaxValue;
        private uint _unitSphereMeshId = uint.MaxValue;

        public int MeshCount => _meshes.Count;
        public ulong SolidInstanceCount { get; private set; }
        public ulong WaterInstanceCount { get; private set; }

        public ExtractContext(DefaultFileProvider provider, string outDir)
        {
            _provider = provider;
            _outDir = outDir;
            _instFs = new FileStream(Path.Combine(outDir, "instances.bin"), FileMode.Create, FileAccess.Write, FileShare.None, 262144);
            _instBw = new BinaryWriter(_instFs);
        }

        public void Dispose()
        {
            _instBw.Dispose();
            _instFs.Dispose();
        }

        public void IncStat(string key, ulong delta = 1)
        {
            if (delta == 0) return;
            _stats[key] = _stats.GetValueOrDefault(key) + delta;
        }

        public void FinalizeFiles(string mapPath, TimeSpan elapsed)
        {
            _instBw.Flush();

            // Write meshes.bin
            var meshPath = Path.Combine(_outDir, "meshes.bin");
            using (var fs = new FileStream(meshPath, FileMode.Create, FileAccess.Write, FileShare.None, 262144))
            using (var bw = new BinaryWriter(fs))
            {
                bw.Write(CollisionMeshMagic);
                bw.Write(CollisionFormatVersion);
                bw.Write((uint)_meshes.Count);

                foreach (var m in _meshes)
                {
                    bw.Write(m.Flags);
                    bw.Write(m.SlopeBehavior);
                    bw.Write(m.WaterKind);
                    bw.Write((ushort)0);
                    bw.Write(m.SlopeAngleDeg);
                    bw.Write(m.MinX); bw.Write(m.MinY); bw.Write(m.MinZ);
                    bw.Write(m.MaxX); bw.Write(m.MaxY); bw.Write(m.MaxZ);
                    uint vCount = (uint)(m.Verts.Length / 3);
                    uint tCount = (uint)(m.Indices.Length / 3);
                    bw.Write(vCount);
                    bw.Write(tCount);
                    bw.Write(MemoryMarshal.AsBytes(m.Verts.AsSpan()));
                    bw.Write(MemoryMarshal.AsBytes(m.Indices.AsSpan()));
                }
            }

            var manifest = new
            {
                FormatVersion = CollisionFormatVersion,
                MapPath = mapPath,
                ExtractedAtUtc = DateTime.UtcNow.ToString("O"),
                MeshCount = _meshes.Count,
                SolidInstanceCount,
                WaterInstanceCount,
                TotalInstanceCount = SolidInstanceCount + WaterInstanceCount,
                Stats = _stats.OrderBy(kv => kv.Key).ToDictionary(kv => kv.Key, kv => kv.Value),
            };

            File.WriteAllText(
                Path.Combine(_outDir, "manifest.json"),
                JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

            Console.WriteLine($"\n[Collision] DONE in {elapsed:hh\\:mm\\:ss}!");
            Console.WriteLine($"  Collision Meshes: {_meshes.Count:N0}");
            Console.WriteLine($"  Solid Instances:  {SolidInstanceCount:N0}");
            Console.WriteLine($"  Water Instances:  {WaterInstanceCount:N0}");
            foreach (var kv in _stats.OrderBy(k => k.Key))
                Console.WriteLine($"  stat.{kv.Key}: {kv.Value:N0}");
        }

        public void ExtractExports(List<UObject> exports, bool isPersistentLevel)
        {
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
                    cls.Contains("SkySphere", StringComparison.OrdinalIgnoreCase) ||
                    cls.Contains("VolumetricCloud", StringComparison.OrdinalIgnoreCase) ||
                    cls.Contains("HallucinationFog", StringComparison.OrdinalIgnoreCase) ||
                    cls.Contains("WeatherBlock", StringComparison.OrdinalIgnoreCase) ||
                    cls.Contains("WaterTileInclusion", StringComparison.OrdinalIgnoreCase) ||
                    cls.Contains("BP_Dev_", StringComparison.OrdinalIgnoreCase) ||
                    cls.Contains("Dev_Spline", StringComparison.OrdinalIgnoreCase))
                {
                    skippedActors.Add(exp.Name);
                }
                else if (cls == "BP_AquaticSurfaceOcean_C") actorWaterKinds[exp.Name] = WaterKind.Ocean;
                else if (cls == "BP_AquaticSurface_Lake_C") actorWaterKinds[exp.Name] = WaterKind.Lake;
                else if (cls == "BP_AquaticSurface_Lake_Swamp_C") actorWaterKinds[exp.Name] = WaterKind.Swamp;
                else if (cls == "BP_FlowmapRiverSystem_C") actorWaterKinds[exp.Name] = WaterKind.River;
                else if (cls == "BP_AquaticSurface_Mud_C") actorWaterKinds[exp.Name] = WaterKind.Mud;
                else if (cls == "BP_BeachSpline_C") actorWaterKinds[exp.Name] = WaterKind.BeachFoam;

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

            var worldTfCache = new Dictionary<UObject, (FTransform Tf, Affine3D Mat)>();

            // 1. FastGeoContainers (primary UE 5.6 world geometry store)
            foreach (var exp in exports)
            {
                if (exp is not UFastGeoContainer fg) continue;
                IncStat("fastgeo_containers");

                foreach (var cluster in fg.ComponentClusters ?? [])
                {
                    foreach (var smc in cluster.StaticMeshComponents)
                    {
                        var sm = smc.SceneProxyDesc?.StaticMeshSceneProxyDesc?.StaticMesh?.Load<UStaticMesh>();
                        if (sm == null || IsAlwaysSkippedMesh(sm.GetPathName())) continue;

                        var cmesh = GetOrRegisterSolidMesh(sm);
                        if (cmesh == null) { IncStat("skip_no_mesh_collision"); continue; }

                        if (!DoesComponentBlockPawn(smc.BodyInstance, smc.bUseDefaultCollision, cmesh.DefaultBlocksPawn, out var slopeBeh, out var slopeAng))
                        {
                            IncStat("skip_nonpawn_fg_smc");
                            continue;
                        }

                        var worldMat = Affine3D.FromFTransform(smc.WorldTransform);
                        if (!worldMat.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(worldMat)) continue;

                        EmitCollisionInstance(cmesh.Id, worldMat, isWater: false, isBlockingVol: false,
                            slopeBeh != 0 ? slopeBeh : cmesh.SlopeBehavior,
                            slopeBeh != 0 ? slopeAng : cmesh.SlopeAngleDeg,
                            WaterKind.None);
                        IncStat("fg_smc_solid");
                    }

                    foreach (var ismc in cluster.InstancedStaticMeshComponents)
                    {
                        if (ismc.PerInstanceSMData is not { Length: > 0 }) continue;
                        var sm = ismc.SceneProxyDesc?.StaticMeshSceneProxyDesc?.StaticMesh?.Load<UStaticMesh>();
                        if (sm == null || IsAlwaysSkippedMesh(sm.GetPathName())) continue;

                        var cmesh = GetOrRegisterSolidMesh(sm);
                        if (cmesh == null) { IncStat("skip_no_mesh_collision", (ulong)ismc.PerInstanceSMData.Length); continue; }

                        if (!DoesComponentBlockPawn(ismc.BodyInstance, ismc.bUseDefaultCollision, cmesh.DefaultBlocksPawn, out var slopeBeh, out var slopeAng))
                        {
                            IncStat("skip_nonpawn_fg_ismc", (ulong)ismc.PerInstanceSMData.Length);
                            continue;
                        }

                        var compWorld = Affine3D.FromFTransform(ismc.WorldTransform);
                        byte effBeh = slopeBeh != 0 ? slopeBeh : cmesh.SlopeBehavior;
                        float effAng = slopeBeh != 0 ? slopeAng : cmesh.SlopeAngleDeg;

                        foreach (var inst in ismc.PerInstanceSMData)
                        {
                            var wm = Affine3D.Multiply(compWorld, Affine3D.FromFTransform(inst.TransformData));
                            if (!wm.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(wm)) continue;
                            EmitCollisionInstance(cmesh.Id, wm, isWater: false, isBlockingVol: false, effBeh, effAng, WaterKind.None);
                            IncStat("fg_ismc_solid");
                        }
                    }
                }
            }

            // 2. Regular UStaticMeshComponent / UInstancedStaticMeshComponent / USplineMeshComponent
            foreach (var exp in exports)
            {
                if (exp is not UStaticMeshComponent smc) continue;
                if (exp.ExportType.Contains("HLOD", StringComparison.OrdinalIgnoreCase) ||
                    exp.ExportType.Contains("LandscapeNanite", StringComparison.OrdinalIgnoreCase) ||
                    exp.ExportType.Contains("LandscapeMeshProxy", StringComparison.OrdinalIgnoreCase))
                    continue;
                var outerName = exp.Outer?.Name.Text;
                if (outerName != null && skippedActors.Contains(outerName)) continue;

                WaterKind forcedWater = WaterKind.None;
                if (outerName != null && actorWaterKinds.TryGetValue(outerName, out var wk))
                    forcedWater = wk;

                bool actorHidden = false;
                if (exp.Outer != null && exp.Outer.TryLoad<UObject>(out var ownerActor))
                {
                    if (ownerActor is ALandscapeProxy) continue;
                    actorHidden = ownerActor.GetOrDefault("bHidden", false);
                }

                // Skip ocean mesh (handled analytically at OceanHeight=20210 cm), beach foam spray, and mud decals
                if (forcedWater is WaterKind.Ocean or WaterKind.BeachFoam or WaterKind.Mud)
                    continue;

                if (forcedWater == WaterKind.River &&
                    (exp.Name.Contains("PostProcess", StringComparison.OrdinalIgnoreCase) ||
                     exp.Name.Contains("-16") || exp.Name.Contains("-20")))
                    continue;

                var mesh = ResolveStaticMesh(smc);
                if (mesh == null) continue;
                var meshPath = mesh.GetPathName();

                // Always skip editor helpers, river under-planes, hidden trigger boxes, and road decals before water/solid checks
                if (IsAlwaysSkippedMesh(meshPath)) continue;

                // Detect water surface components even when outside named water actors
                if (forcedWater == WaterKind.None && IsWaterSurfaceMeshOrPhysMat(smc, meshPath))
                {
                    if (meshPath.Contains("Waterfall", StringComparison.OrdinalIgnoreCase))
                        forcedWater = WaterKind.Waterfall;
                    else if (meshPath.Contains("River", StringComparison.OrdinalIgnoreCase))
                        forcedWater = WaterKind.River;
                    else if (meshPath.Contains("Swamp", StringComparison.OrdinalIgnoreCase))
                        forcedWater = WaterKind.Swamp;
                    else
                        forcedWater = WaterKind.Lake;
                }

                if (forcedWater != WaterKind.None)
                {
                    // Skip waterfall spray/visual skirt meshes and hidden/non-visible water fallback planes
                    if (forcedWater == WaterKind.Waterfall) continue;
                    if (actorHidden || smc.GetOrDefault("bHiddenInGame", false) || !smc.GetOrDefault("bVisible", true))
                        continue;

                    var compWorld = ComputeComponentWorldTransform(smc, worldTfCache);
                    if (smc is USplineMeshComponent splineComp)
                    {
                        if (!compWorld.IsFiniteAndNonDegenerate()) continue;
                        var wmesh = RegisterWaterSplineMesh(splineComp, mesh, forcedWater);
                        if (wmesh == null) continue;
                        EmitCollisionInstance(wmesh.Id, compWorld, isWater: true, isBlockingVol: false, 0, 0f, forcedWater);
                        IncStat($"water_{forcedWater.ToString().ToLowerInvariant()}_splines");
                    }
                    else if (smc is UInstancedStaticMeshComponent ismc)
                    {
                        var insts = ismc.GetInstances();
                        if (insts == null || insts.Length == 0) continue;
                        var wmesh = GetOrRegisterWaterMesh(mesh, forcedWater);
                        if (wmesh == null) continue;
                        foreach (var inst in insts)
                        {
                            var wm = Affine3D.Multiply(compWorld, Affine3D.FromFTransform(inst.TransformData));
                            if (!wm.IsFiniteAndNonDegenerate()) continue;
                            EmitCollisionInstance(wmesh.Id, wm, isWater: true, isBlockingVol: false, 0, 0f, forcedWater);
                            IncStat($"water_{forcedWater.ToString().ToLowerInvariant()}_ism");
                        }
                    }
                    else
                    {
                        if (!compWorld.IsFiniteAndNonDegenerate()) continue;
                        var wmesh = GetOrRegisterWaterMesh(mesh, forcedWater);
                        if (wmesh == null) continue;
                        EmitCollisionInstance(wmesh.Id, compWorld, isWater: true, isBlockingVol: false, 0, 0f, forcedWater);
                        IncStat($"water_{forcedWater.ToString().ToLowerInvariant()}_smc");
                    }
                    continue;
                }

                // Solid non-water static/ISM/spline component
                var bi = ResolveBodyInstance(smc);
                if (smc is USplineMeshComponent solidSpline)
                {
                    var baseMesh = GetOrRegisterSolidMesh(mesh);
                    if (baseMesh == null) { IncStat("skip_no_mesh_collision"); continue; }
                    if (!DoesComponentBlockPawn(bi, false, baseMesh.DefaultBlocksPawn, out var slopeBeh, out var slopeAng))
                    {
                        IncStat("skip_nonpawn_spline");
                        continue;
                    }
                    var compWorld = ComputeComponentWorldTransform(smc, worldTfCache);
                    if (!compWorld.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(compWorld)) continue;
                    var defMesh = RegisterSolidSplineMesh(solidSpline, mesh, baseMesh);
                    if (defMesh == null) continue;
                    EmitCollisionInstance(defMesh.Id, compWorld, isWater: false, isBlockingVol: false,
                        slopeBeh != 0 ? slopeBeh : baseMesh.SlopeBehavior,
                        slopeBeh != 0 ? slopeAng : baseMesh.SlopeAngleDeg,
                        WaterKind.None);
                    IncStat("spline_solid");
                }
                else if (smc is UInstancedStaticMeshComponent ismc)
                {
                    var insts = ismc.GetInstances();
                    if (insts == null || insts.Length == 0) continue;
                    var cmesh = GetOrRegisterSolidMesh(mesh);
                    if (cmesh == null) { IncStat("skip_no_mesh_collision", (ulong)insts.Length); continue; }
                    if (!DoesComponentBlockPawn(bi, false, cmesh.DefaultBlocksPawn, out var slopeBeh, out var slopeAng))
                    {
                        IncStat("skip_nonpawn_ism", (ulong)insts.Length);
                        continue;
                    }
                    var compWorld = ComputeComponentWorldTransform(smc, worldTfCache);
                    byte effBeh = slopeBeh != 0 ? slopeBeh : cmesh.SlopeBehavior;
                    float effAng = slopeBeh != 0 ? slopeAng : cmesh.SlopeAngleDeg;
                    foreach (var inst in insts)
                    {
                        var wm = Affine3D.Multiply(compWorld, Affine3D.FromFTransform(inst.TransformData));
                        if (!wm.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(wm)) continue;
                        EmitCollisionInstance(cmesh.Id, wm, isWater: false, isBlockingVol: false, effBeh, effAng, WaterKind.None);
                        IncStat(exp.ExportType.Contains("Foliage", StringComparison.OrdinalIgnoreCase) ? "foliage_ism_solid" : "ism_solid");
                    }
                }
                else
                {
                    var cmesh = GetOrRegisterSolidMesh(mesh);
                    if (cmesh == null) { IncStat("skip_no_mesh_collision"); continue; }
                    if (!DoesComponentBlockPawn(bi, false, cmesh.DefaultBlocksPawn, out var slopeBeh, out var slopeAng))
                    {
                        IncStat("skip_nonpawn_smc");
                        continue;
                    }
                    var compWorld = ComputeComponentWorldTransform(smc, worldTfCache);
                    if (!compWorld.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(compWorld)) continue;
                    EmitCollisionInstance(cmesh.Id, compWorld, isWater: false, isBlockingVol: false,
                        slopeBeh != 0 ? slopeBeh : cmesh.SlopeBehavior,
                        slopeBeh != 0 ? slopeAng : cmesh.SlopeAngleDeg,
                        WaterKind.None);
                    IncStat("smc_solid");
                }
            }

            // 3. Explicit Pawn-blocking primitive volumes (BoxComponent / SphereComponent / CapsuleComponent on blocking actors)
            foreach (var exp in exports)
            {
                if (exp is not USceneComponent sc) continue;
                var cls = exp.ExportType;
                if (cls is not ("BoxComponent" or "SphereComponent" or "CapsuleComponent")) continue;
                var outerName = exp.Outer?.Name.Text;
                if (outerName != null && (skippedActors.Contains(outerName) || actorWaterKinds.ContainsKey(outerName))) continue;
                var outerCls = exp.Outer?.Load()?.ExportType ?? "";
                if (outerCls.Contains("Edible", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("AmbZone", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("SpawnBounds", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("PlayerStart", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("LevelBounds", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("Audio", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("Sound", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("Water", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("Aquatic", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("River", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("Trigger", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("PostProcess", StringComparison.OrdinalIgnoreCase) ||
                    outerCls.Contains("AIZone", StringComparison.OrdinalIgnoreCase))
                    continue;

                var bi = ResolveBodyInstance(sc);
                // Require explicit blocking profile or Custom blocking Pawn (default BoxComponent profile is OverlapAllDynamic!)
                if (!DoesComponentBlockPawn(bi, false, defaultMeshBlocksPawn: false, out var slopeBeh, out var slopeAng))
                    continue;

                var compWorld = ComputeComponentWorldTransform(sc, worldTfCache);
                if (!compWorld.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(compWorld)) continue;

                if (cls == "BoxComponent")
                {
                    var ext = sc.GetOrDefault("BoxExtent", new FVector(32, 32, 32));
                    if (ext.X <= 0.1f || ext.Y <= 0.1f || ext.Z <= 0.1f) continue;
                    var scaleMat = new Affine3D(
                        ext.X * 2, 0, 0, 0,
                        0, ext.Y * 2, 0, 0,
                        0, 0, ext.Z * 2, 0);
                    var wm = Affine3D.Multiply(compWorld, scaleMat);
                    EmitCollisionInstance(GetUnitBoxMeshId(), wm, false, true, slopeBeh, slopeAng, WaterKind.None);
                    IncStat("blocking_box_volumes");
                }
                else if (cls == "SphereComponent")
                {
                    float r = sc.GetOrDefault("SphereRadius", 32f);
                    if (r <= 0.1f) continue;
                    var scaleMat = new Affine3D(
                        r, 0, 0, 0,
                        0, r, 0, 0,
                        0, 0, r, 0);
                    var wm = Affine3D.Multiply(compWorld, scaleMat);
                    EmitCollisionInstance(GetUnitSphereMeshId(), wm, false, true, slopeBeh, slopeAng, WaterKind.None);
                    IncStat("blocking_sphere_volumes");
                }
            }

            // 4. Blueprint / Packed Level Actor (BPP_PLA_*_C, BP_*_C) SCS template expansion
            foreach (var exp in exports)
            {
                if (exp is UActorComponent || exp is UWorld || exp is ULevel) continue;
                var cls = exp.ExportType;
                if (!cls.EndsWith("_C", StringComparison.Ordinal)) continue;
                if (skippedActors.Contains(exp.Name) || actorWaterKinds.ContainsKey(exp.Name)) continue;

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
                        continue;

                    var compWorld = Affine3D.Multiply(actorWorld, tmpl.RelativeToRoot);

                    if (tmpl.InstanceTransforms is { Length: > 0 } instTfs)
                    {
                        foreach (var itf in instTfs)
                        {
                            var wm = Affine3D.Multiply(compWorld, itf);
                            if (!wm.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(wm)) continue;
                            EmitCollisionInstance(tmpl.MeshId, wm, false, false, tmpl.SlopeBehavior, tmpl.SlopeAngleDeg, WaterKind.None);
                            IncStat("bp_scs_ism_solid");
                        }
                    }
                    else
                    {
                        if (!compWorld.IsFiniteAndNonDegenerate() || IsAbsurdSkyScale(compWorld)) continue;
                        EmitCollisionInstance(tmpl.MeshId, compWorld, false, false, tmpl.SlopeBehavior, tmpl.SlopeAngleDeg, WaterKind.None);
                        IncStat("bp_scs_smc_solid");
                    }
                }
            }
        }

        private CollisionMeshData? GetOrRegisterSolidMesh(UStaticMesh mesh)
        {
            var key = mesh.GetPathName();
            if (_solidMeshCache.TryGetValue(key, out var cached))
                return cached;

            var bs = mesh.BodySetup?.Load<UBodySetup>();
            if (bs == null)
            {
                _solidMeshCache[key] = null;
                return null;
            }

            // Determine mesh default Pawn blocking from BodySetup.DefaultInstance
            bool defaultBlocksPawn = true;
            if (bs.TryGetValue(out FStructFallback defBi, "DefaultInstance"))
            {
                defaultBlocksPawn = DoesBodyInstanceBlockPawnDirect(defBi, fallbackBlocks: true);
            }
            else if (bs.DefaultInstance is { } typedBi)
            {
                var pName = typedBi.CollisionProfileName.HasValue ? typedBi.CollisionProfileName.Value.Text : null;
                if (typedBi.CollisionEnabled is ECollisionEnabled.NoCollision or ECollisionEnabled.PhysicsOnly)
                    defaultBlocksPawn = false;
                else if (!string.IsNullOrEmpty(pName) && NonBlockingProfiles.Contains(pName))
                    defaultBlocksPawn = false;
            }

            ParseWalkableSlope(bs, out byte slopeBeh, out float slopeAng);

            var verts = new List<float>();
            var indices = new List<uint>();
            uint flags = 0;

            bool useComplex = bs.CollisionTraceFlag == ECollisionTraceFlag.CTF_UseComplexAsSimple;
            if (useComplex)
            {
                ExtractComplexCollisionGeometry(mesh, verts, indices);
                flags |= 4u; // complex trimesh
                if (indices.Count > 0) IncStat("meshes_complex_as_simple");
            }
            else
            {
                ExtractSimpleAggGeom(bs.AggGeom, verts, indices);
                flags |= 2u; // simple AggGeom
                if (indices.Count > 0) IncStat("meshes_simple_agggeom");
            }

            if (verts.Count < 9 || indices.Count < 3)
            {
                _solidMeshCache[key] = null;
                return null;
            }

            var data = BuildMeshRecord(flags, slopeBeh, WaterKind.None, slopeAng, defaultBlocksPawn, verts, indices);
            _solidMeshCache[key] = data;
            return data;
        }

        private CollisionMeshData? GetOrRegisterWaterMesh(UStaticMesh mesh, WaterKind wk)
        {
            var key = $"{mesh.GetPathName()}|{(byte)wk}";
            if (_waterMeshCache.TryGetValue(key, out var cached))
                return cached;

            var verts = new List<float>();
            var indices = new List<uint>();
            ExtractVisualGeometry(mesh, verts, indices, onlyCollidingSections: false);
            if (verts.Count < 9 || indices.Count < 3)
            {
                _waterMeshCache[key] = null;
                return null;
            }

            var data = BuildMeshRecord(flags: 1u, 0, wk, 0f, false, verts, indices);
            _waterMeshCache[key] = data;
            return data;
        }

        private CollisionMeshData? RegisterSolidSplineMesh(USplineMeshComponent splineComp, UStaticMesh sourceMesh, CollisionMeshData baseMesh)
        {
            var deformed = DeformVerticesAlongSpline(splineComp, sourceMesh, baseMesh.Verts);
            if (deformed == null) return null;
            return BuildMeshRecord(baseMesh.Flags, baseMesh.SlopeBehavior, WaterKind.None, baseMesh.SlopeAngleDeg, true, deformed, baseMesh.Indices);
        }

        private CollisionMeshData? RegisterWaterSplineMesh(USplineMeshComponent splineComp, UStaticMesh sourceMesh, WaterKind wk)
        {
            var baseWater = GetOrRegisterWaterMesh(sourceMesh, wk);
            if (baseWater == null) return null;
            var deformed = DeformVerticesAlongSpline(splineComp, sourceMesh, baseWater.Verts);
            if (deformed == null) return null;
            return BuildMeshRecord(1u, 0, wk, 0f, false, deformed, baseWater.Indices);
        }

        private static float[]? DeformVerticesAlongSpline(USplineMeshComponent splineComp, UStaticMesh sourceMesh, float[] srcVerts)
        {
            try
            {
                var splineParams = splineComp.SplineParams;
                var forwardAxis = AssetRegistry.ResolveSplineForwardAxis(splineComp);
                var splineUpDir = AssetRegistry.ResolveSplineUpDir(splineComp);
                var boundaryMin = AssetRegistry.ResolveSplineFloat(splineComp, "SplineBoundaryMin", 0f);
                var boundaryMax = AssetRegistry.ResolveSplineFloat(splineComp, "SplineBoundaryMax", 0f);
                var smoothInterp = AssetRegistry.ResolveSplineBool(splineComp, "bSmoothInterpRollScale", false);

                var meshBounds = sourceMesh.RenderData?.Bounds;
                float meshMinAxis, meshRangeAxis;
                if (meshBounds != null)
                {
                    float originA = USplineMeshComponent.GetAxisValueRef(meshBounds.Origin, forwardAxis);
                    float extA = USplineMeshComponent.GetAxisValueRef(meshBounds.BoxExtent, forwardAxis);
                    meshMinAxis = originA - extA;
                    meshRangeAxis = 2f * extA;
                }
                else
                {
                    float minA = float.MaxValue, maxA = float.MinValue;
                    for (int i = 0; i < srcVerts.Length; i += 3)
                    {
                        var v = new FVector(srcVerts[i], srcVerts[i + 1], srcVerts[i + 2]);
                        float a = USplineMeshComponent.GetAxisValueRef(v, forwardAxis);
                        if (a < minA) minA = a;
                        if (a > maxA) maxA = a;
                    }
                    meshMinAxis = minA;
                    meshRangeAxis = MathF.Max(1e-4f, maxA - minA);
                }

                bool hasCustomBoundary = MathF.Abs(boundaryMax - boundaryMin) > 1e-4f;
                float minT = 0f, maxT = 1f;
                if (hasCustomBoundary)
                {
                    minT = MathF.Max(-4f, (meshMinAxis - boundaryMin) / (boundaryMax - boundaryMin));
                    maxT = MathF.Min(4f, ((meshMinAxis + meshRangeAxis) - boundaryMin) / (boundaryMax - boundaryMin));
                }

                var dst = new float[srcVerts.Length];
                for (int i = 0; i < srcVerts.Length; i += 3)
                {
                    var p = new FVector(srcVerts[i], srcVerts[i + 1], srcVerts[i + 2]);
                    float distAlong = USplineMeshComponent.GetAxisValueRef(ref p, forwardAxis);
                    float alpha = hasCustomBoundary
                        ? (distAlong - boundaryMin) / (boundaryMax - boundaryMin)
                        : (meshRangeAxis > 1e-5f ? (distAlong - meshMinAxis) / meshRangeAxis : 0f);

                    var sliceTf = AssetRegistry.CalcSliceTransform(splineParams, forwardAxis, splineUpDir, smoothInterp, alpha, minT, maxT);
                    USplineMeshComponent.SetAxisValueRef(ref p, forwardAxis, 0f);
                    var dp = sliceTf.TransformPosition(p);
                    if (!float.IsFinite(dp.X) || !float.IsFinite(dp.Y) || !float.IsFinite(dp.Z))
                        dp = FVector.ZeroVector;
                    dst[i] = dp.X;
                    dst[i + 1] = dp.Y;
                    dst[i + 2] = dp.Z;
                }
                return dst;
            }
            catch
            {
                return null;
            }
        }

        private CollisionMeshData BuildMeshRecord(
            uint flags, byte slopeBeh, WaterKind wk, float slopeAng, bool defaultBlocksPawn,
            IList<float> vertsList, IList<uint> indicesList)
        {
            var verts = vertsList as float[] ?? vertsList.ToArray();
            var indices = indicesList as uint[] ?? indicesList.ToArray();
            float minX = float.MaxValue, minY = float.MaxValue, minZ = float.MaxValue;
            float maxX = float.MinValue, maxY = float.MinValue, maxZ = float.MinValue;
            for (int i = 0; i < verts.Length; i += 3)
            {
                float x = verts[i], y = verts[i + 1], z = verts[i + 2];
                if (x < minX) minX = x; if (x > maxX) maxX = x;
                if (y < minY) minY = y; if (y > maxY) maxY = y;
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
            }

            var rec = new CollisionMeshData
            {
                Id = (uint)_meshes.Count,
                Flags = flags,
                SlopeBehavior = slopeBeh,
                WaterKind = (byte)wk,
                SlopeAngleDeg = slopeAng,
                MinX = minX, MinY = minY, MinZ = minZ,
                MaxX = maxX, MaxY = maxY, MaxZ = maxZ,
                Verts = verts,
                Indices = indices,
                DefaultBlocksPawn = defaultBlocksPawn,
            };
            _meshes.Add(rec);
            return rec;
        }

        private uint GetUnitBoxMeshId()
        {
            if (_unitBoxMeshId != uint.MaxValue) return _unitBoxMeshId;
            var verts = new List<float>();
            var indices = new List<uint>();
            AppendBox(verts, indices, FVector.ZeroVector, FRotator.ZeroRotator, 1f, 1f, 1f);
            var rec = BuildMeshRecord(8u, 0, WaterKind.None, 0f, true, verts, indices);
            _unitBoxMeshId = rec.Id;
            return _unitBoxMeshId;
        }

        private uint GetUnitSphereMeshId()
        {
            if (_unitSphereMeshId != uint.MaxValue) return _unitSphereMeshId;
            var verts = new List<float>();
            var indices = new List<uint>();
            AppendSphere(verts, indices, FVector.ZeroVector, 1f);
            var rec = BuildMeshRecord(8u, 0, WaterKind.None, 0f, true, verts, indices);
            _unitSphereMeshId = rec.Id;
            return _unitSphereMeshId;
        }

        private void EmitCollisionInstance(
            uint meshId, in Affine3D world, bool isWater, bool isBlockingVol,
            byte slopeBeh, float slopeAng, WaterKind wk)
        {
            ushort flags = 0;
            if (world.Determinant3x3() < 0.0) flags |= 1;
            if (isWater) flags |= 2;
            if (isBlockingVol) flags |= 4;

            var rec = new CollisionInstanceBin
            {
                MeshId = meshId,
                Flags = flags,
                SlopeBehavior = slopeBeh,
                WaterKind = (byte)wk,
                SlopeAngleDeg = slopeAng,
                Reserved = 0,
                R00 = (float)world.M00, R01 = (float)world.M01, R02 = (float)world.M02, R03 = (float)world.M03,
                R10 = (float)world.M10, R11 = (float)world.M11, R12 = (float)world.M12, R13 = (float)world.M13,
                R20 = (float)world.M20, R21 = (float)world.M21, R22 = (float)world.M22, R23 = (float)world.M23,
            };
            var span = MemoryMarshal.CreateReadOnlySpan(ref rec, 1);
            _instBw.Write(MemoryMarshal.AsBytes(span));

            if (isWater) WaterInstanceCount++;
            else SolidInstanceCount++;
        }

        private static void ExtractComplexCollisionGeometry(UStaticMesh mesh, List<float> verts, List<uint> indices)
        {
            ExtractVisualGeometry(mesh, verts, indices, onlyCollidingSections: true);
        }

        private static void ExtractVisualGeometry(UStaticMesh mesh, List<float> verts, List<uint> indices, bool onlyCollidingSections)
        {
            StaticMeshDto? dto = null;
            try
            {
                dto = new StaticMeshDto(mesh, NormalMeshOpts);
                if (dto.LODs.Count == 0 || dto.LODs[0].Indices.Length < 3)
                {
                    dto.Dispose();
                    dto = null;
                }
            }
            catch
            {
                dto?.Dispose();
                dto = null;
            }

            bool isNanite = false;
            if (dto == null && mesh.RenderData?.NaniteResources is { PageStreamingStates.Length: > 0 })
            {
                try
                {
                    dto = new StaticMeshDto(mesh, NaniteMeshOpts);
                    isNanite = true;
                }
                catch
                {
                    dto?.Dispose();
                    dto = null;
                }
            }
            if (dto == null || dto.LODs.Count == 0) return;

            using (dto)
            {
                var lod = dto.LODs[0];
                if (lod.Vertices.Length == 0 || lod.Indices.Length < 3) return;

                // Determine per-section collision enabled flags from UStaticMesh RenderData LOD0
                bool[]? sectionCollides = null;
                if (onlyCollidingSections && !isNanite && mesh.RenderData?.LODs is { Length: > 0 })
                {
                    var ueSections = mesh.RenderData.LODs[0].Sections;
                    if (ueSections != null && ueSections.Length == lod.Sections.Length)
                    {
                        sectionCollides = new bool[ueSections.Length];
                        for (int s = 0; s < ueSections.Length; s++)
                            sectionCollides[s] = ueSections[s].bEnableCollision;
                    }
                }

                // Also filter out leaf/canopy material slots on complex-as-simple foliage if sectionCollides wasn't available
                bool[]? matIsLeaf = null;
                if (onlyCollidingSections && sectionCollides == null && mesh.StaticMaterials is { Length: > 0 } mats)
                {
                    matIsLeaf = new bool[mats.Length];
                    for (int m = 0; m < mats.Length; m++)
                    {
                        var slotTxt = mats[m].MaterialSlotName is { } sn ? sn.Text : "";
                        var mn = slotTxt + " " + (mats[m].MaterialInterface?.Name ?? "");
                        bool isBark = mn.Contains("Bark", StringComparison.OrdinalIgnoreCase) ||
                                      mn.Contains("Trunk", StringComparison.OrdinalIgnoreCase) ||
                                      mn.Contains("Wood", StringComparison.OrdinalIgnoreCase);
                        bool isLeaf = !isBark && (
                            mn.Contains("Leaf", StringComparison.OrdinalIgnoreCase) ||
                            mn.Contains("Leaves", StringComparison.OrdinalIgnoreCase) ||
                            mn.Contains("Frond", StringComparison.OrdinalIgnoreCase) ||
                            mn.Contains("Foliage", StringComparison.OrdinalIgnoreCase) ||
                            mn.Contains("Canopy", StringComparison.OrdinalIgnoreCase) ||
                            mn.Contains("Needle", StringComparison.OrdinalIgnoreCase));
                        matIsLeaf[m] = isLeaf;
                    }
                }

                // Compact only referenced vertices
                var usedMap = new Dictionary<uint, uint>();
                uint baseVert = (uint)(verts.Count / 3);

                void EmitTriRange(int firstIdx, int numFaces)
                {
                    int end = Math.Min(lod.Indices.Length, firstIdx + numFaces * 3);
                    for (int k = firstIdx; k + 2 < end; k += 3)
                    {
                        uint i0 = lod.Indices[k], i1 = lod.Indices[k + 1], i2 = lod.Indices[k + 2];
                        if (i0 >= (uint)lod.Vertices.Length || i1 >= (uint)lod.Vertices.Length || i2 >= (uint)lod.Vertices.Length)
                            continue;
                        // Swap (i1, i2) to convert UE left-handed CW winding into consistent outward right-handed CCW (+Z up)
                        indices.Add(MapVert(i0));
                        indices.Add(MapVert(i2));
                        indices.Add(MapVert(i1));
                    }
                }

                uint MapVert(uint srcIdx)
                {
                    if (usedMap.TryGetValue(srcIdx, out uint mapped)) return mapped;
                    var p = lod.Vertices[srcIdx].Position;
                    uint id = baseVert + (uint)usedMap.Count;
                    verts.Add(p.X); verts.Add(p.Y); verts.Add(p.Z);
                    usedMap[srcIdx] = id;
                    return id;
                }

                if (lod.Sections is { Length: > 0 })
                {
                    for (int s = 0; s < lod.Sections.Length; s++)
                    {
                        var sec = lod.Sections[s];
                        if (sec.NumFaces <= 0) continue;
                        if (sectionCollides != null && !sectionCollides[s]) continue;
                        if (matIsLeaf != null && sec.MaterialIndex >= 0 && sec.MaterialIndex < matIsLeaf.Length && matIsLeaf[sec.MaterialIndex]) continue;
                        EmitTriRange(sec.FirstIndex, sec.NumFaces);
                    }
                }
                else
                {
                    EmitTriRange(0, lod.Indices.Length / 3);
                }
            }
        }

        private static void ExtractSimpleAggGeom(FKAggregateGeom? agg, List<float> verts, List<uint> indices)
        {
            if (agg == null) return;

            if (agg.ConvexElems != null)
            {
                foreach (var ce in agg.ConvexElems)
                {
                    if (ce == null || ce.CollisionEnabled == ECollisionEnabled.NoCollision) continue;
                    AppendConvexElem(verts, indices, ce);
                }
            }
            if (agg.BoxElems != null)
            {
                foreach (var be in agg.BoxElems)
                {
                    if (be == null || be.CollisionEnabled == ECollisionEnabled.NoCollision) continue;
                    if (be.X <= 1e-3f || be.Y <= 1e-3f || be.Z <= 1e-3f) continue;
                    AppendBox(verts, indices, be.Center, be.Rotation, be.X, be.Y, be.Z);
                }
            }
            if (agg.SphylElems != null)
            {
                foreach (var se in agg.SphylElems)
                {
                    if (se == null || se.CollisionEnabled == ECollisionEnabled.NoCollision) continue;
                    if (se.Radius <= 1e-3f) continue;
                    AppendCapsule(verts, indices, se.Center, se.Rotation, se.Radius, se.Length);
                }
            }
            if (agg.SphereElems != null)
            {
                foreach (var spe in agg.SphereElems)
                {
                    if (spe == null || spe.CollisionEnabled == ECollisionEnabled.NoCollision) continue;
                    if (spe.Radius <= 1e-3f) continue;
                    AppendSphere(verts, indices, spe.Center, spe.Radius);
                }
            }
        }

        private static void AppendConvexElem(List<float> verts, List<uint> indices, FKConvexElem ce)
        {
            if (ce.VertexData == null || ce.VertexData.Length < 4) return;

            // Default unserialized FTransform in CUE4Parse may have zero Scale3D and zero Rotation
            var tf = ce.Transform;
            bool hasScale = MathF.Abs(tf.Scale3D.X) > 1e-6f || MathF.Abs(tf.Scale3D.Y) > 1e-6f || MathF.Abs(tf.Scale3D.Z) > 1e-6f;
            bool hasRot = tf.Rotation.SizeSquared > 1e-6f;
            if (!hasScale) tf.Scale3D = new FVector(1, 1, 1);
            if (!hasRot) tf.Rotation = FQuat.Identity;
            var mat = Affine3D.FromFTransform(tf);
            bool flipWinding = mat.Determinant3x3() < 0.0;

            var pts = new FVector[ce.VertexData.Length];
            for (int i = 0; i < ce.VertexData.Length; i++)
            {
                var p = ce.VertexData[i];
                var tp = mat.TransformPoint(p.X, p.Y, p.Z);
                pts[i] = new FVector((float)tp.X, (float)tp.Y, (float)tp.Z);
            }

            if (ce.IndexData is { Length: >= 3 })
            {
                // Verify outward signed volume on IndexData so all convex hulls have consistent outward normals
                double signedVol = 0;
                for (int i = 0; i + 2 < ce.IndexData.Length; i += 3)
                {
                    int i0 = ce.IndexData[i], i1 = ce.IndexData[i + 1], i2 = ce.IndexData[i + 2];
                    if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= pts.Length || i1 >= pts.Length || i2 >= pts.Length) continue;
                    var a = pts[i0]; var b = pts[i1]; var c = pts[i2];
                    signedVol += a.X * (b.Y * c.Z - b.Z * c.Y)
                               + a.Y * (b.Z * c.X - b.X * c.Z)
                               + a.Z * (b.X * c.Y - b.Y * c.X);
                }
                bool flip = signedVol < 0.0;

                uint baseV = (uint)(verts.Count / 3);
                foreach (var p in pts) { verts.Add(p.X); verts.Add(p.Y); verts.Add(p.Z); }
                for (int i = 0; i + 2 < ce.IndexData.Length; i += 3)
                {
                    int i0 = ce.IndexData[i], i1 = ce.IndexData[i + 1], i2 = ce.IndexData[i + 2];
                    if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= pts.Length || i1 >= pts.Length || i2 >= pts.Length) continue;
                    if (flip) (i1, i2) = (i2, i1);
                    indices.Add(baseV + (uint)i0);
                    indices.Add(baseV + (uint)i1);
                    indices.Add(baseV + (uint)i2);
                }
                return;
            }

            // Reconstruct outward-oriented 3D convex hull from VertexData when IndexData is absent
            var hullTris = BuildConvexHull3D(pts);
            if (hullTris.Count >= 12)
            {
                uint baseV = (uint)(verts.Count / 3);
                foreach (var p in pts) { verts.Add(p.X); verts.Add(p.Y); verts.Add(p.Z); }
                foreach (var idx in hullTris) indices.Add(baseV + idx);
            }
            else
            {
                // Fallback to axis-aligned bounding box of the convex points
                float minX = pts.Min(p => p.X), minY = pts.Min(p => p.Y), minZ = pts.Min(p => p.Z);
                float maxX = pts.Max(p => p.X), maxY = pts.Max(p => p.Y), maxZ = pts.Max(p => p.Z);
                var center = new FVector((minX + maxX) * 0.5f, (minY + maxY) * 0.5f, (minZ + maxZ) * 0.5f);
                AppendBox(verts, indices, center, FRotator.ZeroRotator, MathF.Max(1f, maxX - minX), MathF.Max(1f, maxY - minY), MathF.Max(1f, maxZ - minZ));
            }
        }

        // Exact incremental 3D convex hull for small UE convex collision hulls (typically 8-64 vertices)
        private static List<uint> BuildConvexHull3D(FVector[] pts)
        {
            int n = pts.Length;
            var result = new List<uint>();
            if (n < 4) return result;

            // Find 4 non-coplanar vertices to form initial tetrahedron
            int i0 = 0, i1 = -1, i2 = -1, i3 = -1;
            double maxD = 0;
            for (int i = 1; i < n; i++)
            {
                double d = DistSq(pts[i0], pts[i]);
                if (d > maxD) { maxD = d; i1 = i; }
            }
            if (i1 < 0 || maxD < 1e-6) return result;

            maxD = 0;
            var e01 = Sub(pts[i1], pts[i0]);
            for (int i = 0; i < n; i++)
            {
                if (i == i0 || i == i1) continue;
                var c = Cross(e01, Sub(pts[i], pts[i0]));
                double areaSq = Dot(c, c);
                if (areaSq > maxD) { maxD = areaSq; i2 = i; }
            }
            if (i2 < 0 || maxD < 1e-6) return result;

            var triN = Cross(e01, Sub(pts[i2], pts[i0]));
            maxD = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == i0 || i == i1 || i == i2) continue;
                double vol = Math.Abs(Dot(triN, Sub(pts[i], pts[i0])));
                if (vol > maxD) { maxD = vol; i3 = i; }
            }
            if (i3 < 0 || maxD < 1e-6) return result;

            // Ensure i3 is on negative side of (i0,i1,i2) so normals point outward
            if (Dot(triN, Sub(pts[i3], pts[i0])) > 0)
                (i1, i2) = (i2, i1);

            var faces = new List<(int A, int B, int C)>
            {
                (i0, i1, i2),
                (i0, i3, i1),
                (i1, i3, i2),
                (i2, i3, i0),
            };

            const double eps = 1e-4;
            for (int p = 0; p < n; p++)
            {
                if (p == i0 || p == i1 || p == i2 || p == i3) continue;
                var v = pts[p];
                var visible = new List<int>();
                for (int f = 0; f < faces.Count; f++)
                {
                    var (a, b, c) = faces[f];
                    var fn = Cross(Sub(pts[b], pts[a]), Sub(pts[c], pts[a]));
                    double len = Math.Sqrt(Dot(fn, fn));
                    if (len < 1e-10) continue;
                    if (Dot(fn, Sub(v, pts[a])) > eps * len)
                        visible.Add(f);
                }
                if (visible.Count == 0) continue;

                // Collect boundary edges (edges shared by exactly one visible face)
                var visSet = new HashSet<int>(visible);
                var edgeCount = new Dictionary<(int, int), int>();
                var directedEdges = new List<(int, int)>();
                foreach (int f in visible)
                {
                    var (a, b, c) = faces[f];
                    void AddE(int u, int w)
                    {
                        var key = u < w ? (u, w) : (w, u);
                        edgeCount[key] = edgeCount.GetValueOrDefault(key) + 1;
                        directedEdges.Add((u, w));
                    }
                    AddE(a, b); AddE(b, c); AddE(c, a);
                }

                // Remove visible faces
                var nextFaces = new List<(int A, int B, int C)>(faces.Count);
                for (int f = 0; f < faces.Count; f++)
                    if (!visSet.Contains(f)) nextFaces.Add(faces[f]);

                // Add new faces from horizon edges to p
                foreach (var (u, w) in directedEdges)
                {
                    var key = u < w ? (u, w) : (w, u);
                    if (edgeCount[key] == 1)
                        nextFaces.Add((u, w, p));
                }
                faces = nextFaces;
            }

            foreach (var (a, b, c) in faces)
            {
                result.Add((uint)a);
                result.Add((uint)b);
                result.Add((uint)c);
            }
            return result;
        }

        private static (double X, double Y, double Z) Sub(FVector a, FVector b) => (a.X - b.X, a.Y - b.Y, a.Z - b.Z);
        private static (double X, double Y, double Z) Cross((double X, double Y, double Z) a, (double X, double Y, double Z) b)
            => (a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X);
        private static double Dot((double X, double Y, double Z) a, (double X, double Y, double Z) b)
            => a.X * b.X + a.Y * b.Y + a.Z * b.Z;
        private static double DistSq(FVector a, FVector b)
        {
            double dx = a.X - b.X, dy = a.Y - b.Y, dz = a.Z - b.Z;
            return dx * dx + dy * dy + dz * dz;
        }

        private static void AppendBox(List<float> verts, List<uint> indices, FVector center, FRotator rot, float sx, float sy, float sz)
        {
            uint baseV = (uint)(verts.Count / 3);
            var q = rot.Quaternion();
            q.Normalize();
            var tf = Affine3D.FromFTransform(new FTransform(q, center, new FVector(1, 1, 1)));
            double hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
            (double X, double Y, double Z)[] corners =
            [
                (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                (-hx, -hy,  hz), (hx, -hy,  hz), (hx, hy,  hz), (-hx, hy,  hz),
            ];
            foreach (var c in corners)
            {
                var p = tf.TransformPoint(c.X, c.Y, c.Z);
                verts.Add((float)p.X); verts.Add((float)p.Y); verts.Add((float)p.Z);
            }
            // Outward-facing triangles (UE left-handed Z-up: +Z top face normal = (0,0,+1) with CCW from above or matching static mesh winding;
            // our navmesh rasterizer takes |n.z| carefully or computes outward normal via cross product - ensure outward normals!)
            uint[] tris =
            [
                // Bottom (-Z)
                0, 2, 1, 0, 3, 2,
                // Top (+Z)
                4, 5, 6, 4, 6, 7,
                // -Y
                0, 1, 5, 0, 5, 4,
                // +Y
                2, 3, 7, 2, 7, 6,
                // -X
                0, 4, 7, 0, 7, 3,
                // +X
                1, 2, 6, 1, 6, 5,
            ];
            foreach (var t in tris) indices.Add(baseV + t);
        }

        private static void AppendCapsule(List<float> verts, List<uint> indices, FVector center, FRotator rot, float radius, float length)
        {
            uint baseV = (uint)(verts.Count / 3);
            var q = rot.Quaternion();
            q.Normalize();
            var tf = Affine3D.FromFTransform(new FTransform(q, center, new FVector(1, 1, 1)));

            const int segs = 12;
            const int hemiRings = 3;
            double halfLen = length * 0.5;

            // Rings from bottom pole to top pole
            var ringZ = new List<double>();
            var ringR = new List<double>();

            for (int r = 1; r <= hemiRings; r++)
            {
                double phi = -Math.PI * 0.5 + (Math.PI * 0.5) * r / hemiRings;
                ringZ.Add(-halfLen + Math.Sin(phi) * radius);
                ringR.Add(Math.Cos(phi) * radius);
            }
            for (int r = 0; r < hemiRings; r++)
            {
                double phi = (Math.PI * 0.5) * r / hemiRings;
                ringZ.Add(halfLen + Math.Sin(phi) * radius);
                ringR.Add(Math.Cos(phi) * radius);
            }

            // Bottom pole
            var bp = tf.TransformPoint(0, 0, -halfLen - radius);
            uint botPole = baseV;
            verts.Add((float)bp.X); verts.Add((float)bp.Y); verts.Add((float)bp.Z);

            // Ring vertices
            uint ringStart = baseV + 1;
            for (int ri = 0; ri < ringZ.Count; ri++)
            {
                double z = ringZ[ri], rr = ringR[ri];
                for (int s = 0; s < segs; s++)
                {
                    double ang = 2.0 * Math.PI * s / segs;
                    var p = tf.TransformPoint(Math.Cos(ang) * rr, Math.Sin(ang) * rr, z);
                    verts.Add((float)p.X); verts.Add((float)p.Y); verts.Add((float)p.Z);
                }
            }

            // Top pole
            var tp = tf.TransformPoint(0, 0, halfLen + radius);
            uint topPole = ringStart + (uint)(ringZ.Count * segs);
            verts.Add((float)tp.X); verts.Add((float)tp.Y); verts.Add((float)tp.Z);

            // Bottom cap
            for (int s = 0; s < segs; s++)
            {
                uint sNext = (uint)((s + 1) % segs);
                indices.Add(botPole);
                indices.Add(ringStart + sNext);
                indices.Add(ringStart + (uint)s);
            }
            // Middle bands
            for (int ri = 0; ri < ringZ.Count - 1; ri++)
            {
                uint r0 = ringStart + (uint)(ri * segs);
                uint r1 = ringStart + (uint)((ri + 1) * segs);
                for (int s = 0; s < segs; s++)
                {
                    uint sNext = (uint)((s + 1) % segs);
                    indices.Add(r0 + (uint)s); indices.Add(r0 + sNext); indices.Add(r1 + sNext);
                    indices.Add(r0 + (uint)s); indices.Add(r1 + sNext); indices.Add(r1 + (uint)s);
                }
            }
            // Top cap
            uint lastRing = ringStart + (uint)((ringZ.Count - 1) * segs);
            for (int s = 0; s < segs; s++)
            {
                uint sNext = (uint)((s + 1) % segs);
                indices.Add(topPole);
                indices.Add(lastRing + (uint)s);
                indices.Add(lastRing + sNext);
            }
        }

        private static void AppendSphere(List<float> verts, List<uint> indices, FVector center, float radius)
        {
            AppendCapsule(verts, indices, center, FRotator.ZeroRotator, radius, 0f);
        }

        private static bool DoesComponentBlockPawn(
            FStructFallback? bi, bool useDefaultCollision, bool defaultMeshBlocksPawn,
            out byte slopeBeh, out float slopeAng)
        {
            slopeBeh = 0;
            slopeAng = 0f;
            if (bi != null)
                ParseWalkableSlopeFromBodyInstance(bi, out slopeBeh, out slopeAng);

            if (useDefaultCollision || bi == null)
                return defaultMeshBlocksPawn;

            var prof = bi.GetOrDefault<FName>("CollisionProfileName").Text;
            if (string.IsNullOrEmpty(prof) || prof.Equals("None", StringComparison.OrdinalIgnoreCase))
            {
                // Component did not override profile; check if CollisionEnabled explicitly disabled it
                if (TryGetCollisionEnabled(bi, out var ce) && (ce == "NoCollision" || ce == "PhysicsOnly"))
                    return false;
                return defaultMeshBlocksPawn;
            }

            return DoesBodyInstanceBlockPawnDirect(bi, defaultMeshBlocksPawn);
        }

        private static bool DoesBodyInstanceBlockPawnDirect(FStructFallback bi, bool fallbackBlocks)
        {
            // Water physical material is never a solid Pawn-blocking obstacle
            if (bi.TryGetValue(out FPackageIndex pm, "PhysMaterialOverride") &&
                pm.Name.Contains("Water", StringComparison.OrdinalIgnoreCase))
                return false;

            if (TryGetCollisionEnabled(bi, out var ce))
            {
                if (ce.Contains("NoCollision", StringComparison.OrdinalIgnoreCase) ||
                    ce.Contains("PhysicsOnly", StringComparison.OrdinalIgnoreCase))
                    return false;
            }

            var prof = bi.GetOrDefault<FName>("CollisionProfileName").Text;
            if (string.IsNullOrEmpty(prof) || prof.Equals("None", StringComparison.OrdinalIgnoreCase))
                return fallbackBlocks;

            if (NonBlockingProfiles.Contains(prof)) return false;
            if (BlockingProfiles.Contains(prof)) return true;

            if (prof.Equals("Custom", StringComparison.OrdinalIgnoreCase))
            {
                // In UE5, Custom defaults to ECR_Block for Pawn unless overridden in CollisionResponses.ResponseArray
                if (bi.TryGetValue(out FStructFallback cr, "CollisionResponses") &&
                    cr.TryGetValue(out FStructFallback[] arr, "ResponseArray"))
                {
                    foreach (var entry in arr)
                    {
                        var ch = entry.GetOrDefault<FName>("Channel").Text;
                        if (!string.Equals(ch, "Pawn", StringComparison.OrdinalIgnoreCase)) continue;

                        foreach (var prop in entry.Properties)
                        {
                            if (!prop.Name.Text.Equals("Response", StringComparison.OrdinalIgnoreCase)) continue;
                            var valStr = prop.Tag?.GenericValue?.ToString() ?? "";
                            if (valStr.Contains("Ignore", StringComparison.OrdinalIgnoreCase) ||
                                valStr.Contains("Overlap", StringComparison.OrdinalIgnoreCase) ||
                                valStr == "0" || valStr == "1")
                                return false;
                            if (valStr.Contains("Block", StringComparison.OrdinalIgnoreCase) || valStr == "2")
                                return true;
                        }
                    }
                }
                // Check ObjectType: if it's WorldStatic/WorldDynamic/Pawn/etc., default response to Pawn is Block
                return true;
            }

            return fallbackBlocks;
        }

        private static bool TryGetCollisionEnabled(FStructFallback bi, out string val)
        {
            foreach (var p in bi.Properties)
            {
                if (p.Name.Text.Equals("CollisionEnabled", StringComparison.OrdinalIgnoreCase))
                {
                    val = p.Tag?.GenericValue?.ToString() ?? "";
                    return !string.IsNullOrEmpty(val);
                }
            }
            val = "";
            return false;
        }

        private static void ParseWalkableSlope(UObject obj, out byte behavior, out float angleDeg)
        {
            behavior = 0;
            angleDeg = 0f;
            if (obj.TryGetValue(out FStructFallback ws, "WalkableSlopeOverride"))
                ParseWalkableSlopeStruct(ws, out behavior, out angleDeg);
        }

        private static void ParseWalkableSlopeFromBodyInstance(FStructFallback bi, out byte behavior, out float angleDeg)
        {
            behavior = 0;
            angleDeg = 0f;
            if (bi.TryGetValue(out FStructFallback ws, "WalkableSlopeOverride"))
                ParseWalkableSlopeStruct(ws, out behavior, out angleDeg);
        }

        private static void ParseWalkableSlopeStruct(FStructFallback ws, out byte behavior, out float angleDeg)
        {
            behavior = 0;
            angleDeg = ws.GetOrDefault("WalkableSlopeAngle", 0f);
            foreach (var p in ws.Properties)
            {
                if (!p.Name.Text.Equals("WalkableSlopeBehavior", StringComparison.OrdinalIgnoreCase)) continue;
                var s = p.Tag?.GenericValue?.ToString() ?? "";
                if (s.Contains("Increase", StringComparison.OrdinalIgnoreCase) || s == "1") behavior = 1;
                else if (s.Contains("Decrease", StringComparison.OrdinalIgnoreCase) || s == "2") behavior = 2;
                else if (s.Contains("Unwalkable", StringComparison.OrdinalIgnoreCase) || s == "3") behavior = 3;
                else behavior = 0;
            }
        }

        private static bool IsWaterSurfaceMeshOrPhysMat(UStaticMeshComponent smc, string meshPath)
        {
            if (meshPath.Contains("SM_Surface_1x1", StringComparison.OrdinalIgnoreCase) ||
                meshPath.Contains("SM_River_PlaneOver", StringComparison.OrdinalIgnoreCase) ||
                meshPath.Contains("FlowmapRiver", StringComparison.OrdinalIgnoreCase))
                return true;
            if (smc.TryGetValue(out FStructFallback bi, "BodyInstance") &&
                bi.TryGetValue(out FPackageIndex pm, "PhysMaterialOverride") &&
                pm.Name.Contains("Water", StringComparison.OrdinalIgnoreCase))
                return true;
            return false;
        }

        private static FStructFallback? ResolveBodyInstance(UObject comp)
        {
            UObject? cur = comp;
            for (int i = 0; i < 6 && cur != null; i++)
            {
                if (cur.TryGetValue(out FStructFallback bi, "BodyInstance"))
                    return bi;
                cur = cur.Template?.Load();
            }
            return null;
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

        private List<BpScsCollisionComp> GetBlueprintScsComponents(UObject actor)
        {
            var clsKey = actor.Class?.GetPathName() ?? actor.ExportType;
            if (_bpScsCache.TryGetValue(clsKey, out var cached)) return cached;

            var list = new List<BpScsCollisionComp>();
            try
            {
                if (actor.Class?.TryLoad<UStruct>(out var bpClass) == true && bpClass.Owner != null)
                {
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

                    var scsNodes = bpExports.Where(e => e.ExportType == "SCS_Node").ToList();
                    foreach (var node in scsNodes)
                    {
                        var varName = node.GetOrDefault<FName>("InternalVariableName").Text;
                        var compTmpl = node.GetOrDefault<FPackageIndex?>("ComponentTemplate")?.Load<USceneComponent>();
                        if (compTmpl != null)
                        {
                            scsTemplates.Add(compTmpl);
                            if (!string.IsNullOrEmpty(varName)) compToVarName[compTmpl] = varName;
                        }
                    }
                    foreach (var node in scsNodes)
                    {
                        var parentComp = node.GetOrDefault<FPackageIndex?>("ComponentTemplate")?.Load<USceneComponent>();
                        if (parentComp == null) continue;
                        var childNodes = node.GetOrDefault<FPackageIndex?[]>("ChildNodes", []);
                        foreach (var cnRef in childNodes)
                        {
                            var cn = cnRef?.Load();
                            var childComp = cn?.GetOrDefault<FPackageIndex?>("ComponentTemplate")?.Load<USceneComponent>();
                            if (childComp != null) compToParent[childComp] = parentComp;
                        }
                    }

                    foreach (var be in bpExports)
                    {
                        if (be is not UStaticMeshComponent smc) continue;
                        if (scsTemplates.Count > 0 && !scsTemplates.Contains(smc)) continue;
                        if (be.ExportType.Contains("HLOD", StringComparison.OrdinalIgnoreCase) ||
                            be.ExportType.Contains("Landscape", StringComparison.OrdinalIgnoreCase)) continue;

                        var sm = ResolveStaticMesh(smc);
                        if (sm == null || IsAlwaysSkippedMesh(sm.GetPathName())) continue;

                        var chain = new List<USceneComponent>();
                        USceneComponent? cur = smc;
                        var guard = new HashSet<UObject>();
                        while (cur != null && guard.Add(cur))
                        {
                            chain.Add(cur);
                            if (compToParent.TryGetValue(cur, out var p)) cur = p;
                            else cur = cur.AttachParent?.Load<USceneComponent>();
                        }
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

                        var cmesh = GetOrRegisterSolidMesh(sm);
                        if (cmesh == null) continue;
                        var bi = ResolveBodyInstance(smc);
                        if (!DoesComponentBlockPawn(bi, false, cmesh.DefaultBlocksPawn, out var slopeBeh, out var slopeAng))
                            continue;
                        byte effBeh = slopeBeh != 0 ? slopeBeh : cmesh.SlopeBehavior;
                        float effAng = slopeBeh != 0 ? slopeAng : cmesh.SlopeAngleDeg;

                        var varName = compToVarName.TryGetValue(smc, out var vn) ? vn : smc.Name.Replace("_GEN_VARIABLE", "");
                        list.Add(new BpScsCollisionComp(smc.Name, varName, cmesh.Id, effBeh, effAng, rel, instTfs));
                    }
                }
            }
            catch { }

            _bpScsCache[clsKey] = list;
            return list;
        }

        private static Affine3D ComputeComponentWorldTransform(USceneComponent comp, Dictionary<UObject, (FTransform Tf, Affine3D Mat)> cache)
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
                    worldMat = Affine3D.Multiply(worldMat, localMat);
                    worldTf = localTf * worldTf;
                    worldTf.Rotation.Normalize();
                }
                else
                {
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

        private static bool IsAbsurdSkyScale(in Affine3D m)
        {
            double sx2 = m.M00 * m.M00 + m.M10 * m.M10 + m.M20 * m.M20;
            double sy2 = m.M01 * m.M01 + m.M11 * m.M11 + m.M21 * m.M21;
            return sx2 > 1e8 || sy2 > 1e8;
        }

        private static bool IsAlwaysSkippedMesh(string path)
        {
            foreach (var kw in AlwaysSkippedMeshSubstrings)
                if (path.Contains(kw, StringComparison.OrdinalIgnoreCase))
                    return true;
            return false;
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
