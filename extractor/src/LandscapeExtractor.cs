using System.Runtime.InteropServices;
using CUE4Parse.FileProvider;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Actor;
using CUE4Parse.UE4.Assets.Exports.Component;
using CUE4Parse.UE4.Assets.Exports.Component.Landscape;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.Assets.Objects;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.Engine;
using CUE4Parse.UE4.Objects.UObject;

namespace IsleMapExtractor;

public sealed class LandscapeExtractor
{
    private static readonly string[] CanonicalLayers =
    [
        "Sand",      // weights_0.R
        "Grassland", // weights_0.G
        "Dirt",      // weights_0.B
        "Forest",    // weights_0.A
        "Jungle",    // weights_1.R
        "Rock",      // weights_1.G
        "Highland",  // weights_1.B
        "Redwoods",  // weights_1.A
        "ForestDry", // weights_2.R
    ];

    public static LandscapeManifestJson Extract(
        DefaultFileProvider provider,
        List<UObject> mainExports,
        AssetRegistry registry,
        string outDir,
        bool includeGrass,
        Action<InstanceRecordBin>? emitInstance,
        out FVector worldMin,
        out FVector worldMax,
        out FVector landMin,
        out FVector landMax,
        out ulong grassInstancesEmitted)
    {
        grassInstancesEmitted = 0;
        var lsDir = Path.Combine(outDir, "landscape");
        Directory.CreateDirectory(lsDir);

        var proxies = mainExports.OfType<ALandscapeProxy>().ToList();
        if (proxies.Count == 0)
            throw new InvalidOperationException("No ALandscapeProxy actors found in map.");

        // First pass: find global section grid bounds & base transform
        int minSecX = int.MaxValue, minSecY = int.MaxValue;
        int maxSecX = int.MinValue, maxSecY = int.MinValue;
        FVector origin = FVector.ZeroVector;
        FVector scale = new FVector(100, 100, 100);
        bool haveBase = false;
        UMaterialInterface? landscapeMat = null;

        var compEntries = new List<(ALandscapeProxy Proxy, ULandscapeComponent Comp, FVector ProxyLoc, FVector ProxyScale)>();
        foreach (var proxy in proxies)
        {
            var root = proxy.GetOrDefault<FPackageIndex?>("RootComponent")?.Load<USceneComponent>();
            var pLoc = root?.RelativeLocation ?? FVector.ZeroVector;
            var pScale = root?.RelativeScale3D ?? FVector.OneVector;
            if (!haveBase)
            {
                origin = pLoc;
                scale = pScale;
                haveBase = true;
            }
            if (landscapeMat == null && proxy.LandscapeMaterial != null)
                landscapeMat = proxy.LandscapeMaterial.Load<UMaterialInterface>();

            foreach (var cRef in proxy.LandscapeComponents)
            {
                if (!cRef.TryLoad<ULandscapeComponent>(out var comp)) continue;
                minSecX = Math.Min(minSecX, comp.SectionBaseX);
                minSecY = Math.Min(minSecY, comp.SectionBaseY);
                maxSecX = Math.Max(maxSecX, comp.SectionBaseX + comp.ComponentSizeQuads);
                maxSecY = Math.Max(maxSecY, comp.SectionBaseY + comp.ComponentSizeQuads);
                compEntries.Add((proxy, comp, pLoc, pScale));
            }
        }

        // Compute true global origin corresponding to (minSecX, minSecY)
        // Note: on WorldPartition proxies, ProxyLoc already sits at the proxy's local corner OR at the landscape origin!
        // Let's verify using our sample from DeepInspector:
        // Proxy 0: loc=(-609600,-609600,98511), comp0 sec=(0,0) relLoc=(0,0,0), comp1 sec=(254,0) relLoc=(254,0,0)!
        // Let's derive origin directly from each component's actual world position:
        // worldX = pLoc.X + (comp.RelativeLocation.X + localX) * pScale.X
        double globalOriginX = double.MaxValue, globalOriginY = double.MaxValue;
        double globalOriginZ = origin.Z;
        foreach (var (_, comp, pLoc, pScale) in compEntries)
        {
            double wx = pLoc.X + comp.RelativeLocation.X * pScale.X - (comp.SectionBaseX - minSecX) * pScale.X;
            double wy = pLoc.Y + comp.RelativeLocation.Y * pScale.Y - (comp.SectionBaseY - minSecY) * pScale.Y;
            if (wx < globalOriginX) globalOriginX = wx;
            if (wy < globalOriginY) globalOriginY = wy;
            globalOriginZ = pLoc.Z;
        }

        int gridW = (maxSecX - minSecX) + 1;
        int gridH = (maxSecY - minSecY) + 1;
        Console.WriteLine($"[Landscape] Stitching {compEntries.Count} components into {gridW}x{gridH} grid (origin=({globalOriginX:F0},{globalOriginY:F0},{globalOriginZ:F0}), scale={scale})...");

        var heightmap = new ushort[(long)gridW * gridH];
        Array.Fill(heightmap, (ushort)32768);
        var normals = new byte[(long)gridW * gridH * 2];
        Array.Fill(normals, (byte)128);
        var holes = new byte[(long)gridW * gridH];
        var weights0 = new byte[(long)gridW * gridH * 4];
        var weights1 = new byte[(long)gridW * gridH * 4];
        var weights2 = new byte[(long)gridW * gridH];

        // Extract ocean height & landscape material parameters
        var manifest = BuildLandscapeManifest(landscapeMat, registry, gridW, gridH,
            (float)globalOriginX, (float)globalOriginY, (float)globalOriginZ, scale);

        float oceanZ = manifest.OceanHeight;
        float minWZ = float.MaxValue, maxWZ = float.MinValue;
        float landMinX = float.MaxValue, landMinY = float.MaxValue, landMinZ = float.MaxValue;
        float landMaxX = float.MinValue, landMaxY = float.MinValue, landMaxZ = float.MinValue;

        // Channel offsets for FColor (memory order B, G, R, A)
        int[] fcolorChannelOffsets = [2, 1, 0, 3]; // R=2, G=1, B=0, A=3

        // Map canonical layer name -> index 0..8
        var layerIndexMap = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < CanonicalLayers.Length; i++) layerIndexMap[CanonicalLayers[i]] = i;

        // Cache decoded grass type varieties if includeGrass is enabled
        var grassVarietyCache = new Dictionary<string, List<GrassVarietyResolved>>(StringComparer.OrdinalIgnoreCase);

        int terrainIndex = 0;
        foreach (var (_, comp, pLoc, pScale) in compEntries)
        {
            Program.Progress("Preparing terrain", terrainIndex++, compEntries.Count);
            var hmTex = comp.GetHeightmap();
            if (hmTex == null) continue;

            var hmMip = hmTex.GetMip(0);
            var hmBytes = hmMip?.BulkData?.Data;
            if (hmBytes == null || hmBytes.Length == 0) continue;

            int hmStride = hmTex.PlatformData.SizeX;
            int hmHeight = hmTex.PlatformData.SizeY;
            int hmOffX = (int)MathF.Floor(hmStride * comp.HeightmapScaleBias.Z + 1e-4f);
            int hmOffY = (int)MathF.Floor(hmHeight * comp.HeightmapScaleBias.W + 1e-4f);

            int compVerts = comp.ComponentSizeQuads + 1;
            int subVerts = comp.SubsectionSizeQuads + 1;

            // Compute exact component base grid coordinates from its world transform so proxy offsets are exact
            int baseGX = (int)Math.Round(((pLoc.X + comp.RelativeLocation.X * pScale.X) - globalOriginX) / scale.X);
            int baseGY = (int)Math.Round(((pLoc.Y + comp.RelativeLocation.Y * pScale.Y) - globalOriginY) / scale.Y);

            // Prepare weightmap raw buffers for this component
            var wmTexs = comp.GetWeightmapTextures();
            var wmAllocs = comp.GetWeightmapLayerAllocations();
            var wmBuffers = new (byte[] Data, int Stride, int OffX, int OffY)?[wmTexs.Length];
            for (int t = 0; t < wmTexs.Length; t++)
            {
                var wt = wmTexs[t];
                var wm = wt?.GetMip(0)?.BulkData?.Data;
                if (wt != null && wm != null && wm.Length > 0)
                {
                    int ws = wt.PlatformData.SizeX;
                    int wh = wt.PlatformData.SizeY;
                    int wox = (int)MathF.Floor(ws * comp.WeightmapScaleBias.Z + 1e-4f);
                    int woy = (int)MathF.Floor(wh * comp.WeightmapScaleBias.W + 1e-4f);
                    wmBuffers[t] = (wm, ws, wox, woy);
                }
            }

            // Pre-resolve allocation target layers
            var resolvedAllocs = new List<(int TexIdx, int ByteOff, int CanonicalIdx, bool IsHole)>(wmAllocs.Length);
            foreach (var alloc in wmAllocs)
            {
                if (alloc.WeightmapTextureIndex >= wmBuffers.Length || wmBuffers[alloc.WeightmapTextureIndex] == null) continue;
                if (alloc.WeightmapTextureChannel >= 4) continue;

                var li = alloc.LayerInfo?.Load<ULandscapeLayerInfoObject>();
                var name = li?.LayerName.Text ?? alloc.LayerInfo?.Name ?? "";
                bool isHole = name.Contains("VISIBILITY", StringComparison.OrdinalIgnoreCase);
                int canonIdx = layerIndexMap.TryGetValue(name, out var ci) ? ci : -1;
                if (isHole || canonIdx >= 0)
                    resolvedAllocs.Add((alloc.WeightmapTextureIndex, fcolorChannelOffsets[alloc.WeightmapTextureChannel], canonIdx, isHole));
            }

            for (int ly = 0; ly < compVerts; ly++)
            {
                int gy = baseGY + ly;
                if ((uint)gy >= (uint)gridH) continue;

                int subNumY = ly == 0 ? 0 : (ly - 1) / (subVerts - 1);
                int subY = ly == 0 ? 0 : (ly - 1) % (subVerts - 1) + 1;
                int texY = subNumY * subVerts + subY;

                long rowBase = (long)gy * gridW;
                double worldY = globalOriginY + gy * scale.Y;

                for (int lx = 0; lx < compVerts; lx++)
                {
                    int gx = baseGX + lx;
                    if ((uint)gx >= (uint)gridW) continue;

                    int subNumX = lx == 0 ? 0 : (lx - 1) / (subVerts - 1);
                    int subX = lx == 0 ? 0 : (lx - 1) % (subVerts - 1) + 1;
                    int texX = subNumX * subVerts + subX;

                    int hmIdx = (texX + hmOffX + (texY + hmOffY) * hmStride) * 4;
                    if ((uint)(hmIdx + 3) >= (uint)hmBytes.Length) continue;

                    // FColor memory layout: [0]=B, [1]=G, [2]=R, [3]=A
                    byte b = hmBytes[hmIdx + 0];
                    byte g = hmBytes[hmIdx + 1];
                    byte r = hmBytes[hmIdx + 2];
                    byte a = hmBytes[hmIdx + 3];

                    ushort h16 = (ushort)((r << 8) | g);
                    long dstIdx = rowBase + gx;
                    heightmap[dstIdx] = h16;
                    normals[dstIdx * 2 + 0] = b;
                    normals[dstIdx * 2 + 1] = a;

                    float wz = (float)(globalOriginZ + ((h16 - 32768.0) / 128.0) * scale.Z);
                    if (wz < minWZ) minWZ = wz;
                    if (wz > maxWZ) maxWZ = wz;
                    if (wz > oceanZ - 250f)
                    {
                        float wx = (float)(globalOriginX + gx * scale.X);
                        if (wx < landMinX) landMinX = wx;
                        if (wx > landMaxX) landMaxX = wx;
                        if ((float)worldY < landMinY) landMinY = (float)worldY;
                        if ((float)worldY > landMaxY) landMaxY = (float)worldY;
                        if (wz < landMinZ) landMinZ = wz;
                        if (wz > landMaxZ) landMaxZ = wz;
                    }

                    if (resolvedAllocs.Count > 0)
                    {
                        // Clear shared-seam vertex channels before writing this component's exact weight vector (sum=255)
                        weights0[dstIdx * 4 + 0] = 0;
                        weights0[dstIdx * 4 + 1] = 0;
                        weights0[dstIdx * 4 + 2] = 0;
                        weights0[dstIdx * 4 + 3] = 0;
                        weights1[dstIdx * 4 + 0] = 0;
                        weights1[dstIdx * 4 + 1] = 0;
                        weights1[dstIdx * 4 + 2] = 0;
                        weights1[dstIdx * 4 + 3] = 0;
                        weights2[dstIdx] = 0;

                        foreach (var ra in resolvedAllocs)
                        {
                            var wb = wmBuffers[ra.TexIdx]!.Value;
                            int wIdx = (texX + wb.OffX + (texY + wb.OffY) * wb.Stride) * 4 + ra.ByteOff;
                            if ((uint)wIdx >= (uint)wb.Data.Length) continue;
                            byte wVal = wb.Data[wIdx];

                            if (ra.IsHole)
                            {
                                if (wVal > 0) holes[dstIdx] = wVal;
                            }
                            else if (ra.CanonicalIdx < 4)
                            {
                                weights0[dstIdx * 4 + ra.CanonicalIdx] = wVal;
                            }
                            else if (ra.CanonicalIdx < 8)
                            {
                                weights1[dstIdx * 4 + (ra.CanonicalIdx - 4)] = wVal;
                            }
                            else if (ra.CanonicalIdx == 8)
                            {
                                weights2[dstIdx] = wVal;
                            }
                        }
                    }
                }
            }

            // Optional Landscape Grass scatter from baked FLandscapeComponentGrassData!
            if (includeGrass && emitInstance != null && comp.GrassData is { NumElements: > 0, WeightOffsets: { Count: > 0 } wOffsets, HeightWeightData: { Length: > 0 } hwData })
            {
                grassInstancesEmitted += EmitGrassForComponent(
                    comp, baseGX, baseGY, gridW, gridH, globalOriginX, globalOriginY, globalOriginZ,
                    scale, heightmap, oceanZ, wOffsets, hwData, comp.GrassData.NumElements,
                    registry, null, grassVarietyCache, emitInstance);
            }
        }

        Program.Progress("Writing terrain maps");
        Console.WriteLine($"[Landscape] Writing binary terrain maps to {lsDir}...");
        File.WriteAllBytes(Path.Combine(lsDir, "heightmap.u16"), MemoryMarshal.AsBytes(heightmap.AsSpan()).ToArray());
        File.WriteAllBytes(Path.Combine(lsDir, "normals.rg8"), normals);
        File.WriteAllBytes(Path.Combine(lsDir, "holes.u8"), holes);
        File.WriteAllBytes(Path.Combine(lsDir, "weights_0.rgba8"), weights0);
        File.WriteAllBytes(Path.Combine(lsDir, "weights_1.rgba8"), weights1);
        File.WriteAllBytes(Path.Combine(lsDir, "weights_2.r8"), weights2);

        worldMin = new FVector((float)globalOriginX, (float)globalOriginY, minWZ);
        worldMax = new FVector((float)(globalOriginX + (gridW - 1) * scale.X), (float)(globalOriginY + (gridH - 1) * scale.Y), maxWZ);
        if (landMinX > landMaxX) { landMin = worldMin; landMax = worldMax; }
        else { landMin = new FVector(landMinX, landMinY, landMinZ); landMax = new FVector(landMaxX, landMaxY, landMaxZ); }

        Console.WriteLine($"[Landscape] World XY: [{worldMin.X:F0}..{worldMax.X:F0}] x [{worldMin.Y:F0}..{worldMax.Y:F0}] cm");
        Console.WriteLine($"[Landscape] Land  XY: [{landMin.X:F0}..{landMax.X:F0}] x [{landMin.Y:F0}..{landMax.Y:F0}] cm ({(landMax.X - landMin.X) / 100000f:F2} x {(landMax.Y - landMin.Y) / 100000f:F2} km)");
        if (includeGrass)
            Console.WriteLine($"[Landscape] Emitted {grassInstancesEmitted:N0} procedural ground-cover grass/fern/bush instances.");

        return manifest;
    }

    private sealed record GrassVarietyResolved(
        uint MeshId,
        string MeshName,
        float DensityPer10m2,
        float CumWeight,
        float MinScale,
        float MaxScale,
        bool CastShadow,
        bool IsStone,
        float RadiusCm);

    private static List<GrassVarietyResolved> ResolveGrassVarieties(
        UObject gtObj,
        Func<UStaticMesh, (uint Id, float RadiusCm, float HeightCm)?> resolveMesh)
    {
        var raw = new List<(uint MeshId, string Name, float Dens, float MinS, float MaxS, bool CastShadow, bool IsStone, float Rad)>();
        var rawVars = gtObj.GetOrDefault<FStructFallback[]>("GrassVarieties", []);
        foreach (var v in rawVars)
        {
            var meshRef = v.GetOrDefault<FPackageIndex?>("GrassMesh");
            var sm = meshRef?.Load<UStaticMesh>();
            if (sm == null) continue;
            var resolved = resolveMesh(sm);
            if (!resolved.HasValue) continue;
            var (meshId, rad, heightCm) = resolved.Value;
            if (rad < 35f) continue;

            float density = 1.0f;
            if (v.TryGetValue(out FPerPlatformFloat ppf, "GrassDensity"))
                density = ppf.Value;
            else if (v.TryGetValue(out float df, "GrassDensity"))
                density = df;
            density = Math.Clamp(density, 0.05f, 1500f);

            float minS = 0.78f, maxS = 1.24f;
            if (v.TryGetValue(out FStructFallback sx, "ScaleX"))
            {
                float lo = sx.GetOrDefault("Min", sx.GetOrDefault("LowerBound", 0.78f));
                float hi = sx.GetOrDefault("Max", sx.GetOrDefault("UpperBound", 1.24f));
                if (lo > 0.1f && hi >= lo)
                {
                    minS = lo;
                    maxS = MathF.Max(hi, lo + 0.18f);
                }
            }
            minS = Math.Clamp(minS, 0.35f, 2.5f);
            maxS = Math.Clamp(maxS, minS, 3.0f);

            var mn = sm.Name ?? "";
            bool isStone = mn.Contains("Rock", StringComparison.OrdinalIgnoreCase)
                || mn.Contains("Stone", StringComparison.OrdinalIgnoreCase)
                || mn.Contains("Gravel", StringComparison.OrdinalIgnoreCase)
                || mn.Contains("Root", StringComparison.OrdinalIgnoreCase);

            // Bushes, ferns, palms, tall wild grass, and banana/philodendron/dracaena plants cast crisp down-right shadows!
            bool castShadow = !isStone && (
                (rad >= 88f && heightCm >= 58f) ||
                mn.Contains("Bush", StringComparison.OrdinalIgnoreCase) ||
                mn.Contains("Fern", StringComparison.OrdinalIgnoreCase) ||
                mn.Contains("Palm", StringComparison.OrdinalIgnoreCase) ||
                mn.Contains("Banana", StringComparison.OrdinalIgnoreCase) ||
                mn.Contains("Philodendron", StringComparison.OrdinalIgnoreCase) ||
                mn.Contains("Dracaena", StringComparison.OrdinalIgnoreCase) ||
                mn.Contains("PlantsGrassMedium", StringComparison.OrdinalIgnoreCase));

            raw.Add((meshId, mn, density, minS, maxS, castShadow, isStone, rad));
        }

        float totalW = 0f;
        foreach (var r in raw) totalW += r.Dens;
        if (totalW <= 1e-6f) return [];

        var outList = new List<GrassVarietyResolved>(raw.Count);
        float acc = 0f;
        foreach (var r in raw)
        {
            acc += r.Dens / totalW;
            outList.Add(new GrassVarietyResolved(r.MeshId, r.Name, r.Dens, acc, r.MinS, r.MaxS, r.CastShadow, r.IsStone, r.Rad));
        }
        return outList;
    }

    private static ulong EmitGrassForComponent(
        ULandscapeComponent comp,
        int baseGX, int baseGY, int gridW, int gridH,
        double originX, double originY, double originZ,
        FVector scale,
        ushort[] heightmap,
        float oceanZ,
        Dictionary<FPackageIndex, int> weightOffsets,
        byte[] hwData,
        int numElements,
        AssetRegistry? registry,
        Func<UStaticMesh, (uint Id, float RadiusCm, float HeightCm)?>? customResolver,
        Dictionary<string, List<GrassVarietyResolved>> cache,
        Action<InstanceRecordBin> emit)
    {
        int side = (int)Math.Round(Math.Sqrt(numElements));
        if (side * side != numElements || side < 2) return 0;

        ulong emitted = 0;
        double compWorldW = comp.ComponentSizeQuads * scale.X;
        double compWorldH = comp.ComponentSizeQuads * scale.Y;
        double compOriginX = originX + baseGX * scale.X;
        double compOriginY = originY + baseGY * scale.Y;

        Func<UStaticMesh, (uint Id, float RadiusCm, float HeightCm)?> resolver = customResolver ?? (sm =>
        {
            if (registry == null || !registry.TryRegisterStaticMesh(sm, out var reg)) return null;
            float hz = sm.RenderData?.Bounds != null ? sm.RenderData.Bounds.BoxExtent.Z * 2f : reg.BoundsRadius;
            return (reg.Id, reg.BoundsRadius, hz);
        });

        foreach (var (gtRef, byteOffset) in weightOffsets)
        {
            if (byteOffset < 0 || byteOffset + numElements > hwData.Length) continue;
            var gtObj = gtRef.Load();
            if (gtObj == null) continue;

            var gtKey = gtObj.GetPathName();
            if (!cache.TryGetValue(gtKey, out var varieties))
            {
                varieties = ResolveGrassVarieties(gtObj, resolver);
                cache[gtKey] = varieties;
            }
            if (varieties.Count == 0) continue;

            // Choose realistic spawn rate per 3m x 3m cell (step=2 on 1.5m grass grid) by grass type category:
            // - Pure stone/gravel/sand types: sparse realistic rocks/pebbles
            // - Dense grass/fern/bush/herb carpets: lush 2.4-2.8 clumps per 3m x 3m cell (~1.8m avg spacing for 1.3-2.6m clumps!)
            // - Leaf litter / pine needles / dry floor: natural 1.3 patches per 3m x 3m cell
            bool isStoneOnlyType = gtKey.Contains("Dirt", StringComparison.OrdinalIgnoreCase)
                || gtKey.Contains("Gravel", StringComparison.OrdinalIgnoreCase)
                || gtKey.Contains("Sand", StringComparison.OrdinalIgnoreCase);
            bool isLeafFloorType = gtKey.Contains("Leaves", StringComparison.OrdinalIgnoreCase)
                || gtKey.Contains("PineNeedles", StringComparison.OrdinalIgnoreCase)
                || gtKey.Contains("Forest_Dry", StringComparison.OrdinalIgnoreCase);

            float maxInstancesPerCell = isStoneOnlyType ? 0.16f : (isLeafFloorType ? 1.20f : 2.55f);

            const int step = 2;
            uint seedBase = (uint)(gtKey.GetHashCode() ^ (baseGX * 73856093) ^ (baseGY * 19349663));
            for (int sy = 0; sy < side; sy += step)
            {
                for (int sx = 0; sx < side; sx += step)
                {
                    byte w = hwData[byteOffset + sy * side + sx];
                    if (w < 40) continue;

                    float expected = (w / 255f) * maxInstancesPerCell;
                    uint h0 = Hash32(seedBase ^ (uint)(sx * 374761393 + sy * 668265263));
                    int count = (int)MathF.Floor(expected);
                    float frac = expected - count;
                    if ((h0 & 0xFFFF) / 65535f < frac) count++;
                    if (count <= 0) continue;

                    for (int k = 0; k < count; k++)
                    {
                        uint h = Hash32(h0 ^ (uint)((k + 1) * 0x9E3779B9u));
                        uint h2 = Hash32(h ^ 0x85EBCA6Bu);

                        // Density-weighted variety pick via CDF!
                        float pick = (h & 0xFFFF) / 65535f;
                        var v = varieties[varieties.Count - 1];
                        for (int vi = 0; vi < varieties.Count; vi++)
                        {
                            if (pick <= varieties[vi].CumWeight)
                            {
                                v = varieties[vi];
                                break;
                            }
                        }

                        float jx = ((h2 & 0xFF) / 255f - 0.5f) * step * 1.15f;
                        float jy = (((h2 >> 8) & 0xFF) / 255f - 0.5f) * step * 1.15f;
                        double u = Math.Clamp((sx + 0.5 + jx) / side, 0.0, 0.9999);
                        double vv = Math.Clamp((sy + 0.5 + jy) / side, 0.0, 0.9999);

                        double wx = compOriginX + u * compWorldW;
                        double wy = compOriginY + vv * compWorldH;
                        int gx = Math.Clamp((int)Math.Round((wx - originX) / scale.X), 0, gridW - 1);
                        int gy = Math.Clamp((int)Math.Round((wy - originY) / scale.Y), 0, gridH - 1);
                        ushort h16 = heightmap[(long)gy * gridW + gx];
                        double wz = originZ + ((h16 - 32768.0) / 128.0) * scale.Z;
                        if (wz < oceanZ + 28.0) continue; // Keep beaches & ocean cleanly free of grass

                        float yaw = (((h2 >> 16) & 0xFF) / 255f) * MathF.Tau;
                        float sc = v.MinScale + (((h2 >> 24) & 0xFF) / 255f) * (v.MaxScale - v.MinScale);
                        float c = MathF.Cos(yaw) * sc;
                        float s = MathF.Sin(yaw) * sc;

                        ushort flags = SceneConstants.FlagIsGrass;
                        if (!v.IsStone) flags |= SceneConstants.FlagIsFoliage;
                        if (v.CastShadow) flags |= SceneConstants.FlagCastShadow;

                        emit(new InstanceRecordBin
                        {
                            MeshId = v.MeshId,
                            OverrideOffset = SceneConstants.InvalidId,
                            OverrideCount = 0,
                            Flags = flags,
                            R00 = c, R01 = -s, R02 = 0, R03 = (float)wx,
                            R10 = s, R11 = c, R12 = 0, R13 = (float)wy,
                            R20 = 0, R21 = 0, R22 = sc, R23 = (float)wz
                        });
                        emitted++;
                    }
                }
            }
        }
        return emitted;
    }

    /// <summary>
    /// Fast grass/fern/bush-only rebuild on an already-extracted scene directory:
    /// replays the exact deterministic grass mesh mapping against m_000000..m_000042, strips old FlagIsGrass
    /// instances from instances.bin, and writes density-weighted grass/ferns/bushes in ~10 seconds!
    /// </summary>
    public static int RebuildGrassOnly(DefaultFileProvider provider, string mapPath, string outDir)
    {
        var mfPath = Path.Combine(outDir, "manifest.json");
        var manifest = System.Text.Json.JsonSerializer.Deserialize<SceneManifestJson>(File.ReadAllText(mfPath))
            ?? throw new InvalidOperationException($"Failed to parse {mfPath}");
        var ls = manifest.Landscape;

        var hmBytes = File.ReadAllBytes(Path.Combine(outDir, "landscape", "heightmap.u16"));
        var heightmap = MemoryMarshal.Cast<byte, ushort>(hmBytes).ToArray();
        int gridW = ls.GridWidth, gridH = ls.GridHeight;

        var mainPkg = provider.LoadPackage(mapPath);
        var proxies = mainPkg.GetExports().OfType<ALandscapeProxy>().ToList();
        var compEntries = new List<(ULandscapeComponent Comp, FVector ProxyLoc, FVector ProxyScale)>();
        foreach (var proxy in proxies)
        {
            var root = proxy.GetOrDefault<FPackageIndex?>("RootComponent")?.Load<USceneComponent>();
            var pLoc = root?.RelativeLocation ?? FVector.ZeroVector;
            var pScale = root?.RelativeScale3D ?? FVector.OneVector;
            foreach (var cRef in proxy.LandscapeComponents)
                if (cRef.TryLoad<ULandscapeComponent>(out var comp))
                    compEntries.Add((comp, pLoc, pScale));
        }

        // Reproduce exact original sequential mesh ID assignment (0..42) from LandscapeExtractor.Extract()
        // and cross-verify every single mesh's radius/bounds against meshes/m_XXXXXX.bin!
        var meshIdByPath = new Dictionary<string, (uint Id, float RadiusCm, float HeightCm)>(StringComparer.OrdinalIgnoreCase);
        uint nextId = 0;
        var seenSkipped = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        (uint Id, float RadiusCm, float HeightCm)? ResolveExistingGrassMesh(UStaticMesh sm)
        {
            var key = sm.GetPathName();
            if (meshIdByPath.TryGetValue(key, out var hit)) return hit;
            if (seenSkipped.Contains(key)) return null;

            // Compute exact bounds from RenderData (note: original Extract registered ALL GrassMeshes BEFORE filtering rad < 35cm!)
            var rb = sm.RenderData?.Bounds;

            // Read existing binary header m_{nextId:D6}.bin and verify bounds match closely!
            var mp = Path.Combine(outDir, "meshes", $"m_{nextId:D6}.bin");
            if (!File.Exists(mp))
                throw new InvalidOperationException($"Expected existing grass mesh {mp} for {sm.Name}");

            using var br = new BinaryReader(File.OpenRead(mp));
            uint magic = br.ReadUInt32();
            uint ver = br.ReadUInt32();
            float minX = br.ReadSingle(), minY = br.ReadSingle(), minZ = br.ReadSingle();
            float maxX = br.ReadSingle(), maxY = br.ReadSingle(), maxZ = br.ReadSingle();
            float ex = (maxX - minX) * 0.5f, ey = (maxY - minY) * 0.5f, ez = (maxZ - minZ) * 0.5f;
            float binRad = MathF.Sqrt(ex * ex + ey * ey + ez * ez);
            float binHeight = maxZ - minZ;

            if (rb != null)
            {
                // Note: UE RenderData.Bounds can include Positive/NegativeBoundsExtension (wind sway padding),
                // so tight vertex AABB (bin) can be slightly smaller than UE RenderData.Bounds, never much larger!
                float ueX = rb.BoxExtent.X * 2f, ueY = rb.BoxExtent.Y * 2f, ueZ = rb.BoxExtent.Z * 2f;
                float bx = maxX - minX, by = maxY - minY, bz = maxZ - minZ;
                if (bx > ueX + 15f || by > ueY + 15f || bz > ueZ + 15f ||
                    MathF.Abs(bz - ueZ) > MathF.Max(55f, ueZ * 0.35f) ||
                    MathF.Abs(bx - ueX) > MathF.Max(80f, ueX * 0.35f) ||
                    MathF.Abs(by - ueY) > MathF.Max(80f, ueY * 0.35f))
                    throw new InvalidOperationException(
                        $"Mesh ID alignment mismatch at m_{nextId:D6} for {sm.Name}: " +
                        $"UE=({ueX:F1},{ueY:F1},{ueZ:F1}) vs bin=({bx:F1},{by:F1},{bz:F1})");
            }

            uint id = nextId++;
            var res = (id, binRad, binHeight);
            meshIdByPath[key] = res;
            Console.WriteLine($"  [GrassMesh] m_{id:D6} <= {sm.Name,-30} ({maxX-minX:F0}x{maxY-minY:F0}x{maxZ-minZ:F0}cm, rad={binRad:F1}cm)");
            return res;
        }

        // Pre-pass in exact original order to register all 43 grass meshes against m_000000..m_000042!
        var preSeenGt = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (comp, _, _) in compEntries)
        {
            if (comp.GrassData is not { NumElements: > 0, WeightOffsets: { Count: > 0 } wOffsets, HeightWeightData: { Length: > 0 } hwData })
                continue;
            foreach (var (gtRef, byteOffset) in wOffsets)
            {
                if (byteOffset < 0 || byteOffset + comp.GrassData.NumElements > hwData.Length) continue;
                var gtObj = gtRef.Load();
                if (gtObj == null || !preSeenGt.Add(gtObj.GetPathName())) continue;
                foreach (var v in gtObj.GetOrDefault<FStructFallback[]>("GrassVarieties", []))
                {
                    var sm = v.GetOrDefault<FPackageIndex?>("GrassMesh")?.Load<UStaticMesh>();
                    if (sm != null) ResolveExistingGrassMesh(sm);
                }
            }
        }
        Console.WriteLine($"[RebuildGrass] Verified {meshIdByPath.Count} existing grass/fern/bush meshes!");

        // Stream non-grass instances from existing instances.bin into instances.new.bin, then append new dense grass!
        var instPath = Path.Combine(outDir, "instances.bin");
        var tmpPath = Path.Combine(outDir, "instances.new.bin");
        ulong keptNonGrass = 0;
        ulong oldGrass = 0;
        ulong newGrass = 0;
        ulong newGrassShadow = 0;

        int recSize = Marshal.SizeOf<InstanceRecordBin>();
        var recBuf = new byte[recSize];

        using (var outFs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
        {
            // 1. Copy all existing non-grass instances
            using (var inFs = new FileStream(instPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20))
            {
                while (inFs.Read(recBuf, 0, recSize) == recSize)
                {
                    var rec = MemoryMarshal.Read<InstanceRecordBin>(recBuf);
                    if ((rec.Flags & SceneConstants.FlagIsGrass) != 0)
                    {
                        oldGrass++;
                        continue;
                    }
                    outFs.Write(recBuf, 0, recSize);
                    keptNonGrass++;
                }
            }

            // 2. Emit upgraded density-weighted grass/ferns/bushes/herbs/palms!
            var grassCache = new Dictionary<string, List<GrassVarietyResolved>>(StringComparer.OrdinalIgnoreCase);
            var scaleVec = new FVector(ls.ScaleX, ls.ScaleY, ls.ScaleZ);

            void Emit(InstanceRecordBin rec)
            {
                MemoryMarshal.Write(recBuf, in rec);
                outFs.Write(recBuf, 0, recSize);
                if ((rec.Flags & SceneConstants.FlagCastShadow) != 0) newGrassShadow++;
            }

            foreach (var (comp, pLoc, pScale) in compEntries)
            {
                if (comp.GrassData is not { NumElements: > 0, WeightOffsets: { Count: > 0 } wOffsets, HeightWeightData: { Length: > 0 } hwData })
                    continue;
                int baseGX = (int)Math.Round(((pLoc.X + comp.RelativeLocation.X * pScale.X) - ls.OriginX) / ls.ScaleX);
                int baseGY = (int)Math.Round(((pLoc.Y + comp.RelativeLocation.Y * pScale.Y) - ls.OriginY) / ls.ScaleY);
                newGrass += EmitGrassForComponent(
                    comp, baseGX, baseGY, gridW, gridH,
                    ls.OriginX, ls.OriginY, ls.OriginZ,
                    scaleVec, heightmap, ls.OceanHeight,
                    wOffsets, hwData, comp.GrassData.NumElements,
                    null, ResolveExistingGrassMesh, grassCache, Emit);
            }
        }

        File.Move(tmpPath, instPath, overwrite: true);

        manifest.InstanceCount = keptNonGrass + newGrass;
        manifest.Stats["grass_instances"] = newGrass;
        File.WriteAllText(mfPath, System.Text.Json.JsonSerializer.Serialize(manifest, new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));

        Console.WriteLine($"[RebuildGrass] Done! Replaced {oldGrass:N0} old grass -> {newGrass:N0} dense grass/ferns/bushes ({newGrassShadow:N0} shadow-casting); total instances = {manifest.InstanceCount:N0}.");
        return 0;
    }

    /// <summary>
    /// Exports lossless UE5 FLandscapeComponentGrassData weightmaps + exact UE5 FGrassVariety densities
    /// into extracted/gateway/grass_field.bin (~60 MB) so the Rust renderer can stream 100% true UE5
    /// grass/fern/clover/bush density per tile on demand without bloating instances.bin.
    /// </summary>
    public static int ExportGrassFieldOnly(DefaultFileProvider provider, string mapPath, string outDir)
    {
        var mfPath = Path.Combine(outDir, "manifest.json");
        var manifest = System.Text.Json.JsonSerializer.Deserialize<SceneManifestJson>(File.ReadAllText(mfPath))
            ?? throw new InvalidOperationException($"Failed to parse {mfPath}");
        var ls = manifest.Landscape;

        var mainPkg = provider.LoadPackage(mapPath);
        var proxies = mainPkg.GetExports().OfType<ALandscapeProxy>().ToList();
        var compEntries = new List<(ULandscapeComponent Comp, FVector ProxyLoc, FVector ProxyScale)>();
        foreach (var proxy in proxies)
        {
            var root = proxy.GetOrDefault<FPackageIndex?>("RootComponent")?.Load<USceneComponent>();
            var pLoc = root?.RelativeLocation ?? FVector.ZeroVector;
            var pScale = root?.RelativeScale3D ?? FVector.OneVector;
            foreach (var cRef in proxy.LandscapeComponents)
                if (cRef.TryLoad<ULandscapeComponent>(out var comp))
                    compEntries.Add((comp, pLoc, pScale));
        }

        // Reproduce exact sequential grass mesh ID assignment against existing m_000000..m_000043
        var meshIdByPath = new Dictionary<string, (uint Id, float RadiusCm, float HeightCm)>(StringComparer.OrdinalIgnoreCase);
        uint nextId = 0;

        (uint Id, float RadiusCm, float HeightCm)? ResolveExistingGrassMesh(UStaticMesh sm)
        {
            var key = sm.GetPathName();
            if (meshIdByPath.TryGetValue(key, out var hit)) return hit;

            var rb = sm.RenderData?.Bounds;
            var mp = Path.Combine(outDir, "meshes", $"m_{nextId:D6}.bin");
            if (!File.Exists(mp))
                throw new InvalidOperationException($"Expected existing grass mesh {mp} for {sm.Name}");

            using var br = new BinaryReader(File.OpenRead(mp));
            uint magic = br.ReadUInt32();
            uint ver = br.ReadUInt32();
            float minX = br.ReadSingle(), minY = br.ReadSingle(), minZ = br.ReadSingle();
            float maxX = br.ReadSingle(), maxY = br.ReadSingle(), maxZ = br.ReadSingle();
            float ex = (maxX - minX) * 0.5f, ey = (maxY - minY) * 0.5f, ez = (maxZ - minZ) * 0.5f;
            float binRad = MathF.Sqrt(ex * ex + ey * ey + ez * ez);
            float binHeight = maxZ - minZ;

            if (rb != null)
            {
                float ueX = rb.BoxExtent.X * 2f, ueY = rb.BoxExtent.Y * 2f, ueZ = rb.BoxExtent.Z * 2f;
                float bx = maxX - minX, by = maxY - minY, bz = maxZ - minZ;
                if (bx > ueX + 15f || by > ueY + 15f || bz > ueZ + 15f ||
                    MathF.Abs(bz - ueZ) > MathF.Max(55f, ueZ * 0.35f) ||
                    MathF.Abs(bx - ueX) > MathF.Max(80f, ueX * 0.35f) ||
                    MathF.Abs(by - ueY) > MathF.Max(80f, ueY * 0.35f))
                    throw new InvalidOperationException(
                        $"Mesh ID alignment mismatch at m_{nextId:D6} for {sm.Name}: " +
                        $"UE=({ueX:F1},{ueY:F1},{ueZ:F1}) vs bin=({bx:F1},{by:F1},{bz:F1})");
            }

            uint id = nextId++;
            var res = (id, binRad, binHeight);
            meshIdByPath[key] = res;
            return res;
        }

        // Register all grass meshes in exact canonical order first
        var preSeenGt = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (comp, _, _) in compEntries)
        {
            if (comp.GrassData is not { NumElements: > 0, WeightOffsets: { Count: > 0 } wOffsets, HeightWeightData: { Length: > 0 } hwData })
                continue;
            foreach (var (gtRef, byteOffset) in wOffsets)
            {
                if (byteOffset < 0 || byteOffset + comp.GrassData.NumElements > hwData.Length) continue;
                var gtObj = gtRef.Load();
                if (gtObj == null || !preSeenGt.Add(gtObj.GetPathName())) continue;
                foreach (var v in gtObj.GetOrDefault<FStructFallback[]>("GrassVarieties", []))
                {
                    var sm = v.GetOrDefault<FPackageIndex?>("GrassMesh")?.Load<UStaticMesh>();
                    if (sm != null) ResolveExistingGrassMesh(sm);
                }
            }
        }
        Console.WriteLine($"[ExportGrassField] Verified {meshIdByPath.Count} grass/fern/bush meshes.");

        // Collect all GrassTypes with true UE5 GrassDensity values
        var typeIndexByKey = new Dictionary<string, uint>(StringComparer.OrdinalIgnoreCase);
        var types = new List<(string Name, float TotalDensity, bool IsStoneOnly, bool IsLeafFloor, List<GrassVarietyResolved> Vars)>();
        var compBlocks = new List<(int BaseGX, int BaseGY, float Ox, float Oy, float W, float H, uint Side, List<(uint TypeId, uint SeedHash, byte[] Weights)> Layers)>();

        ulong totalWeightBytes = 0;
        int grassIndex = 0;
        foreach (var (comp, pLoc, pScale) in compEntries)
        {
            Program.Progress("Collecting grass", grassIndex++, compEntries.Count);
            if (comp.GrassData is not { NumElements: > 0, WeightOffsets: { Count: > 0 } wOffsets, HeightWeightData: { Length: > 0 } hwData })
                continue;
            int numEl = comp.GrassData.NumElements;
            int side = (int)Math.Round(Math.Sqrt(numEl));
            if (side * side != numEl || side < 2) continue;

            int baseGX = (int)Math.Round(((pLoc.X + comp.RelativeLocation.X * pScale.X) - ls.OriginX) / ls.ScaleX);
            int baseGY = (int)Math.Round(((pLoc.Y + comp.RelativeLocation.Y * pScale.Y) - ls.OriginY) / ls.ScaleY);
            float compOriginX = ls.OriginX + baseGX * ls.ScaleX;
            float compOriginY = ls.OriginY + baseGY * ls.ScaleY;
            float compWorldW = comp.ComponentSizeQuads * ls.ScaleX;
            float compWorldH = comp.ComponentSizeQuads * ls.ScaleY;

            var layers = new List<(uint TypeId, uint SeedHash, byte[] Weights)>();
            foreach (var (gtRef, byteOffset) in wOffsets)
            {
                if (byteOffset < 0 || byteOffset + numEl > hwData.Length) continue;
                var gtObj = gtRef.Load();
                if (gtObj == null) continue;

                // Quick non-zero check so empty weight layers don't bloat the file
                bool anyNonZero = false;
                for (int i = 0; i < numEl; i++)
                {
                    if (hwData[byteOffset + i] >= 12) { anyNonZero = true; break; }
                }
                if (!anyNonZero) continue;

                var gtKey = gtObj.GetPathName();
                if (!typeIndexByKey.TryGetValue(gtKey, out uint tid))
                {
                    var vars = ResolveGrassVarieties(gtObj, ResolveExistingGrassMesh);
                    if (vars.Count == 0) continue;
                    bool isStoneOnly = gtKey.Contains("Dirt", StringComparison.OrdinalIgnoreCase)
                        || gtKey.Contains("Gravel", StringComparison.OrdinalIgnoreCase)
                        || gtKey.Contains("Sand", StringComparison.OrdinalIgnoreCase);
                    bool isLeafFloor = gtKey.Contains("Leaves", StringComparison.OrdinalIgnoreCase)
                        || gtKey.Contains("PineNeedles", StringComparison.OrdinalIgnoreCase)
                        || gtKey.Contains("Forest_Dry", StringComparison.OrdinalIgnoreCase);
                    float sumDens = 0f;
                    foreach (var v in vars) sumDens += v.DensityPer10m2;
                    // Stone/gravel types have huge pebble counts (4332/100m2 for 12cm gravel); keep stones realistic (~8/100m2)
                    // while keeping 100% REAL UE5 GrassDensity for all vegetation!
                    float effectiveDens = isStoneOnly ? MathF.Min(sumDens, 8.0f) : sumDens;
                    tid = (uint)types.Count;
                    typeIndexByKey[gtKey] = tid;
                    var shortName = gtObj.Name ?? gtKey;
                    types.Add((shortName, effectiveDens, isStoneOnly, isLeafFloor, vars));
                    Console.WriteLine($"  [GrassType #{tid,2}] {shortName,-34} vars={vars.Count,2}  UE5_dens={sumDens,7:F1} -> eff={effectiveDens,7:F1} /100m^2");
                }

                var wCopy = new byte[numEl];
                Buffer.BlockCopy(hwData, byteOffset, wCopy, 0, numEl);
                uint seedHash = Fnv1a32(gtKey);
                layers.Add((tid, seedHash, wCopy));
                totalWeightBytes += (ulong)numEl;
            }

            if (layers.Count > 0)
                compBlocks.Add((baseGX, baseGY, compOriginX, compOriginY, compWorldW, compWorldH, (uint)side, layers));
        }

        Program.Progress("Saving grass data", step: 3);
        var outPath = Path.Combine(outDir, "grass_field.bin");
        using (var bw = new BinaryWriter(new FileStream(outPath, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20)))
        {
            bw.Write((byte)'I'); bw.Write((byte)'G'); bw.Write((byte)'R'); bw.Write((byte)'F');
            bw.Write(1u); // version
            bw.Write((uint)types.Count);
            bw.Write((uint)compBlocks.Count);

            foreach (var t in types)
            {
                var nameBytes = System.Text.Encoding.UTF8.GetBytes(t.Name);
                bw.Write((uint)nameBytes.Length);
                bw.Write(nameBytes);
                bw.Write(t.TotalDensity);
                bw.Write((byte)(t.IsStoneOnly ? 1 : 0));
                bw.Write((byte)(t.IsLeafFloor ? 1 : 0));
                bw.Write((ushort)t.Vars.Count);
                foreach (var v in t.Vars)
                {
                    bw.Write(v.MeshId);
                    bw.Write(v.DensityPer10m2);
                    bw.Write(v.CumWeight);
                    bw.Write(v.MinScale);
                    bw.Write(v.MaxScale);
                    bw.Write(v.RadiusCm);
                    uint flags = 0;
                    if (v.IsStone) flags |= 1u;
                    if (v.CastShadow) flags |= 2u;
                    if (!v.IsStone) flags |= 4u; // is_foliage
                    flags |= 8u; // align_to_surface
                    bw.Write(flags);
                }
            }

            foreach (var cb in compBlocks)
            {
                bw.Write(cb.BaseGX);
                bw.Write(cb.BaseGY);
                bw.Write(cb.Ox);
                bw.Write(cb.Oy);
                bw.Write(cb.W);
                bw.Write(cb.H);
                bw.Write(cb.Side);
                bw.Write((uint)cb.Layers.Count);
                foreach (var l in cb.Layers)
                {
                    bw.Write(l.TypeId);
                    bw.Write(l.SeedHash);
                    bw.Write(l.Weights);
                }
            }
        }

        var szMb = new FileInfo(outPath).Length / (1024.0 * 1024.0);
        Console.WriteLine($"[ExportGrassField] Wrote {outPath} ({szMb:F2} MB): {types.Count} grass types, {compBlocks.Count} components, {totalWeightBytes / (1024.0 * 1024.0):F2} MB raw UE5 weightmaps!");
        return 0;
    }

    private static uint Fnv1a32(string s)
    {
        uint h = 2166136261u;
        foreach (char c in s)
        {
            h ^= (byte)c;
            h *= 16777619u;
        }
        return h;
    }

    private static uint Hash32(uint x)
    {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    private static LandscapeManifestJson BuildLandscapeManifest(
        UMaterialInterface? mat,
        AssetRegistry registry,
        int gridW, int gridH,
        float originX, float originY, float originZ,
        FVector scale)
    {
        var scalars = new Dictionary<string, float>(StringComparer.OrdinalIgnoreCase);
        var vectors = new Dictionary<string, FLinearColor>(StringComparer.OrdinalIgnoreCase);
        var texParams = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        // Walk MI_Landscape_Island -> M_Landscape_Island parent chain + CachedExpressionData defaults
        UMaterialInterface? cur = mat;
        int depth = 0;
        while (cur != null && depth < 6)
        {
            if (cur is UMaterialInstanceConstant mic)
            {
                foreach (var sp in mic.ScalarParameterValues) scalars.TryAdd(sp.Name, sp.ParameterValue);
                foreach (var vp in mic.VectorParameterValues) if (vp.ParameterValue.HasValue) vectors.TryAdd(vp.Name, vp.ParameterValue.Value);
                foreach (var tp in mic.TextureParameterValues)
                {
                    var p = tp.ParameterValue?.ResolvedObject?.GetPathName();
                    if (!string.IsNullOrEmpty(p)) texParams.TryAdd(tp.Name, p);
                }
                cur = mic.Parent?.Load<UMaterialInterface>();
            }
            else if (cur is UMaterial um)
            {
                AssetRegistry.MergeMaterialCachedDefaults(um, scalars, vectors, texParams);
                break;
            }
            else break;
            depth++;
        }

        float GetScalar(string k, float def) => scalars.TryGetValue(k, out var v) ? v : def;
        string GetTex(string k, string def) => texParams.TryGetValue(k, out var v) && !string.IsNullOrEmpty(v) ? v : def;
        uint RegTex(string path, bool srgb) => registry.TryRegisterTextureByPath(path, srgb, isLandscape: true, out var id, out _) ? id : SceneConstants.InvalidId;

        var manifest = new LandscapeManifestJson
        {
            GridWidth = gridW,
            GridHeight = gridH,
            OriginX = originX,
            OriginY = originY,
            OriginZ = originZ,
            ScaleX = scale.X,
            ScaleY = scale.Y,
            ScaleZ = scale.Z,
            OceanHeight = GetScalar("OceanHeight", 20210f),
            OceanWetnessBlend = GetScalar("OceanWetnessOffsetTop", 75f),
            MacroVariationTex = RegTex("/Game/TheIsle/MaterialLibrary/Landscape/Velada/Textures/T_MacroVariation.T_MacroVariation", true),
            DetailAlbedoTex = RegTex("/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_Landscape_Detail_01_D.T_Landscape_Detail_01_D", true),
            DetailNormalTex = RegTex("/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_Landscape_Detail_01_N.T_Landscape_Detail_01_N", false),
            CliffAlbedoTex = RegTex(GetTex("Cliff Diffuse", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_Albedo_Tiled_Rock_009.T_Albedo_Tiled_Rock_009"), true),
            CliffNormalTex = RegTex(GetTex("Cliff Normal", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_RockLandscape01_N.T_RockLandscape01_N"), false),
            CliffTint = [1.06f, 0.99f, 0.86f],
            CliffTilingCm = 420f,
            CliffRoughness = GetScalar("Cliff Roughness", 0.75f),
        };

        // True UE5 MI_Landscape_Island + M_Landscape_Island textures & biome colorimetry:
        // - Rock (PM_Gravel): true T_Jungle_Rock_Gravel_D + N with UE5 Gravel Desat=0.90 & warm volcanic tan matching RockDistanceColor
        // - Highland (PM_Grass_Dry): UE5 Grassland Dry Distant golden-straw savannah (Desat=0.52, warm ochre-gold)
        // - Dirt: UE5 Dirt Desaturation=0.44 pale dusty trails (fixes terracotta shift!)
        // - Grassland/Forest/Jungle/Redwoods/ForestDry: warm UE5 yellow-olive hues calibrated for linear mipmaps & ACES Filmic!
        var layerSpecs = new (string Name, string Albedo, string Normal, float[] Tint, float Bright, float Desat, float Rough, float TilingCm)[]
        {
            ("Sand",
                GetTex("Sand Diffuse", "/Game/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_whtP7f_4K_Albedo.T_Sand_whtP7f_4K_Albedo"),
                GetTex("Sand Normal", "/Game/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_whtP7f_4K_Normal.T_Sand_whtP7f_4K_Normal"),
                [1.00f, 0.92f, 0.82f], 0.86f, 0.12f, GetScalar("Sand Roughness", 0.86f), 550f),
            ("Grassland",
                GetTex("Grassland Diffuse", "/Game/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_and_Grass_HwC9Sr_Albedo.T_Sand_and_Grass_HwC9Sr_Albedo"),
                GetTex("Grassland Normal", "/Game/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_and_Grass_HwC9Sr_Normal.T_Sand_and_Grass_HwC9Sr_Normal"),
                [1.00f, 1.06f, 0.62f], 0.98f, 0.16f, GetScalar("Grassland Roughness", 0.88f), 620f),
            ("Dirt",
                GetTex("Dirt A Diffuse", "/Game/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_LightDirt_D.T_LightDirt_D"),
                GetTex("Dirt A Normal", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_LightDirt_N.T_LightDirt_N"),
                [1.02f, 0.96f, 0.74f], 0.70f, Math.Clamp(GetScalar("Dirt Desaturation", 0.40f) + 0.04f, 0.35f, 0.55f), 0.90f, 520f),
            ("Forest",
                GetTex("Leaves Diffuse", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestGround01_D.T_ForestGround01_D"),
                GetTex("Leaves Normal", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestGround01_N.T_ForestGround01_N"),
                [0.98f, 1.06f, 0.56f], 0.96f, 0.22f, GetScalar("Leaves Roughness", 0.84f), 580f),
            ("Jungle",
                GetTex("Redwoods A Diffuse", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestMulch.T_ForestMulch"),
                GetTex("Redwoods A Normal", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestMulch_N.T_ForestMulch_N"),
                [0.96f, 1.08f, 0.62f], 1.08f, 0.20f, 0.82f, 540f),
            ("Rock",
                "/Game/TheIsle/MaterialLibrary/Landscape/Velada/Textures/T_Jungle_Rock_Gravel_D.T_Jungle_Rock_Gravel_D",
                "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_Jungle_Rock_Gravel_N.T_Jungle_Rock_Gravel_N",
                [1.04f, 0.91f, 0.70f], 6.40f, Math.Clamp(GetScalar("Gravel Desaturation", 1.0f), 0.85f, 1.0f), 0.90f, 440f),
            ("Highland",
                GetTex("Grassland Diffuse", "/Game/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_and_Grass_HwC9Sr_Albedo.T_Sand_and_Grass_HwC9Sr_Albedo"),
                GetTex("Grassland Normal", "/Game/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_and_Grass_HwC9Sr_Normal.T_Sand_and_Grass_HwC9Sr_Normal"),
                [1.14f, 0.94f, 0.56f], 1.95f, Math.Clamp(GetScalar("Grassland Dry Distant Desaturation", 0.50f), 0.45f, 0.62f), 0.88f, 660f),
            ("Redwoods",
                GetTex("Redwoods A Diffuse", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestMulch.T_ForestMulch"),
                GetTex("Redwoods A Normal", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestMulch_N.T_ForestMulch_N"),
                [1.02f, 0.96f, 0.68f], 1.18f, GetScalar("Redwoods Desaturation", 0.22f), 0.80f, 580f),
            ("ForestDry",
                GetTex("Leaves Diffuse", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestGround01_D.T_ForestGround01_D"),
                GetTex("Leaves Normal", "/Game/TheIsle/MaterialLibrary/Landscape/Templates/JungleForest/Textures/T_ForestGround01_N.T_ForestGround01_N"),
                [1.10f, 0.96f, 0.64f], 1.12f, 0.28f, 0.86f, 600f),
        };

        for (int i = 0; i < layerSpecs.Length; i++)
        {
            var s = layerSpecs[i];
            manifest.Layers.Add(new LandscapeLayerJson
            {
                Index = i,
                Name = s.Name,
                AlbedoTex = RegTex(s.Albedo, true),
                NormalTex = RegTex(s.Normal, false),
                TintColor = s.Tint,
                Brightness = s.Bright,
                Desaturation = s.Desat,
                Roughness = s.Rough,
                TilingCm = s.TilingCm,
            });
        }

        return manifest;
    }
}
