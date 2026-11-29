using CUE4Parse.FileProvider;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse_Conversion.Options;
using CUE4Parse_Conversion.Textures;

namespace IsleMapExtractor;

internal static class LandscapeMatProbe
{
    public static int Run(DefaultFileProvider provider)
    {
        var miPath = "TheIsle/Content/TheIsle/Maps/Developer/Biomes2Assets/Landscape/MI_Landscape_Island.uasset";
        var pkg = provider.LoadPackage(miPath);
        var mi = pkg.GetExports().OfType<UMaterialInstanceConstant>().First();

        Console.WriteLine($"=== MI: {mi.GetPathName()} ===");
        Console.WriteLine("TextureParameters:");
        foreach (var tp in mi.TextureParameterValues)
            Console.WriteLine($"  '{tp.Name}' => {tp.ParameterValue?.ResolvedObject?.GetPathName()}");
        Console.WriteLine("ScalarParameters:");
        foreach (var sp in mi.ScalarParameterValues)
            Console.WriteLine($"  '{sp.Name}' = {sp.ParameterValue}");
        Console.WriteLine("VectorParameters:");
        foreach (var vp in mi.VectorParameterValues)
            Console.WriteLine($"  '{vp.Name}' = {vp.ParameterValue} (lin: {vp.ParameterValue?.R:F3},{vp.ParameterValue?.G:F3},{vp.ParameterValue?.B:F3})");

        if (mi.Parent?.TryLoad<UMaterial>(out var master) == true)
        {
            Console.WriteLine($"\n=== MASTER: {master.GetPathName()} ===");
            // Inspect MaterialFunction imports/dependencies in master package!
            var masterPkg = master.Owner!;
            Console.WriteLine("Package imports containing Landscape / Layer / MaterialFunction / Texture:");
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var imp in masterPkg.GetExports())
                Console.WriteLine($"  export {imp.ExportType} '{imp.Name}'");

            // Find all landscape material functions and textures in Biomes2Assets/Landscape & MaterialLibrary/Landscape!
            Console.WriteLine("\n=== ALL LANDSCAPE MATERIAL FUNCTIONS & TEXTURES IN PAKS ===");
            var mfFiles = provider.Files.Keys
                .Where(k => k.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase) &&
                            (k.Contains("/Landscape/", StringComparison.OrdinalIgnoreCase) &&
                             (k.Contains("MF_", StringComparison.OrdinalIgnoreCase) ||
                              k.Contains("ML_", StringComparison.OrdinalIgnoreCase) ||
                              k.Contains("M_Landscape", StringComparison.OrdinalIgnoreCase))))
                .OrderBy(k => k)
                .ToList();
            foreach (var mf in mfFiles)
            {
                Console.WriteLine($"\n--- {mf} ---");
                if (!provider.TryLoadPackage(mf, out var fp)) continue;
                foreach (var e in fp.GetExports())
                {
                    if (e is UMaterial um)
                    {
                        Console.WriteLine($"  UMaterial '{um.Name}' RefTexs={um.ReferencedTextures.Count}:");
                        for (int i = 0; i < um.ReferencedTextures.Count; i++)
                            Console.WriteLine($"    [{i}] {um.ReferencedTextures[i]?.ResolvedObject?.GetPathName()}");
                    }
                    else
                    {
                        Console.WriteLine($"  {e.ExportType} '{e.Name}' props=[{string.Join(", ", e.Properties.Select(p => p.Name))}]");
                        // Check if it references textures via Properties
                        foreach (var p in e.Properties)
                        {
                            var s = p.Tag?.GenericValue?.ToString() ?? "";
                            if (s.Contains("Texture", StringComparison.OrdinalIgnoreCase) || p.Name.Text.Contains("Texture", StringComparison.OrdinalIgnoreCase) || p.Name.Text.Contains("Function", StringComparison.OrdinalIgnoreCase))
                                Console.WriteLine($"      {p.Name} = {s}");
                        }
                    }
                }
            }

            // Also inspect average RGB of every albedo texture referenced by master!
            Console.WriteLine("\n=== MASTER REFERENCED TEXTURES PIXEL AVERAGES ===");
            var topts = new ExportOptions(texturePlatform: ETexturePlatform.DesktopMobile);
            for (int i = 0; i < master.ReferencedTextures.Count; i++)
            {
                var rt = master.ReferencedTextures[i];
                var path = rt?.ResolvedObject?.GetPathName() ?? "<null>";
                if (path.EndsWith("_N", StringComparison.OrdinalIgnoreCase) || path.Contains("Normal", StringComparison.OrdinalIgnoreCase))
                    continue;
                if (rt?.TryLoad<UTexture2D>(out var t2d) == true)
                {
                    try
                    {
                        var dec = t2d.Decode(128, topts);
                        if (dec != null && (dec.PixelFormat == EPixelFormat.PF_R8G8B8A8 || dec.PixelFormat == EPixelFormat.PF_B8G8R8A8))
                        {
                            bool bgra = dec.PixelFormat == EPixelFormat.PF_B8G8R8A8;
                            int px = dec.Width * dec.Height;
                            double r=0, g=0, b=0;
                            for (int k = 0; k < px; k++) { r += dec.Data[k*4+(bgra?2:0)]; g += dec.Data[k*4+1]; b += dec.Data[k*4+(bgra?0:2)]; }
                            Console.WriteLine($"  [{i,2}] {t2d.PlatformData.SizeX}x{t2d.PlatformData.SizeY} avgRGB=({r/px:F0},{g/px:F0},{b/px:F0}) {path}");
                        }
                    }
                    catch { Console.WriteLine($"  [{i,2}] (decode err) {path}"); }
                }
            }
        }
        return 0;
    }

    public static int PatchVolcanoRock(DefaultFileProvider provider, string outDir)
    {
        var opts = new ExportOptions(texturePlatform: ETexturePlatform.DesktopMobile);
        void WriteTex(string pkgPath, int texId, bool isSrgb)
        {
            var pkg = provider.LoadPackage(pkgPath);
            var tex = pkg.GetExports().OfType<UTexture2D>().First();
            var dec = tex.Decode(2048, opts) ?? throw new Exception($"Failed decode {pkgPath}");
            var px = dec.Width * dec.Height;
            var rgba = new byte[px * 4];
            if (dec.PixelFormat == EPixelFormat.PF_R8G8B8A8)
                Buffer.BlockCopy(dec.Data, 0, rgba, 0, px * 4);
            else if (dec.PixelFormat == EPixelFormat.PF_B8G8R8A8)
            {
                for (int i = 0; i < px; i++)
                {
                    rgba[i * 4 + 0] = dec.Data[i * 4 + 2];
                    rgba[i * 4 + 1] = dec.Data[i * 4 + 1];
                    rgba[i * 4 + 2] = dec.Data[i * 4 + 0];
                    rgba[i * 4 + 3] = dec.Data[i * 4 + 3];
                }
            }
            var dst = Path.Combine(outDir, "textures", $"t_{texId:D6}.tex");
            using var fs = new FileStream(dst, FileMode.Create, FileAccess.Write);
            using var bw = new BinaryWriter(fs);
            bw.Write(SceneConstants.TexMagic);
            bw.Write(SceneConstants.FormatVersion);
            bw.Write((uint)dec.Width);
            bw.Write((uint)dec.Height);
            bw.Write(isSrgb && tex.SRGB ? 1u : 0u);
            bw.Write(4u);
            bw.Write(rgba);
            Console.WriteLine($"[Patch] Wrote {dst} ({dec.Width}x{dec.Height}, srgb={isSrgb && tex.SRGB}) from {pkgPath}");
        }

        WriteTex("TheIsle/Content/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_and_Pebbles_aLdzhb_Albedo.uasset", 15, true);
        WriteTex("TheIsle/Content/TheIsle/Maps/Developer/Biomes2Assets/Landscape/Textures/T_Sand_and_Pebbles_aLdzhb_Normal.uasset", 16, false);

        var mfPath = Path.Combine(outDir, "manifest.json");
        var manifest = System.Text.Json.JsonSerializer.Deserialize<SceneManifestJson>(File.ReadAllText(mfPath))!;
        manifest.Landscape.CliffTint = [0.96f, 0.92f, 0.84f];
        var patches = new (float[] Tint, float Bright, float Desat, float Rough, float Tiling)[]
        {
            ([1.00f, 0.97f, 0.90f], 0.95f, 0.18f, 0.86f, 550f), // Sand
            ([0.92f, 1.05f, 0.82f], 1.18f, 0.22f, 0.88f, 650f), // Grassland
            ([0.98f, 0.94f, 0.82f], 0.82f, 0.20f, 0.90f, 520f), // Dirt
            ([0.88f, 1.12f, 0.80f], 1.30f, 0.25f, 0.85f, 600f), // Forest
            ([0.84f, 1.14f, 0.80f], 1.45f, 0.26f, 0.82f, 560f), // Jungle
            ([0.98f, 0.93f, 0.80f], 0.56f, 0.45f, 0.90f, 520f), // Rock (Volcano ash-grey harmonizing with rim boulders!)
            ([1.02f, 1.02f, 0.80f], 1.30f, 0.22f, 0.88f, 700f), // Highland
            ([0.90f, 0.96f, 0.82f], 1.25f, 0.28f, 0.80f, 600f), // Redwoods
            ([1.02f, 0.98f, 0.80f], 1.28f, 0.28f, 0.86f, 620f), // ForestDry
        };
        for (int i = 0; i < manifest.Landscape.Layers.Count && i < patches.Length; i++)
        {
            var l = manifest.Landscape.Layers[i];
            l.TintColor = patches[i].Tint;
            l.Brightness = patches[i].Bright;
            l.Desaturation = patches[i].Desat;
            l.Roughness = patches[i].Rough;
            l.TilingCm = patches[i].Tiling;
        }
        File.WriteAllText(mfPath, System.Text.Json.JsonSerializer.Serialize(manifest, new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"[Patch] Updated {mfPath} with real in-game Volcano Rock + Distant biome palette!");
        return 0;
    }

    public static int ProbeRoads(DefaultFileProvider provider)
    {
        string[] paths =
        [
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dockyard/Structure/Materials/MI_DY_Concrete_Flooring_Clean.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dockyard/Structure/Materials/MI_DY_Asphalt_Cracked.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dome/Materials/MI_Poured_Concrete_NL.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dome/Materials/MI_Dome_Exterior_Kit_A.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dome/Materials/MI_Dome_Windows.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Materials/MI_Trim_Metal_003.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Materials/MI_Smooth_Painted_Wall_EXT.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Rocks/UniversalRocks/Materials/MI_UniversaBigRock_7.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Rocks/UniversalRocks/Materials/MI_UniversaBigRock_7_Grey.uasset",
        ];
        // Also resolve by substring search across provider.Files if path differs
        var targets = new[] { "MI_DY_Concrete_Flooring_Clean", "MI_DY_Asphalt_Cracked", "MI_Poured_Concrete_NL", "MI_Dome_Exterior_Kit_A", "MI_Dome_Windows", "MI_Trim_Metal_003", "MI_Smooth_Painted_Wall_EXT", "MI_UniversaBigRock_7", "MI_UniversaBigRock_7_Grey", "MI_Rock_Sharp_02_Grey" };
        foreach (var t in targets)
        {
            var match = provider.Files.Keys.FirstOrDefault(k => k.EndsWith("/" + t + ".uasset", StringComparison.OrdinalIgnoreCase));
            if (match == null) { Console.WriteLine($"MISS: {t}"); continue; }
            if (!provider.TryLoadPackage(match, out var pkg)) continue;
            var mi = pkg.GetExports().OfType<UMaterialInstanceConstant>().FirstOrDefault();
            if (mi == null) continue;
            Console.WriteLine($"\n=== {mi.GetPathName()} (parent={mi.Parent?.ResolvedObject?.GetPathName()}) ===");
            foreach (var tp in mi.TextureParameterValues)
                Console.WriteLine($"  TEX '{tp.Name}' => {tp.ParameterValue?.ResolvedObject?.GetPathName()}");
            foreach (var sp in mi.ScalarParameterValues)
                Console.WriteLine($"  SCL '{sp.Name}' = {sp.ParameterValue}");
            foreach (var vp in mi.VectorParameterValues)
                Console.WriteLine($"  VEC '{vp.Name}' = ({vp.ParameterValue?.R:F3},{vp.ParameterValue?.G:F3},{vp.ParameterValue?.B:F3},{vp.ParameterValue?.A:F3})");
        }
        return 0;
    }

    public static int ProbeGrass(DefaultFileProvider provider, string mapPath)
    {
        var pkg = provider.LoadPackage(mapPath);
        var proxies = pkg.GetExports().OfType<CUE4Parse.UE4.Assets.Exports.Actor.ALandscapeProxy>().ToList();
        var gtStats = new Dictionary<string, (UObject Obj, int Comps, long NonZeroCells, long WeightSum)>(StringComparer.OrdinalIgnoreCase);

        foreach (var p in proxies)
        {
            foreach (var cRef in p.LandscapeComponents)
            {
                if (!cRef.TryLoad<CUE4Parse.UE4.Assets.Exports.Component.Landscape.ULandscapeComponent>(out var comp)) continue;
                var gd = comp.GrassData;
                if (gd is not { NumElements: > 0, WeightOffsets: { Count: > 0 } wOff, HeightWeightData: { Length: > 0 } hw }) continue;
                foreach (var (gtRef, off) in wOff)
                {
                    if (off < 0 || off + gd.NumElements > hw.Length) continue;
                    var gt = gtRef.Load();
                    if (gt == null) continue;
                    long nz = 0, ws = 0;
                    for (int i = 0; i < gd.NumElements; i++)
                    {
                        byte w = hw[off + i];
                        if (w >= 32) { nz++; ws += w; }
                    }
                    var k = gt.GetPathName();
                    if (gtStats.TryGetValue(k, out var cur))
                        gtStats[k] = (cur.Obj, cur.Comps + 1, cur.NonZeroCells + nz, cur.WeightSum + ws);
                    else
                        gtStats[k] = (gt, 1, nz, ws);
                }
            }
        }

        Console.WriteLine($"=== GATEWAY LANDSCAPE GRASS TYPES ({gtStats.Count}) ===");
        foreach (var (k, st) in gtStats.OrderByDescending(x => x.Value.NonZeroCells))
        {
            var areaM2 = st.NonZeroCells * 2.25; // ~1.5m x 1.5m per grid sample
            Console.WriteLine($"\nGrassType: {k.Split('/').Last()} | comps={st.Comps} nonZeroCells={st.NonZeroCells:N0} (~{areaM2/1e6:F2} km2) avgW={(st.NonZeroCells>0 ? (double)st.WeightSum/st.NonZeroCells : 0):F1}");
            var vars = st.Obj.GetOrDefault<CUE4Parse.UE4.Assets.Objects.FStructFallback[]>("GrassVarieties", []);
            for (int i = 0; i < vars.Length; i++)
            {
                var v = vars[i];
                var sm = v.GetOrDefault<FPackageIndex?>("GrassMesh")?.Load<CUE4Parse.UE4.Assets.Exports.StaticMesh.UStaticMesh>();
                float dens = 1f;
                if (v.TryGetValue(out CUE4Parse.UE4.Objects.Engine.FPerPlatformFloat ppf, "GrassDensity")) dens = ppf.Value;
                else if (v.TryGetValue(out float df, "GrassDensity")) dens = df;
                float minS = 1f, maxS = 1f;
                if (v.TryGetValue(out CUE4Parse.UE4.Assets.Objects.FStructFallback sx, "ScaleX"))
                {
                    minS = sx.GetOrDefault("LowerBound", 1f);
                    maxS = sx.GetOrDefault("UpperBound", 1f);
                }
                var b = sm?.RenderData?.Bounds;
                float rad = b?.SphereRadius ?? -1f;
                var ext = b != null ? $"({b.BoxExtent.X*2:F0}x{b.BoxExtent.Y*2:F0}x{b.BoxExtent.Z*2:F0}cm)" : "?";
                Console.WriteLine($"  [{i}] dens={dens,6:F2}/10m2 scale=[{minS:F2}..{maxS:F2}] rad={rad,5:F1}cm {ext,-22} {sm?.Name ?? "<null>"}");
            }
        }
        return 0;
    }

    public static int ProbeSplines(DefaultFileProvider provider, string mapPath)
    {
        var mainPkg = provider.LoadPackage(mapPath);
        var mainExports = mainPkg.GetExports().ToList();
        var cellPaths = new List<string>();
        foreach (var e in mainExports)
        {
            if (!e.ExportType.Contains("WorldPartitionRuntimeLevelStreamingCell", StringComparison.OrdinalIgnoreCase)) continue;
            if (e.GetOrDefault("bIsHLOD", false)) continue;
            var lsObj = e.GetOrDefault<FPackageIndex?>("LevelStreaming")?.Load();
            if (lsObj != null && lsObj.TryGetValue(out CUE4Parse.UE4.Objects.UObject.FSoftObjectPath wa, "WorldAsset"))
                cellPaths.Add(wa.AssetPathName.Text);
        }

        // Targets: (label, targetX, targetY)
        var targets = new (string Label, double X, double Y)[]
        {
            ("s002348_float175", 235574, -428108),
            ("s002344_bury66",   230767, -426703),
            ("s004933_bury41",   239640, -437468),
            ("s004922_bury73",   246308, -446375),
            ("s004621_bury24m",  438142, -298102),
            ("s002207_high19m",  365221, -249328),
            ("s002752_float194", 365172,  -65345),
        };
        var found = new HashSet<string>();

        int totalRoadSplines = 0;
        var rvtPassCounts = new Dictionary<string, int>();
        var ownerClassCounts = new Dictionary<string, int>();
        var castShadowCounts = new Dictionary<string, int>();
        var hiddenCounts = new Dictionary<string, int>();

        void InspectExports(List<UObject> exports, string src)
        {
            foreach (var exp in exports)
            {
                if (exp is not CUE4Parse.UE4.Assets.Exports.Component.SplineMesh.USplineMeshComponent smc) continue;
                var matNames = string.Join(",", (smc.OverrideMaterials ?? []).Select(m => m?.Name ?? ""));
                var sm = smc.GetStaticMesh().IsNull ? null : smc.GetStaticMesh().Load<CUE4Parse.UE4.Assets.Exports.StaticMesh.UStaticMesh>();
                var smName = sm?.Name ?? "";
                if (!matNames.Contains("Road", StringComparison.OrdinalIgnoreCase) && !smName.Contains("Road", StringComparison.OrdinalIgnoreCase))
                    continue;
                totalRoadSplines++;

                var owner = smc.Outer?.Load();
                var ownerCls = owner?.ExportType ?? "null";
                ownerClassCounts[ownerCls] = ownerClassCounts.GetValueOrDefault(ownerCls) + 1;

                var rvtPass = smc.Properties.FirstOrDefault(p => p.Name.Text == "VirtualTextureRenderPassType")?.Tag?.GenericValue?.ToString() ?? "<unset>";
                rvtPassCounts[rvtPass] = rvtPassCounts.GetValueOrDefault(rvtPass) + 1;

                var cs = smc.Properties.FirstOrDefault(p => p.Name.Text == "CastShadow")?.Tag?.GenericValue?.ToString() ?? "<unset>";
                castShadowCounts[cs] = castShadowCounts.GetValueOrDefault(cs) + 1;

                var hid = smc.Properties.FirstOrDefault(p => p.Name.Text == "bHiddenInGame")?.Tag?.GenericValue?.ToString() ?? "<unset>";
                hiddenCounts[hid] = hiddenCounts.GetValueOrDefault(hid) + 1;

                // Compute world location
                var tf = smc.GetRelativeTransform();
                var parent = smc.AttachParent?.Load<CUE4Parse.UE4.Assets.Exports.Component.USceneComponent>();
                var pLoc = parent?.RelativeLocation ?? CUE4Parse.UE4.Objects.Core.Math.FVector.ZeroVector;
                var wx = tf.Translation.X + pLoc.X;
                var wy = tf.Translation.Y + pLoc.Y;
                var wz = tf.Translation.Z + pLoc.Z;

                foreach (var (lbl, tx, ty) in targets)
                {
                    if (found.Contains(lbl)) continue;
                    if (Math.Abs(wx - tx) < 1200 && Math.Abs(wy - ty) < 1200)
                    {
                        found.Add(lbl);
                        Console.WriteLine($"\n=== MATCH {lbl} in {src} ===");
                        Console.WriteLine($"  Comp={smc.Name} ({smc.ExportType}) Outer={owner?.Name} ({ownerCls}) StaticMesh={sm?.GetPathName()}");
                        Console.WriteLine($"  RelLoc={tf.Translation} RelRot={tf.Rotation} RelScale={tf.Scale3D} Parent={parent?.Name} ParentLoc={pLoc}");
                        var sp = smc.SplineParams;
                        Console.WriteLine($"  SplineParams: StartPos={sp.StartPos} EndPos={sp.EndPos} StartTan={sp.StartTangent} EndTan={sp.EndTangent}");
                        Console.WriteLine($"                StartRoll={sp.StartRoll:F4} EndRoll={sp.EndRoll:F4} StartOff={sp.StartOffset} EndOff={sp.EndOffset} StartScale={sp.StartScale} EndScale={sp.EndScale}");
                        Console.WriteLine("  All Serialized Properties on Component:");
                        foreach (var prop in smc.Properties)
                        {
                            var val = prop.Tag?.GenericValue?.ToString() ?? prop.Tag?.ToString() ?? "null";
                            if (val.Length > 140) val = val[..140] + "...";
                            Console.WriteLine($"    {prop.Name.Text} = {val}");
                        }
                        if (owner != null)
                        {
                            Console.WriteLine("  Owner Actor Properties:");
                            foreach (var prop in owner.Properties)
                            {
                                var val = prop.Tag?.GenericValue?.ToString() ?? prop.Tag?.ToString() ?? "null";
                                if (val.Length > 140) val = val[..140] + "...";
                                Console.WriteLine($"    [Owner] {prop.Name.Text} = {val}");
                            }
                        }
                    }
                }
            }
        }

        InspectExports(mainExports, "PersistentLevel");
        foreach (var raw in cellPaths)
        {
            var p = raw;
            var dot = p.IndexOf('.');
            if (dot > 0 && !p.EndsWith(".umap", StringComparison.OrdinalIgnoreCase)) p = p[..dot];
            if (p.StartsWith("/Game/", StringComparison.OrdinalIgnoreCase)) p = "TheIsle/Content/" + p["/Game/".Length..];
            if (!p.EndsWith(".umap", StringComparison.OrdinalIgnoreCase)) p += ".umap";
            if (provider.TryLoadPackage(p, out var cellPkg))
                InspectExports(cellPkg.GetExports().ToList(), p.Split('/').Last());
        }

        Console.WriteLine($"\n=== ROAD SPLINE SUMMARY (total={totalRoadSplines}) ===");
        Console.WriteLine("  OwnerClasses: " + string.Join(", ", ownerClassCounts.Select(kv => $"{kv.Key}={kv.Value}")));
        Console.WriteLine("  VirtualTextureRenderPassType: " + string.Join(", ", rvtPassCounts.Select(kv => $"{kv.Key}={kv.Value}")));
        Console.WriteLine("  CastShadow: " + string.Join(", ", castShadowCounts.Select(kv => $"{kv.Key}={kv.Value}")));
        Console.WriteLine("  bHiddenInGame: " + string.Join(", ", hiddenCounts.Select(kv => $"{kv.Key}={kv.Value}")));
        return 0;
    }
}
