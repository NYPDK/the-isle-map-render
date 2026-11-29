using CUE4Parse.FileProvider;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse_Conversion.Dto;
using CUE4Parse_Conversion.Options;
using CUE4Parse_Conversion.Textures;

namespace IsleMapExtractor;

internal static class QualityAudit2
{
    public static int Run(DefaultFileProvider provider)
    {
        Console.WriteLine("=== 1. DOME WINDOWS & GLASS MATERIALS ===");
        var domeMats = provider.Files.Keys
            .Where(k => k.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase) &&
                        (k.Contains("MI_Dome_Windows", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("MI_Skylight", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("MI_Dome_Base", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("MI_Dome_Roof", StringComparison.OrdinalIgnoreCase) ||
                         k.Contains("SM_Dome_Ceilling", StringComparison.OrdinalIgnoreCase)))
            .OrderBy(k => k)
            .ToList();
        foreach (var dm in domeMats)
        {
            if (!provider.TryLoadPackage(dm, out var pkg)) continue;
            foreach (var exp in pkg.GetExports())
            {
                if (exp is UMaterialInterface mi)
                    DumpMatChain(mi);
                else if (exp is UStaticMesh sm)
                {
                    Console.WriteLine($"\nMesh {sm.GetPathName()}: mats=[{string.Join(", ", sm.StaticMaterials.Select(m => m.MaterialInterface?.ResolvedObject?.GetPathName() ?? "null"))}]");
                    var normalOpts = new ExportOptions(naniteMeshFormat: ENaniteMeshFormat.NoNanite, meshQuality: EMeshQuality.Highest);
                    using var dto = new StaticMeshDto(sm, normalOpts);
                    if (dto.LODs.Count > 0)
                    {
                        var lod = dto.LODs[0];
                        var vc = lod.VertexColors is { Length: > 0 } ? lod.VertexColors[0].Colors : null;
                        if (vc != null && vc.Length > 0)
                        {
                            double ar = vc.Average(c => c.R), ag = vc.Average(c => c.G), ab = vc.Average(c => c.B), aa = vc.Average(c => c.A);
                            Console.WriteLine($"  LOD0 verts={lod.Vertices.Length}, tris={lod.Indices.Length/3}, vcolor avg RGBA=({ar:F0},{ag:F0},{ab:F0},{aa:F0})");
                        }
                        else Console.WriteLine($"  LOD0 verts={lod.Vertices.Length}, tris={lod.Indices.Length/3}, NO vertex colors");
                    }
                }
            }
        }

        Console.WriteLine("\n=== 2. NANITE VS LOD0 ON ROCKS, CLIFFS, TREES, OVERHANGS ===");
        var cats = new[] { "SM_Rock_Sharp", "SM_Cliff", "SM_Overhang", "SM_UniversalBigRock", "SM_Redwood", "SM_Acacia", "SM_Symphonia", "SM_Banyan", "SM_BaldCypress", "SM_Mangrove" };
        var normalO = new ExportOptions(naniteMeshFormat: ENaniteMeshFormat.NoNanite, meshQuality: EMeshQuality.Highest);
        var naniteO = new ExportOptions(naniteMeshFormat: ENaniteMeshFormat.NaniteOnly, meshQuality: EMeshQuality.Highest);
        foreach (var cat in cats)
        {
            var matches = provider.Files.Keys
                .Where(k => k.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase) && k.Contains(cat, StringComparison.OrdinalIgnoreCase))
                .OrderBy(k => k).Take(4).ToList();
            foreach (var sp in matches)
            {
                if (!provider.TryLoadPackage(sp, out var p)) continue;
                var sm = p.GetExports().OfType<UStaticMesh>().FirstOrDefault();
                if (sm == null) continue;
                bool hasNanite = sm.RenderData?.NaniteResources is { PageStreamingStates.Length: > 0 };
                int lod0 = 0;
                try { using var nd = new StaticMeshDto(sm, normalO); if (nd.LODs.Count > 0) lod0 = nd.LODs[0].Indices.Length / 3; } catch { }
                int nan = -1;
                string nanErr = "";
                if (hasNanite)
                {
                    try { using var n = new StaticMeshDto(sm, naniteO); nan = n.LODs.Count > 0 ? n.LODs[0].Indices.Length / 3 : 0; }
                    catch (Exception ex) { nanErr = ex.Message; }
                }
                Console.WriteLine($"  {sm.Name,-44} LOD0={lod0,7:N0} | hasNanite={hasNanite,-5} nanTris={nan,8:N0} {nanErr}");
            }
        }

        Console.WriteLine("\n=== 3. PACKED TEXTURE CHANNEL INSPECTION (_MR, _MRM, _SHR, _DM, _M) ===");
        var texSamples = new[]
        {
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dockyard/Structure/Textures/DY_Metal_Base/T_DY_Metal_Base_MR.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dome/Textures/T_DY_Wall_Poured_Concrete_MR.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dockyard/Structure/Textures/DY_Trim_Metal_003/T_DY_Metal_Trim_003_MR.uasset",
            "TheIsle/Content/TheIsle/Art/Human/Structures/Dockyard/Structure/Textures/Smooth_Painted_Wall/T_Smooth_Painted_Wall_MRM.uasset",
            "TheIsle/Content/TheIsle/Temp/NewRocks/Textures/T_MossRock_SHR.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Foliage/Redwoods/Trees/Redwood/Textures/T_Redwood_Atlas_DM.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Foliage/Redwoods/Trees/Redwood/Textures/T_Redwood_Atlas_M.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Foliage/Jungle/Trees/AcaciaKoa/Textures/T_AcaciaKoa_Atlas_DM.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Foliage/Jungle/Trees/Kapok/Textures/T_KapokAcaciaEucalyptus_Branch_M.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Foliage/Jungle/Trees/Symphonia/Textures/T_Symphonia_Branch_D.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Foliage/Jungle/Trees/Symphonia/Textures/T_Symphonia_Branch_M.uasset",
            "TheIsle/Content/TheIsle/Maps/Developer/Biomes2Assets/Rocks/Rock_Pack/Texture/Surface/T_Rock_Surface_B_D+AO.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Rocks/BeachCliffs/Textures/T_cliff_360_noGreen_BC.uasset",
            "TheIsle/Content/TheIsle/Art/Nature/Rocks/Tropic/Textures/T_Rock_Sharp_02_D.uasset",
        };
        var topts = new ExportOptions(texturePlatform: ETexturePlatform.DesktopMobile);
        foreach (var tp in texSamples)
        {
            if (!provider.TryLoadPackage(tp, out var pkg)) { Console.WriteLine($"  [MISS] {tp}"); continue; }
            var tex = pkg.GetExports().OfType<UTexture2D>().FirstOrDefault();
            if (tex == null) continue;
            var dec = tex.Decode(256, topts);
            if (dec == null) continue;
            var d = dec.Data;
            int px = dec.Width * dec.Height;
            double sr=0, sg=0, sb=0, sa=0;
            int lowA = 0;
            if (dec.PixelFormat == EPixelFormat.PF_R8G8B8A8 || dec.PixelFormat == EPixelFormat.PF_B8G8R8A8)
            {
                bool bgra = dec.PixelFormat == EPixelFormat.PF_B8G8R8A8;
                for (int i = 0; i < px; i++)
                {
                    byte r = d[i*4 + (bgra ? 2 : 0)], g = d[i*4 + 1], b = d[i*4 + (bgra ? 0 : 2)], a = d[i*4 + 3];
                    sr += r; sg += g; sb += b; sa += a;
                    if (a < 128) lowA++;
                }
                sr /= px; sg /= px; sb /= px; sa /= px;
            }
            Console.WriteLine($"  {tex.Name,-42} native={tex.PlatformData.SizeX}x{tex.PlatformData.SizeY} srgb={tex.SRGB,-5} fmt={tex.Format,-14} avgRGBA=({sr:F0},{sg:F0},{sb:F0},{sa:F0}) lowA={100.0*lowA/px:F0}%");
        }

        Console.WriteLine("\n=== 4. GATEWAY MI_LANDSCAPE_ISLAND PARAMS & TEXTURE SIZE HISTOGRAM ===");
        var lsCandidates = provider.Files.Keys.Where(k => k.Contains("MI_Landscape", StringComparison.OrdinalIgnoreCase) && k.EndsWith(".uasset")).OrderBy(k => k).ToList();
        Console.WriteLine($"MI_Landscape* files: {string.Join(", ", lsCandidates.Take(10))}");

        // Check native sizes of 500 random T_ textures in TheIsle/Art & Biomes2Assets
        var sizeHist = new Dictionary<int, int>();
        var tFiles = provider.Files.Keys.Where(k => k.EndsWith(".uasset") && k.Contains("/Textures/T_", StringComparison.OrdinalIgnoreCase)).Take(400).ToList();
        foreach (var tf in tFiles)
        {
            if (!provider.TryLoadPackage(tf, out var pkg)) continue;
            var t = pkg.GetExports().OfType<UTexture2D>().FirstOrDefault();
            if (t?.PlatformData == null) continue;
            int md = Math.Max(t.PlatformData.SizeX, t.PlatformData.SizeY);
            sizeHist[md] = sizeHist.GetValueOrDefault(md) + 1;
        }
        Console.WriteLine("Native texture max-dim histogram (400 sample textures):");
        foreach (var kv in sizeHist.OrderBy(k => k.Key))
            Console.WriteLine($"  {kv.Key,5}px : {kv.Value}");

        return 0;
    }

    private static void DumpMatChain(UMaterialInterface mat)
    {
        Console.WriteLine($"\n--- {mat.GetPathName()} ---");
        UMaterialInterface? cur = mat;
        int depth = 0;
        while (cur != null && depth < 6)
        {
            Console.WriteLine($"  [L{depth}] {cur.GetPathName()} ({cur.ExportType})");
            if (cur is UMaterialInstanceConstant mic)
            {
                if (mic.BasePropertyOverrides != null)
                    Console.WriteLine($"    Overrides: Blend={mic.BasePropertyOverrides.bOverride_BlendMode}:{mic.BasePropertyOverrides.BlendMode}, TwoSided={mic.BasePropertyOverrides.bOverride_TwoSided}:{mic.BasePropertyOverrides.TwoSided}");
                foreach (var tp in mic.TextureParameterValues)
                    Console.WriteLine($"    Tex '{tp.Name}' => {tp.ParameterValue?.ResolvedObject?.GetPathName()}");
                foreach (var sp in mic.ScalarParameterValues)
                    Console.WriteLine($"    Scl '{sp.Name}' = {sp.ParameterValue}");
                foreach (var vp in mic.VectorParameterValues)
                    Console.WriteLine($"    Vec '{vp.Name}' = {vp.ParameterValue}");
                cur = mic.Parent?.Load<UMaterialInterface>();
            }
            else if (cur is UMaterial um)
            {
                Console.WriteLine($"    Master: Blend={um.BlendMode}, TwoSided={um.TwoSided}");
                break;
            }
            else break;
            depth++;
        }
    }
}
