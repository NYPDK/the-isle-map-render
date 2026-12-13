using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.InteropServices;
using CUE4Parse.FileProvider;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.Component.SplineMesh;
using CUE4Parse.UE4.Assets.Exports.Material;
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.Assets.Objects;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse_Conversion;
using CUE4Parse_Conversion.Dto;
using CUE4Parse_Conversion.Options;
using CUE4Parse_Conversion.Textures;

namespace IsleMapExtractor;

public sealed class AssetRegistry
{
    private readonly DefaultFileProvider _provider;
    private readonly string _outDir;
    private readonly int _maxTexSize;
    private readonly int _landscapeTexSize;
    private readonly ExportOptions _normalMeshOpts;
    private readonly ExportOptions _naniteMeshOpts;
    private readonly ExportOptions _texOpts;
    private ExportSessionCache _matCache = new();

    private readonly object _texLock = new();
    private readonly Dictionary<string, (uint Id, bool HasAlpha)> _texMap = new(StringComparer.OrdinalIgnoreCase);
    private uint _nextTexId;

    private readonly object _matLock = new();
    private readonly Dictionary<string, uint> _matMap = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<MaterialEntryJson> _materials = [];

    private readonly object _meshLock = new();
    private readonly Dictionary<string, MeshRegistration> _meshMap = new(StringComparer.OrdinalIgnoreCase);
    private uint _nextMeshId;

    private readonly object _splineLock = new();
    private uint _nextSplineId;

    public void ClearTransientCaches()
    {
        lock (_matLock)
        {
            _matCache = new ExportSessionCache();
        }
    }

    public uint TextureCount => _nextTexId;
    public uint MaterialCount => (uint)_materials.Count;
    public uint StaticMeshCount => _nextMeshId;
    public uint SplineMeshCount => _nextSplineId;
    public IReadOnlyList<MaterialEntryJson> Materials => _materials;

    public List<object> GetMeshCatalog()
    {
        lock (_meshLock)
        {
            return _meshMap
                .Where(kv => kv.Value.Id != SceneConstants.InvalidId)
                .OrderBy(kv => kv.Value.Id)
                .Select(kv => (object)new
                {
                    Id = kv.Value.Id,
                    Path = kv.Key,
                    File = $"meshes/m_{kv.Value.Id:D6}.bin",
                    HasFoliageMat = kv.Value.HasFoliageMat,
                    HasWaterMat = kv.Value.HasWaterMat,
                    BoundsRadiusCm = kv.Value.BoundsRadius,
                })
                .ToList();
        }
    }

    public List<object> GetTextureCatalog()
    {
        lock (_texLock)
        {
            return _texMap
                .Where(kv => kv.Value.Id != SceneConstants.InvalidId)
                .OrderBy(kv => kv.Value.Id)
                .Select(kv => (object)new
                {
                    Id = kv.Value.Id,
                    Path = kv.Key,
                    File = $"textures/t_{kv.Value.Id:D6}.tex",
                    HasAlpha = kv.Value.HasAlpha,
                })
                .ToList();
        }
    }

    public ulong NaniteFallbackUsed;
    public ulong FailedMeshes;
    public ulong FailedTextures;

    public readonly record struct MeshRegistration(uint Id, bool HasFoliageMat, bool HasWaterMat, bool AllSkipRender, float BoundsRadius);

    public AssetRegistry(DefaultFileProvider provider, string outDir, int maxTexSize, int landscapeTexSize)
    {
        _provider = provider;
        _outDir = outDir;
        _maxTexSize = maxTexSize;
        _landscapeTexSize = landscapeTexSize;

        Directory.CreateDirectory(Path.Combine(outDir, "meshes"));
        Directory.CreateDirectory(Path.Combine(outDir, "splines"));
        Directory.CreateDirectory(Path.Combine(outDir, "textures"));

        _normalMeshOpts = new ExportOptions(
            naniteMeshFormat: ENaniteMeshFormat.NoNanite,
            meshQuality: EMeshQuality.Highest,
            materialDepth: EMaterialDepth.AllLayers);

        _naniteMeshOpts = new ExportOptions(
            naniteMeshFormat: ENaniteMeshFormat.NaniteOnly,
            meshQuality: EMeshQuality.Highest,
            materialDepth: EMaterialDepth.AllLayers);

        _texOpts = new ExportOptions(
            texturePlatform: ETexturePlatform.DesktopMobile,
            materialDepth: EMaterialDepth.AllLayers);
    }

    public bool TryLoadTextureByGamePath(string gamePath, out UTexture tex)
    {
        tex = null!;
        if (string.IsNullOrWhiteSpace(gamePath) || gamePath == "None") return false;
        try
        {
            if (_provider.TryLoadPackageObject<UTexture>(gamePath, out var direct))
            {
                tex = direct;
                return true;
            }
            var pkgPath = NormalizeAssetPath(gamePath);
            if (!_provider.TryLoadPackage(pkgPath, out var pkg)) return false;
            var found = pkg.GetExports().OfType<UTexture>().FirstOrDefault();
            if (found == null) return false;
            tex = found;
            return true;
        }
        catch
        {
            return false;
        }
    }

    public bool TryRegisterTextureByPath(string gamePath, bool isSrgb, bool isLandscape, out uint texId, out bool hasAlpha)
    {
        texId = SceneConstants.InvalidId;
        hasAlpha = false;
        if (!TryLoadTextureByGamePath(gamePath, out var tex)) return false;
        return TryRegisterTexture(tex, isSrgb, isLandscape, out texId, out hasAlpha);
    }

    internal static void MergeMaterialCachedDefaults(
        UMaterialInterface mi,
        Dictionary<string, float> allScalars,
        Dictionary<string, FLinearColor> allVectors,
        Dictionary<string, string> cachedTexPaths)
    {
        try
        {
            var ced = mi.CachedExpressionData;
            if (ced == null) return;

            var mp = ced.TryGetValue(out FStructFallback nestedParams, "Parameters") ? nestedParams : ced;
            if (!mp.TryGetAllValues(out FStructFallback[] runtimeEntries, "RuntimeEntries")) return;

            if (mp.TryGetValue(out float[] scalarValues, "ScalarValues") && runtimeEntries.Length > 0)
            {
                if (runtimeEntries[0].TryGetValue(out FMaterialParameterInfo[] infos, "ParameterInfoSet") ||
                    runtimeEntries[0].TryGetValue(out infos, "ParameterInfos"))
                {
                    int n = Math.Min(infos.Length, scalarValues.Length);
                    for (int i = 0; i < n; i++)
                    {
                        var name = infos[i].Name.Text;
                        if (!string.IsNullOrEmpty(name))
                            allScalars.TryAdd(name, scalarValues[i]);
                    }
                }
            }

            if (mp.TryGetValue(out FLinearColor[] vectorValues, "VectorValues") && runtimeEntries.Length > 1)
            {
                if (runtimeEntries[1].TryGetValue(out FMaterialParameterInfo[] infos, "ParameterInfoSet") ||
                    runtimeEntries[1].TryGetValue(out infos, "ParameterInfos"))
                {
                    int n = Math.Min(infos.Length, vectorValues.Length);
                    for (int i = 0; i < n; i++)
                    {
                        var name = infos[i].Name.Text;
                        if (!string.IsNullOrEmpty(name))
                            allVectors.TryAdd(name, vectorValues[i]);
                    }
                }
            }

            if (mp.TryGetValue(out FSoftObjectPath[] softTexValues, "TextureValues"))
            {
                FMaterialParameterInfo[]? infos = null;
                foreach (int idx in new[] { 3, 2 })
                {
                    if (runtimeEntries.Length > idx &&
                        (runtimeEntries[idx].TryGetValue(out FMaterialParameterInfo[] cand, "ParameterInfoSet") ||
                         runtimeEntries[idx].TryGetValue(out cand, "ParameterInfos")) &&
                        cand.Length == softTexValues.Length)
                    {
                        infos = cand;
                        break;
                    }
                }
                if (infos != null)
                {
                    for (int i = 0; i < infos.Length; i++)
                    {
                        var name = infos[i].Name.Text;
                        var tp = softTexValues[i].AssetPathName.Text;
                        if (!string.IsNullOrEmpty(name) && !string.IsNullOrEmpty(tp) && tp != "None")
                            cachedTexPaths.TryAdd(name, tp);
                    }
                }
            }
            else if (mp.TryGetValue(out FPackageIndex[] pkgTexValues, "TextureValues"))
            {
                FMaterialParameterInfo[]? infos = null;
                foreach (int idx in new[] { 3, 2 })
                {
                    if (runtimeEntries.Length > idx &&
                        (runtimeEntries[idx].TryGetValue(out FMaterialParameterInfo[] cand, "ParameterInfoSet") ||
                         runtimeEntries[idx].TryGetValue(out cand, "ParameterInfos")) &&
                        cand.Length == pkgTexValues.Length)
                    {
                        infos = cand;
                        break;
                    }
                }
                if (infos != null)
                {
                    for (int i = 0; i < infos.Length; i++)
                    {
                        var name = infos[i].Name.Text;
                        var tp = pkgTexValues[i]?.ResolvedObject?.GetPathName();
                        if (!string.IsNullOrEmpty(name) && !string.IsNullOrEmpty(tp))
                            cachedTexPaths.TryAdd(name, tp);
                    }
                }
            }
        }
        catch
        {
            // Keep collected instance overrides if CachedExpressionData fails to parse
        }
    }

    public bool TryRegisterTexture(UTexture? tex, bool isSrgb, bool isLandscape, out uint texId, out bool hasAlpha)
    {
        texId = SceneConstants.InvalidId;
        hasAlpha = false;
        if (tex == null) return false;

        var key = tex.GetPathName();
        if (string.IsNullOrWhiteSpace(key)) return false;

        // Skip engine render targets / virtual placeholder textures
        if (key.Contains("PlaceholderTexture", StringComparison.OrdinalIgnoreCase) ||
            key.Contains("RenderTarget", StringComparison.OrdinalIgnoreCase) ||
            key.Contains("WaterLevelTarget", StringComparison.OrdinalIgnoreCase) ||
            key.Contains("Weather_Mask_", StringComparison.OrdinalIgnoreCase) ||
            key.Contains("VT_Landscape_", StringComparison.OrdinalIgnoreCase) ||
            tex is UTextureRenderTarget2D)
            return false;

        lock (_texLock)
        {
            if (_texMap.TryGetValue(key, out var existing))
            {
                texId = existing.Id;
                hasAlpha = existing.HasAlpha;
                return existing.Id != SceneConstants.InvalidId;
            }
        }

        int maxDim = isLandscape ? _landscapeTexSize : _maxTexSize;
        CTexture? decoded = null;
        try
        {
            decoded = tex.Decode(maxDim, _texOpts);
        }
        catch
        {
            try
            {
                // Fallback to smaller mip if top mip failed
                decoded = tex.Decode(Math.Min(512, maxDim), _texOpts);
            }
            catch
            {
                decoded = null;
            }
        }

        if (decoded == null || decoded.Width <= 0 || decoded.Height <= 0 || decoded.Data == null || decoded.Data.Length == 0)
        {
            Interlocked.Increment(ref FailedTextures);
            lock (_texLock) { _texMap[key] = (SceneConstants.InvalidId, false); }
            return false;
        }

        var rgba = ConvertToRgba8(decoded, out hasAlpha);
        if (rgba == null)
        {
            Interlocked.Increment(ref FailedTextures);
            lock (_texLock) { _texMap[key] = (SceneConstants.InvalidId, false); }
            return false;
        }

        uint id;
        lock (_texLock)
        {
            if (_texMap.TryGetValue(key, out var race))
            {
                texId = race.Id;
                hasAlpha = race.HasAlpha;
                return race.Id != SceneConstants.InvalidId;
            }
            id = _nextTexId++;
            _texMap[key] = (id, hasAlpha);
        }

        var outPath = Path.Combine(_outDir, "textures", $"t_{id:D6}.tex");
        using (var fs = new FileStream(outPath, FileMode.Create, FileAccess.Write, FileShare.None, 65536))
        using (var bw = new BinaryWriter(fs))
        {
            bw.Write(SceneConstants.TexMagic);
            bw.Write(SceneConstants.FormatVersion);
            bw.Write((uint)decoded.Width);
            bw.Write((uint)decoded.Height);
            bw.Write(isSrgb && tex.SRGB ? 1u : 0u);
            bw.Write(4u);
            bw.Write(rgba);
        }

        texId = id;
        return true;
    }

    public uint RegisterMaterial(UMaterialInterface? mat, WaterKind forcedWater = WaterKind.None)
    {
        if (mat == null) return SceneConstants.InvalidId;

        // Collapse MaterialInstanceDynamic to its parent MIC/Material to avoid hundreds of duplicate per-actor MIDs
        if (mat is UMaterialInstanceDynamic mid && mid.Parent?.TryLoad<UMaterialInterface>(out var parentMat) == true)
            mat = parentMat;

        var rawPath = mat.GetPathName();
        string key = forcedWater == WaterKind.None ? rawPath : $"{rawPath}#W{(int)forcedWater}";

        lock (_matLock)
        {
            if (_matMap.TryGetValue(key, out var existing))
                return existing;
        }

        var entry = ResolveMaterialEntry(mat, rawPath, forcedWater);

        lock (_matLock)
        {
            if (_matMap.TryGetValue(key, out var race))
                return race;

            entry.Id = (uint)_materials.Count;
            _materials.Add(entry);
            _matMap[key] = entry.Id;
            return entry.Id;
        }
    }

    private MaterialEntryJson ResolveMaterialEntry(UMaterialInterface mat, string path, WaterKind forcedWater)
    {
        var entry = new MaterialEntryJson
        {
            Path = path,
            BaseColor = [1f, 1f, 1f, 1f],
            Roughness = 0.85f,
            Metallic = 0f,
            AlphaCutoff = 0.333f,
            BlendMode = (byte)BlendModeKind.Opaque,
            UvScale = 1f,
        };

        var pathWater = ClassifyWater(path, null);
        var waterKind = (pathWater == WaterKind.Waterfall || pathWater == WaterKind.River || pathWater == WaterKind.Lake)
            ? pathWater
            : (forcedWater != WaterKind.None ? forcedWater : pathWater);
        entry.WaterKind = (byte)waterKind;

        PbrMaterialDto? pbr = null;
        try
        {
            pbr = _matCache.ResolveMaterial(mat, EMaterialDepth.AllLayers);
        }
        catch
        {
            // Fall through to manual chain inspection
        }

        // Collect all textures/scalars/vectors/static-switches walking the full parent chain + root UMaterial CachedExpressionData!
        var allTextures = new Dictionary<string, UTexture>(StringComparer.OrdinalIgnoreCase);
        var cachedTexPaths = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var allScalars = new Dictionary<string, float>(StringComparer.OrdinalIgnoreCase);
        var allVectors = new Dictionary<string, FLinearColor>(StringComparer.OrdinalIgnoreCase);
        var allSwitches = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);
        bool chainTwoSided = false;
        EBlendMode? chainBlendMode = null;
        float? chainOpacityClip = null;
        string? chainShadingModel = null;
        string? rootMasterName = null;

        UMaterialInterface? cur = mat;
        int depth = 0;
        var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        while (cur != null && depth < 12)
        {
            var cp = cur.GetPathName();
            if (!visited.Add(cp)) break;
            rootMasterName = cp;

            if (cur is UMaterialInstanceConstant mic)
            {
                foreach (var tp in mic.TextureParameterValues)
                {
                    if (!allTextures.ContainsKey(tp.Name) && tp.ParameterValue?.TryLoad<UTexture>(out var t) == true)
                        allTextures[tp.Name] = t;
                }
                foreach (var sp in mic.ScalarParameterValues)
                    allScalars.TryAdd(sp.Name, sp.ParameterValue);
                foreach (var vp in mic.VectorParameterValues)
                    if (vp.ParameterValue.HasValue) allVectors.TryAdd(vp.Name, vp.ParameterValue.Value);
                if (mic.StaticParameters?.StaticSwitchParameters != null)
                {
                    foreach (var sw in mic.StaticParameters.StaticSwitchParameters)
                        allSwitches.TryAdd(sw.Name, sw.Value);
                }
            }

            if (cur is UMaterialInstance mi)
            {
                if (mi.BasePropertyOverrides != null)
                {
                    if (mi.BasePropertyOverrides.bOverride_TwoSided && mi.BasePropertyOverrides.TwoSided)
                        chainTwoSided = true;
                    if (mi.BasePropertyOverrides.bOverride_BlendMode && !chainBlendMode.HasValue)
                        chainBlendMode = mi.BasePropertyOverrides.BlendMode;
                    if (mi.BasePropertyOverrides.bOverride_OpacityMaskClipValue && !chainOpacityClip.HasValue)
                        chainOpacityClip = mi.BasePropertyOverrides.OpacityMaskClipValue;
                }
                if (chainShadingModel == null && mi.TryGetValue(out FStructFallback bpoRaw, "BasePropertyOverrides"))
                {
                    if (bpoRaw.GetOrDefault("bOverride_ShadingModel", false) &&
                        bpoRaw.TryGetValue(out EMaterialShadingModel ovSm, "ShadingModel"))
                        chainShadingModel = ovSm.ToString();
                }
                cur = mi.Parent?.Load<UMaterialInterface>();
            }
            else if (cur is UMaterial um)
            {
                if (um.TwoSided) chainTwoSided = true;
                if (!chainBlendMode.HasValue) chainBlendMode = um.BlendMode;
                if (um.TryGetValue(out float clip, "OpacityMaskClipValue") && !chainOpacityClip.HasValue)
                    chainOpacityClip = clip;
                if (chainShadingModel == null)
                {
                    if (um.TryGetValue(out EMaterialShadingModel sm, "ShadingModel"))
                        chainShadingModel = sm.ToString();
                }
                MergeMaterialCachedDefaults(um, allScalars, allVectors, cachedTexPaths);
                break;
            }
            else break;
            depth++;
        }

        // Lazy loader that checks explicit allTextures first, then root UMaterial CachedExpressionData texture defaults
        UTexture? TryGetParamTex(params string[] names)
        {
            foreach (var n in names)
            {
                if (allTextures.TryGetValue(n, out var t))
                    return t;
            }
            foreach (var n in names)
            {
                if (cachedTexPaths.TryGetValue(n, out var tp) && !string.IsNullOrWhiteSpace(tp))
                {
                    if (TryLoadTextureByGamePath(tp, out var loaded))
                    {
                        allTextures[n] = loaded;
                        return loaded;
                    }
                }
            }
            return null;
        }

        if (waterKind == WaterKind.None && rootMasterName != null)
        {
            waterKind = ClassifyWater(path, rootMasterName);
            entry.WaterKind = (byte)waterKind;
        }

        string master = rootMasterName ?? "";
        bool isMasterFoliage = master.Contains("M_MasterFoliage", StringComparison.OrdinalIgnoreCase);
        bool isMasterBark = master.Contains("M_MasterBark", StringComparison.OrdinalIgnoreCase);
        bool isRockShader = master.Contains("M_RockShader", StringComparison.OrdinalIgnoreCase);
        bool isMasterRock = master.Contains("M_MasterRock", StringComparison.OrdinalIgnoreCase);
        bool isDirtRoad = master.Contains("M_DirtRoad", StringComparison.OrdinalIgnoreCase);
        bool isModularBuilding = master.Contains("M_MasterModularBuilding", StringComparison.OrdinalIgnoreCase);
        bool isBuildingsMaster = master.Contains("M_Buildings_Master", StringComparison.OrdinalIgnoreCase);
        bool isMasterFlooring = master.Contains("M_Master_Flooring", StringComparison.OrdinalIgnoreCase);
        bool isPropsMaster = master.Contains("M_Props_Master", StringComparison.OrdinalIgnoreCase)
            || master.Contains("M_MasterProp", StringComparison.OrdinalIgnoreCase);
        bool isDecalCutout = master.Contains("M_Decal_Blend_C_Cutout", StringComparison.OrdinalIgnoreCase);
        bool isGlassMaster = master.Contains("M_Glass_Master", StringComparison.OrdinalIgnoreCase)
            || path.Contains("MI_Dome_Windows", StringComparison.OrdinalIgnoreCase);
        bool isTwoSidedFoliageModel = chainShadingModel != null
            && chainShadingModel.Contains("TwoSidedFoliage", StringComparison.OrdinalIgnoreCase);

        // Resolve blend mode & double-sided
        var blend = chainBlendMode ?? pbr?.BlendMode ?? EBlendMode.BLEND_Opaque;
        entry.BlendMode = blend switch
        {
            EBlendMode.BLEND_Masked => (byte)BlendModeKind.Masked,
            EBlendMode.BLEND_Translucent or EBlendMode.BLEND_AlphaComposite or EBlendMode.BLEND_AlphaHoldout => (byte)BlendModeKind.Translucent,
            EBlendMode.BLEND_Additive or EBlendMode.BLEND_Modulate => (byte)BlendModeKind.Additive,
            _ => (byte)BlendModeKind.Opaque
        };

        bool isOpaqueNamed = path.Contains("Opaq", StringComparison.OrdinalIgnoreCase)
            || path.Contains("_OPQ", StringComparison.OrdinalIgnoreCase);
        entry.IsGlass = waterKind == WaterKind.None && !isOpaqueNamed && (isGlassMaster || ClassifyGlass(path, master));
        entry.SkipRender = ClassifySkipRender(path, master, (BlendModeKind)entry.BlendMode, waterKind, entry.IsGlass);
        if (entry.SkipRender)
            return entry;

        // M_Pure_Black (SM_Dome_BlackBox interior light-blockers): pure dark matte instead of default white!
        if (path.Contains("M_Pure_Black", StringComparison.OrdinalIgnoreCase))
        {
            entry.BaseColor = [0.015f, 0.015f, 0.015f, 1f];
            entry.Roughness = 0.95f;
            entry.Metallic = 0f;
            return entry;
        }

        // Accurate foliage classification using master shader + UE5 ShadingModel (no false positives on buildings/bark/rocks!)
        if (waterKind != WaterKind.None || entry.IsGlass || isMasterBark || isMasterRock || isRockShader || isDirtRoad || isBuildingsMaster || isModularBuilding || isMasterFlooring)
            entry.IsFoliage = false;
        else if (isMasterFoliage || isTwoSidedFoliageModel)
            entry.IsFoliage = true;
        else
            entry.IsFoliage = ClassifyFoliage(path, rootMasterName);

        entry.IsRock = isRockShader || isMasterRock;
        entry.UnscaledNormal = isRockShader;
        entry.DoubleSided = chainTwoSided || (pbr?.DoubleSided ?? false) || entry.IsFoliage || waterKind == WaterKind.Waterfall;
        entry.AlphaCutoff = Math.Clamp(chainOpacityClip ?? pbr?.AlphaCutoff ?? 0.333f, 0.05f, 0.95f);

        // Start from PBR converter values
        if (pbr != null)
        {
            entry.BaseColor = [pbr.BaseColor.X, pbr.BaseColor.Y, pbr.BaseColor.Z, pbr.BaseColor.W];
            entry.Roughness = Math.Clamp(pbr.Roughness, 0.05f, 1.0f);
            entry.Metallic = Math.Clamp(pbr.Metallic, 0f, 1f);
            entry.UseOpacity = pbr.UseOpacity;
        }

        // Scalar Roughness / Metallic overrides (now including root UMaterial CachedExpressionData defaults!)
        if (allScalars.TryGetValue("Roughness", out var rVal) ||
            allScalars.TryGetValue("Rock Roughness Value", out rVal) ||
            allScalars.TryGetValue("Roughness Value", out rVal) ||
            allScalars.TryGetValue("Roughness Amount", out rVal) ||
            allScalars.TryGetValue("Paint_Roughness", out rVal))
        {
            entry.Roughness = Math.Clamp(rVal, 0.08f, 1.0f);
        }
        if (allScalars.TryGetValue("Metallic", out var mVal) ||
            allScalars.TryGetValue("Metalness", out mVal))
        {
            entry.Metallic = Math.Clamp(mVal, 0f, 1f);
        }

        // Resolve BaseColor texture with full master-shader awareness (fixes 64,493 Redwood/BaldCypress trees & 844 windows!)
        // Note: MI_Road_Gravel uses Rock Diffuse (T_Pine_Dirt_Road_AlphaBorder_01_COL) for BOTH packed gravel/tire tracks AND masked roadside alpha borders!
        UTexture? baseTex = null;
        bool dirtRoadIsGravel = isDirtRoad && path.Contains("Gravel", StringComparison.OrdinalIgnoreCase);

        if (isRockShader)
        {
            baseTex = TryGetParamTex("Detail Map A Base Color", "Detail Map B Base Color")
                ?? FindBestTexture(allTextures, ["Detail Map A Base Color", "Detail Map B Base Color", "BaseColor", "Diffuse"], allowDetail: true);
        }
        else if (isMasterBark)
        {
            baseTex = TryGetParamTex("Albedo Trunk", "Trunk Albedo", "Bark Albedo", "BaseColor", "Albedo", "Diffuse")
                ?? FindBestTexture(allTextures, ["Albedo Trunk", "Trunk", "Bark", "BaseColor", "Albedo", "Diffuse"], allowDetail: false);
        }
        else if (isMasterRock || isDirtRoad)
        {
            baseTex = TryGetParamTex("Rock Diffuse", "BaseColor", "Albedo", "Diffuse")
                ?? FindBestTexture(allTextures, ["Rock Diffuse", "BaseColor", "Albedo", "Diffuse"], allowDetail: false);
        }
        else if (isModularBuilding)
        {
            baseTex = TryGetParamTex("R_Albedo", "G_Albedo", "Base_Albedo", "Trim_Albedo", "B_Albedo")
                ?? FindBestTexture(allTextures, ["R_Albedo", "G_Albedo", "Base_Albedo", "Albedo", "Trim_Albedo", "B_Albedo"], allowDetail: false);
        }
        else if (isBuildingsMaster)
        {
            baseTex = TryGetParamTex("Base_Albedo", "R_Albedo", "Albedo", "Diffuse")
                ?? FindBestTexture(allTextures, ["Base_Albedo", "R_Albedo", "Albedo", "Diffuse"], allowDetail: false);
        }
        else if (isGlassMaster)
        {
            baseTex = TryGetParamTex("Glass_D", "Base_Albedo", "BaseColor", "Albedo", "Diffuse")
                ?? FindBestTexture(allTextures, ["Glass_D", "BaseColor", "Albedo", "Diffuse"], allowDetail: false);
            if (baseTex == null && path.Contains("Window_Trims", StringComparison.OrdinalIgnoreCase))
            {
                if (TryLoadTextureByGamePath("/Game/TheIsle/Art/Human/Structures/Dockyard/Glass/Textures/T_Window_Trims_D.T_Window_Trims_D", out var wt))
                    baseTex = wt;
            }
        }

        if (baseTex == null && pbr?.BaseColorTexture != null)
        {
            // Never accept Jungle_Moss fallback onto non-moss glass/window trims!
            var bn = pbr.BaseColorTexture.Name;
            if (!(isGlassMaster && bn.Contains("Moss", StringComparison.OrdinalIgnoreCase)))
                baseTex = pbr.BaseColorTexture;
        }
        if (baseTex == null)
            baseTex = TryGetParamTex("Base_Albedo", "Albedo Map", "BaseColor", "Albedo", "Diffuse", "Base_Color", "Rock Diffuse", "Glass_D")
                ?? FindBestTexture(allTextures, ["Base_Albedo", "Albedo Map", "BaseColor", "Albedo", "Diffuse", "Base_Color", "Rock Diffuse", "Glass_D", "Color", "BC", "_D"], allowDetail: false);
        if (baseTex == null && cur is UMaterial rootMat && waterKind == WaterKind.None)
            baseTex = FindFallbackReferencedTexture(rootMat, isNormal: false);

        if (baseTex != null && TryRegisterTexture(baseTex, isSrgb: true, isLandscape: false, out var bcId, out var bcHasAlpha))
        {
            entry.BaseColorTex = bcId;
            entry.BaseColorHasAlpha = bcHasAlpha;
        }

        // Resolve Normal texture matching the selected layer!
        UTexture? normTex = null;
        if (isRockShader)
            normTex = TryGetParamTex("Mesh Normal", "Detail Map A Base Normal")
                ?? FindBestTexture(allTextures, ["Mesh Normal", "Detail Map A Base Normal", "Normal"], allowDetail: true);
        else if (isMasterBark)
            normTex = TryGetParamTex("Normal Trunk", "Trunk Normal", "Bark Normal", "Normal")
                ?? FindBestTexture(allTextures, ["Normal Trunk", "Trunk", "Normal"], allowDetail: false);
        else if (isMasterRock || isDirtRoad)
        {
            normTex = TryGetParamTex("Rock Normal", "Normal")
                ?? FindBestTexture(allTextures, ["Rock Normal", "Normal"], allowDetail: false);
            if (dirtRoadIsGravel && normTex == null && TryLoadTextureByGamePath("/Game/TheIsle/Art/Human/Props/General/Roads/Textures/T_Pine_Dirt_Road_01_NRM.T_Pine_Dirt_Road_01_NRM", out var rn))
                normTex = rn;
        }
        else if (isModularBuilding)
            normTex = TryGetParamTex("R_Normal", "G_Normal", "Base_Normal", "Trim_Normal")
                ?? FindBestTexture(allTextures, ["R_Normal", "G_Normal", "Base_Normal", "Normal", "Trim_Normal"], allowDetail: false);
        else if (isBuildingsMaster)
            normTex = TryGetParamTex("Base_Normal", "R_Normal", "Normal")
                ?? FindBestTexture(allTextures, ["Base_Normal", "R_Normal", "Normal"], allowDetail: false);
        else if (isGlassMaster)
        {
            normTex = TryGetParamTex("Glass_N", "Base_Normal", "Normal")
                ?? FindBestTexture(allTextures, ["Glass_N", "Normal"], allowDetail: false);
            if (normTex == null && path.Contains("Window_Trims", StringComparison.OrdinalIgnoreCase))
            {
                if (TryLoadTextureByGamePath("/Game/TheIsle/Art/Human/Structures/Dockyard/Glass/Textures/T_Window_Trims_N.T_Window_Trims_N", out var wtn))
                    normTex = wtn;
            }
        }

        if (normTex == null && pbr?.NormalTexture != null)
        {
            var nn = pbr.NormalTexture.Name;
            bool badNormal = nn.EndsWith("_M", StringComparison.OrdinalIgnoreCase)
                || (isGlassMaster && nn.Contains("Moss", StringComparison.OrdinalIgnoreCase));
            if (!badNormal) normTex = pbr.NormalTexture;
        }
        if (normTex == null)
            normTex = FindBestTexture(allTextures, ["Base_Normal", "Normal Map", "Rock Normal", "Normal", "Norm", "_N"], allowDetail: false);
        if (normTex != null && !normTex.Name.EndsWith("_M", StringComparison.OrdinalIgnoreCase)
            && TryRegisterTexture(normTex, isSrgb: false, isLandscape: false, out var nId, out _))
        {
            entry.NormalTex = nId;
        }

        // Resolve ORM / MRH / SHR / Metallic&Roughness texture (fixes all 3,445 swapped RMA->MRH & ColorMask->ORM bugs!)
        UTexture? ormTex = null;
        byte ormLayout = (byte)OrmLayoutKind.None;
        bool isTheIsleMrhMaster = isPropsMaster || isBuildingsMaster || isModularBuilding || isMasterFlooring || isGlassMaster || isDecalCutout;

        if (isModularBuilding)
            ormTex = TryGetParamTex("R_Metallic&Roughness", "G_Metallic&Roughness", "Trim_Metallic&Roughness", "B_Metallic&Roughness", "Base_MRH");
        else if (isBuildingsMaster)
            ormTex = TryGetParamTex("Base_MRH", "R_MRH", "R_ MRH", "Metallic&Roughness", "Base_LOD_MR");
        else if (isGlassMaster)
            ormTex = TryGetParamTex("Glass_Metallic & Roughness", "Metallic&Roughness", "Base_MRH");
        else if (isDecalCutout)
            ormTex = TryGetParamTex("Mask", "Base_MRH", "Metallic&Roughness");
        else if (isMasterRock)
            ormTex = TryGetParamTex("Rock SHR", "Rock_SHR", "SHR"); // NEVER bind Moss SHR onto rock body!

        if (ormTex == null && pbr?.OrmTexture != null)
        {
            var pn = pbr.OrmTexture.Name;
            bool badOrm = pn.Contains("ColorMask", StringComparison.OrdinalIgnoreCase)
                || pn.Contains("RegionalColor", StringComparison.OrdinalIgnoreCase)
                || pn.Equals("T_White_M", StringComparison.OrdinalIgnoreCase)
                || pn.Equals("T_RGB_M", StringComparison.OrdinalIgnoreCase)
                || pn.Equals("T_Black_M", StringComparison.OrdinalIgnoreCase)
                || (isMasterRock && pn.Contains("Moss", StringComparison.OrdinalIgnoreCase));
            if (!badOrm)
            {
                ormTex = pbr.OrmTexture;
                ormLayout = MapOrmLayout(pbr.OrmTextureLayout);
            }
        }
        if (ormTex == null)
        {
            string[] mrKeys = isMasterRock
                ? ["Rock SHR", "Rock_SHR", "_SHR", "_ORM"]
                : ["Base_MRH", "Metallic&Roughness", "Metallic & Roughness", "Metalic&Roughness", "Base_LOD_MR", "_ORM", "_RMA", "_MRA", "_SHR", "_MRH", "_MRM", "_MRS", "Roughness"];
            ormTex = FindOrmTexture(allTextures, mrKeys, rejectMoss: isMasterRock);
        }
        if (ormTex != null)
        {
            var tn = ormTex.Name;
            // All The Isle building/prop/flooring/glass/decal MR/MRM/RMA textures pack R=Metal, G=Rough, B=Height (MRH)!
            if (isTheIsleMrhMaster || tn.EndsWith("_MR", StringComparison.OrdinalIgnoreCase)
                || tn.EndsWith("_MRM", StringComparison.OrdinalIgnoreCase)
                || tn.EndsWith("_MRH", StringComparison.OrdinalIgnoreCase)
                || tn.EndsWith("_RMA", StringComparison.OrdinalIgnoreCase))
            {
                ormLayout = (byte)OrmLayoutKind.MRH;
            }
            else if (tn.Contains("_SHR", StringComparison.OrdinalIgnoreCase)) ormLayout = (byte)OrmLayoutKind.SHR;
            else if (tn.Contains("_ORM", StringComparison.OrdinalIgnoreCase)) ormLayout = (byte)OrmLayoutKind.ORM;
            else if (tn.Contains("_MRA", StringComparison.OrdinalIgnoreCase)) ormLayout = (byte)OrmLayoutKind.MRA;
            else if (tn.Contains("_MRS", StringComparison.OrdinalIgnoreCase)) ormLayout = (byte)OrmLayoutKind.MRS;
            else if (ormLayout == (byte)OrmLayoutKind.None) ormLayout = (byte)OrmLayoutKind.MRH;

            if (TryRegisterTexture(ormTex, isSrgb: false, isLandscape: false, out var ormId, out _))
            {
                entry.OrmTex = ormId;
                entry.OrmLayout = ormLayout;
            }
        }

        // CRITICAL FIX: Opacity / alpha cutout resolution!
        if (!entry.BaseColorHasAlpha && waterKind == WaterKind.None)
        {
            UTexture? opTex = pbr?.OpacityTexture;
            if (opTex != null && IsNonOpacityMaskName(opTex.Name))
                opTex = null;
            if (opTex == null && (entry.BlendMode == (byte)BlendModeKind.Masked || entry.IsFoliage))
                opTex = FindOpacityTexture(allTextures);
            if (opTex != null && !ReferenceEquals(opTex, baseTex) && TryRegisterTexture(opTex, isSrgb: false, isLandscape: false, out var opId, out _))
            {
                entry.OpacityTex = opId;
                entry.UseOpacity = true;
            }
        }
        else if (entry.BaseColorHasAlpha)
        {
            entry.OpacityTex = SceneConstants.InvalidId;
        }

        if (entry.IsFoliage && (entry.BaseColorHasAlpha || entry.OpacityTex != SceneConstants.InvalidId))
        {
            if (entry.BlendMode == (byte)BlendModeKind.Opaque)
                entry.BlendMode = (byte)BlendModeKind.Masked;
            entry.UseOpacity = true;
        }
        else if (entry.BlendMode == (byte)BlendModeKind.Masked && (entry.BaseColorHasAlpha || entry.OpacityTex != SceneConstants.InvalidId))
        {
            entry.UseOpacity = true;
        }
        else if (entry.BlendMode == (byte)BlendModeKind.Opaque)
        {
            entry.UseOpacity = false;
        }

        // =====================================================================
        // MASTER-SPECIFIC TRUE UE5 COLOR, DESATURATION & PHASE 3 MULTI-LAYER!
        // =====================================================================
        if (isMasterFoliage || entry.IsFoliage)
        {
            // M_MasterFoliage uses Blend_Overlay where Color=(0.5,0.5,0.5) is exact 1.0x identity!
            if (allVectors.TryGetValue("Color", out var fc) && (fc.R + fc.G + fc.B > 0.01f))
            {
                float gain = isMasterFoliage ? 2.0f : 1.45f;
                entry.BaseColor =
                [
                    Math.Clamp(fc.R * gain, 0.14f, 1.85f),
                    Math.Clamp(fc.G * gain, 0.14f, 1.85f),
                    Math.Clamp(fc.B * gain, 0.08f, 1.75f),
                    1f
                ];
            }
            else if (isMasterFoliage)
            {
                entry.BaseColor = [1.0f, 1.0f, 1.0f, 1f];
            }

            if (allScalars.TryGetValue("Desaturation", out var fDesat))
                entry.Desaturation = Math.Clamp(fDesat, -0.25f, 0.90f);

            // Real UE5 MF_FoliageColorVariation (e.g. MI_LeafyCover VariationColor=0.0625 @ 79.4cm, AcaciaKoa_Young, WildGrass!)
            if (allVectors.TryGetValue("VariationColor", out var vc))
            {
                float vScale = allScalars.TryGetValue("VariationColorScale", out var vs) && vs > 5f ? vs : 2000f;
                // Only activate if VariationColor meaningfully differs from neutral 0.5
                if (MathF.Abs(vc.R - 0.5f) > 0.04f || MathF.Abs(vc.G - 0.5f) > 0.04f || MathF.Abs(vc.B - 0.5f) > 0.04f)
                    entry.VariationColor = [Math.Clamp(vc.R, 0.02f, 1.5f), Math.Clamp(vc.G, 0.02f, 1.5f), Math.Clamp(vc.B, 0.02f, 1.5f), vScale];
            }

            // Preserve true UE5 SS Amount including 0.0 on dead leaves, inheriting master default 1.5!
            entry.SubsurfaceAmount = allScalars.TryGetValue("SS Amount", out var ssa)
                ? Math.Clamp(ssa, 0.0f, 2.0f)
                : (isMasterFoliage ? 1.5f : 0.95f);

            // MI_LeafyCover has zero-blue raw leaves (sRGB [112,139,0]) darkened via VariationColor=0.0625;
            // keep a modest base scale + real Desaturation so floating river patches blend naturally without blue bias!
            if (path.Contains("MI_LeafyCover", StringComparison.OrdinalIgnoreCase))
            {
                entry.BaseColor = [0.32f, 0.36f, 0.36f, 1f];
                entry.Desaturation = Math.Max(entry.Desaturation, 0.28f);
                entry.SubsurfaceAmount = 0.75f;
            }
            else if (path.Contains("MI_LeafyStem", StringComparison.OrdinalIgnoreCase))
            {
                entry.BaseColor = [0.06f, 0.08f, 0.04f, 1f];
                entry.Desaturation = 0.50f;
                entry.SubsurfaceAmount = 0.40f;
            }
        }
        else if (isMasterBark)
        {
            if (allVectors.TryGetValue("Color Trunk", out var ct) && (ct.R + ct.G + ct.B > 0.01f))
            {
                entry.BaseColor =
                [
                    Math.Clamp(ct.R * 2.0f, 0.20f, 1.60f),
                    Math.Clamp(ct.G * 2.0f, 0.20f, 1.60f),
                    Math.Clamp(ct.B * 2.0f, 0.16f, 1.50f),
                    1f
                ];
            }
            if (allScalars.TryGetValue("Desaturation", out var bDesat))
                entry.Desaturation = Math.Clamp(bDesat, -0.2f, 0.90f);
            if (allScalars.TryGetValue("TrunkTilingX", out var tx) && tx > 0.05f && tx < 50f)
                entry.UvScale = tx;
            if (allScalars.TryGetValue("TrunkTilingY", out var ty) && ty > 0.05f && ty < 50f)
                entry.UvScaleY = ty;
        }
        else if (isRockShader)
        {
            // Phase 3 M_RockShader (7,671 ha cliffs/boulders): warm Colour_Tint + Detail B + AO Dirt + 4K T_Rock_Sharp_Mask!
            if (allVectors.TryGetValue("Colour_Tint", out var ct) && (ct.R + ct.G + ct.B > 0.02f))
            {
                float lum = MathF.Max(0.05f, ct.R * 0.2126f + ct.G * 0.7152f + ct.B * 0.0722f);
                float norm = 1.38f / lum;
                entry.BaseColor =
                [
                    Math.Clamp(ct.R * norm, 0.55f, 1.80f),
                    Math.Clamp(ct.G * norm, 0.55f, 1.75f),
                    Math.Clamp(ct.B * norm, 0.48f, 1.65f),
                    1f
                ];
            }
            else
            {
                entry.BaseColor = [1.45f, 1.34f, 1.18f, 1f];
            }
            if (allScalars.TryGetValue("Detail Map A Tiling", out var dt) && dt >= 0.5f && dt <= 24f)
                entry.UvScale = dt;

            // Bind Phase 3 multi-layer textures: LayerB = Detail Map B, LayerC = AO Dirt, Mask = Rock Mask Map
            entry.MultiLayerKind = 1;
            var detB = TryGetParamTex("Detail Map B Base Color");
            if (detB != null && TryRegisterTexture(detB, isSrgb: true, isLandscape: false, out var detBId, out _))
                entry.LayerBTex = detBId;
            var aoDirt = TryGetParamTex("AO Dirt Base Color");
            if (aoDirt != null && TryRegisterTexture(aoDirt, isSrgb: true, isLandscape: false, out var aoId, out _))
                entry.LayerCTex = aoId;
            var rMask = TryGetParamTex("Rock Mask Map");
            if (rMask != null && TryRegisterTexture(rMask, isSrgb: false, isLandscape: false, out var rmId, out _))
                entry.MaskTex = rmId;

            float dtB = allScalars.TryGetValue("Detail Map B Tiling", out var btv) && btv >= 0.5f ? btv : 3.0f;
            var ovB = allVectors.TryGetValue("Detail Map B Overlay", out var vb) ? vb : new FLinearColor(0.5f, 0.5f, 0.5f, 1f);
            entry.LayerBColor = [Math.Clamp(ovB.R * 2f, 0.3f, 1.8f), Math.Clamp(ovB.G * 2f, 0.3f, 1.8f), Math.Clamp(ovB.B * 2f, 0.3f, 1.8f), dtB];

            float dtC = allScalars.TryGetValue("AO Dirt Tiling", out var ctv) && ctv >= 0.5f ? ctv : 5.0f;
            var ovC = allVectors.TryGetValue("AO Dirt Overlay", out var vc2) ? vc2 : new FLinearColor(0.6f, 0.45f, 0.30f, 1f);
            entry.LayerCColor = [Math.Clamp(ovC.R, 0.15f, 1.4f), Math.Clamp(ovC.G, 0.12f, 1.2f), Math.Clamp(ovC.B, 0.08f, 1.0f), dtC];
        }
        else if (isMasterRock)
        {
            // True UE5 M_MasterRock: apply real Rock Desaturation (before Rock Color in shaders.wgsl!) & preserve true tonal range!
            if (allScalars.TryGetValue("Rock Desaturation", out var rDesat))
                entry.Desaturation = Math.Clamp(rDesat, 0f, 1.0f);
            if (allScalars.TryGetValue("Rock Tiling", out var rTile) && rTile > 0.02f && rTile < 50f)
                entry.UvScale = rTile;

            if (allVectors.TryGetValue("Rock Color", out var rc) && (rc.R + rc.G + rc.B > 0.01f))
            {
                // Scale linearly around UE5's ~2.0x sunlit rock multiplier without flattening dark volcanic vs bleached limestone!
                // Slight soft floor for ultra-dark river pebbles (0.10) so they remain readable stone.
                float gain = 2.0f;
                entry.BaseColor =
                [
                    Math.Clamp(rc.R * gain, 0.22f, 2.40f),
                    Math.Clamp(rc.G * gain, 0.20f, 2.30f),
                    Math.Clamp(rc.B * gain, 0.18f, 2.15f),
                    1f
                ];
            }
            else
            {
                entry.BaseColor = [1.55f, 1.48f, 1.38f, 1f];
            }

            // Upward-facing moss cap using REAL UE5 Moss Diffuse + Moss - Color!
            bool hasMossOff = allScalars.TryGetValue("Moss Height Offset", out var mho);
            bool mossy = !path.Contains("NoMoss", StringComparison.OrdinalIgnoreCase) && (
                path.Contains("Moss", StringComparison.OrdinalIgnoreCase)
                || path.Contains("Cliff_360", StringComparison.OrdinalIgnoreCase)
                || (hasMossOff && mho > -2.5f)
                || (!hasMossOff && allTextures.ContainsKey("Moss Diffuse")));
            if (mossy)
            {
                entry.HasMossTop = true;
                if (allVectors.TryGetValue("Moss - Color", out var mc) && (mc.R + mc.G + mc.B > 0.02f))
                    entry.MossColor = [Math.Clamp(mc.R, 0.05f, 1.5f), Math.Clamp(mc.G, 0.05f, 1.5f), Math.Clamp(mc.B, 0.03f, 1.5f)];
                else
                    entry.MossColor = [0.22f, 0.30f, 0.14f];

                var mossTex = TryGetParamTex("Moss Diffuse");
                if (mossTex != null && TryRegisterTexture(mossTex, isSrgb: true, isLandscape: false, out var mtId, out _))
                {
                    entry.LayerBTex = mtId;
                    entry.MultiLayerKind = 4;
                }
            }

            // Phase 3 Gateway World-Space Regional Cliff Color Mask (T_RockCliffRegionalColorMask_Offset)
            if (allSwitches.TryGetValue("UseRockRegionalColorMask", out var useReg) && useReg)
            {
                var regTex = TryGetParamTex("Rock Regional Color Mask", "RegionalColorMask");
                if (regTex == null && TryLoadTextureByGamePath("/Game/TheIsle/Maps/Game/Gateway/Gateway_sharedassets/Textures/T_RockCliffRegionalColorMask_Offset.T_RockCliffRegionalColorMask_Offset", out var rLoaded))
                    regTex = rLoaded;
                if (regTex != null && TryRegisterTexture(regTex, isSrgb: false, isLandscape: false, out var regId, out _))
                {
                    entry.MaskTex = regId;
                    entry.MultiLayerKind = 4;
                    var regR = allVectors.TryGetValue("Rock Regional Color [R]", out var rr) ? rr : new FLinearColor(0.55f, 0.48f, 0.40f, 1f);
                    var regG = allVectors.TryGetValue("Rock Regional Color [G]", out var rg) ? rg : new FLinearColor(0.28f, 0.26f, 0.24f, 1f);
                    entry.LayerBColor = [Math.Clamp(regR.R * 2f, 0.15f, 1.8f), Math.Clamp(regR.G * 2f, 0.15f, 1.8f), Math.Clamp(regR.B * 2f, 0.12f, 1.8f), 1f];
                    entry.LayerCColor = [Math.Clamp(regG.R * 2f, 0.12f, 1.6f), Math.Clamp(regG.G * 2f, 0.12f, 1.6f), Math.Clamp(regG.B * 2f, 0.10f, 1.6f), 1f];
                }
            }
        }
        else if (isDirtRoad)
        {
            if (dirtRoadIsGravel)
            {
                // True T_Pine_Dirt_Road_AlphaBorder_01_COL (packed wheel-track road + feathered alpha edge) with UE5 MI_Road_Gravel Rock Color ratio (1.0 : 0.825 : 0.65)!
                entry.BaseColor = [0.86f, 0.73f, 0.58f, 1f];
                entry.Desaturation = 0.25f;
            }
            else if (path.Contains("NoFade", StringComparison.OrdinalIgnoreCase))
            {
                entry.BaseColor = [0.78f, 0.70f, 0.56f, 1f];
                entry.Desaturation = 0.25f;
            }
            else
            {
                // Pale dusty sandy trail matching Vulnona instead of reddish terracotta!
                entry.BaseColor = [0.84f, 0.76f, 0.58f, 1f];
                entry.Desaturation = 0.22f;
            }
        }
        else if (entry.IsGlass)
        {
            // Neutral smoky architectural glass matching Vulnona Dome skylights
            entry.BaseColor = [0.85f, 0.85f, 0.82f, 1f];
            entry.Roughness = 0.14f;
            entry.Metallic = 0.08f;
        }
        else if (isModularBuilding)
        {
            // Phase 3 M_MasterModularBuilding_V2 (272.5 ha Dome & Hangars): R=concrete, G=concrete/brick, B=dark steel!
            var rOv = allVectors.TryGetValue("R_Overlay", out var ro) && (ro.R + ro.G + ro.B > 0.02f) ? ro : new FLinearColor(1f, 1f, 1f, 1f);
            float cGain = 1.48f; // Balanced sunlit architectural concrete (matches Vulnona Dome without chalky 2.9x blowout!)
            entry.BaseColor = [Math.Clamp(rOv.R * cGain, 0.35f, 1.90f), Math.Clamp(rOv.G * cGain, 0.35f, 1.90f), Math.Clamp(rOv.B * cGain * 0.97f, 0.32f, 1.85f), 1f];

            float uvMulti = allScalars.TryGetValue("UV_Multi", out var uvm) && uvm > 0.05f ? uvm : 1.0f;
            float rTile = allScalars.TryGetValue("R_TilingValue", out var rtv) && rtv > 0.05f ? rtv : 1.0f;
            entry.UvScale = Math.Clamp(uvMulti * rTile, 0.1f, 20f);

            entry.MultiLayerKind = 2;
            var gAlb = TryGetParamTex("G_Albedo");
            if (gAlb != null && TryRegisterTexture(gAlb, isSrgb: true, isLandscape: false, out var gId, out _))
                entry.LayerBTex = gId;
            var bAlb = TryGetParamTex("B_Albedo", "Trim_Albedo");
            if (bAlb != null && TryRegisterTexture(bAlb, isSrgb: true, isLandscape: false, out var bId, out _))
                entry.LayerCTex = bId;
            var dMask = TryGetParamTex("Dirt_Mask");
            if (dMask != null && TryRegisterTexture(dMask, isSrgb: true, isLandscape: false, out var dmId, out _))
                entry.MaskTex = dmId;

            var gOv = allVectors.TryGetValue("Green_Overlay", out var go) && (go.R + go.G + go.B > 0.02f) ? go : new FLinearColor(1f, 1f, 1f, 1f);
            float gTile = allScalars.TryGetValue("G_TilingValue", out var gtv) && gtv > 0.05f ? gtv : 1.0f;
            entry.LayerBColor = [Math.Clamp(gOv.R * cGain, 0.35f, 1.90f), Math.Clamp(gOv.G * cGain, 0.35f, 1.90f), Math.Clamp(gOv.B * cGain * 0.97f, 0.32f, 1.85f), Math.Clamp(uvMulti * gTile, 0.1f, 20f)];

            float bTile = allScalars.TryGetValue("B_TilingValue", out var btv2) && btv2 > 0.05f ? btv2 : 1.0f;
            // B_Albedo is dark structural steel (T_DY_Metal_Base_D sRGB 32..33): gunmetal architectural steel matching Vulnona!
            entry.LayerCColor = [1.80f, 1.80f, 1.85f, Math.Clamp(uvMulti * bTile, 0.1f, 20f)];
        }
        else if (isBuildingsMaster)
        {
            // Restore TRUE UE5 Base_Albedo_Color (fixes 70/127 walls, dark plaster, concrete & asphalt!)
            bool isAsphalt = path.Contains("Asphalt", StringComparison.OrdinalIgnoreCase);
            float bGain = isAsphalt ? 1.15f : 1.45f;
            if (allVectors.TryGetValue("Base_Albedo_Color", out var bac) && (bac.R + bac.G + bac.B > 0.01f))
            {
                entry.BaseColor =
                [
                    Math.Clamp(bac.R * bGain, 0.08f, 2.10f),
                    Math.Clamp(bac.G * bGain, 0.08f, 2.10f),
                    Math.Clamp(bac.B * bGain * 0.98f, 0.07f, 2.05f),
                    1f
                ];
            }
            else
            {
                entry.BaseColor = [bGain, bGain, bGain * 0.98f, 1f];
            }

            if (allSwitches.TryGetValue("BaseIsWorldAligned", out var bwa) && bwa)
            {
                float waCm = allScalars.TryGetValue("Base_TilingValue", out var btv3) && btv3 > 10f ? btv3 : 300f;
                entry.WorldAlignedCm = waCm;
            }
            else if (allScalars.TryGetValue("Base_TilingValue", out var btv4) && btv4 > 0.05f && btv4 <= 32f)
            {
                entry.UvScale = btv4;
            }

            // Phase 3 vertex-color R/B layer support (93 painted road/bridge splines + weathered walls!)
            var rAlb = TryGetParamTex("R_Albedo");
            var bAlb = TryGetParamTex("B_Albedo", "G_Albedo");
            if (rAlb != null || bAlb != null)
            {
                entry.MultiLayerKind = 3;
                if (rAlb != null && TryRegisterTexture(rAlb, isSrgb: true, isLandscape: false, out var rId, out _))
                    entry.LayerBTex = rId;
                if (bAlb != null && TryRegisterTexture(bAlb, isSrgb: true, isLandscape: false, out var bId2, out _))
                    entry.LayerCTex = bId2;
                entry.LayerBColor = [1.30f, 1.28f, 1.24f, 1.0f];
                entry.LayerCColor = [1.20f, 1.18f, 1.15f, 1.0f];
            }
        }
        else if (isMasterFlooring)
        {
            bool isAsphalt = path.Contains("Asphalt", StringComparison.OrdinalIgnoreCase);
            float fGain = isAsphalt ? 1.15f : 2.10f; // Crisp bright warm Dockyard concrete pier vs realistic dark tarmac!
            entry.BaseColor = [fGain, fGain * 0.99f, fGain * 0.95f, 1f];
        }
        else if (isPropsMaster)
        {
            // Unlock true UE5 ColorVariation_A/B & Color_Overlay (paints all 1,881 Dockyard shipping containers & 6,372 props!)
            bool hasVarA = allVectors.TryGetValue("ColorVariation_A", out var cva) && (cva.R + cva.G + cva.B > 0.02f);
            bool hasVarB = allVectors.TryGetValue("ColorVariation_B", out var cvb) && (cvb.R + cvb.G + cvb.B > 0.02f);
            bool isVarOn = (allScalars.TryGetValue("IsColorVariation", out var icv) && icv > 0.5f)
                || (allSwitches.TryGetValue("ColorVariation", out var swv) && swv)
                || path.Contains("Container", StringComparison.OrdinalIgnoreCase)
                || path.Contains("Dumpster", StringComparison.OrdinalIgnoreCase)
                || path.Contains("Crate", StringComparison.OrdinalIgnoreCase)
                || path.Contains("Locker", StringComparison.OrdinalIgnoreCase);

            if (hasVarA && isVarOn)
            {
                // Greyscale diffuse (e.g. T_Container_D sRGB 68) multiplied by vibrant UE5 paint color
                float pGain = 1.90f;
                entry.BaseColor = [Math.Clamp(cva.R * pGain, 0.06f, 2.2f), Math.Clamp(cva.G * pGain, 0.06f, 2.2f), Math.Clamp(cva.B * pGain, 0.06f, 2.2f), 1f];
                if (hasVarB)
                    entry.VariationColor = [Math.Clamp(cvb.R * pGain, 0.06f, 2.2f), Math.Clamp(cvb.G * pGain, 0.06f, 2.2f), Math.Clamp(cvb.B * pGain, 0.06f, 2.2f), -1.0f];
            }
            else if (allVectors.TryGetValue("Color_Overlay", out var co) && (co.R + co.G + co.B > 0.02f) &&
                     (MathF.Abs(co.R - 0.5f) > 0.03f || MathF.Abs(co.G - 0.5f) > 0.03f || MathF.Abs(co.B - 0.5f) > 0.03f))
            {
                entry.BaseColor = [Math.Clamp(co.R * 2f, 0.08f, 2.0f), Math.Clamp(co.G * 2f, 0.08f, 2.0f), Math.Clamp(co.B * 2f, 0.08f, 2.0f), 1f];
            }
            else if (allVectors.TryGetValue("BaseColor", out var pb) && (pb.R + pb.G + pb.B > 0.02f))
            {
                entry.BaseColor = [Math.Clamp(pb.R, 0.05f, 2.0f), Math.Clamp(pb.G, 0.05f, 2.0f), Math.Clamp(pb.B, 0.05f, 2.0f), 1f];
            }
        }
        else if (entry.BaseColor[0] > 0.99f && entry.BaseColor[1] > 0.99f && entry.BaseColor[2] > 0.99f)
        {
            foreach (var kv in allVectors)
            {
                var n = kv.Key;
                if ((n.Contains("BaseColor", StringComparison.OrdinalIgnoreCase) ||
                     n.Contains("Albedo", StringComparison.OrdinalIgnoreCase) ||
                     n.Contains("Diffuse", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("Color", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("Tint", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("ColorTint", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("Base Tint", StringComparison.OrdinalIgnoreCase)) &&
                    !n.Contains("Emissive", StringComparison.OrdinalIgnoreCase) &&
                    !n.Contains("Subsurface", StringComparison.OrdinalIgnoreCase) &&
                    !n.Contains("Specular", StringComparison.OrdinalIgnoreCase))
                {
                    var c = kv.Value;
                    if (c.R + c.G + c.B > 0.01f)
                    {
                        entry.BaseColor = [Math.Clamp(c.R, 0f, 2f), Math.Clamp(c.G, 0f, 2f), Math.Clamp(c.B, 0f, 2f), 1f];
                        break;
                    }
                }
            }
        }

        // UV tiling scalar if present (when not already set by M_RockShader)
        if (MathF.Abs(entry.UvScale - 1f) < 1e-3f)
        {
            foreach (var kv in allScalars)
            {
                var n = kv.Key;
                if ((n.Equals("Tiling", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("UV Tiling", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("UVTiling", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("TextureTiling", StringComparison.OrdinalIgnoreCase) ||
                     n.Equals("BaseTiling", StringComparison.OrdinalIgnoreCase)) &&
                    kv.Value > 0.01f && kv.Value < 100f)
                {
                    entry.UvScale = kv.Value;
                    break;
                }
            }
        }

        // Resolve Emissive texture
        if (pbr?.EmissiveTexture != null && TryRegisterTexture(pbr.EmissiveTexture, isSrgb: true, isLandscape: false, out var emId, out _))
            entry.EmissiveTex = emId;

        return entry;
    }

    public bool TryRegisterStaticMesh(UStaticMesh? mesh, out MeshRegistration reg)
    {
        reg = default;
        if (mesh == null) return false;

        var key = mesh.GetPathName();
        if (string.IsNullOrWhiteSpace(key)) return false;

        lock (_meshLock)
        {
            if (_meshMap.TryGetValue(key, out reg))
                return reg.Id != SceneConstants.InvalidId;
        }

        try
        {
            var (defaultMatIds, hasFoliage, hasWater, allSkip) = RegisterMeshMaterials(mesh);
            bool isFoliageMesh = hasFoliage || key.Contains("/Foliage/", StringComparison.OrdinalIgnoreCase);

            using var dto = BuildBestStaticMeshDto(mesh, isFoliageMesh);
            if (dto == null || dto.LODs.Count == 0 || dto.LODs[0].Vertices.Length == 0 || dto.LODs[0].Indices.Length == 0)
            {
                Interlocked.Increment(ref FailedMeshes);
                lock (_meshLock) { _meshMap[key] = new MeshRegistration(SceneConstants.InvalidId, false, false, true, 0f); }
                return false;
            }

            var lod = dto.LODs[0];

            uint id;
            lock (_meshLock)
            {
                if (_meshMap.TryGetValue(key, out reg))
                    return reg.Id != SceneConstants.InvalidId;
                id = _nextMeshId++;
            }

            var outPath = Path.Combine(_outDir, "meshes", $"m_{id:D6}.bin");
            var radius = WriteMeshBinary(outPath, lod, defaultMatIds);
            var registered = new MeshRegistration(id, hasFoliage, hasWater, allSkip, radius);

            lock (_meshLock)
            {
                _meshMap[key] = registered;
            }
            reg = registered;
            return true;
        }
        catch
        {
            Interlocked.Increment(ref FailedMeshes);
            lock (_meshLock) { _meshMap[key] = new MeshRegistration(SceneConstants.InvalidId, false, false, true, 0f); }
            return false;
        }
    }

    /// <summary>
    /// Deforms a static mesh along a USplineMeshComponent's Hermite spline (supporting Template-inherited meshes and properties)
    /// and writes a baked spline mesh binary file s_&lt;id&gt;.bin.
    /// </summary>
    public bool TryRegisterSplineMesh(
        USplineMeshComponent splineComp,
        UStaticMesh sourceMesh,
        WaterKind forcedWater,
        out uint splineMeshId,
        out bool hasFoliage,
        out bool hasWater)
    {
        splineMeshId = SceneConstants.InvalidId;
        hasFoliage = false;
        hasWater = forcedWater != WaterKind.None;

        try
        {
            var (defaultMatIds, fFlag, wFlag, _) = RegisterMeshMaterials(sourceMesh, forcedWater);
            hasFoliage = fFlag;
            hasWater |= wFlag;
            bool isFoliageMesh = fFlag || sourceMesh.GetPathName().Contains("/Foliage/", StringComparison.OrdinalIgnoreCase);

            using var dto = BuildBestStaticMeshDto(sourceMesh, isFoliageMesh);
            if (dto == null || dto.LODs.Count == 0 || dto.LODs[0].Vertices.Length == 0 || dto.LODs[0].Indices.Length == 0)
                return false;

            var lod = dto.LODs[0];

            // Resolve spline parameters walking Template chain if needed
            var splineParams = splineComp.SplineParams;
            var forwardAxis = ResolveSplineForwardAxis(splineComp);
            var splineUpDir = ResolveSplineUpDir(splineComp);
            var boundaryMin = ResolveSplineFloat(splineComp, "SplineBoundaryMin", 0f);
            var boundaryMax = ResolveSplineFloat(splineComp, "SplineBoundaryMax", 0f);
            var smoothInterp = ResolveSplineBool(splineComp, "bSmoothInterpRollScale", false);

            var meshBounds = sourceMesh.RenderData?.Bounds;
            float meshMinAxis = 0f, meshRangeAxis = 1f;
            if (meshBounds != null)
            {
                float originA = USplineMeshComponent.GetAxisValueRef(meshBounds.Origin, forwardAxis);
                float extA = USplineMeshComponent.GetAxisValueRef(meshBounds.BoxExtent, forwardAxis);
                meshMinAxis = originA - extA;
                meshRangeAxis = 2f * extA;
            }
            else
            {
                var b = lod.CalculateLodBounds();
                float minA = USplineMeshComponent.GetAxisValueRef(b.Min, forwardAxis);
                float maxA = USplineMeshComponent.GetAxisValueRef(b.Max, forwardAxis);
                meshMinAxis = minA;
                meshRangeAxis = maxA - minA;
            }

            bool hasCustomBoundary = MathF.Abs(boundaryMax - boundaryMin) > 1e-4f;
            float minT = 0f, maxT = 1f;
            if (hasCustomBoundary)
            {
                float boundMinT = (meshMinAxis - boundaryMin) / (boundaryMax - boundaryMin);
                float boundMaxT = ((meshMinAxis + meshRangeAxis) - boundaryMin) / (boundaryMax - boundaryMin);
                minT = MathF.Max(-4f, boundMinT);
                maxT = MathF.Min(4f, boundMaxT);
            }

            var verts = new MeshVertexBin[lod.Vertices.Length];
            var vColors = lod.VertexColors is { Length: > 0 } ? lod.VertexColors[0].Colors : null;

            float bMinX = float.MaxValue, bMinY = float.MaxValue, bMinZ = float.MaxValue;
            float bMaxX = float.MinValue, bMaxY = float.MinValue, bMaxZ = float.MinValue;

            for (int i = 0; i < lod.Vertices.Length; i++)
            {
                var src = lod.Vertices[i];
                var p = src.Position;
                float distAlong = USplineMeshComponent.GetAxisValueRef(ref p, forwardAxis);

                float alpha = 0f;
                if (hasCustomBoundary)
                    alpha = (distAlong - boundaryMin) / (boundaryMax - boundaryMin);
                else if (meshRangeAxis > 1e-5f)
                    alpha = (distAlong - meshMinAxis) / meshRangeAxis;

                var sliceTf = CalcSliceTransform(splineParams, forwardAxis, splineUpDir, smoothInterp, alpha, minT, maxT);
                USplineMeshComponent.SetAxisValueRef(ref p, forwardAxis, 0f);
                var deformedPos = sliceTf.TransformPosition(p);
                var deformedNorm = sliceTf.TransformVectorNoScale(new FVector(src.Normal.X, src.Normal.Y, src.Normal.Z)).GetSafeNormal();
                var deformedTan = sliceTf.TransformVectorNoScale(new FVector(src.Tangent.X, src.Tangent.Y, src.Tangent.Z)).GetSafeNormal();

                if (!float.IsFinite(deformedPos.X) || !float.IsFinite(deformedPos.Y) || !float.IsFinite(deformedPos.Z))
                    deformedPos = FVector.ZeroVector;

                if (deformedPos.X < bMinX) bMinX = deformedPos.X;
                if (deformedPos.Y < bMinY) bMinY = deformedPos.Y;
                if (deformedPos.Z < bMinZ) bMinZ = deformedPos.Z;
                if (deformedPos.X > bMaxX) bMaxX = deformedPos.X;
                if (deformedPos.Y > bMaxY) bMaxY = deformedPos.Y;
                if (deformedPos.Z > bMaxZ) bMaxZ = deformedPos.Z;

                var col = vColors != null && i < vColors.Length ? vColors[i] : new FColor(255, 255, 255, 255);
                // UE5 stores tangent basis handedness (bitangent sign) in TangentZ.W (src.Normal.W), NOT TangentX.W!
                float tanW = MathF.Abs(src.Normal.W) > 0.5f
                    ? (src.Normal.W < 0f ? -1f : 1f)
                    : (src.Tangent.W < 0f ? -1f : 1f);
                verts[i] = new MeshVertexBin
                {
                    PosX = deformedPos.X, PosY = deformedPos.Y, PosZ = deformedPos.Z,
                    NormX = deformedNorm.X, NormY = deformedNorm.Y, NormZ = deformedNorm.Z,
                    TanX = deformedTan.X, TanY = deformedTan.Y, TanZ = deformedTan.Z, TanW = tanW,
                    U = src.Uv.U, V = src.Uv.V,
                    ColR = col.R, ColG = col.G, ColB = col.B, ColA = col.A
                };
            }

            if (bMinX > bMaxX) return false;

            EnsureValidTangents(verts, lod.Indices);

            uint id;
            lock (_splineLock) { id = _nextSplineId++; }

            var outPath = Path.Combine(_outDir, "splines", $"s_{id:D6}.bin");
            WriteRawMeshBinary(outPath, new FVector(bMinX, bMinY, bMinZ), new FVector(bMaxX, bMaxY, bMaxZ), verts, lod.Indices, lod.Sections, defaultMatIds);

            splineMeshId = id | SceneConstants.SplineMeshBit;
            return true;
        }
        catch
        {
            return false;
        }
    }

    internal static bool ShouldPreferNanite(int normalTriCount, uint naniteInputTris, bool isFoliage)
    {
        if (naniteInputTris == 0)
            return false;
        if (normalTriCount < 8)
            return true;
        if (isFoliage)
        {
            // Foliage meshes are instanced tens of thousands to millions of times; only upgrade
            // severely broken coarse fallbacks (such as 64-tri tree proxies) with modest Nanite budgets.
            return normalTriCount < 256
                && naniteInputTris > (uint)(normalTriCount * 2)
                && naniteInputTris <= 16_000;
        }
        // Non-foliage architectural, structural, and prop meshes: UE5 Nanite fallback proxies
        // are often decimated down to 200-2,000 tris (collapsing trusses like the Dome main ribs).
        // Upgrade coarse fallbacks (< 4,000 tris) when Nanite provides materially higher detail
        // while staying within a fast RT BLAS triangle budget (<= 50,000 tris).
        return normalTriCount < 4_000
            && naniteInputTris > (uint)(normalTriCount * 1.25f)
            && naniteInputTris <= 50_000;
    }

    internal StaticMeshDto? BuildBestStaticMeshDto(UStaticMesh mesh, bool isFoliage)
    {
        StaticMeshDto? dto = null;
        int normalTriCount = 0;
        try
        {
            dto = new StaticMeshDto(mesh, _normalMeshOpts);
            if (dto.LODs.Count > 0)
                normalTriCount = dto.LODs[0].Indices.Length / 3;
        }
        catch
        {
            dto?.Dispose();
            dto = null;
            normalTriCount = 0;
        }

        var nanite = mesh.RenderData?.NaniteResources;
        if (nanite is { PageStreamingStates.Length: > 0 } &&
            ShouldPreferNanite(normalTriCount, nanite.NumInputTriangles, isFoliage))
        {
            try
            {
                var naniteDto = new StaticMeshDto(mesh, _naniteMeshOpts);
                if (naniteDto.LODs.Count > 0 &&
                    naniteDto.LODs[0].Vertices.Length > 0 &&
                    naniteDto.LODs[0].Indices.Length > normalTriCount * 3)
                {
                    dto?.Dispose();
                    Interlocked.Increment(ref NaniteFallbackUsed);
                    return naniteDto;
                }
                naniteDto.Dispose();
            }
            catch
            {
                // Keep normal LOD0 if Nanite page decoding fails
            }
        }

        return dto;
    }

    private (uint[] MatIds, bool HasFoliage, bool HasWater, bool AllSkipRender) RegisterMeshMaterials(UStaticMesh mesh, WaterKind forcedWater = WaterKind.None)
    {
        var slots = mesh.StaticMaterials;
        var ids = new uint[slots.Length];
        bool hasFoliage = false;
        bool hasWater = forcedWater != WaterKind.None;
        int validCount = 0;
        int skipCount = 0;

        for (int i = 0; i < slots.Length; i++)
        {
            var matObj = slots[i].MaterialInterface?.Load<UMaterialInterface>();
            if (matObj != null)
            {
                var mid = RegisterMaterial(matObj, forcedWater);
                ids[i] = mid;
                if (mid != SceneConstants.InvalidId)
                {
                    validCount++;
                    var m = _materials[(int)mid];
                    if (m.SkipRender) skipCount++;
                    if (m.IsFoliage) hasFoliage = true;
                    if (m.WaterKind != 0) hasWater = true;
                }
            }
            else
            {
                ids[i] = SceneConstants.InvalidId;
            }
        }
        bool allSkip = validCount > 0 && skipCount == validCount;
        return (ids, hasFoliage, hasWater, allSkip);
    }

    private static float WriteMeshBinary(string outPath, MeshLodDto<MeshVertex> lod, uint[] defaultMatIds)
    {
        var verts = new MeshVertexBin[lod.Vertices.Length];
        var vColors = lod.VertexColors is { Length: > 0 } ? lod.VertexColors[0].Colors : null;

        float bMinX = float.MaxValue, bMinY = float.MaxValue, bMinZ = float.MaxValue;
        float bMaxX = float.MinValue, bMaxY = float.MinValue, bMaxZ = float.MinValue;

        for (int i = 0; i < lod.Vertices.Length; i++)
        {
            var v = lod.Vertices[i];
            var p = v.Position;
            if (p.X < bMinX) bMinX = p.X;
            if (p.Y < bMinY) bMinY = p.Y;
            if (p.Z < bMinZ) bMinZ = p.Z;
            if (p.X > bMaxX) bMaxX = p.X;
            if (p.Y > bMaxY) bMaxY = p.Y;
            if (p.Z > bMaxZ) bMaxZ = p.Z;

            var col = vColors != null && i < vColors.Length ? vColors[i] : new FColor(255, 255, 255, 255);
            // UE5 stores mirrored-UV bitangent determinant sign in TangentZ.W (v.Normal.W), NOT TangentX.W!
            float tanW = MathF.Abs(v.Normal.W) > 0.5f
                ? (v.Normal.W < 0f ? -1f : 1f)
                : (v.Tangent.W < 0f ? -1f : 1f);
            verts[i] = new MeshVertexBin
            {
                PosX = p.X, PosY = p.Y, PosZ = p.Z,
                NormX = v.Normal.X, NormY = v.Normal.Y, NormZ = v.Normal.Z,
                TanX = v.Tangent.X, TanY = v.Tangent.Y, TanZ = v.Tangent.Z, TanW = tanW,
                U = v.Uv.U, V = v.Uv.V,
                ColR = col.R, ColG = col.G, ColB = col.B, ColA = col.A
            };
        }

        EnsureValidTangents(verts, lod.Indices);

        WriteRawMeshBinary(outPath, new FVector(bMinX, bMinY, bMinZ), new FVector(bMaxX, bMaxY, bMaxZ), verts, lod.Indices, lod.Sections, defaultMatIds);
        float dx = bMaxX - bMinX, dy = bMaxY - bMinY, dz = bMaxZ - bMinZ;
        return 0.5f * MathF.Sqrt(dx * dx + dy * dy + dz * dz);
    }

    /// <summary>
    /// Computes UV-aligned tangent vectors and bitangent handedness (TanW) for vertices lacking
    /// explicit tangents (such as UE5 Nanite clusters built with bHasTangents = false).
    /// Matches UE5's tangent convention so normal maps shade identically to normal LOD0 meshes.
    /// </summary>
    internal static void EnsureValidTangents(MeshVertexBin[] verts, uint[] indices)
    {
        bool anyMissing = false;
        for (int i = 0; i < verts.Length; i++)
        {
            float lenSq = verts[i].TanX * verts[i].TanX
                        + verts[i].TanY * verts[i].TanY
                        + verts[i].TanZ * verts[i].TanZ;
            if (lenSq < 1e-4f)
            {
                anyMissing = true;
                break;
            }
        }
        if (!anyMissing) return;

        var tanAccum = new Vector3[verts.Length];
        var bitanAccum = new Vector3[verts.Length];

        for (int i = 0; i + 2 < indices.Length; i += 3)
        {
            uint i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
            if (i0 >= (uint)verts.Length || i1 >= (uint)verts.Length || i2 >= (uint)verts.Length)
                continue;

            ref readonly var v0 = ref verts[i0];
            ref readonly var v1 = ref verts[i1];
            ref readonly var v2 = ref verts[i2];

            var e1 = new Vector3(v1.PosX - v0.PosX, v1.PosY - v0.PosY, v1.PosZ - v0.PosZ);
            var e2 = new Vector3(v2.PosX - v0.PosX, v2.PosY - v0.PosY, v2.PosZ - v0.PosZ);
            float du1 = v1.U - v0.U, dv1 = v1.V - v0.V;
            float du2 = v2.U - v0.U, dv2 = v2.V - v0.V;
            float det = du1 * dv2 - du2 * dv1;
            if (MathF.Abs(det) <= 1e-10f)
                continue;

            // Multiply by sign(det) instead of dividing by det so triangle UV area weights naturally
            // without exploding on sliver triangles.
            float s = det > 0f ? 1f : -1f;
            var t = (e1 * dv2 - e2 * dv1) * s;
            var b = (e2 * du1 - e1 * du2) * s;

            tanAccum[i0] += t; tanAccum[i1] += t; tanAccum[i2] += t;
            bitanAccum[i0] += b; bitanAccum[i1] += b; bitanAccum[i2] += b;
        }

        for (int i = 0; i < verts.Length; i++)
        {
            float lenSq = verts[i].TanX * verts[i].TanX
                        + verts[i].TanY * verts[i].TanY
                        + verts[i].TanZ * verts[i].TanZ;
            if (lenSq >= 1e-4f)
                continue;

            var n = new Vector3(verts[i].NormX, verts[i].NormY, verts[i].NormZ);
            float nLenSq = n.LengthSquared();
            n = nLenSq > 1e-10f ? Vector3.Normalize(n) : Vector3.UnitZ;

            var tRaw = tanAccum[i] - n * Vector3.Dot(n, tanAccum[i]);
            Vector3 t;
            float sign;
            if (tRaw.LengthSquared() > 1e-10f)
            {
                t = Vector3.Normalize(tRaw);
                sign = Vector3.Dot(Vector3.Cross(n, t), bitanAccum[i]) >= 0f ? 1f : -1f;
            }
            else
            {
                var up = MathF.Abs(n.Z) < 0.99f ? Vector3.UnitZ : Vector3.UnitX;
                t = Vector3.Normalize(Vector3.Cross(up, n));
                sign = 1f;
            }

            verts[i].TanX = t.X;
            verts[i].TanY = t.Y;
            verts[i].TanZ = t.Z;
            verts[i].TanW = sign;
        }
    }

    /// <summary>
    /// In-place Nanite mesh upgrade for an already-extracted scene directory: scans meshes.json,
    /// re-extracts any coarse Nanite fallback mesh qualifying under ShouldPreferNanite, and
    /// preserves existing mesh IDs and default material slot mappings.
    /// </summary>
    public static int UpgradeNaniteMeshesInPlace(DefaultFileProvider provider, string extractedDir)
    {
        var catalogPath = Path.Combine(extractedDir, "meshes.json");
        if (!File.Exists(catalogPath))
        {
            Console.Error.WriteLine($"[PatchNanite] meshes.json not found in {extractedDir}");
            return 1;
        }

        var naniteOpts = new ExportOptions(
            naniteMeshFormat: ENaniteMeshFormat.NaniteOnly,
            meshQuality: EMeshQuality.Highest,
            materialDepth: EMaterialDepth.AllLayers);

        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(catalogPath));
        int scanned = 0, upgraded = 0, failed = 0;
        long oldTrisTotal = 0, newTrisTotal = 0;

        foreach (var el in doc.RootElement.EnumerateArray())
        {
            scanned++;
            uint id = el.GetProperty("Id").GetUInt32();
            string uePath = el.GetProperty("Path").GetString()!;
            string relFile = el.GetProperty("File").GetString()!;
            bool hasFoliage = el.TryGetProperty("HasFoliageMat", out var hf) && hf.GetBoolean();
            bool isFoliage = hasFoliage || uePath.Contains("/Foliage/", StringComparison.OrdinalIgnoreCase);

            string binPath = Path.Combine(extractedDir, relFile);
            if (!File.Exists(binPath)) continue;

            uint[] existingDefaultMats;
            int curTris;
            using (var fs = File.OpenRead(binPath))
            using (var br = new BinaryReader(fs))
            {
                uint magic = br.ReadUInt32();
                if (magic != SceneConstants.MeshMagic) continue;
                fs.Seek(36, SeekOrigin.Begin);
                curTris = (int)(br.ReadUInt32() / 3);
                fs.Seek(44, SeekOrigin.Begin);
                uint matCount = br.ReadUInt32();
                existingDefaultMats = new uint[matCount];
                for (int m = 0; m < matCount; m++)
                    existingDefaultMats[m] = br.ReadUInt32();
            }

            var pkgPath = NormalizeAssetPath(uePath);
            if (!provider.TryLoadPackage(pkgPath, out var pkg)) continue;
            var sm = pkg.GetExports().OfType<UStaticMesh>().FirstOrDefault();
            var nr = sm?.RenderData?.NaniteResources;
            if (sm == null || nr is not { PageStreamingStates.Length: > 0 }) continue;
            if (!ShouldPreferNanite(curTris, nr.NumInputTriangles, isFoliage)) continue;

            try
            {
                using var naniteDto = new StaticMeshDto(sm, naniteOpts);
                if (naniteDto.LODs.Count == 0 ||
                    naniteDto.LODs[0].Vertices.Length == 0 ||
                    naniteDto.LODs[0].Indices.Length <= curTris * 3)
                    continue;

                var lod = naniteDto.LODs[0];
                int nanTris = lod.Indices.Length / 3;
                WriteMeshBinary(binPath, lod, existingDefaultMats);
                upgraded++;
                oldTrisTotal += curTris;
                newTrisTotal += nanTris;
                if (uePath.Contains("/Dome/Meshes/Dome/", StringComparison.OrdinalIgnoreCase))
                    Console.WriteLine($"  [Dome] m_{id:D6} {sm.Name,-44} {curTris,6:N0}t -> {nanTris,6:N0}t");
            }
            catch (Exception ex)
            {
                failed++;
                Console.Error.WriteLine($"  [Warn] Failed Nanite upgrade for m_{id:D6} ({sm.Name}): {ex.Message}");
            }
        }

        Console.WriteLine($"[PatchNanite] Scanned {scanned:N0} meshes: upgraded {upgraded:N0} ({oldTrisTotal:N0}t -> {newTrisTotal:N0}t, +{newTrisTotal - oldTrisTotal:N0}t), failed={failed}.");
        return 0;
    }

    private static void WriteRawMeshBinary(
        string outPath,
        FVector bMin,
        FVector bMax,
        MeshVertexBin[] verts,
        uint[] indices,
        MeshSectionDto[] sections,
        uint[] defaultMatIds)
    {
        var validSections = new List<MeshSectionBin>(sections.Length);
        foreach (var s in sections)
        {
            if (s.NumFaces <= 0) continue;
            uint first = (uint)Math.Max(0, s.FirstIndex);
            uint count = (uint)(s.NumFaces * 3);
            if (first + count > (uint)indices.Length)
                count = (uint)Math.Max(0, indices.Length - (int)first);
            if (count < 3) continue;
            validSections.Add(new MeshSectionBin
            {
                MaterialSlot = (uint)Math.Max(0, s.MaterialIndex),
                FirstIndex = first,
                IndexCount = count,
                Flags = s.CastShadow ? 1u : 0u
            });
        }
        if (validSections.Count == 0 && indices.Length >= 3)
        {
            validSections.Add(new MeshSectionBin
            {
                MaterialSlot = 0,
                FirstIndex = 0,
                IndexCount = (uint)indices.Length,
                Flags = 1u
            });
        }

        using var fs = new FileStream(outPath, FileMode.Create, FileAccess.Write, FileShare.None, 65536);
        using var bw = new BinaryWriter(fs);
        bw.Write(SceneConstants.MeshMagic);
        bw.Write(SceneConstants.FormatVersion);
        bw.Write(bMin.X); bw.Write(bMin.Y); bw.Write(bMin.Z);
        bw.Write(bMax.X); bw.Write(bMax.Y); bw.Write(bMax.Z);
        bw.Write((uint)verts.Length);
        bw.Write((uint)indices.Length);
        bw.Write((uint)validSections.Count);
        bw.Write((uint)defaultMatIds.Length);

        foreach (var m in defaultMatIds) bw.Write(m);
        foreach (var s in validSections)
        {
            bw.Write(s.MaterialSlot);
            bw.Write(s.FirstIndex);
            bw.Write(s.IndexCount);
            bw.Write(s.Flags);
        }

        bw.Write(MemoryMarshal.AsBytes(verts.AsSpan()));
        bw.Write(MemoryMarshal.AsBytes(indices.AsSpan()));
    }

    internal static FTransform CalcSliceTransform(
        FSplineMeshParams p,
        ESplineMeshAxis forwardAxis,
        FVector splineUpDir,
        bool smoothInterp,
        float alpha,
        float minT,
        float maxT)
    {
        float h = smoothInterp ? USplineMeshComponent.SmoothStep(0f, 1f, alpha) : alpha;
        FVector splinePos;
        FVector splineDir;
        if (alpha < minT)
        {
            var t0 = p.SplineEvalTangent(minT);
            splinePos = p.SplineEvalPos(minT) + t0 * (alpha - minT);
            splineDir = t0.GetSafeNormal();
        }
        else if (alpha > maxT)
        {
            var t1 = p.SplineEvalTangent(maxT);
            splinePos = p.SplineEvalPos(maxT) + t1 * (alpha - maxT);
            splineDir = t1.GetSafeNormal();
        }
        else
        {
            splinePos = p.SplineEvalPos(alpha);
            splineDir = p.SplineEvalDir(alpha);
        }

        var baseXVec = (splineUpDir ^ splineDir).GetSafeNormal();
        if (baseXVec.IsNearlyZero())
            baseXVec = (new FVector(1, 0, 0) ^ splineDir).GetSafeNormal();
        var baseYVec = (splineDir ^ baseXVec).GetSafeNormal();

        var sliceOffset = UnrealMath.Lerp(p.StartOffset, p.EndOffset, h);
        splinePos += sliceOffset.X * baseXVec + sliceOffset.Y * baseYVec;

        var roll = UnrealMath.Lerp(p.StartRoll, p.EndRoll, h);
        float c = MathF.Cos(roll), s = MathF.Sin(roll);
        var xVec = c * baseXVec - s * baseYVec;
        var yVec = c * baseYVec + s * baseXVec;
        var useScale = UnrealMath.Lerp(p.StartScale, p.EndScale, h);

        FTransform tf = forwardAxis switch
        {
            ESplineMeshAxis.X => new FTransform(splineDir, xVec, yVec, splinePos) { Scale3D = new FVector(1, useScale.X, useScale.Y) },
            ESplineMeshAxis.Y => new FTransform(yVec, splineDir, xVec, splinePos) { Scale3D = new FVector(useScale.Y, 1, useScale.X) },
            _ => new FTransform(xVec, yVec, splineDir, splinePos) { Scale3D = new FVector(useScale.X, useScale.Y, 1) }
        };
        return tf;
    }

    internal static ESplineMeshAxis ResolveSplineForwardAxis(USplineMeshComponent comp)
    {
        UObject? cur = comp;
        for (int i = 0; i < 6 && cur != null; i++)
        {
            if (cur.TryGetValue(out ESplineMeshAxis ax, "ForwardAxis")) return ax;
            cur = cur.Template?.Load();
        }
        return ESplineMeshAxis.X;
    }

    internal static FVector ResolveSplineUpDir(USplineMeshComponent comp)
    {
        UObject? cur = comp;
        for (int i = 0; i < 6 && cur != null; i++)
        {
            if (cur.TryGetValue(out FVector v, "SplineUpDir")) return v;
            cur = cur.Template?.Load();
        }
        return new FVector(0, 0, 1);
    }

    internal static float ResolveSplineFloat(USplineMeshComponent comp, string prop, float def)
    {
        UObject? cur = comp;
        for (int i = 0; i < 6 && cur != null; i++)
        {
            if (cur.TryGetValue(out float v, prop)) return v;
            cur = cur.Template?.Load();
        }
        return def;
    }

    internal static bool ResolveSplineBool(USplineMeshComponent comp, string prop, bool def)
    {
        UObject? cur = comp;
        for (int i = 0; i < 6 && cur != null; i++)
        {
            if (cur.TryGetValue(out bool v, prop)) return v;
            cur = cur.Template?.Load();
        }
        return def;
    }

    private static byte[]? ConvertToRgba8(CTexture tex, out bool hasAlpha)
    {
        hasAlpha = false;
        int pixelCount = tex.Width * tex.Height;
        var src = tex.Data;
        var dst = new byte[pixelCount * 4];

        switch (tex.PixelFormat)
        {
            case EPixelFormat.PF_R8G8B8A8:
                if (src.Length < pixelCount * 4) return null;
                Buffer.BlockCopy(src, 0, dst, 0, pixelCount * 4);
                break;

            case EPixelFormat.PF_B8G8R8A8:
            case EPixelFormat.PF_A8R8G8B8:
                if (src.Length < pixelCount * 4) return null;
                for (int i = 0; i < pixelCount; i++)
                {
                    int o = i * 4;
                    dst[o + 0] = src[o + 2];
                    dst[o + 1] = src[o + 1];
                    dst[o + 2] = src[o + 0];
                    dst[o + 3] = src[o + 3];
                }
                break;

            case EPixelFormat.PF_G8:
                if (src.Length < pixelCount) return null;
                for (int i = 0; i < pixelCount; i++)
                {
                    byte g = src[i];
                    int o = i * 4;
                    dst[o + 0] = g; dst[o + 1] = g; dst[o + 2] = g; dst[o + 3] = 255;
                }
                break;

            case EPixelFormat.PF_G16:
                if (src.Length < pixelCount * 2) return null;
                for (int i = 0; i < pixelCount; i++)
                {
                    byte g = src[i * 2 + 1];
                    int o = i * 4;
                    dst[o + 0] = g; dst[o + 1] = g; dst[o + 2] = g; dst[o + 3] = 255;
                }
                break;

            case EPixelFormat.PF_V8U8:
                if (src.Length < pixelCount * 2) return null;
                for (int i = 0; i < pixelCount; i++)
                {
                    float nx = ((sbyte)src[i * 2 + 0]) / 127f;
                    float ny = ((sbyte)src[i * 2 + 1]) / 127f;
                    float nz = MathF.Sqrt(MathF.Max(0f, 1f - nx * nx - ny * ny));
                    int o = i * 4;
                    dst[o + 0] = (byte)Math.Clamp((nx * 0.5f + 0.5f) * 255f, 0, 255);
                    dst[o + 1] = (byte)Math.Clamp((ny * 0.5f + 0.5f) * 255f, 0, 255);
                    dst[o + 2] = (byte)Math.Clamp((nz * 0.5f + 0.5f) * 255f, 0, 255);
                    dst[o + 3] = 255;
                }
                break;

            case EPixelFormat.PF_FloatRGBA:
                if (src.Length < pixelCount * 8) return null;
                var halfs = MemoryMarshal.Cast<byte, Half>(src.AsSpan(0, pixelCount * 8));
                for (int i = 0; i < pixelCount; i++)
                {
                    int o = i * 4;
                    dst[o + 0] = (byte)Math.Clamp((float)halfs[o + 0] * 255f, 0, 255);
                    dst[o + 1] = (byte)Math.Clamp((float)halfs[o + 1] * 255f, 0, 255);
                    dst[o + 2] = (byte)Math.Clamp((float)halfs[o + 2] * 255f, 0, 255);
                    dst[o + 3] = (byte)Math.Clamp((float)halfs[o + 3] * 255f, 0, 255);
                }
                break;

            case EPixelFormat.PF_A16B16G16R16:
                if (src.Length < pixelCount * 8) return null;
                for (int i = 0; i < pixelCount; i++)
                {
                    int o = i * 4;
                    dst[o + 0] = src[i * 8 + 1];
                    dst[o + 1] = src[i * 8 + 3];
                    dst[o + 2] = src[i * 8 + 5];
                    dst[o + 3] = src[i * 8 + 7];
                }
                break;

            default:
                return null;
        }

        // Sample alpha channel to see if texture actually carries transparency / cutout mask
        int stride = Math.Max(1, pixelCount / 16384);
        int lowAlphaCount = 0;
        for (int i = 0; i < pixelCount; i += stride)
        {
            if (dst[i * 4 + 3] < 240)
            {
                lowAlphaCount++;
                if (lowAlphaCount >= 8)
                {
                    hasAlpha = true;
                    break;
                }
            }
        }
        return dst;
    }

    private static UTexture? FindBestTexture(Dictionary<string, UTexture> dict, string[] keywords, bool allowDetail = false)
    {
        // Pass 1: exact parameter name match
        foreach (var kw in keywords)
        {
            if (dict.TryGetValue(kw, out var exact))
                return exact;
        }
        // Pass 2: substring match
        foreach (var kw in keywords)
        {
            foreach (var kv in dict)
            {
                if (kv.Key.Contains(kw, StringComparison.OrdinalIgnoreCase) &&
                    (allowDetail || !kv.Key.Contains("Detail", StringComparison.OrdinalIgnoreCase)) &&
                    !kv.Key.Contains("Macro", StringComparison.OrdinalIgnoreCase) &&
                    !kv.Key.Contains("Variation", StringComparison.OrdinalIgnoreCase))
                    return kv.Value;
            }
        }
        return null;
    }

    private static UTexture? FindOrmTexture(Dictionary<string, UTexture> dict, string[] keywords, bool rejectMoss = false)
    {
        bool IsExcluded(string key, string texName)
        {
            return key.Contains("Normal", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("Norm", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("Albedo", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("Diffuse", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("BaseColor", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("Detail", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("Macro", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("Variation", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("Dirt_Mask", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("ColorMask", StringComparison.OrdinalIgnoreCase) ||
                   key.Contains("RegionalColor", StringComparison.OrdinalIgnoreCase) ||
                   texName.Contains("ColorMask", StringComparison.OrdinalIgnoreCase) ||
                   texName.Contains("RegionalColor", StringComparison.OrdinalIgnoreCase) ||
                   texName.Equals("T_White_M", StringComparison.OrdinalIgnoreCase) ||
                   texName.Equals("T_RGB_M", StringComparison.OrdinalIgnoreCase) ||
                   texName.Equals("T_Black_M", StringComparison.OrdinalIgnoreCase) ||
                   (rejectMoss && (key.Contains("Moss", StringComparison.OrdinalIgnoreCase) || texName.Contains("Moss", StringComparison.OrdinalIgnoreCase))) ||
                   texName.EndsWith("_N", StringComparison.OrdinalIgnoreCase) ||
                   texName.EndsWith("_NM", StringComparison.OrdinalIgnoreCase) ||
                   texName.EndsWith("_D", StringComparison.OrdinalIgnoreCase) ||
                   texName.EndsWith("_DM", StringComparison.OrdinalIgnoreCase) ||
                   texName.Contains("Normal", StringComparison.OrdinalIgnoreCase);
        }

        foreach (var kw in keywords)
        {
            if (dict.TryGetValue(kw, out var exact) && !IsExcluded(kw, exact.Name))
                return exact;
        }
        foreach (var kw in keywords)
        {
            foreach (var kv in dict)
            {
                if (IsExcluded(kv.Key, kv.Value.Name)) continue;
                if (kv.Key.Contains(kw, StringComparison.OrdinalIgnoreCase) ||
                    kv.Value.Name.Contains(kw, StringComparison.OrdinalIgnoreCase))
                    return kv.Value;
            }
        }
        return null;
    }

    private static UTexture? FindOpacityTexture(Dictionary<string, UTexture> dict)
    {
        string[] keys = ["OpacityMask", "Opacity", "AlphaMask", "Alpha"];
        foreach (var kw in keys)
        {
            foreach (var kv in dict)
            {
                if (kv.Key.Contains(kw, StringComparison.OrdinalIgnoreCase) && !IsNonOpacityMaskName(kv.Key) && !IsNonOpacityMaskName(kv.Value.Name))
                    return kv.Value;
            }
        }
        return null;
    }

    private static bool IsNonOpacityMaskName(string name)
    {
        return name.Contains("Branch", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Noise", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Grunge", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Rock", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Floor", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Variation", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Macro", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Detail", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Dirt", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("Atlas_M", StringComparison.OrdinalIgnoreCase);
    }

    private static UTexture? FindFallbackReferencedTexture(UMaterial mat, bool isNormal)
    {
        foreach (var rt in mat.ReferencedTextures)
        {
            if (rt == null) continue;
            var name = rt.Name;
            if (name.Contains("Default", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("Noise", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("White", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("Placeholder", StringComparison.OrdinalIgnoreCase))
                continue;

            bool looksNormal = name.EndsWith("_N", StringComparison.OrdinalIgnoreCase) || name.Contains("Normal", StringComparison.OrdinalIgnoreCase);
            bool looksDiffuse = name.EndsWith("_D", StringComparison.OrdinalIgnoreCase) || name.EndsWith("_BC", StringComparison.OrdinalIgnoreCase)
                || name.Contains("Albedo", StringComparison.OrdinalIgnoreCase) || name.Contains("BaseColor", StringComparison.OrdinalIgnoreCase)
                || name.Contains("Diffuse", StringComparison.OrdinalIgnoreCase);

            if (isNormal && looksNormal && rt.TryLoad<UTexture>(out var nt)) return nt;
            if (!isNormal && looksDiffuse && rt.TryLoad<UTexture>(out var dt)) return dt;
        }
        return null;
    }

    private static WaterKind ClassifyWater(string path, string? masterPath)
    {
        string combined = masterPath != null ? $"{path} {masterPath}" : path;
        if (string.IsNullOrEmpty(combined)) return WaterKind.None;
        if (combined.Contains("Underside", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("M_Water_River_LOD", StringComparison.OrdinalIgnoreCase))
            return WaterKind.None;
        if (combined.Contains("Waterfall", StringComparison.OrdinalIgnoreCase))
            return WaterKind.Waterfall;
        if (combined.Contains("M_Waves", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("M_ShoreWaves", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("BeachSpline", StringComparison.OrdinalIgnoreCase))
            return WaterKind.BeachFoam;
        if (combined.Contains("Mud", StringComparison.OrdinalIgnoreCase) && combined.Contains("Aquatic", StringComparison.OrdinalIgnoreCase))
            return WaterKind.Mud;
        if (combined.Contains("River", StringComparison.OrdinalIgnoreCase) && (combined.Contains("Water", StringComparison.OrdinalIgnoreCase) || combined.Contains("Aquatic", StringComparison.OrdinalIgnoreCase)))
            return WaterKind.River;
        if ((combined.Contains("Swamp", StringComparison.OrdinalIgnoreCase) || combined.Contains("Duckweed", StringComparison.OrdinalIgnoreCase)) &&
            (combined.Contains("Water", StringComparison.OrdinalIgnoreCase) || combined.Contains("Aquatic", StringComparison.OrdinalIgnoreCase)))
            return WaterKind.Swamp;
        if (combined.Contains("Lake", StringComparison.OrdinalIgnoreCase) && combined.Contains("Water", StringComparison.OrdinalIgnoreCase))
            return WaterKind.Lake;
        if (combined.Contains("MI_Water_", StringComparison.OrdinalIgnoreCase) || combined.Contains("AquaticOverWater", StringComparison.OrdinalIgnoreCase))
            return WaterKind.Ocean;
        return WaterKind.None;
    }

    private static bool ClassifyGlass(string path, string masterPath)
    {
        string combined = $"{path} {masterPath}";
        if (combined.Contains("Opaq", StringComparison.OrdinalIgnoreCase) || combined.Contains("_OPQ", StringComparison.OrdinalIgnoreCase))
            return false;
        return combined.Contains("MI_Dome_Windows", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("M_Glass_Master", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Glass", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("MI_Window_", StringComparison.OrdinalIgnoreCase);
    }

    private static bool ClassifySkipRender(string path, string masterPath, BlendModeKind blend, WaterKind waterKind, bool isGlass)
    {
        string combined = $"{path} {masterPath}";
        if (combined.Contains("UDS_", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("UltraDynamicSky", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("Volumetric_Fog", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("M_WorldBounds", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("MI_BlackFade", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("MasterDebugGrid", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("WorldGridMaterial", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("BasicShapeMaterial", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("M_Tester", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("LandscapeMaterialInstanceConstant", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("LandscapeStreamingProxy", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("Underside", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("M_Water_River_LOD", StringComparison.OrdinalIgnoreCase))
            return true;

        // Skip non-water, non-glass Translucent/Additive VFX & decal cards (leaks, edge trims, paint planes)
        // which would otherwise render as flat opaque sheets in a forward rasterizer
        if (waterKind == WaterKind.None && !isGlass && (blend == BlendModeKind.Translucent || blend == BlendModeKind.Additive))
            return true;

        return false;
    }

    private static bool ClassifyFoliage(string path, string? masterPath)
    {
        string combined = masterPath != null ? $"{path} {masterPath}" : path;
        // Bark/trunks/logs/stumps/rocks are NOT foliage leaves (note: "Redwood" contains "Wood"!)
        if (combined.Contains("Bark", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("Trunk", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("Log", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("Stump", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("Rock", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("Cliff", StringComparison.OrdinalIgnoreCase))
            return false;

        if (combined.Contains("Wood", StringComparison.OrdinalIgnoreCase) &&
            !combined.Contains("Redwood", StringComparison.OrdinalIgnoreCase))
            return false;

        return combined.Contains("Leaf", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Leaves", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Foliage", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Frond", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Fern", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Canopy", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Branch", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Bush", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Shrub", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Grass", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Needle", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Crown", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Plant", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Vine", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Moss", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Palm", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Bamboo", StringComparison.OrdinalIgnoreCase) ||
               combined.Contains("Reed", StringComparison.OrdinalIgnoreCase);
    }

    private static byte MapOrmLayout(EMaterialTextureLayout layout) => layout switch
    {
        EMaterialTextureLayout.ORM => (byte)OrmLayoutKind.ORM,
        EMaterialTextureLayout.RMA => (byte)OrmLayoutKind.RMA,
        EMaterialTextureLayout.ROM => (byte)OrmLayoutKind.ROM,
        EMaterialTextureLayout.RSM => (byte)OrmLayoutKind.RSM,
        EMaterialTextureLayout.MRA => (byte)OrmLayoutKind.MRA,
        EMaterialTextureLayout.MRO => (byte)OrmLayoutKind.MRO,
        EMaterialTextureLayout.SRM => (byte)OrmLayoutKind.SRM,
        EMaterialTextureLayout.HRM => (byte)OrmLayoutKind.HRM,
        _ => (byte)OrmLayoutKind.ORM
    };

    private static string NormalizeAssetPath(string gamePath)
    {
        var p = gamePath;
        var dot = p.IndexOf('.');
        if (dot > 0) p = p[..dot];
        if (p.StartsWith("/Game/", StringComparison.OrdinalIgnoreCase))
            p = "TheIsle/Content/" + p["/Game/".Length..];
        if (!p.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase))
            p += ".uasset";
        return p;
    }
}
