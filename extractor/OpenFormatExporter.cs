using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace IsleMapExtractor;

public enum ExportCoordSpace
{
    /// <summary>Standard 3D / glTF / WebGL right-handed Y-up meters: (ue_x*0.01, ue_z*0.01, ue_y*0.01).</summary>
    GltfYUpMeters,
    /// <summary>Unreal Engine Z-up meters: (ue_x*0.01, ue_y*0.01, ue_z*0.01).</summary>
    UeZUpMeters,
    /// <summary>Raw Unreal Engine Z-up centimeters: (ue_x, ue_y, ue_z).</summary>
    UeZUpCm,
}

public sealed class OpenExportOptions
{
    public string InputDir { get; set; } = "extracted/gateway";
    public string OutputDir { get; set; } = "exported/gateway_open";
    public string MeshFormat { get; set; } = "glb";       // glb | obj
    public string InstanceFormat { get; set; } = "csv";   // csv | jsonl
    public ExportCoordSpace Coords { get; set; } = ExportCoordSpace.GltfYUpMeters;
    public float[]? BoundsXyCm { get; set; }              // [minX, minY, maxX, maxY] in UE cm
    public bool IncludeGrassInstances { get; set; } = true;
    public int TerrainStep { get; set; } = 0;             // 0 = auto (1 for small bounds, 8 for full island)
    public bool ExportSceneGlb { get; set; } = false;
    public bool EmbedTexturesInGlb { get; set; } = false;
    public bool AllAssets { get; set; } = false;
    public HashSet<string>? OnlySections { get; set; }    // landscape, textures, meshes, splines, instances, grass, scene

    public bool Wants(string section) =>
        OnlySections == null || OnlySections.Count == 0 || OnlySections.Contains(section);
}

public sealed class CollisionOpenExportOptions
{
    public string InputDir { get; set; } = "extracted/gateway_collision";
    public string OutputDir { get; set; } = "exported/gateway_collision_open";
    public string MeshFormat { get; set; } = "glb";       // glb | obj
    public string InstanceFormat { get; set; } = "csv";   // csv | jsonl
    public ExportCoordSpace Coords { get; set; } = ExportCoordSpace.GltfYUpMeters;
    public float[]? BoundsXyCm { get; set; }
    public bool SolidOnly { get; set; } = false;
    public bool WaterOnly { get; set; } = false;
    public bool ExportBakedScene { get; set; } = false;
    public bool ExportIndividualMeshes { get; set; } = true;
}

/// <summary>
/// Converts IsleMapExtractor's compact binary scene and collision bundles into standard open formats:
/// PNG (8-bit/16-bit gray, RGB, RGBA), glTF 2.0 (.glb), Wavefront (.obj/.mtl), CSV/JSONL, and JSON.
/// Runs completely standalone without UE5 game files, AES keys, or .usmap mappings.
/// </summary>
public static class OpenFormatExporter
{
    private static readonly JsonSerializerOptions PrettyJson = new()
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    private static readonly JsonSerializerOptions CompactJson = new()
    {
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static ExportCoordSpace ParseCoordSpace(string? s) => (s ?? "gltf-meters").ToLowerInvariant() switch
    {
        "gltf-meters" or "gltf" or "yup-m" => ExportCoordSpace.GltfYUpMeters,
        "ue-meters" or "zup-m" => ExportCoordSpace.UeZUpMeters,
        "ue-cm" or "ue" or "zup-cm" => ExportCoordSpace.UeZUpCm,
        _ => throw new ArgumentException($"Unknown --coords '{s}'. Expected gltf-meters, ue-meters, or ue-cm."),
    };

    public static float[]? ParseBounds(string? s)
    {
        if (string.IsNullOrWhiteSpace(s)) return null;
        var parts = s.Split(',', StringSplitOptions.TrimEntries);
        if (parts.Length != 4)
            throw new ArgumentException($"Expected --bounds \"min_x,min_y,max_x,max_y\" (UE cm), got '{s}'.");
        float x0 = float.Parse(parts[0], CultureInfo.InvariantCulture);
        float y0 = float.Parse(parts[1], CultureInfo.InvariantCulture);
        float x1 = float.Parse(parts[2], CultureInfo.InvariantCulture);
        float y1 = float.Parse(parts[3], CultureInfo.InvariantCulture);
        return [MathF.Min(x0, x1), MathF.Min(y0, y1), MathF.Max(x0, x1), MathF.Max(y0, y1)];
    }

    // =========================================================================
    // Scene Bundle Open Export
    // =========================================================================

    public static int ExportSceneOpen(OpenExportOptions opts)
    {
        var sw = Stopwatch.StartNew();
        var inDir = Path.GetFullPath(opts.InputDir);
        var outDir = Path.GetFullPath(opts.OutputDir);
        Directory.CreateDirectory(outDir);

        var manifestPath = Path.Combine(inDir, "manifest.json");
        var materialsPath = Path.Combine(inDir, "materials.json");
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Scene manifest not found: {manifestPath}");

        Program.Progress("Reading scene data", step: 1);
        var manifest = JsonSerializer.Deserialize<SceneManifestJson>(File.ReadAllText(manifestPath))
            ?? throw new InvalidDataException("Failed to deserialize manifest.json");
        var materials = File.Exists(materialsPath)
            ? (JsonSerializer.Deserialize<List<MaterialEntryJson>>(File.ReadAllText(materialsPath)) ?? [])
            : [];
        var matById = materials.ToDictionary(m => m.Id);

        // Optional asset name catalogs (emitted by newer extractions)
        var meshNameMap = LoadOptionalNameMap(Path.Combine(inDir, "meshes.json"));
        var texNameMap = LoadOptionalNameMap(Path.Combine(inDir, "textures.json"));

        bool meshIsObj = opts.MeshFormat.Equals("obj", StringComparison.OrdinalIgnoreCase);
        string meshExt = meshIsObj ? "obj" : "glb";
        bool instIsJsonl = opts.InstanceFormat.Equals("jsonl", StringComparison.OrdinalIgnoreCase);

        Console.WriteLine($"[OpenExport] Input:  {inDir}");
        Console.WriteLine($"[OpenExport] Output: {outDir}");
        Console.WriteLine($"[OpenExport] Options: meshes={meshExt}, instances={(instIsJsonl ? "jsonl" : "csv")}, coords={opts.Coords}, grass={opts.IncludeGrassInstances}, bounds={(opts.BoundsXyCm != null ? string.Join(",", opts.BoundsXyCm) : "full")}");

        // Copy core JSON metadata
        File.Copy(manifestPath, Path.Combine(outDir, "manifest.json"), overwrite: true);
        if (File.Exists(materialsPath))
            File.Copy(materialsPath, Path.Combine(outDir, "materials.json"), overwrite: true);

        // 1. Scan / export instances (and track referenced meshes & materials when bounded)
        HashSet<uint>? usedStaticMeshes = (opts.BoundsXyCm != null && !opts.AllAssets) ? [] : null;
        HashSet<uint>? usedSplineMeshes = (opts.BoundsXyCm != null && !opts.AllAssets) ? [] : null;
        HashSet<uint>? usedTextures = (opts.BoundsXyCm != null && !opts.AllAssets) ? [] : null;
        List<InstanceRecordBin>? sceneInstances = opts.ExportSceneGlb ? [] : null;
        uint[] materialOverrides = ReadMaterialOverrides(Path.Combine(inDir, "material_overrides.u32"));

        ulong exportedInstances = 0;
        if (opts.Wants("instances") || usedStaticMeshes != null || opts.ExportSceneGlb)
        {
            bool writeInstFile = opts.Wants("instances");
            Program.Progress("Exporting instances");
            exportedInstances = ExportInstances(
                Path.Combine(inDir, "instances.bin"),
                materialOverrides,
                writeInstFile ? Path.Combine(outDir, instIsJsonl ? "instances.jsonl" : "instances.csv") : null,
                instIsJsonl,
                meshExt,
                opts,
                usedStaticMeshes,
                usedSplineMeshes,
                sceneInstances);
        }

        // Collect textures referenced by landscape layers if landscape is wanted
        if (usedTextures != null && opts.Wants("landscape"))
        {
            var ls = manifest.Landscape;
            AddValidId(usedTextures, ls.MacroVariationTex);
            AddValidId(usedTextures, ls.DetailAlbedoTex);
            AddValidId(usedTextures, ls.DetailNormalTex);
            AddValidId(usedTextures, ls.CliffAlbedoTex);
            AddValidId(usedTextures, ls.CliffNormalTex);
            foreach (var layer in ls.Layers)
            {
                AddValidId(usedTextures, layer.AlbedoTex);
                AddValidId(usedTextures, layer.NormalTex);
            }
        }

        // 2. Landscape (16-bit PNG heightmap, RGB normal PNG, 8-bit hole & biome weight PNGs, 3D terrain mesh)
        if (opts.Wants("landscape"))
        {
            Program.Progress("Exporting terrain");
            ExportLandscape(inDir, outDir, manifest, meshIsObj, opts);
        }

        // 3. Static meshes & Spline meshes (glTF 2.0 .glb or Wavefront .obj/.mtl)
        var referencedMatIds = new ConcurrentDictionary<uint, byte>();
        if (opts.Wants("meshes"))
        {
            Program.Progress("Exporting meshes");
            ExportMeshDirectory(
                inDir,
                Path.Combine(inDir, "meshes"),
                Path.Combine(outDir, "meshes"),
                "m_",
                manifest.StaticMeshCount,
                usedStaticMeshes,
                matById,
                meshNameMap,
                meshIsObj,
                opts,
                referencedMatIds);
        }

        if (opts.Wants("splines"))
        {
            Program.Progress("Exporting splines");
            ExportMeshDirectory(
                inDir,
                Path.Combine(inDir, "splines"),
                Path.Combine(outDir, "splines"),
                "s_",
                manifest.SplineMeshCount,
                usedSplineMeshes,
                matById,
                null,
                meshIsObj,
                opts,
                referencedMatIds);
        }

        if (usedTextures != null)
        {
            foreach (var matId in referencedMatIds.Keys)
            {
                if (!matById.TryGetValue(matId, out var mat)) continue;
                AddValidId(usedTextures, mat.BaseColorTex);
                AddValidId(usedTextures, mat.NormalTex);
                AddValidId(usedTextures, mat.OrmTex);
                AddValidId(usedTextures, mat.OpacityTex);
                AddValidId(usedTextures, mat.EmissiveTex);
                AddValidId(usedTextures, mat.LayerBTex);
                AddValidId(usedTextures, mat.LayerCTex);
                AddValidId(usedTextures, mat.MaskTex);
            }
        }

        // 4. Textures (.tex -> standard lossless RGBA8 .png + textures.json)
        if (opts.Wants("textures"))
        {
            Program.Progress("Exporting textures");
            ExportTextures(inDir, outDir, manifest.TextureCount, usedTextures, texNameMap);
        }

        // 5. Grass field (grass_field.bin -> grass_field.json + stitched per-type 8-bit PNG density maps)
        if (opts.Wants("grass") && File.Exists(Path.Combine(inDir, "grass_field.bin")))
        {
            Program.Progress("Exporting grass");
            ExportGrassField(inDir, outDir, manifest, opts);
        }

        // 6. Optional assembled 3D glTF 2.0 scene (.glb) containing terrain + placed instanced meshes + textures
        if (opts.ExportSceneGlb)
        {
            Program.Progress("Assembling scene");
            ExportAssembledSceneGlb(
                inDir,
                Path.Combine(outDir, "scene.glb"),
                manifest,
                matById,
                materialOverrides,
                sceneInstances ?? [],
                opts);
        }

        // Write open-export summary metadata
        Program.Progress("Saving export summary", step: 3);
        var openSummary = new
        {
            Format = "isle-scene-open-v1",
            SourceDir = inDir,
            ExportedAtUtc = DateTime.UtcNow.ToString("O"),
            Coords = opts.Coords.ToString(),
            MeshFormat = meshExt,
            InstanceFormat = instIsJsonl ? "jsonl" : "csv",
            BoundsXyCm = opts.BoundsXyCm,
            IncludeGrassInstances = opts.IncludeGrassInstances,
            ExportedInstanceCount = exportedInstances,
            ExportedSceneGlb = opts.ExportSceneGlb,
        };
        File.WriteAllText(
            Path.Combine(outDir, "open_export.json"),
            JsonSerializer.Serialize(openSummary, PrettyJson));

        Console.WriteLine($"[OpenExport] DONE in {sw.Elapsed.TotalSeconds:F2}s -> {outDir}");
        return 0;
    }

    // =========================================================================
    // Collision Bundle Open Export
    // =========================================================================

    public static int ExportCollisionOpen(CollisionOpenExportOptions opts)
    {
        var sw = Stopwatch.StartNew();
        var inDir = Path.GetFullPath(opts.InputDir);
        var outDir = Path.GetFullPath(opts.OutputDir);
        Directory.CreateDirectory(outDir);

        var manifestPath = Path.Combine(inDir, "manifest.json");
        var meshesBinPath = Path.Combine(inDir, "meshes.bin");
        var instBinPath = Path.Combine(inDir, "instances.bin");
        if (!File.Exists(meshesBinPath) || !File.Exists(instBinPath))
            throw new FileNotFoundException($"Collision meshes.bin or instances.bin not found in {inDir}");

        if (File.Exists(manifestPath))
            File.Copy(manifestPath, Path.Combine(outDir, "manifest.json"), overwrite: true);

        bool meshIsObj = opts.MeshFormat.Equals("obj", StringComparison.OrdinalIgnoreCase);
        string meshExt = meshIsObj ? "obj" : "glb";
        bool instIsJsonl = opts.InstanceFormat.Equals("jsonl", StringComparison.OrdinalIgnoreCase);
        bool bakeScene = opts.ExportBakedScene || opts.BoundsXyCm != null;

        Program.Progress("Loading collision meshes", step: 1);
        Console.WriteLine($"[CollisionOpenExport] Loading {meshesBinPath}...");
        var colMeshes = ReadCollisionMeshes(meshesBinPath);
        Console.WriteLine($"[CollisionOpenExport] Loaded {colMeshes.Count:N0} collision meshes.");

        var usedMeshes = new HashSet<uint>();
        var keptInstances = new List<CollisionInstanceBin>();

        var instOutPath = Path.Combine(outDir, instIsJsonl ? "instances.jsonl" : "instances.csv");
        using (var fs = new FileStream(instBinPath, FileMode.Open, FileAccess.Read, FileShare.Read, 262144))
        using (var swOut = new StreamWriter(instOutPath, false, new UTF8Encoding(false), 262144))
        {
            if (!instIsJsonl)
            {
                swOut.WriteLine(
                    "index,mesh_id,mesh_file,flags,is_water,is_blocking_volume,neg_det," +
                    "slope_behavior,slope_angle_deg,water_kind," +
                    "pos_x,pos_y,pos_z,rot_x,rot_y,rot_z,rot_w,scale_x,scale_y,scale_z," +
                    "m00,m01,m02,m03,m10,m11,m12,m13,m20,m21,m22,m23");
            }

            byte[] buf = new byte[64 * 4096];
            ulong rawIdx = 0;
            int read;
            while ((read = fs.Read(buf, 0, buf.Length)) > 0)
            {
                Program.Progress("Exporting instances", (int)(rawIdx / 4096), (int)((fs.Length + buf.Length - 1) / buf.Length));
            int count = read / 64;
                var span = MemoryMarshal.Cast<byte, CollisionInstanceBin>(buf.AsSpan(0, count * 64));
                for (int i = 0; i < count; i++, rawIdx++)
                {
                    ref readonly var rec = ref span[i];
                    bool isWater = (rec.Flags & 2) != 0 || rec.WaterKind != 0;
                    if (opts.SolidOnly && isWater) continue;
                    if (opts.WaterOnly && !isWater) continue;
                    if (opts.BoundsXyCm != null && !PointInBounds(rec.R03, rec.R13, opts.BoundsXyCm))
                        continue;

                    usedMeshes.Add(rec.MeshId);
                    if (bakeScene) keptInstances.Add(rec);

                    var m = ConvertAffine(
                        rec.R00, rec.R01, rec.R02, rec.R03,
                        rec.R10, rec.R11, rec.R12, rec.R13,
                        rec.R20, rec.R21, rec.R22, rec.R23,
                        opts.Coords);
                    DecomposeAffine(m, out var pos, out var rot, out var scl);
                    string meshFile = $"meshes/c_{rec.MeshId:D6}.{meshExt}";
                    bool isBlocking = (rec.Flags & 4) != 0;
                    bool negDet = (rec.Flags & 1) != 0;
                    string slopeName = SlopeBehaviorName(rec.SlopeBehavior);
                    string waterName = WaterKindName(rec.WaterKind);

                    if (instIsJsonl)
                    {
                        var rowObj = new
                        {
                            index = rawIdx,
                            mesh_id = rec.MeshId,
                            mesh_file = meshFile,
                            flags = rec.Flags,
                            is_water = isWater,
                            is_blocking_volume = isBlocking,
                            neg_det = negDet,
                            slope_behavior = slopeName,
                            slope_angle_deg = rec.SlopeAngleDeg,
                            water_kind = waterName,
                            position = pos,
                            rotation_quat = rot,
                            scale = scl,
                            matrix_3x4 = m,
                        };
                        swOut.WriteLine(JsonSerializer.Serialize(rowObj, CompactJson));
                    }
                    else
                    {
                        swOut.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"{rawIdx},{rec.MeshId},{meshFile},{rec.Flags},{(isWater ? 1 : 0)},{(isBlocking ? 1 : 0)},{(negDet ? 1 : 0)}," +
                            $"{slopeName},{rec.SlopeAngleDeg:G9},{waterName}," +
                            $"{pos[0]:G9},{pos[1]:G9},{pos[2]:G9}," +
                            $"{rot[0]:G9},{rot[1]:G9},{rot[2]:G9},{rot[3]:G9}," +
                            $"{scl[0]:G9},{scl[1]:G9},{scl[2]:G9}," +
                            $"{m[0]:G9},{m[1]:G9},{m[2]:G9},{m[3]:G9}," +
                            $"{m[4]:G9},{m[5]:G9},{m[6]:G9},{m[7]:G9}," +
                            $"{m[8]:G9},{m[9]:G9},{m[10]:G9},{m[11]:G9}"));
                    }
                }
            }
        }
        Console.WriteLine($"[CollisionOpenExport] Wrote {instOutPath} ({usedMeshes.Count:N0} referenced meshes).");

        Program.Progress("Exporting collision meshes");
        // Export individual collision meshes + meshes.json catalog
        var meshCatalog = new List<object>(colMeshes.Count);
        var meshOutDir = Path.Combine(outDir, "meshes");
        if (opts.ExportIndividualMeshes)
            Directory.CreateDirectory(meshOutDir);

        int exportedMeshCount = 0;
        for (int id = 0; id < colMeshes.Count; id++)
        {
            Program.Progress("Exporting collision meshes", id, colMeshes.Count);
            var cm = colMeshes[id];
            bool include = opts.BoundsXyCm == null || usedMeshes.Contains((uint)id);
            if (!include) continue;

            string relFile = $"meshes/c_{id:D6}.{meshExt}";
            if (opts.ExportIndividualMeshes && cm.Verts.Length >= 9 && cm.Indices.Length >= 3)
            {
                var fullOut = Path.Combine(meshOutDir, $"c_{id:D6}.{meshExt}");
                if (meshIsObj)
                    WriteCollisionMeshObj(fullOut, cm, opts.Coords);
                else
                    WriteCollisionMeshGlb(fullOut, cm, opts.Coords);
                exportedMeshCount++;
            }

            var b0 = ConvertPos(cm.MinX, cm.MinY, cm.MinZ, opts.Coords);
            var b1 = ConvertPos(cm.MaxX, cm.MaxY, cm.MaxZ, opts.Coords);
            meshCatalog.Add(new
            {
                id,
                file = opts.ExportIndividualMeshes ? relFile : null,
                vertex_count = cm.Verts.Length / 3,
                triangle_count = cm.Indices.Length / 3,
                flags = cm.Flags,
                is_water = (cm.Flags & 1) != 0,
                simple_agggeom = (cm.Flags & 2) != 0,
                complex_trimesh = (cm.Flags & 4) != 0,
                primitive_volume = (cm.Flags & 8) != 0,
                slope_behavior = SlopeBehaviorName(cm.SlopeBehavior),
                slope_angle_deg = cm.SlopeAngleDeg,
                water_kind = WaterKindName(cm.WaterKind),
                bbox_min = new[] { MathF.Min(b0.X, b1.X), MathF.Min(b0.Y, b1.Y), MathF.Min(b0.Z, b1.Z) },
                bbox_max = new[] { MathF.Max(b0.X, b1.X), MathF.Max(b0.Y, b1.Y), MathF.Max(b0.Z, b1.Z) },
            });
        }
        Program.Progress("Saving collision catalog", step: 3);
        File.WriteAllText(Path.Combine(outDir, "meshes.json"), JsonSerializer.Serialize(meshCatalog, PrettyJson));
        if (opts.ExportIndividualMeshes)
            Console.WriteLine($"[CollisionOpenExport] Exported {exportedMeshCount:N0} individual collision .{meshExt} files.");

        // Optional world-space baked collision scene (.glb or .obj)
        if (bakeScene && keptInstances.Count > 0)
        {
            var sceneOutPath = Path.Combine(outDir, $"collision_scene.{meshExt}");
            Program.Progress("Assembling collision geometry", step: 3);
            ExportBakedCollisionScene(sceneOutPath, colMeshes, keptInstances, meshIsObj, opts.Coords);
        }

        Console.WriteLine($"[CollisionOpenExport] DONE in {sw.Elapsed.TotalSeconds:F2}s -> {outDir}");
        return 0;
    }

    // =========================================================================
    // Landscape Export (16-bit PNG heightmap, RGB normals, 8-bit holes/weights, 3D mesh)
    // =========================================================================

    private static void ExportLandscape(
        string inDir,
        string outDir,
        SceneManifestJson manifest,
        bool meshIsObj,
        OpenExportOptions opts)
    {
        var ls = manifest.Landscape;
        int gw = ls.GridWidth;
        int gh = ls.GridHeight;
        var lsInDir = Path.Combine(inDir, "landscape");
        var lsOutDir = Path.Combine(outDir, "landscape");
        var weightsOutDir = Path.Combine(lsOutDir, "weights");
        Directory.CreateDirectory(lsOutDir);
        Directory.CreateDirectory(weightsOutDir);

        int gx0 = 0, gy0 = 0, gx1 = gw - 1, gy1 = gh - 1;
        if (opts.BoundsXyCm != null)
        {
            gx0 = Math.Clamp((int)MathF.Floor((opts.BoundsXyCm[0] - ls.OriginX) / ls.ScaleX), 0, gw - 1);
            gy0 = Math.Clamp((int)MathF.Floor((opts.BoundsXyCm[1] - ls.OriginY) / ls.ScaleY), 0, gh - 1);
            gx1 = Math.Clamp((int)MathF.Ceiling((opts.BoundsXyCm[2] - ls.OriginX) / ls.ScaleX), gx0, gw - 1);
            gy1 = Math.Clamp((int)MathF.Ceiling((opts.BoundsXyCm[3] - ls.OriginY) / ls.ScaleY), gy0, gh - 1);
        }
        int cw = gx1 - gx0 + 1;
        int ch = gy1 - gy0 + 1;
        Console.WriteLine($"[Landscape] Exporting {cw}x{ch} grid (x={gx0}..{gx1}, y={gy0}..{gy1}) to standard PNGs + 3D mesh...");

        var hmRaw = File.ReadAllBytes(Path.Combine(lsInDir, "heightmap.u16"));
        var normRaw = File.ReadAllBytes(Path.Combine(lsInDir, "normals.rg8"));
        var holeRaw = File.ReadAllBytes(Path.Combine(lsInDir, "holes.u8"));
        var w0Raw = File.ReadAllBytes(Path.Combine(lsInDir, "weights_0.rgba8"));
        var w1Raw = File.ReadAllBytes(Path.Combine(lsInDir, "weights_1.rgba8"));
        var w2Raw = File.ReadAllBytes(Path.Combine(lsInDir, "weights_2.r8"));

        // 16-bit grayscale heightmap PNG (big-endian u16 pixels, lossless exact)
        var hmCrop = new ushort[(long)cw * ch];
        var normRgb = new byte[(long)cw * ch * 3];
        var holeCrop = new byte[(long)cw * ch];

        Parallel.For(0, ch, y =>
        {
            long srcRow = (long)(gy0 + y) * gw + gx0;
            long dstRow = (long)y * cw;
            for (int x = 0; x < cw; x++)
            {
                long si = srcRow + x;
                long di = dstRow + x;
                hmCrop[di] = BinaryPrimitives.ReadUInt16LittleEndian(hmRaw.AsSpan((int)(si * 2), 2));
                holeCrop[di] = holeRaw[si];

                byte nxByte = normRaw[si * 2];
                byte nyByte = normRaw[si * 2 + 1];
                float nx = nxByte * (2f / 255f) - 1f;
                float ny = nyByte * (2f / 255f) - 1f;
                float nz = MathF.Sqrt(MathF.Max(0.0001f, 1f - nx * nx - ny * ny));
                byte nzByte = (byte)Math.Clamp((int)MathF.Round((nz * 0.5f + 0.5f) * 255f), 0, 255);
                normRgb[di * 3 + 0] = nxByte;
                normRgb[di * 3 + 1] = nyByte;
                normRgb[di * 3 + 2] = nzByte;
            }
        });

        PngWriter.WriteGray16(Path.Combine(lsOutDir, "heightmap.png"), cw, ch, hmCrop);
        PngWriter.WriteRgb8(Path.Combine(lsOutDir, "normals.png"), cw, ch, normRgb);
        PngWriter.WriteGray8(Path.Combine(lsOutDir, "holes.png"), cw, ch, holeCrop);

        // 9 individual biome weight PNGs
        string[] defaultNames = ["Sand", "Grassland", "Dirt", "Forest", "Jungle", "Rock", "Highland", "Redwoods", "ForestDry"];
        var weightFiles = new List<object>();
        Parallel.For(0, 9, layerIdx =>
        {
            string name = layerIdx < ls.Layers.Count && !string.IsNullOrWhiteSpace(ls.Layers[layerIdx].Name)
                ? SanitizeFileName(ls.Layers[layerIdx].Name)
                : defaultNames[layerIdx];
            var plane = new byte[(long)cw * ch];
            for (int y = 0; y < ch; y++)
            {
                long srcRow = (long)(gy0 + y) * gw + gx0;
                long dstRow = (long)y * cw;
                for (int x = 0; x < cw; x++)
                {
                    long si = srcRow + x;
                    plane[dstRow + x] = layerIdx switch
                    {
                        < 4 => w0Raw[si * 4 + layerIdx],
                        < 8 => w1Raw[si * 4 + (layerIdx - 4)],
                        _ => w2Raw[si],
                    };
                }
            }
            string filePath = Path.Combine(weightsOutDir, $"{layerIdx}_{name}.png");
            PngWriter.WriteGray8(filePath, cw, ch, plane);
        });

        for (int i = 0; i < 9; i++)
        {
            string name = i < ls.Layers.Count && !string.IsNullOrWhiteSpace(ls.Layers[i].Name)
                ? SanitizeFileName(ls.Layers[i].Name)
                : defaultNames[i];
            weightFiles.Add(new { index = i, name, file = $"weights/{i}_{name}.png" });
        }

        // 3D Terrain mesh (.glb or .obj)
        int step = opts.TerrainStep;
        if (step <= 0)
            step = (cw <= 1025 && ch <= 1025) ? 1 : 8;

        string terrainMeshFile = meshIsObj ? "terrain.obj" : "terrain.glb";
        var terrainMeshData = BuildTerrainMesh(ls, hmRaw, normRaw, holeRaw, gx0, gy0, gx1, gy1, step, opts.Coords);
        if (meshIsObj)
            WriteSimpleTriMeshObj(Path.Combine(lsOutDir, terrainMeshFile), "Terrain", terrainMeshData);
        else
            WriteTerrainGlb(Path.Combine(lsOutDir, terrainMeshFile), terrainMeshData);

        var lsMeta = new
        {
            grid_width = cw,
            grid_height = ch,
            full_grid_width = gw,
            full_grid_height = gh,
            crop_grid_min = new[] { gx0, gy0 },
            crop_grid_max = new[] { gx1, gy1 },
            origin_ue_cm = new[] { ls.OriginX + gx0 * ls.ScaleX, ls.OriginY + gy0 * ls.ScaleY, ls.OriginZ },
            scale_ue_cm = new[] { ls.ScaleX, ls.ScaleY, ls.ScaleZ },
            ocean_height_ue_cm = ls.OceanHeight,
            height_formula_ue_cm = "z_cm = origin_z + ((h16 - 32768.0) / 128.0) * scale_z",
            files = new
            {
                heightmap_16bit_png = "heightmap.png",
                normals_rgb8_png = "normals.png",
                holes_gray8_png = "holes.png",
                terrain_mesh = terrainMeshFile,
                terrain_mesh_step = step,
                weights = weightFiles,
            },
        };
        File.WriteAllText(Path.Combine(lsOutDir, "landscape_open.json"), JsonSerializer.Serialize(lsMeta, PrettyJson));
        Console.WriteLine($"[Landscape] Wrote heightmap.png, normals.png, holes.png, 9 biome weight PNGs, and {terrainMeshFile} (step={step}, {terrainMeshData.Positions.Length / 3:N0} verts, {terrainMeshData.Indices.Length / 3:N0} tris).");
    }

    private sealed class SimpleMeshBuffers
    {
        public float[] Positions = [];
        public float[] Normals = [];
        public float[] Uvs = [];
        public uint[] Indices = [];
    }

    private static SimpleMeshBuffers BuildTerrainMesh(
        LandscapeManifestJson ls,
        byte[] hmRaw,
        byte[] normRaw,
        byte[] holeRaw,
        int gx0, int gy0, int gx1, int gy1,
        int step,
        ExportCoordSpace coords)
    {
        int gw = ls.GridWidth;
        var hmAll = MemoryMarshal.Cast<byte, ushort>(hmRaw);

        var xs = new List<int>();
        for (int x = gx0; x < gx1; x += step) xs.Add(x);
        xs.Add(gx1);
        var ys = new List<int>();
        for (int y = gy0; y < gy1; y += step) ys.Add(y);
        ys.Add(gy1);

        int nx = xs.Count;
        int ny = ys.Count;
        int vCount = nx * ny;
        var pos = new float[vCount * 3];
        var nrm = new float[vCount * 3];
        var uvs = new float[vCount * 2];

        float spanX = MathF.Max(1f, gx1 - gx0);
        float spanY = MathF.Max(1f, gy1 - gy0);

        for (int iy = 0; iy < ny; iy++)
        {
            int gy = ys[iy];
            float wy = ls.OriginY + gy * ls.ScaleY;
            float v = (gy - gy0) / spanY;
            for (int ix = 0; ix < nx; ix++)
            {
                int gx = xs[ix];
                int vi = iy * nx + ix;
                long gi = (long)gy * gw + gx;

                ushort h16 = hmAll[(int)gi];
                float wx = ls.OriginX + gx * ls.ScaleX;
                float wz = (float)(ls.OriginZ + ((h16 - 32768.0) / 128.0) * ls.ScaleZ);
                var p = ConvertPos(wx, wy, wz, coords);
                pos[vi * 3 + 0] = p.X;
                pos[vi * 3 + 1] = p.Y;
                pos[vi * 3 + 2] = p.Z;

                float lnx = normRaw[gi * 2] * (2f / 255f) - 1f;
                float lny = normRaw[gi * 2 + 1] * (2f / 255f) - 1f;
                float lnz = MathF.Sqrt(MathF.Max(0.0001f, 1f - lnx * lnx - lny * lny));
                var n = ConvertDir(lnx, lny, lnz, coords);
                nrm[vi * 3 + 0] = n.X;
                nrm[vi * 3 + 1] = n.Y;
                nrm[vi * 3 + 2] = n.Z;

                uvs[vi * 2 + 0] = (gx - gx0) / spanX;
                uvs[vi * 2 + 1] = v;
            }
        }

        // Check winding for right-handed Y-up:
        // In glTF Y-up: +X is right (ix+1), +Z is down/south (iy+1), +Y is up.
        // Cross((0,0,+1), (+1,0,0)) = (0,+1,0) = +Y up! So CCW facing +Y is (i00, i01, i10) & (i10, i01, i11).
        // In UE Z-up: +X is right, +Y is south, +Z is up: Cross((+1,0,0), (0,+1,0)) = (0,0,+1) = +Z up!
        bool flipForZUp = coords != ExportCoordSpace.GltfYUpMeters;
        var indices = new List<uint>((nx - 1) * (ny - 1) * 6);
        for (int iy = 0; iy < ny - 1; iy++)
        {
            int gy = ys[iy];
            for (int ix = 0; ix < nx - 1; ix++)
            {
                int gx = xs[ix];
                // Skip landscape holes (tunnel mouths)
                if (holeRaw[(long)gy * gw + gx] > 127) continue;

                uint i00 = (uint)(iy * nx + ix);
                uint i10 = (uint)(iy * nx + ix + 1);
                uint i01 = (uint)((iy + 1) * nx + ix);
                uint i11 = (uint)((iy + 1) * nx + ix + 1);

                if (flipForZUp)
                {
                    indices.Add(i00); indices.Add(i10); indices.Add(i01);
                    indices.Add(i10); indices.Add(i11); indices.Add(i01);
                }
                else
                {
                    indices.Add(i00); indices.Add(i01); indices.Add(i10);
                    indices.Add(i10); indices.Add(i01); indices.Add(i11);
                }
            }
        }

        return new SimpleMeshBuffers
        {
            Positions = pos,
            Normals = nrm,
            Uvs = uvs,
            Indices = indices.ToArray(),
        };
    }

    // =========================================================================
    // Texture Export (.tex -> lossless RGBA8 .png + textures.json)
    // =========================================================================

    private static void ExportTextures(
        string inDir,
        string outDir,
        uint textureCount,
        HashSet<uint>? filterIds,
        Dictionary<uint, string>? texNameMap)
    {
        var texInDir = Path.Combine(inDir, "textures");
        var texOutDir = Path.Combine(outDir, "textures");
        Directory.CreateDirectory(texOutDir);

        var ids = new List<uint>();
        if (filterIds != null)
        {
            foreach (var id in filterIds.OrderBy(x => x))
                if (id < textureCount) ids.Add(id);
        }
        else
        {
            for (uint i = 0; i < textureCount; i++) ids.Add(i);
        }

        var catalog = new ConcurrentBag<(uint Id, string File, uint Width, uint Height, bool Srgb, string? Path)>();
        int done = 0;

        Parallel.ForEach(ids, id =>
        {
            var srcPath = Path.Combine(texInDir, $"t_{id:D6}.tex");
            if (!File.Exists(srcPath)) return;

            var tex = ReadItex(srcPath);
            string relName = $"t_{id:D6}.png";
            PngWriter.WriteRgba8(Path.Combine(texOutDir, relName), (int)tex.Width, (int)tex.Height, tex.Rgba, tex.IsSrgb);

            string? uePath = texNameMap != null && texNameMap.TryGetValue(id, out var p) ? p : null;
            catalog.Add((id, $"textures/{relName}", tex.Width, tex.Height, tex.IsSrgb, uePath));

            int c = Interlocked.Increment(ref done);
            Program.Progress("Exporting textures", c, ids.Count);
            if (c % 250 == 0 || c == ids.Count)
                Console.WriteLine($"  [Textures] {c:N0}/{ids.Count:N0} PNGs encoded...");
        });

        var sortedCatalog = catalog
            .OrderBy(x => x.Id)
            .Select(x => new { id = x.Id, file = x.File, width = x.Width, height = x.Height, srgb = x.Srgb, path = x.Path })
            .ToList();
        File.WriteAllText(Path.Combine(outDir, "textures.json"), JsonSerializer.Serialize(sortedCatalog, PrettyJson));
        Console.WriteLine($"[Textures] Exported {sortedCatalog.Count:N0} PNG textures + textures.json.");
    }

    // =========================================================================
    // Mesh & Spline Directory Export (IMSH -> glTF 2.0 .glb or Wavefront .obj/.mtl)
    // =========================================================================

    private static void ExportMeshDirectory(
        string sceneInDir,
        string meshInDir,
        string meshOutDir,
        string prefix,
        uint totalCount,
        HashSet<uint>? filterIds,
        Dictionary<uint, MaterialEntryJson> matById,
        Dictionary<uint, string>? nameMap,
        bool meshIsObj,
        OpenExportOptions opts,
        ConcurrentDictionary<uint, byte> referencedMatIds)
    {
        Directory.CreateDirectory(meshOutDir);
        string ext = meshIsObj ? "obj" : "glb";
        string subDirName = prefix == "s_" ? "splines" : "meshes";

        var ids = new List<uint>();
        if (filterIds != null)
        {
            foreach (var id in filterIds.OrderBy(x => x))
                if (id < totalCount) ids.Add(id);
        }
        else
        {
            for (uint i = 0; i < totalCount; i++) ids.Add(i);
        }

        var catalog = new ConcurrentBag<(uint Id, string File, int Verts, int Tris, uint[] Mats, float[] BMin, float[] BMax, string? Path)>();
        int done = 0;

        Parallel.ForEach(ids, id =>
        {
            var srcPath = Path.Combine(meshInDir, $"{prefix}{id:D6}.bin");
            if (!File.Exists(srcPath)) return;

            var mesh = ReadImsh(srcPath);
            foreach (var mId in mesh.DefaultMatIds)
                if (mId != SceneConstants.InvalidId) referencedMatIds.TryAdd(mId, 0);

            string relFile = $"{subDirName}/{prefix}{id:D6}.{ext}";
            string dstPath = Path.Combine(meshOutDir, $"{prefix}{id:D6}.{ext}");

            if (mesh.Vertices.Length > 0 && mesh.Indices.Length >= 3)
            {
                if (meshIsObj)
                    WriteImshObj(dstPath, mesh, matById, opts.Coords);
                else
                    WriteImshGlb(dstPath, mesh, matById, sceneInDir, opts);
            }

            var b0 = ConvertPos(mesh.MinX, mesh.MinY, mesh.MinZ, opts.Coords);
            var b1 = ConvertPos(mesh.MaxX, mesh.MaxY, mesh.MaxZ, opts.Coords);
            string? uePath = nameMap != null && nameMap.TryGetValue(id, out var p) ? p : null;

            catalog.Add((
                id,
                relFile,
                mesh.Vertices.Length,
                mesh.Indices.Length / 3,
                mesh.DefaultMatIds,
                [MathF.Min(b0.X, b1.X), MathF.Min(b0.Y, b1.Y), MathF.Min(b0.Z, b1.Z)],
                [MathF.Max(b0.X, b1.X), MathF.Max(b0.Y, b1.Y), MathF.Max(b0.Z, b1.Z)],
                uePath));

            int c = Interlocked.Increment(ref done);
            Program.Progress(prefix == "s_" ? "Exporting splines" : "Exporting meshes", c, ids.Count);
            if (c % 500 == 0 || c == ids.Count)
                Console.WriteLine($"  [{subDirName}] {c:N0}/{ids.Count:N0} .{ext} exported...");
        });

        var sorted = catalog
            .OrderBy(x => x.Id)
            .Select(x => new
            {
                id = x.Id,
                file = x.File,
                vertex_count = x.Verts,
                triangle_count = x.Tris,
                default_material_ids = x.Mats,
                bbox_min = x.BMin,
                bbox_max = x.BMax,
                path = x.Path,
            })
            .ToList();

        string catalogFile = prefix == "s_" ? "splines.json" : "meshes.json";
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(meshOutDir)!, catalogFile), JsonSerializer.Serialize(sorted, PrettyJson));
        Console.WriteLine($"[{subDirName}] Exported {sorted.Count:N0} .{ext} files + {catalogFile}.");
    }

    // =========================================================================
    // Instance Table Export (instances.bin + material_overrides.u32 -> CSV / JSONL)
    // =========================================================================

    private static ulong ExportInstances(
        string instBinPath,
        uint[] overrides,
        string? outPath,
        bool isJsonl,
        string meshExt,
        OpenExportOptions opts,
        HashSet<uint>? usedStaticMeshes,
        HashSet<uint>? usedSplineMeshes,
        List<InstanceRecordBin>? collectForScene)
    {
        if (!File.Exists(instBinPath)) return 0;

        StreamWriter? sw = outPath != null ? new StreamWriter(outPath, false, new UTF8Encoding(false), 262144) : null;
        try
        {
            if (sw != null && !isJsonl)
            {
                sw.WriteLine(
                    "index,kind,mesh_id,mesh_file,flags,cast_shadow,is_water,is_foliage,is_grass,neg_det," +
                    "pos_x,pos_y,pos_z,rot_x,rot_y,rot_z,rot_w,scale_x,scale_y,scale_z," +
                    "m00,m01,m02,m03,m10,m11,m12,m13,m20,m21,m22,m23,material_overrides");
            }

            using var fs = new FileStream(instBinPath, FileMode.Open, FileAccess.Read, FileShare.Read, 262144);
            byte[] buf = new byte[60 * 4096];
            ulong rawIdx = 0;
            ulong exported = 0;
            int read;

            while ((read = fs.Read(buf, 0, buf.Length)) > 0)
            {
                Program.Progress("Exporting instances", (int)(rawIdx / 4096), (int)((fs.Length + buf.Length - 1) / buf.Length));
                int count = read / 60;
                var span = MemoryMarshal.Cast<byte, InstanceRecordBin>(buf.AsSpan(0, count * 60));
                for (int i = 0; i < count; i++, rawIdx++)
                {
                    ref readonly var rec = ref span[i];
                    bool isGrass = (rec.Flags & SceneConstants.FlagIsGrass) != 0;
                    if (!opts.IncludeGrassInstances && isGrass) continue;
                    if (opts.BoundsXyCm != null && !PointInBounds(rec.R03, rec.R13, opts.BoundsXyCm))
                        continue;

                    bool isSpline = (rec.MeshId & SceneConstants.SplineMeshBit) != 0;
                    uint rawMeshId = rec.MeshId & ~SceneConstants.SplineMeshBit;

                    if (isSpline) usedSplineMeshes?.Add(rawMeshId);
                    else usedStaticMeshes?.Add(rawMeshId);
                    collectForScene?.Add(rec);
                    exported++;

                    if (sw == null) continue;

                    var m = ConvertAffine(
                        rec.R00, rec.R01, rec.R02, rec.R03,
                        rec.R10, rec.R11, rec.R12, rec.R13,
                        rec.R20, rec.R21, rec.R22, rec.R23,
                        opts.Coords);
                    DecomposeAffine(m, out var pos, out var rot, out var scl);

                    string kind = isSpline ? "spline" : "static";
                    string meshFile = isSpline ? $"splines/s_{rawMeshId:D6}.{meshExt}" : $"meshes/m_{rawMeshId:D6}.{meshExt}";
                    bool castShadow = (rec.Flags & SceneConstants.FlagCastShadow) != 0;
                    bool isWater = (rec.Flags & SceneConstants.FlagIsWater) != 0;
                    bool isFoliage = (rec.Flags & SceneConstants.FlagIsFoliage) != 0;
                    bool negDet = (rec.Flags & SceneConstants.FlagNegativeDet) != 0;

                    uint[]? ovSlice = null;
                    if (rec.OverrideCount > 0 && rec.OverrideOffset != SceneConstants.InvalidId &&
                        rec.OverrideOffset + rec.OverrideCount <= (uint)overrides.Length)
                    {
                        ovSlice = new uint[rec.OverrideCount];
                        Array.Copy(overrides, rec.OverrideOffset, ovSlice, 0, rec.OverrideCount);
                    }

                    if (isJsonl)
                    {
                        var row = new
                        {
                            index = rawIdx,
                            kind,
                            mesh_id = rawMeshId,
                            mesh_file = meshFile,
                            flags = rec.Flags,
                            cast_shadow = castShadow,
                            is_water = isWater,
                            is_foliage = isFoliage,
                            is_grass = isGrass,
                            neg_det = negDet,
                            position = pos,
                            rotation_quat = rot,
                            scale = scl,
                            matrix_3x4 = m,
                            material_overrides = ovSlice,
                        };
                        sw.WriteLine(JsonSerializer.Serialize(row, CompactJson));
                    }
                    else
                    {
                        string ovStr = ovSlice != null ? string.Join(';', ovSlice) : "";
                        sw.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"{rawIdx},{kind},{rawMeshId},{meshFile},{rec.Flags}," +
                            $"{(castShadow ? 1 : 0)},{(isWater ? 1 : 0)},{(isFoliage ? 1 : 0)},{(isGrass ? 1 : 0)},{(negDet ? 1 : 0)}," +
                            $"{pos[0]:G9},{pos[1]:G9},{pos[2]:G9}," +
                            $"{rot[0]:G9},{rot[1]:G9},{rot[2]:G9},{rot[3]:G9}," +
                            $"{scl[0]:G9},{scl[1]:G9},{scl[2]:G9}," +
                            $"{m[0]:G9},{m[1]:G9},{m[2]:G9},{m[3]:G9}," +
                            $"{m[4]:G9},{m[5]:G9},{m[6]:G9},{m[7]:G9}," +
                            $"{m[8]:G9},{m[9]:G9},{m[10]:G9},{m[11]:G9},{ovStr}"));
                    }
                }
            }

            if (outPath != null)
                Console.WriteLine($"[Instances] Exported {exported:N0} / {rawIdx:N0} instances -> {Path.GetFileName(outPath)}");
            return exported;
        }
        finally
        {
            sw?.Dispose();
        }
    }

    // =========================================================================
    // Grass Field Export (IGRF -> grass_field.json + stitched per-type PNG density maps)
    // =========================================================================

    private static void ExportGrassField(string inDir, string outDir, SceneManifestJson manifest, OpenExportOptions opts)
    {
        var grassPath = Path.Combine(inDir, "grass_field.bin");
        var gfOutDir = Path.Combine(outDir, "grass_field");
        var wOutDir = Path.Combine(gfOutDir, "weights");
        Directory.CreateDirectory(wOutDir);

        var ls = manifest.Landscape;
        int gw = ls.GridWidth;
        int gh = ls.GridHeight;
        int gx0 = 0, gy0 = 0, gx1 = gw - 1, gy1 = gh - 1;
        if (opts.BoundsXyCm != null)
        {
            gx0 = Math.Clamp((int)MathF.Floor((opts.BoundsXyCm[0] - ls.OriginX) / ls.ScaleX), 0, gw - 1);
            gy0 = Math.Clamp((int)MathF.Floor((opts.BoundsXyCm[1] - ls.OriginY) / ls.ScaleY), 0, gh - 1);
            gx1 = Math.Clamp((int)MathF.Ceiling((opts.BoundsXyCm[2] - ls.OriginX) / ls.ScaleX), gx0, gw - 1);
            gy1 = Math.Clamp((int)MathF.Ceiling((opts.BoundsXyCm[3] - ls.OriginY) / ls.ScaleY), gy0, gh - 1);
        }
        int cw = gx1 - gx0 + 1;
        int ch = gy1 - gy0 + 1;

        using var fs = new FileStream(grassPath, FileMode.Open, FileAccess.Read, FileShare.Read, 262144);
        using var br = new BinaryReader(fs);
        uint magic = br.ReadUInt32();
        if (magic != 0x46524749) // "IGRF"
            throw new InvalidDataException($"Invalid grass_field.bin magic: 0x{magic:X8}");
        uint version = br.ReadUInt32();
        uint typeCount = br.ReadUInt32();
        uint compCount = br.ReadUInt32();

        var typeNames = new string[typeCount];
        var typeJson = new List<object>((int)typeCount);
        for (uint ti = 0; ti < typeCount; ti++)
        {
            uint nameLen = br.ReadUInt32();
            string name = Encoding.UTF8.GetString(br.ReadBytes((int)nameLen));
            float totalDensity = br.ReadSingle();
            bool isStoneOnly = br.ReadByte() != 0;
            bool isLeafFloor = br.ReadByte() != 0;
            ushort varCount = br.ReadUInt16();

            var vars = new List<object>(varCount);
            for (int vi = 0; vi < varCount; vi++)
            {
                uint meshId = br.ReadUInt32();
                float dens = br.ReadSingle();
                float cumW = br.ReadSingle();
                float minS = br.ReadSingle();
                float maxS = br.ReadSingle();
                float rad = br.ReadSingle();
                uint flags = br.ReadUInt32();
                vars.Add(new
                {
                    mesh_id = meshId,
                    density_per_10m2 = dens,
                    cumulative_weight = cumW,
                    min_scale = minS,
                    max_scale = maxS,
                    radius_cm = rad,
                    flags,
                    is_stone = (flags & 1) != 0,
                    cast_shadow = (flags & 2) != 0,
                    is_foliage = (flags & 4) != 0,
                    align_to_surface = (flags & 8) != 0,
                });
            }

            typeNames[ti] = SanitizeFileName(name);
            typeJson.Add(new
            {
                id = ti,
                name,
                weight_png = $"weights/{ti:D2}_{typeNames[ti]}.png",
                total_density_per_10m2 = totalDensity,
                is_stone_only = isStoneOnly,
                is_leaf_floor = isLeafFloor,
                varieties = vars,
            });
        }

        // Allocate stitched grayscale buffers per type for the requested crop
        var stitched = new byte[typeCount][];
        for (uint ti = 0; ti < typeCount; ti++)
            stitched[ti] = new byte[(long)cw * ch];

        var compsJson = new List<object>((int)compCount);
        for (uint ci = 0; ci < compCount; ci++)
        {
            int baseGX = br.ReadInt32();
            int baseGY = br.ReadInt32();
            float ox = br.ReadSingle();
            float oy = br.ReadSingle();
            float w = br.ReadSingle();
            float h = br.ReadSingle();
            uint side = br.ReadUInt32();
            uint layerCount = br.ReadUInt32();

            var layerIds = new List<uint>((int)layerCount);
            int numEl = (int)(side * side);
            for (uint li = 0; li < layerCount; li++)
            {
                uint tid = br.ReadUInt32();
                uint seedHash = br.ReadUInt32();
                byte[] weights = br.ReadBytes(numEl);
                layerIds.Add(tid);

                if (tid >= typeCount) continue;
                var dst = stitched[tid];
                int yStart = Math.Max(0, gy0 - baseGY);
                int yEnd = Math.Min((int)side - 1, gy1 - baseGY);
                int xStart = Math.Max(0, gx0 - baseGX);
                int xEnd = Math.Min((int)side - 1, gx1 - baseGX);
                if (yStart > yEnd || xStart > xEnd) continue;

                for (int sy = yStart; sy <= yEnd; sy++)
                {
                    long dstRow = (long)(baseGY + sy - gy0) * cw;
                    int srcRow = sy * (int)side;
                    for (int sx = xStart; sx <= xEnd; sx++)
                    {
                        byte val = weights[srcRow + sx];
                        if (val != 0)
                            dst[dstRow + (baseGX + sx - gx0)] = val;
                    }
                }
            }

            if (baseGX + (int)side >= gx0 && baseGX <= gx1 && baseGY + (int)side >= gy0 && baseGY <= gy1)
            {
                compsJson.Add(new
                {
                    base_grid_x = baseGX,
                    base_grid_y = baseGY,
                    origin_ue_cm = new[] { ox, oy },
                    size_ue_cm = new[] { w, h },
                    side,
                    type_ids = layerIds,
                });
            }
        }

        Parallel.For(0, (int)typeCount, ti =>
        {
            PngWriter.WriteGray8(Path.Combine(wOutDir, $"{ti:D2}_{typeNames[ti]}.png"), cw, ch, stitched[ti]);
        });

        var meta = new
        {
            format_version = version,
            grid_width = cw,
            grid_height = ch,
            crop_grid_min = new[] { gx0, gy0 },
            crop_grid_max = new[] { gx1, gy1 },
            type_count = typeCount,
            component_count = compsJson.Count,
            types = typeJson,
            components = compsJson,
        };
        File.WriteAllText(Path.Combine(gfOutDir, "grass_field.json"), JsonSerializer.Serialize(meta, PrettyJson));
        Console.WriteLine($"[GrassField] Exported grass_field.json + {typeCount} stitched {cw}x{ch} density PNGs.");
    }

    // =========================================================================
    // Assembled 3D Region Scene (.glb): terrain + deduplicated meshes + instance nodes + textures
    // =========================================================================

    private static void ExportAssembledSceneGlb(
        string inDir,
        string outGlbPath,
        SceneManifestJson manifest,
        Dictionary<uint, MaterialEntryJson> matById,
        uint[] overrides,
        List<InstanceRecordBin> instances,
        OpenExportOptions opts)
    {
        Console.WriteLine($"[SceneGLB] Building assembled glTF 2.0 scene ({instances.Count:N0} instances)...");
        var glb = new GlbBuilder();
        var rootNodes = new List<int>();

        // 1. Add terrain mesh
        var ls = manifest.Landscape;
        int gw = ls.GridWidth, gh = ls.GridHeight;
        int gx0 = 0, gy0 = 0, gx1 = gw - 1, gy1 = gh - 1;
        if (opts.BoundsXyCm != null)
        {
            gx0 = Math.Clamp((int)MathF.Floor((opts.BoundsXyCm[0] - ls.OriginX) / ls.ScaleX), 0, gw - 1);
            gy0 = Math.Clamp((int)MathF.Floor((opts.BoundsXyCm[1] - ls.OriginY) / ls.ScaleY), 0, gh - 1);
            gx1 = Math.Clamp((int)MathF.Ceiling((opts.BoundsXyCm[2] - ls.OriginX) / ls.ScaleX), gx0, gw - 1);
            gy1 = Math.Clamp((int)MathF.Ceiling((opts.BoundsXyCm[3] - ls.OriginY) / ls.ScaleY), gy0, gh - 1);
        }
        int step = opts.TerrainStep > 0 ? opts.TerrainStep : ((gx1 - gx0 <= 1024 && gy1 - gy0 <= 1024) ? 1 : 8);
        var lsInDir = Path.Combine(inDir, "landscape");
        var terrainBuf = BuildTerrainMesh(
            ls,
            File.ReadAllBytes(Path.Combine(lsInDir, "heightmap.u16")),
            File.ReadAllBytes(Path.Combine(lsInDir, "normals.rg8")),
            File.ReadAllBytes(Path.Combine(lsInDir, "holes.u8")),
            gx0, gy0, gx1, gy1, step, opts.Coords);

        int terrainMat = glb.AddMaterial("Terrain", [0.32f, 0.44f, 0.24f, 1f], 0.9f, 0f, "OPAQUE", null, false, null, null);
        int terrainMeshIdx = glb.AddMeshFromSimpleBuffers("Terrain", terrainBuf, terrainMat);
        if (terrainMeshIdx >= 0)
            rootNodes.Add(glb.AddNode("Terrain", terrainMeshIdx, null));

        // 2. Deduplicate (meshId, materialOverrideKey) pairs -> glTF meshes
        var glbTexCache = new Dictionary<uint, int>();
        var glbMatCache = new Dictionary<uint, int>();
        var glbMeshCache = new Dictionary<string, int>();
        var imshCache = new Dictionary<uint, ImshData?>();

        int ResolveGlbMaterial(uint matId)
        {
            if (glbMatCache.TryGetValue(matId, out int existing)) return existing;
            if (!matById.TryGetValue(matId, out var mat))
            {
                int def = glb.AddMaterial($"Mat_{matId}", [0.7f, 0.7f, 0.7f, 1f], 0.85f, 0f, "OPAQUE", null, false, null, null);
                glbMatCache[matId] = def;
                return def;
            }

            int? baseColorTexIdx = null;
            if (opts.EmbedTexturesInGlb && mat.BaseColorTex != SceneConstants.InvalidId)
            {
                if (!glbTexCache.TryGetValue(mat.BaseColorTex, out int tIdx))
                {
                    var texPath = Path.Combine(inDir, "textures", $"t_{mat.BaseColorTex:D6}.tex");
                    if (File.Exists(texPath))
                    {
                        var tex = ReadItex(texPath);
                        byte[] pngBytes = PngWriter.EncodeRgba8(tex.Rgba, (int)tex.Width, (int)tex.Height, tex.IsSrgb);
                        tIdx = glb.AddPngTexture($"t_{mat.BaseColorTex:D6}", pngBytes);
                        glbTexCache[mat.BaseColorTex] = tIdx;
                        baseColorTexIdx = tIdx;
                    }
                }
                else
                {
                    baseColorTexIdx = tIdx;
                }
            }

            string alphaMode = mat.BlendMode switch
            {
                (byte)BlendModeKind.Masked => "MASK",
                (byte)BlendModeKind.Translucent or (byte)BlendModeKind.Additive => "BLEND",
                _ => "OPAQUE",
            };
            float[] bc = mat.BaseColor.Length >= 4
                ? [Clamp01(mat.BaseColor[0]), Clamp01(mat.BaseColor[1]), Clamp01(mat.BaseColor[2]), Clamp01(mat.BaseColor[3])]
                : [1f, 1f, 1f, 1f];
            if (baseColorTexIdx.HasValue)
            {
                // Avoid double-darkening when textured unless tinted
                bc = [1f, 1f, 1f, bc[3]];
            }
            var extras = BuildMaterialExtras(mat);
            int idx = glb.AddMaterial(
                ShortAssetName(mat.Path, $"Mat_{mat.Id}"),
                bc,
                Clamp01(mat.Roughness),
                Clamp01(mat.Metallic),
                alphaMode,
                alphaMode == "MASK" ? Clamp01(mat.AlphaCutoff) : null,
                mat.DoubleSided || mat.IsFoliage,
                baseColorTexIdx,
                extras);
            glbMatCache[matId] = idx;
            return idx;
        }

        int placed = 0;
        for (int i = 0; i < instances.Count; i++)
        {
            Program.Progress("Assembling scene", i, instances.Count);
            var rec = instances[i];
            bool isSpline = (rec.MeshId & SceneConstants.SplineMeshBit) != 0;
            uint rawId = rec.MeshId & ~SceneConstants.SplineMeshBit;

            if (!imshCache.TryGetValue(rec.MeshId, out var mesh))
            {
                string p = isSpline
                    ? Path.Combine(inDir, "splines", $"s_{rawId:D6}.bin")
                    : Path.Combine(inDir, "meshes", $"m_{rawId:D6}.bin");
                mesh = File.Exists(p) ? ReadImsh(p) : null;
                imshCache[rec.MeshId] = mesh;
            }
            if (mesh == null || mesh.Vertices.Length == 0 || mesh.Indices.Length < 3) continue;

            // Build effective material slots (default + instance overrides)
            uint[] effMats = (uint[])mesh.DefaultMatIds.Clone();
            string ovKey = "";
            if (rec.OverrideCount > 0 && rec.OverrideOffset != SceneConstants.InvalidId &&
                rec.OverrideOffset + rec.OverrideCount <= (uint)overrides.Length)
            {
                var sb = new StringBuilder();
                for (int s = 0; s < rec.OverrideCount; s++)
                {
                    uint ovId = overrides[rec.OverrideOffset + s];
                    if (s < effMats.Length && ovId != SceneConstants.InvalidId)
                        effMats[s] = ovId;
                    if (s > 0) sb.Append(',');
                    sb.Append(ovId);
                }
                ovKey = sb.ToString();
            }

            string cacheKey = $"{rec.MeshId}|{ovKey}";
            if (!glbMeshCache.TryGetValue(cacheKey, out int glbMeshIdx))
            {
                bool skipAll = effMats.Length > 0 && effMats.All(mId => matById.TryGetValue(mId, out var m) && m.SkipRender);
                if (skipAll)
                {
                    glbMeshCache[cacheKey] = -1;
                    continue;
                }
                string mName = isSpline ? $"s_{rawId:D6}" : $"m_{rawId:D6}";
                glbMeshIdx = AddImshToGlb(glb, mName, mesh, effMats, matById, ResolveGlbMaterial, opts.Coords);
                glbMeshCache[cacheKey] = glbMeshIdx;
            }
            if (glbMeshIdx < 0) continue;

            var m3x4 = ConvertAffine(
                rec.R00, rec.R01, rec.R02, rec.R03,
                rec.R10, rec.R11, rec.R12, rec.R13,
                rec.R20, rec.R21, rec.R22, rec.R23,
                opts.Coords);
            // glTF 2.0 node.matrix is column-major 4x4
            float[] colMajor =
            [
                m3x4[0], m3x4[4], m3x4[8],  0f,
                m3x4[1], m3x4[5], m3x4[9],  0f,
                m3x4[2], m3x4[6], m3x4[10], 0f,
                m3x4[3], m3x4[7], m3x4[11], 1f,
            ];
            rootNodes.Add(glb.AddNode(null, glbMeshIdx, colMajor));
            placed++;
        }

        glb.WriteGlb(outGlbPath, rootNodes);
        var szMb = new FileInfo(outGlbPath).Length / (1024.0 * 1024.0);
        Console.WriteLine($"[SceneGLB] Wrote {outGlbPath} ({szMb:F2} MB): {placed:N0} placed nodes, {glbMeshCache.Count:N0} unique meshes, {glbTexCache.Count:N0} embedded textures.");
    }

    // =========================================================================
    // Baked Collision Scene Export (.glb or .obj)
    // =========================================================================

    private static void ExportBakedCollisionScene(
        string outPath,
        List<CollisionMeshRecord> meshes,
        List<CollisionInstanceBin> instances,
        bool isObj,
        ExportCoordSpace coords)
    {
        // Guard against exceeding glTF 2.0's 4 GB uint32 binary chunk limit on full-island baked exports
        long estVerts = 0;
        long estTris = 0;
        foreach (var inst in instances)
        {
            if (inst.MeshId >= (uint)meshes.Count) continue;
            var cm = meshes[(int)inst.MeshId];
            estVerts += cm.Verts.Length / 3;
            estTris += cm.Indices.Length / 3;
        }
        long estBytes = estVerts * 12L + estTris * 12L;
        if (!isObj && (estBytes > 3_500_000_000L || estVerts > 150_000_000L))
        {
            Console.WriteLine(
                $"[CollisionOpenExport] Skipping baked collision_scene.glb: {instances.Count:N0} instances expand to " +
                $"{estTris:N0} tris (~{estBytes / 1e9:F2} GB), exceeding glTF 2.0's 4 GB binary limit. " +
                "Use --bounds \"min_x,min_y,max_x,max_y\" for a baked region scene, or consume the instanced meshes/ + instances.csv.");
            return;
        }

        // Group world-space triangles into named semantic buckets
        var bucketOrder = new[] { "Solid", "Unwalkable", "SlopeOverride", "BlockingVolume", "Ocean", "Lake", "Swamp", "River", "Mud" };
        var bucketPos = bucketOrder.ToDictionary(k => k, _ => new List<float>());
        var bucketIdx = bucketOrder.ToDictionary(k => k, _ => new List<uint>());

        foreach (var inst in instances)
        {
            if (inst.MeshId >= (uint)meshes.Count) continue;
            var cm = meshes[(int)inst.MeshId];
            if (cm.Verts.Length < 9 || cm.Indices.Length < 3) continue;

            bool isWater = (inst.Flags & 2) != 0 || inst.WaterKind != 0;
            bool isBlocking = (inst.Flags & 4) != 0;
            string bucket;
            if (isWater)
            {
                bucket = inst.WaterKind switch
                {
                    1 => "Ocean",
                    2 => "Lake",
                    3 => "Swamp",
                    4 => "River",
                    5 => "Mud",
                    _ => "Lake",
                };
            }
            else if (isBlocking) bucket = "BlockingVolume";
            else if (inst.SlopeBehavior == 3) bucket = "Unwalkable";
            else if (inst.SlopeBehavior is 1 or 2) bucket = "SlopeOverride";
            else bucket = "Solid";

            var posList = bucketPos[bucket];
            var idxList = bucketIdx[bucket];
            uint baseV = (uint)(posList.Count / 3);
            int vc = cm.Verts.Length / 3;

            for (int v = 0; v < vc; v++)
            {
                float lx = cm.Verts[v * 3 + 0];
                float ly = cm.Verts[v * 3 + 1];
                float lz = cm.Verts[v * 3 + 2];
                float wx = inst.R00 * lx + inst.R01 * ly + inst.R02 * lz + inst.R03;
                float wy = inst.R10 * lx + inst.R11 * ly + inst.R12 * lz + inst.R13;
                float wz = inst.R20 * lx + inst.R21 * ly + inst.R22 * lz + inst.R23;
                var p = ConvertPos(wx, wy, wz, coords);
                posList.Add(p.X);
                posList.Add(p.Y);
                posList.Add(p.Z);
            }

            bool negDet = (inst.Flags & 1) != 0;
            for (int t = 0; t < cm.Indices.Length; t += 3)
            {
                uint i0 = baseV + cm.Indices[t];
                uint i1 = baseV + cm.Indices[t + 1];
                uint i2 = baseV + cm.Indices[t + 2];
                if (negDet) { idxList.Add(i0); idxList.Add(i2); idxList.Add(i1); }
                else { idxList.Add(i0); idxList.Add(i1); idxList.Add(i2); }
            }
        }

        if (isObj)
        {
            using var sw = new StreamWriter(outPath, false, new UTF8Encoding(false), 262144);
            sw.WriteLine("# IsleMapExtractor baked collision scene");
            uint vOffset = 1;
            foreach (var name in bucketOrder)
            {
                var p = bucketPos[name];
                var idx = bucketIdx[name];
                if (idx.Count == 0) continue;
                sw.WriteLine($"g {name}");
                for (int i = 0; i < p.Count; i += 3)
                    sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"v {p[i]:G9} {p[i + 1]:G9} {p[i + 2]:G9}"));
                for (int i = 0; i < idx.Count; i += 3)
                    sw.WriteLine($"f {idx[i] + vOffset} {idx[i + 1] + vOffset} {idx[i + 2] + vOffset}");
                vOffset += (uint)(p.Count / 3);
            }
        }
        else
        {
            var glb = new GlbBuilder();
            var nodes = new List<int>();
            foreach (var name in bucketOrder)
            {
                var p = bucketPos[name];
                var idx = bucketIdx[name];
                if (idx.Count == 0) continue;
                float[] col = name switch
                {
                    "Solid" => [0.68f, 0.66f, 0.62f, 1f],
                    "Unwalkable" => [0.85f, 0.20f, 0.16f, 1f],
                    "SlopeOverride" => [0.92f, 0.65f, 0.12f, 1f],
                    "BlockingVolume" => [0.75f, 0.25f, 0.85f, 0.7f],
                    "Ocean" => [0.04f, 0.18f, 0.62f, 0.7f],
                    "Lake" => [0.08f, 0.45f, 0.85f, 0.7f],
                    "Swamp" => [0.22f, 0.48f, 0.24f, 0.7f],
                    "River" => [0.10f, 0.62f, 0.90f, 0.7f],
                    "Mud" => [0.36f, 0.24f, 0.14f, 0.9f],
                    _ => [0.7f, 0.7f, 0.7f, 1f],
                };
                string alphaMode = col[3] < 0.99f ? "BLEND" : "OPAQUE";
                int matIdx = glb.AddMaterial(name, col, 0.85f, 0f, alphaMode, null, true, null, null);
                int meshIdx = glb.AddPosOnlyMesh(name, p.ToArray(), idx.ToArray(), matIdx);
                if (meshIdx >= 0) nodes.Add(glb.AddNode(name, meshIdx, null));
            }
            glb.WriteGlb(outPath, nodes);
        }
        var szMb = new FileInfo(outPath).Length / (1024.0 * 1024.0);
        Console.WriteLine($"[CollisionOpenExport] Wrote baked scene {outPath} ({szMb:F2} MB, {instances.Count:N0} instances).");
    }

    // =========================================================================
    // Single Mesh Writers (IMSH & ICLM -> GLB / OBJ+MTL)
    // =========================================================================

    private static void WriteImshGlb(
        string outPath,
        ImshData mesh,
        Dictionary<uint, MaterialEntryJson> matById,
        string sceneInDir,
        OpenExportOptions opts)
    {
        var glb = new GlbBuilder();
        var texCache = new Dictionary<uint, int>();
        var matCache = new Dictionary<uint, int>();

        int ResolveMat(uint matId)
        {
            if (matCache.TryGetValue(matId, out int existing)) return existing;
            if (!matById.TryGetValue(matId, out var mat))
            {
                int def = glb.AddMaterial($"Mat_{matId}", [0.75f, 0.75f, 0.75f, 1f], 0.85f, 0f, "OPAQUE", null, false, null, null);
                matCache[matId] = def;
                return def;
            }
            int? texIdx = null;
            if (opts.EmbedTexturesInGlb && mat.BaseColorTex != SceneConstants.InvalidId)
            {
                if (!texCache.TryGetValue(mat.BaseColorTex, out int t))
                {
                    var tp = Path.Combine(sceneInDir, "textures", $"t_{mat.BaseColorTex:D6}.tex");
                    if (File.Exists(tp))
                    {
                        var itex = ReadItex(tp);
                        t = glb.AddPngTexture($"t_{mat.BaseColorTex:D6}", PngWriter.EncodeRgba8(itex.Rgba, (int)itex.Width, (int)itex.Height, itex.IsSrgb));
                        texCache[mat.BaseColorTex] = t;
                        texIdx = t;
                    }
                }
                else texIdx = t;
            }
            string alphaMode = mat.BlendMode switch
            {
                (byte)BlendModeKind.Masked => "MASK",
                (byte)BlendModeKind.Translucent or (byte)BlendModeKind.Additive => "BLEND",
                _ => "OPAQUE",
            };
            float[] bc = mat.BaseColor.Length >= 4
                ? [Clamp01(mat.BaseColor[0]), Clamp01(mat.BaseColor[1]), Clamp01(mat.BaseColor[2]), Clamp01(mat.BaseColor[3])]
                : [1f, 1f, 1f, 1f];
            if (texIdx.HasValue) bc = [1f, 1f, 1f, bc[3]];

            int idx = glb.AddMaterial(
                ShortAssetName(mat.Path, $"Mat_{mat.Id}"),
                bc, Clamp01(mat.Roughness), Clamp01(mat.Metallic),
                alphaMode, alphaMode == "MASK" ? Clamp01(mat.AlphaCutoff) : null,
                mat.DoubleSided || mat.IsFoliage,
                texIdx,
                BuildMaterialExtras(mat));
            matCache[matId] = idx;
            return idx;
        }

        string name = Path.GetFileNameWithoutExtension(outPath);
        int meshIdx = AddImshToGlb(glb, name, mesh, mesh.DefaultMatIds, matById, ResolveMat, opts.Coords);
        var nodes = new List<int>();
        if (meshIdx >= 0) nodes.Add(glb.AddNode(name, meshIdx, null));
        glb.WriteGlb(outPath, nodes);
    }

    private static int AddImshToGlb(
        GlbBuilder glb,
        string name,
        ImshData mesh,
        uint[] effMats,
        Dictionary<uint, MaterialEntryJson> matById,
        Func<uint, int> resolveMat,
        ExportCoordSpace coords)
    {
        int vc = mesh.Vertices.Length;
        if (vc == 0 || mesh.Indices.Length < 3) return -1;

        var pos = new float[vc * 3];
        var nrm = new float[vc * 3];
        var tan = new float[vc * 4];
        var uvs = new float[vc * 2];
        var col = new byte[vc * 4];
        bool hasNonWhiteColor = false;

        for (int i = 0; i < vc; i++)
        {
            ref readonly var v = ref mesh.Vertices[i];
            var p = ConvertPos(Sanitize(v.PosX), Sanitize(v.PosY), Sanitize(v.PosZ), coords);
            pos[i * 3 + 0] = p.X; pos[i * 3 + 1] = p.Y; pos[i * 3 + 2] = p.Z;

            var n = ConvertDir(Sanitize(v.NormX), Sanitize(v.NormY), Sanitize(v.NormZ), coords);
            nrm[i * 3 + 0] = n.X; nrm[i * 3 + 1] = n.Y; nrm[i * 3 + 2] = n.Z;

            var t = ConvertDir(Sanitize(v.TanX), Sanitize(v.TanY), Sanitize(v.TanZ), coords);
            float tw = v.TanW < 0f ? -1f : 1f;
            if (coords == ExportCoordSpace.GltfYUpMeters) tw = -tw;
            tan[i * 4 + 0] = t.X; tan[i * 4 + 1] = t.Y; tan[i * 4 + 2] = t.Z; tan[i * 4 + 3] = tw;

            uvs[i * 2 + 0] = Sanitize(v.U);
            uvs[i * 2 + 1] = Sanitize(v.V);

            col[i * 4 + 0] = v.ColR; col[i * 4 + 1] = v.ColG; col[i * 4 + 2] = v.ColB; col[i * 4 + 3] = v.ColA;
            if (v.ColR != 255 || v.ColG != 255 || v.ColB != 255 || v.ColA != 255)
                hasNonWhiteColor = true;
        }

        int posAcc = glb.AddVec3Accessor(pos, withMinMax: true);
        int nrmAcc = glb.AddVec3Accessor(nrm, withMinMax: false);
        int tanAcc = glb.AddVec4Accessor(tan);
        int uvAcc = glb.AddVec2Accessor(uvs);
        int? colAcc = hasNonWhiteColor ? glb.AddColorRgba8Accessor(col) : null;

        var primitives = new List<object>();
        foreach (var sec in mesh.Sections)
        {
            if (sec.IndexCount < 3 || sec.FirstIndex + sec.IndexCount > (uint)mesh.Indices.Length)
                continue;
            uint matId = sec.MaterialSlot < (uint)effMats.Length ? effMats[sec.MaterialSlot] : SceneConstants.InvalidId;
            if (matId != SceneConstants.InvalidId && matById.TryGetValue(matId, out var mEntry) && mEntry.SkipRender)
                continue;

            int glbMat = resolveMat(matId);
            var secIndices = new uint[sec.IndexCount];
            Array.Copy(mesh.Indices, sec.FirstIndex, secIndices, 0, sec.IndexCount);
            int idxAcc = glb.AddIndicesAccessor(secIndices, (uint)vc);

            var attrs = new Dictionary<string, int>
            {
                ["POSITION"] = posAcc,
                ["NORMAL"] = nrmAcc,
                ["TANGENT"] = tanAcc,
                ["TEXCOORD_0"] = uvAcc,
            };
            if (colAcc.HasValue) attrs["COLOR_0"] = colAcc.Value;

            primitives.Add(new
            {
                attributes = attrs,
                indices = idxAcc,
                material = glbMat,
            });
        }

        if (primitives.Count == 0) return -1;
        return glb.AddMeshWithPrimitives(name, primitives);
    }

    private static void WriteImshObj(
        string outObjPath,
        ImshData mesh,
        Dictionary<uint, MaterialEntryJson> matById,
        ExportCoordSpace coords)
    {
        string mtlName = Path.GetFileNameWithoutExtension(outObjPath) + ".mtl";
        string mtlPath = Path.ChangeExtension(outObjPath, ".mtl");

        var usedMats = new HashSet<uint>();
        using (var sw = new StreamWriter(outObjPath, false, new UTF8Encoding(false), 65536))
        {
            sw.WriteLine("# IsleMapExtractor Wavefront OBJ");
            sw.WriteLine($"mtllib {mtlName}");
            foreach (var v in mesh.Vertices)
            {
                var p = ConvertPos(Sanitize(v.PosX), Sanitize(v.PosY), Sanitize(v.PosZ), coords);
                sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"v {p.X:G9} {p.Y:G9} {p.Z:G9}"));
            }
            foreach (var v in mesh.Vertices)
            {
                // OBJ V=0 is bottom, UE/glTF V=0 is top -> 1 - V
                sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"vt {Sanitize(v.U):G9} {1f - Sanitize(v.V):G9}"));
            }
            foreach (var v in mesh.Vertices)
            {
                var n = ConvertDir(Sanitize(v.NormX), Sanitize(v.NormY), Sanitize(v.NormZ), coords);
                sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"vn {n.X:G9} {n.Y:G9} {n.Z:G9}"));
            }
            for (int si = 0; si < mesh.Sections.Length; si++)
            {
                var sec = mesh.Sections[si];
                uint matId = sec.MaterialSlot < (uint)mesh.DefaultMatIds.Length
                    ? mesh.DefaultMatIds[sec.MaterialSlot]
                    : SceneConstants.InvalidId;
                usedMats.Add(matId);
                string mName = matId == SceneConstants.InvalidId ? "default" : $"mat_{matId}";
                sw.WriteLine($"g section_{si}");
                sw.WriteLine($"usemtl {mName}");
                uint end = Math.Min((uint)mesh.Indices.Length, sec.FirstIndex + sec.IndexCount);
                for (uint i = sec.FirstIndex; i + 2 < end; i += 3)
                {
                    uint a = mesh.Indices[i] + 1;
                    uint b = mesh.Indices[i + 1] + 1;
                    uint c = mesh.Indices[i + 2] + 1;
                    sw.WriteLine($"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}");
                }
            }
        }

        using var msw = new StreamWriter(mtlPath, false, new UTF8Encoding(false), 16384);
        msw.WriteLine("# IsleMapExtractor Wavefront MTL");
        foreach (var matId in usedMats.OrderBy(x => x))
        {
            if (matId == SceneConstants.InvalidId || !matById.TryGetValue(matId, out var mat))
            {
                msw.WriteLine("newmtl default");
                msw.WriteLine("Kd 0.75 0.75 0.75");
                msw.WriteLine("d 1.0");
                continue;
            }
            msw.WriteLine($"newmtl mat_{matId}");
            float r = mat.BaseColor.Length > 0 ? Clamp01(mat.BaseColor[0]) : 1f;
            float g = mat.BaseColor.Length > 1 ? Clamp01(mat.BaseColor[1]) : 1f;
            float b = mat.BaseColor.Length > 2 ? Clamp01(mat.BaseColor[2]) : 1f;
            float a = mat.BaseColor.Length > 3 ? Clamp01(mat.BaseColor[3]) : 1f;
            msw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"Kd {r:F4} {g:F4} {b:F4}"));
            msw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"d {a:F4}"));
            if (mat.BaseColorTex != SceneConstants.InvalidId)
                msw.WriteLine($"map_Kd ../textures/t_{mat.BaseColorTex:D6}.png");
        }
    }

    private static void WriteCollisionMeshGlb(string outPath, CollisionMeshRecord cm, ExportCoordSpace coords)
    {
        int vc = cm.Verts.Length / 3;
        var pos = new float[cm.Verts.Length];
        for (int i = 0; i < vc; i++)
        {
            var p = ConvertPos(cm.Verts[i * 3], cm.Verts[i * 3 + 1], cm.Verts[i * 3 + 2], coords);
            pos[i * 3 + 0] = p.X; pos[i * 3 + 1] = p.Y; pos[i * 3 + 2] = p.Z;
        }
        var glb = new GlbBuilder();
        bool isWater = (cm.Flags & 1) != 0;
        float[] col = isWater ? [0.1f, 0.55f, 0.9f, 0.75f] : [0.7f, 0.68f, 0.65f, 1f];
        int matIdx = glb.AddMaterial(isWater ? "WaterCollision" : "SolidCollision", col, 0.85f, 0f, isWater ? "BLEND" : "OPAQUE", null, true, null, null);
        string name = Path.GetFileNameWithoutExtension(outPath);
        int meshIdx = glb.AddPosOnlyMesh(name, pos, cm.Indices, matIdx);
        var nodes = new List<int>();
        if (meshIdx >= 0) nodes.Add(glb.AddNode(name, meshIdx, null));
        glb.WriteGlb(outPath, nodes);
    }

    private static void WriteCollisionMeshObj(string outPath, CollisionMeshRecord cm, ExportCoordSpace coords)
    {
        using var sw = new StreamWriter(outPath, false, new UTF8Encoding(false), 65536);
        sw.WriteLine("# IsleMapExtractor collision mesh");
        int vc = cm.Verts.Length / 3;
        for (int i = 0; i < vc; i++)
        {
            var p = ConvertPos(cm.Verts[i * 3], cm.Verts[i * 3 + 1], cm.Verts[i * 3 + 2], coords);
            sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"v {p.X:G9} {p.Y:G9} {p.Z:G9}"));
        }
        for (int t = 0; t + 2 < cm.Indices.Length; t += 3)
            sw.WriteLine($"f {cm.Indices[t] + 1} {cm.Indices[t + 1] + 1} {cm.Indices[t + 2] + 1}");
    }

    private static void WriteTerrainGlb(string outPath, SimpleMeshBuffers buf)
    {
        var glb = new GlbBuilder();
        int matIdx = glb.AddMaterial("Terrain", [0.34f, 0.48f, 0.26f, 1f], 0.9f, 0f, "OPAQUE", null, false, null, null);
        int meshIdx = glb.AddMeshFromSimpleBuffers("Terrain", buf, matIdx);
        var nodes = new List<int>();
        if (meshIdx >= 0) nodes.Add(glb.AddNode("Terrain", meshIdx, null));
        glb.WriteGlb(outPath, nodes);
    }

    private static void WriteSimpleTriMeshObj(string outPath, string groupName, SimpleMeshBuffers buf)
    {
        using var sw = new StreamWriter(outPath, false, new UTF8Encoding(false), 262144);
        sw.WriteLine("# IsleMapExtractor terrain Wavefront OBJ");
        sw.WriteLine($"g {groupName}");
        int vc = buf.Positions.Length / 3;
        for (int i = 0; i < vc; i++)
            sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"v {buf.Positions[i * 3]:G9} {buf.Positions[i * 3 + 1]:G9} {buf.Positions[i * 3 + 2]:G9}"));
        for (int i = 0; i < vc; i++)
            sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"vt {buf.Uvs[i * 2]:G9} {1f - buf.Uvs[i * 2 + 1]:G9}"));
        for (int i = 0; i < vc; i++)
            sw.WriteLine(string.Create(CultureInfo.InvariantCulture, $"vn {buf.Normals[i * 3]:G9} {buf.Normals[i * 3 + 1]:G9} {buf.Normals[i * 3 + 2]:G9}"));
        for (int i = 0; i + 2 < buf.Indices.Length; i += 3)
        {
            uint a = buf.Indices[i] + 1;
            uint b = buf.Indices[i + 1] + 1;
            uint c = buf.Indices[i + 2] + 1;
            sw.WriteLine($"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}");
        }
    }

    // =========================================================================
    // Binary Readers for IMSH, ITEX, ICLM, material_overrides.u32
    // =========================================================================

    private sealed class ImshData
    {
        public float MinX, MinY, MinZ, MaxX, MaxY, MaxZ;
        public uint[] DefaultMatIds = [];
        public MeshSectionBin[] Sections = [];
        public MeshVertexBin[] Vertices = [];
        public uint[] Indices = [];
    }

    private static ImshData ReadImsh(string path)
    {
        var bytes = File.ReadAllBytes(path);
        var span = bytes.AsSpan();
        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]);
        if (magic != SceneConstants.MeshMagic)
            throw new InvalidDataException($"Invalid IMSH magic 0x{magic:X8} in {path}");
        uint version = BinaryPrimitives.ReadUInt32LittleEndian(span[4..8]);
        if (version != 1)
            throw new InvalidDataException($"Unsupported IMSH version {version} in {path}");

        var d = new ImshData
        {
            MinX = BinaryPrimitives.ReadSingleLittleEndian(span[8..12]),
            MinY = BinaryPrimitives.ReadSingleLittleEndian(span[12..16]),
            MinZ = BinaryPrimitives.ReadSingleLittleEndian(span[16..20]),
            MaxX = BinaryPrimitives.ReadSingleLittleEndian(span[20..24]),
            MaxY = BinaryPrimitives.ReadSingleLittleEndian(span[24..28]),
            MaxZ = BinaryPrimitives.ReadSingleLittleEndian(span[28..32]),
        };
        uint vCount = BinaryPrimitives.ReadUInt32LittleEndian(span[32..36]);
        uint iCount = BinaryPrimitives.ReadUInt32LittleEndian(span[36..40]);
        uint sCount = BinaryPrimitives.ReadUInt32LittleEndian(span[40..44]);
        uint mCount = BinaryPrimitives.ReadUInt32LittleEndian(span[44..48]);

        int off = 48;
        d.DefaultMatIds = MemoryMarshal.Cast<byte, uint>(span.Slice(off, (int)mCount * 4)).ToArray();
        off += (int)mCount * 4;
        d.Sections = MemoryMarshal.Cast<byte, MeshSectionBin>(span.Slice(off, (int)sCount * 16)).ToArray();
        off += (int)sCount * 16;
        d.Vertices = MemoryMarshal.Cast<byte, MeshVertexBin>(span.Slice(off, (int)vCount * 52)).ToArray();
        off += (int)vCount * 52;
        d.Indices = MemoryMarshal.Cast<byte, uint>(span.Slice(off, (int)iCount * 4)).ToArray();
        return d;
    }

    private sealed class ItexData
    {
        public uint Width, Height;
        public bool IsSrgb;
        public byte[] Rgba = [];
    }

    private static ItexData ReadItex(string path)
    {
        var bytes = File.ReadAllBytes(path);
        var span = bytes.AsSpan();
        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]);
        if (magic != SceneConstants.TexMagic)
            throw new InvalidDataException($"Invalid ITEX magic 0x{magic:X8} in {path}");
        uint width = BinaryPrimitives.ReadUInt32LittleEndian(span[8..12]);
        uint height = BinaryPrimitives.ReadUInt32LittleEndian(span[12..16]);
        bool isSrgb = BinaryPrimitives.ReadUInt32LittleEndian(span[16..20]) != 0;
        var rgba = new byte[bytes.Length - 24];
        Buffer.BlockCopy(bytes, 24, rgba, 0, rgba.Length);
        return new ItexData { Width = width, Height = height, IsSrgb = isSrgb, Rgba = rgba };
    }

    private sealed class CollisionMeshRecord
    {
        public uint Flags;
        public byte SlopeBehavior;
        public byte WaterKind;
        public float SlopeAngleDeg;
        public float MinX, MinY, MinZ, MaxX, MaxY, MaxZ;
        public float[] Verts = [];
        public uint[] Indices = [];
    }

    private static List<CollisionMeshRecord> ReadCollisionMeshes(string path)
    {
        var list = new List<CollisionMeshRecord>();
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 262144);
        using var br = new BinaryReader(fs);
        uint magic = br.ReadUInt32();
        if (magic != CollisionExtractor.CollisionMeshMagic)
            throw new InvalidDataException($"Invalid ICLM magic 0x{magic:X8}");
        uint ver = br.ReadUInt32();
        if (ver != 1)
            throw new InvalidDataException($"Unsupported ICLM version {ver}");
        uint count = br.ReadUInt32();
        list.Capacity = (int)count;

        for (uint i = 0; i < count; i++)
        {
            var r = new CollisionMeshRecord
            {
                Flags = br.ReadUInt32(),
                SlopeBehavior = br.ReadByte(),
                WaterKind = br.ReadByte(),
            };
            _ = br.ReadUInt16(); // pad
            r.SlopeAngleDeg = br.ReadSingle();
            r.MinX = br.ReadSingle(); r.MinY = br.ReadSingle(); r.MinZ = br.ReadSingle();
            r.MaxX = br.ReadSingle(); r.MaxY = br.ReadSingle(); r.MaxZ = br.ReadSingle();
            uint vCount = br.ReadUInt32();
            uint tCount = br.ReadUInt32();
            var vBytes = br.ReadBytes((int)vCount * 12);
            var iBytes = br.ReadBytes((int)tCount * 12);
            r.Verts = MemoryMarshal.Cast<byte, float>(vBytes).ToArray();
            r.Indices = MemoryMarshal.Cast<byte, uint>(iBytes).ToArray();
            list.Add(r);
        }
        return list;
    }

    private static uint[] ReadMaterialOverrides(string path)
    {
        if (!File.Exists(path)) return [];
        var bytes = File.ReadAllBytes(path);
        return MemoryMarshal.Cast<byte, uint>(bytes).ToArray();
    }

    private static Dictionary<uint, string>? LoadOptionalNameMap(string jsonPath)
    {
        if (!File.Exists(jsonPath)) return null;
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(jsonPath));
            var map = new Dictionary<uint, string>();
            foreach (var el in doc.RootElement.EnumerateArray())
            {
                if (el.TryGetProperty("Id", out var idEl) || el.TryGetProperty("id", out idEl))
                {
                    if ((el.TryGetProperty("Path", out var pEl) || el.TryGetProperty("path", out pEl)) && pEl.ValueKind == JsonValueKind.String)
                        map[idEl.GetUInt32()] = pEl.GetString()!;
                }
            }
            return map;
        }
        catch
        {
            return null;
        }
    }

    // =========================================================================
    // Coordinate Math & Matrix Decomposition
    // =========================================================================

    private static (float X, float Y, float Z) ConvertPos(float x, float y, float z, ExportCoordSpace coords) => coords switch
    {
        ExportCoordSpace.GltfYUpMeters => (x * 0.01f, z * 0.01f, y * 0.01f),
        ExportCoordSpace.UeZUpMeters => (x * 0.01f, y * 0.01f, z * 0.01f),
        ExportCoordSpace.UeZUpCm => (x, y, z),
        _ => (x, y, z),
    };

    private static (float X, float Y, float Z) ConvertDir(float x, float y, float z, ExportCoordSpace coords)
    {
        (float nx, float ny, float nz) = coords == ExportCoordSpace.GltfYUpMeters ? (x, z, y) : (x, y, z);
        float len = MathF.Sqrt(nx * nx + ny * ny + nz * nz);
        if (len < 1e-6f || !float.IsFinite(len)) return coords == ExportCoordSpace.GltfYUpMeters ? (0f, 1f, 0f) : (0f, 0f, 1f);
        return (nx / len, ny / len, nz / len);
    }

    /// <summary>
    /// Converts a UE 3x4 affine matrix (row-major storage, column-vector convention p' = A*p + t)
    /// into the target coordinate space. For GltfYUpMeters: A' = S * A * S and t' = 0.01 * S * t
    /// where S swaps Y and Z.
    /// </summary>
    private static float[] ConvertAffine(
        float r00, float r01, float r02, float r03,
        float r10, float r11, float r12, float r13,
        float r20, float r21, float r22, float r23,
        ExportCoordSpace coords)
    {
        return coords switch
        {
            ExportCoordSpace.GltfYUpMeters =>
            [
                r00, r02, r01, r03 * 0.01f,
                r20, r22, r21, r23 * 0.01f,
                r10, r12, r11, r13 * 0.01f,
            ],
            ExportCoordSpace.UeZUpMeters =>
            [
                r00, r01, r02, r03 * 0.01f,
                r10, r11, r12, r13 * 0.01f,
                r20, r21, r22, r23 * 0.01f,
            ],
            _ => [r00, r01, r02, r03, r10, r11, r12, r13, r20, r21, r22, r23],
        };
    }

    private static void DecomposeAffine(float[] m, out float[] pos, out float[] quat, out float[] scale)
    {
        pos = [m[3], m[7], m[11]];

        double sx = Math.Sqrt((double)m[0] * m[0] + (double)m[4] * m[4] + (double)m[8] * m[8]);
        double sy = Math.Sqrt((double)m[1] * m[1] + (double)m[5] * m[5] + (double)m[9] * m[9]);
        double sz = Math.Sqrt((double)m[2] * m[2] + (double)m[6] * m[6] + (double)m[10] * m[10]);

        double det =
            (double)m[0] * ((double)m[5] * m[10] - (double)m[6] * m[9]) -
            (double)m[1] * ((double)m[4] * m[10] - (double)m[6] * m[8]) +
            (double)m[2] * ((double)m[4] * m[9] - (double)m[5] * m[8]);
        if (det < 0.0) sx = -sx;

        scale = [(float)sx, (float)sy, (float)sz];
        if (Math.Abs(sx) < 1e-9 || Math.Abs(sy) < 1e-9 || Math.Abs(sz) < 1e-9)
        {
            quat = [0f, 0f, 0f, 1f];
            return;
        }

        double r00 = m[0] / sx, r01 = m[1] / sy, r02 = m[2] / sz;
        double r10 = m[4] / sx, r11 = m[5] / sy, r12 = m[6] / sz;
        double r20 = m[8] / sx, r21 = m[9] / sy, r22 = m[10] / sz;

        double trace = r00 + r11 + r22;
        double qx, qy, qz, qw;
        if (trace > 0.0)
        {
            double s = Math.Sqrt(trace + 1.0) * 2.0;
            qw = 0.25 * s;
            qx = (r21 - r12) / s;
            qy = (r02 - r20) / s;
            qz = (r10 - r01) / s;
        }
        else if (r00 > r11 && r00 > r22)
        {
            double s = Math.Sqrt(1.0 + r00 - r11 - r22) * 2.0;
            qw = (r21 - r12) / s;
            qx = 0.25 * s;
            qy = (r01 + r10) / s;
            qz = (r02 + r20) / s;
        }
        else if (r11 > r22)
        {
            double s = Math.Sqrt(1.0 + r11 - r00 - r22) * 2.0;
            qw = (r02 - r20) / s;
            qx = (r01 + r10) / s;
            qy = 0.25 * s;
            qz = (r12 + r21) / s;
        }
        else
        {
            double s = Math.Sqrt(1.0 + r22 - r00 - r11) * 2.0;
            qw = (r10 - r01) / s;
            qx = (r02 + r20) / s;
            qy = (r12 + r21) / s;
            qz = 0.25 * s;
        }

        double qlen = Math.Sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (qlen > 1e-9) { qx /= qlen; qy /= qlen; qz /= qlen; qw /= qlen; }
        else { qx = qy = qz = 0.0; qw = 1.0; }
        quat = [(float)qx, (float)qy, (float)qz, (float)qw];
    }

    private static bool PointInBounds(float x, float y, float[] b) =>
        x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];

    private static void AddValidId(HashSet<uint> set, uint id)
    {
        if (id != SceneConstants.InvalidId) set.Add(id);
    }

    private static float Sanitize(float v) => float.IsFinite(v) ? v : 0f;
    private static float Clamp01(float v) => float.IsFinite(v) ? Math.Clamp(v, 0f, 1f) : 0f;

    private static string SlopeBehaviorName(byte b) => b switch
    {
        0 => "Default",
        1 => "Increase",
        2 => "Decrease",
        3 => "Unwalkable",
        _ => $"Unknown({b})",
    };

    private static string WaterKindName(byte b) => b switch
    {
        0 => "None",
        1 => "Ocean",
        2 => "Lake",
        3 => "Swamp",
        4 => "River",
        5 => "Mud",
        6 => "BeachFoam",
        7 => "Waterfall",
        _ => $"Unknown({b})",
    };

    private static string ShortAssetName(string uePath, string fallback)
    {
        if (string.IsNullOrWhiteSpace(uePath)) return fallback;
        int dot = uePath.LastIndexOf('.');
        string tail = dot >= 0 && dot + 1 < uePath.Length ? uePath[(dot + 1)..] : uePath;
        int slash = tail.LastIndexOf('/');
        return slash >= 0 && slash + 1 < tail.Length ? tail[(slash + 1)..] : tail;
    }

    private static string SanitizeFileName(string name)
    {
        var sb = new StringBuilder(name.Length);
        foreach (char c in name)
            sb.Append(char.IsLetterOrDigit(c) || c is '_' or '-' ? c : '_');
        return sb.Length > 0 ? sb.ToString() : "unnamed";
    }

    private static Dictionary<string, object> BuildMaterialExtras(MaterialEntryJson mat)
    {
        var extras = new Dictionary<string, object>
        {
            ["materialId"] = mat.Id,
            ["uePath"] = mat.Path,
            ["isFoliage"] = mat.IsFoliage,
            ["isRock"] = mat.IsRock,
            ["waterKind"] = WaterKindName(mat.WaterKind),
            ["ormLayout"] = ((OrmLayoutKind)mat.OrmLayout).ToString(),
        };
        if (mat.BaseColorTex != SceneConstants.InvalidId) extras["baseColorTexFile"] = $"textures/t_{mat.BaseColorTex:D6}.png";
        if (mat.NormalTex != SceneConstants.InvalidId) extras["normalTexFile"] = $"textures/t_{mat.NormalTex:D6}.png";
        if (mat.OrmTex != SceneConstants.InvalidId) extras["ormTexFile"] = $"textures/t_{mat.OrmTex:D6}.png";
        if (mat.OpacityTex != SceneConstants.InvalidId) extras["opacityTexFile"] = $"textures/t_{mat.OpacityTex:D6}.png";
        if (mat.EmissiveTex != SceneConstants.InvalidId) extras["emissiveTexFile"] = $"textures/t_{mat.EmissiveTex:D6}.png";
        return extras;
    }

    // =========================================================================
    // Pure C# glTF 2.0 Binary (.glb) Builder (Zero external dependencies)
    // =========================================================================

    private sealed class GlbBuilder
    {
        private readonly MemoryStream _bin = new();
        private readonly List<object> _bufferViews = [];
        private readonly List<object> _accessors = [];
        private readonly List<object> _images = [];
        private readonly List<object> _textures = [];
        private readonly List<object> _materials = [];
        private readonly List<object> _meshes = [];
        private readonly List<object> _nodes = [];
        private bool _hasSampler;

        private void AlignBin4()
        {
            long rem = _bin.Length & 3;
            if (rem != 0)
            {
                for (long i = rem; i < 4; i++) _bin.WriteByte(0);
            }
        }

        private int AppendBufferView(ReadOnlySpan<byte> data, int? target)
        {
            AlignBin4();
            int offset = (int)_bin.Length;
            _bin.Write(data);
            int idx = _bufferViews.Count;
            if (target.HasValue)
                _bufferViews.Add(new { buffer = 0, byteOffset = offset, byteLength = data.Length, target = target.Value });
            else
                _bufferViews.Add(new { buffer = 0, byteOffset = offset, byteLength = data.Length });
            return idx;
        }

        public int AddVec3Accessor(float[] data, bool withMinMax)
        {
            int bv = AppendBufferView(MemoryMarshal.AsBytes(data.AsSpan()), 34962);
            int count = data.Length / 3;
            int idx = _accessors.Count;
            if (withMinMax && count > 0)
            {
                float minX = data[0], minY = data[1], minZ = data[2];
                float maxX = minX, maxY = minY, maxZ = minZ;
                for (int i = 3; i < data.Length; i += 3)
                {
                    if (data[i] < minX) minX = data[i]; if (data[i] > maxX) maxX = data[i];
                    if (data[i + 1] < minY) minY = data[i + 1]; if (data[i + 1] > maxY) maxY = data[i + 1];
                    if (data[i + 2] < minZ) minZ = data[i + 2]; if (data[i + 2] > maxZ) maxZ = data[i + 2];
                }
                _accessors.Add(new
                {
                    bufferView = bv,
                    componentType = 5126,
                    count,
                    type = "VEC3",
                    min = new[] { minX, minY, minZ },
                    max = new[] { maxX, maxY, maxZ },
                });
            }
            else
            {
                _accessors.Add(new { bufferView = bv, componentType = 5126, count, type = "VEC3" });
            }
            return idx;
        }

        public int AddVec4Accessor(float[] data)
        {
            int bv = AppendBufferView(MemoryMarshal.AsBytes(data.AsSpan()), 34962);
            int idx = _accessors.Count;
            _accessors.Add(new { bufferView = bv, componentType = 5126, count = data.Length / 4, type = "VEC4" });
            return idx;
        }

        public int AddVec2Accessor(float[] data)
        {
            int bv = AppendBufferView(MemoryMarshal.AsBytes(data.AsSpan()), 34962);
            int idx = _accessors.Count;
            _accessors.Add(new { bufferView = bv, componentType = 5126, count = data.Length / 2, type = "VEC2" });
            return idx;
        }

        public int AddColorRgba8Accessor(byte[] data)
        {
            int bv = AppendBufferView(data, 34962);
            int idx = _accessors.Count;
            _accessors.Add(new { bufferView = bv, componentType = 5121, normalized = true, count = data.Length / 4, type = "VEC4" });
            return idx;
        }

        public int AddIndicesAccessor(uint[] indices, uint vertexCount)
        {
            int idx = _accessors.Count;
            if (vertexCount <= 65535)
            {
                var u16 = new ushort[indices.Length];
                for (int i = 0; i < indices.Length; i++) u16[i] = (ushort)indices[i];
                int bv = AppendBufferView(MemoryMarshal.AsBytes(u16.AsSpan()), 34963);
                _accessors.Add(new { bufferView = bv, componentType = 5123, count = indices.Length, type = "SCALAR" });
            }
            else
            {
                int bv = AppendBufferView(MemoryMarshal.AsBytes(indices.AsSpan()), 34963);
                _accessors.Add(new { bufferView = bv, componentType = 5125, count = indices.Length, type = "SCALAR" });
            }
            return idx;
        }

        public int AddPngTexture(string name, byte[] pngBytes)
        {
            _hasSampler = true;
            int bv = AppendBufferView(pngBytes, null);
            int imgIdx = _images.Count;
            _images.Add(new { name, bufferView = bv, mimeType = "image/png" });
            int texIdx = _textures.Count;
            _textures.Add(new { sampler = 0, source = imgIdx });
            return texIdx;
        }

        public int AddMaterial(
            string name,
            float[] baseColorFactor,
            float roughnessFactor,
            float metallicFactor,
            string alphaMode,
            float? alphaCutoff,
            bool doubleSided,
            int? baseColorTextureIdx,
            Dictionary<string, object>? extras)
        {
            var pbr = new Dictionary<string, object>
            {
                ["baseColorFactor"] = baseColorFactor,
                ["roughnessFactor"] = roughnessFactor,
                ["metallicFactor"] = metallicFactor,
            };
            if (baseColorTextureIdx.HasValue)
                pbr["baseColorTexture"] = new { index = baseColorTextureIdx.Value };

            var mat = new Dictionary<string, object>
            {
                ["name"] = name,
                ["pbrMetallicRoughness"] = pbr,
                ["doubleSided"] = doubleSided,
            };
            if (alphaMode != "OPAQUE") mat["alphaMode"] = alphaMode;
            if (alphaMode == "MASK" && alphaCutoff.HasValue) mat["alphaCutoff"] = alphaCutoff.Value;
            if (extras != null && extras.Count > 0) mat["extras"] = extras;

            int idx = _materials.Count;
            _materials.Add(mat);
            return idx;
        }

        public int AddMeshWithPrimitives(string name, List<object> primitives)
        {
            int idx = _meshes.Count;
            _meshes.Add(new { name, primitives });
            return idx;
        }

        public int AddMeshFromSimpleBuffers(string name, SimpleMeshBuffers buf, int materialIdx)
        {
            if (buf.Positions.Length < 9 || buf.Indices.Length < 3) return -1;
            int posAcc = AddVec3Accessor(buf.Positions, withMinMax: true);
            int nrmAcc = AddVec3Accessor(buf.Normals, withMinMax: false);
            int uvAcc = AddVec2Accessor(buf.Uvs);
            int idxAcc = AddIndicesAccessor(buf.Indices, (uint)(buf.Positions.Length / 3));
            var prim = new
            {
                attributes = new Dictionary<string, int>
                {
                    ["POSITION"] = posAcc,
                    ["NORMAL"] = nrmAcc,
                    ["TEXCOORD_0"] = uvAcc,
                },
                indices = idxAcc,
                material = materialIdx,
            };
            return AddMeshWithPrimitives(name, [prim]);
        }

        public int AddPosOnlyMesh(string name, float[] positions, uint[] indices, int materialIdx)
        {
            if (positions.Length < 9 || indices.Length < 3) return -1;
            int posAcc = AddVec3Accessor(positions, withMinMax: true);
            int idxAcc = AddIndicesAccessor(indices, (uint)(positions.Length / 3));
            var prim = new
            {
                attributes = new Dictionary<string, int> { ["POSITION"] = posAcc },
                indices = idxAcc,
                material = materialIdx,
            };
            return AddMeshWithPrimitives(name, [prim]);
        }

        public int AddNode(string? name, int meshIdx, float[]? colMajorMatrix)
        {
            var node = new Dictionary<string, object> { ["mesh"] = meshIdx };
            if (!string.IsNullOrEmpty(name)) node["name"] = name;
            if (colMajorMatrix != null) node["matrix"] = colMajorMatrix;
            int idx = _nodes.Count;
            _nodes.Add(node);
            return idx;
        }

        public void WriteGlb(string outPath, List<int> rootNodes)
        {
            AlignBin4();
            byte[] binBytes = _bin.ToArray();

            var root = new Dictionary<string, object>
            {
                ["asset"] = new { version = "2.0", generator = "IsleMapExtractor OpenFormatExporter" },
                ["scene"] = 0,
                ["scenes"] = new[] { new { nodes = rootNodes } },
                ["nodes"] = _nodes,
                ["meshes"] = _meshes,
                ["materials"] = _materials,
                ["accessors"] = _accessors,
                ["bufferViews"] = _bufferViews,
                ["buffers"] = new[] { new { byteLength = binBytes.Length } },
            };
            if (_images.Count > 0) root["images"] = _images;
            if (_textures.Count > 0) root["textures"] = _textures;
            if (_hasSampler)
            {
                root["samplers"] = new[]
                {
                    new { magFilter = 9729, minFilter = 9987, wrapS = 10497, wrapT = 10497 }
                };
            }

            byte[] jsonRaw = JsonSerializer.SerializeToUtf8Bytes(root, CompactJson);
            int jsonPad = (4 - (jsonRaw.Length & 3)) & 3;
            int jsonChunkLen = jsonRaw.Length + jsonPad;
            int totalLen = 12 + 8 + jsonChunkLen + 8 + binBytes.Length;

            using var fs = new FileStream(outPath, FileMode.Create, FileAccess.Write, FileShare.None, 262144);
            using var bw = new BinaryWriter(fs);
            bw.Write(0x46546C67u); // "glTF"
            bw.Write(2u);
            bw.Write((uint)totalLen);

            bw.Write((uint)jsonChunkLen);
            bw.Write(0x4E4F534Au); // "JSON"
            bw.Write(jsonRaw);
            for (int i = 0; i < jsonPad; i++) bw.Write((byte)0x20);

            bw.Write((uint)binBytes.Length);
            bw.Write(0x004E4942u); // "BIN\0"
            bw.Write(binBytes);
        }
    }

    // =========================================================================
    // Pure C# Lossless PNG Encoder (8-bit Gray, 16-bit Gray BE, 8-bit RGB, 8-bit RGBA)
    // =========================================================================

    private static class PngWriter
    {
        private static readonly byte[] Signature = [137, 80, 78, 71, 13, 10, 26, 10];
        private static readonly uint[] CrcTable = BuildCrcTable();

        private static uint[] BuildCrcTable()
        {
            var t = new uint[256];
            for (uint n = 0; n < 256; n++)
            {
                uint c = n;
                for (int k = 0; k < 8; k++)
                    c = (c & 1) != 0 ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                t[n] = c;
            }
            return t;
        }

        private static uint Crc32(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
        {
            uint c = 0xFFFFFFFFu;
            foreach (byte x in a) c = CrcTable[(c ^ x) & 0xFF] ^ (c >> 8);
            foreach (byte x in b) c = CrcTable[(c ^ x) & 0xFF] ^ (c >> 8);
            return c ^ 0xFFFFFFFFu;
        }

        public static void WriteGray8(string path, int width, int height, byte[] gray)
        {
            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 262144);
            WriteStream(fs, width, height, 8, 0, 1, gray, writeSrgb: false);
        }

        public static void WriteGray16(string path, int width, int height, ushort[] gray16)
        {
            // PNG 16-bit samples are big-endian
            var be = new byte[(long)width * height * 2];
            for (long i = 0; i < gray16.Length; i++)
            {
                ushort v = gray16[i];
                be[i * 2 + 0] = (byte)(v >> 8);
                be[i * 2 + 1] = (byte)(v & 0xFF);
            }
            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 262144);
            WriteStream(fs, width, height, 16, 0, 2, be, writeSrgb: false);
        }

        public static void WriteRgb8(string path, int width, int height, byte[] rgb)
        {
            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 262144);
            WriteStream(fs, width, height, 8, 2, 3, rgb, writeSrgb: false);
        }

        public static void WriteRgba8(string path, int width, int height, byte[] rgba, bool isSrgb)
        {
            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 262144);
            WriteStream(fs, width, height, 8, 6, 4, rgba, writeSrgb: isSrgb);
        }

        public static byte[] EncodeRgba8(byte[] rgba, int width, int height, bool isSrgb)
        {
            using var ms = new MemoryStream();
            WriteStream(ms, width, height, 8, 6, 4, rgba, writeSrgb: isSrgb);
            return ms.ToArray();
        }

        private static void WriteStream(
            Stream dst,
            int width,
            int height,
            byte bitDepth,
            byte colorType,
            int bpp,
            byte[] rawPixels,
            bool writeSrgb)
        {
            dst.Write(Signature);

            Span<byte> ihdr = stackalloc byte[13];
            BinaryPrimitives.WriteUInt32BigEndian(ihdr[0..4], (uint)width);
            BinaryPrimitives.WriteUInt32BigEndian(ihdr[4..8], (uint)height);
            ihdr[8] = bitDepth;
            ihdr[9] = colorType;
            ihdr[10] = 0;
            ihdr[11] = 0;
            ihdr[12] = 0;
            WriteChunk(dst, "IHDR"u8, ihdr);

            if (writeSrgb)
            {
                Span<byte> srgb = stackalloc byte[1];
                srgb[0] = 0; // Perceptual intent
                WriteChunk(dst, "sRGB"u8, srgb);
            }

            // Compress scanlines with PNG Sub filter (filter type 1) into IDAT
            using var idatMs = new MemoryStream();
            using (var zlib = new ZLibStream(idatMs, CompressionLevel.Fastest, leaveOpen: true))
            {
                int rowBytes = width * bpp;
                var line = new byte[1 + rowBytes];
                line[0] = 1; // Sub filter
                for (int y = 0; y < height; y++)
                {
                    long srcOff = (long)y * rowBytes;
                    for (int x = 0; x < bpp; x++)
                        line[1 + x] = rawPixels[srcOff + x];
                    for (int x = bpp; x < rowBytes; x++)
                        line[1 + x] = unchecked((byte)(rawPixels[srcOff + x] - rawPixels[srcOff + x - bpp]));
                    zlib.Write(line, 0, line.Length);
                }
            }

            WriteChunk(dst, "IDAT"u8, idatMs.GetBuffer().AsSpan(0, (int)idatMs.Length));
            WriteChunk(dst, "IEND"u8, ReadOnlySpan<byte>.Empty);
        }

        private static void WriteChunk(Stream dst, ReadOnlySpan<byte> type, ReadOnlySpan<byte> data)
        {
            Span<byte> lenBe = stackalloc byte[4];
            BinaryPrimitives.WriteUInt32BigEndian(lenBe, (uint)data.Length);
            dst.Write(lenBe);
            dst.Write(type);
            if (!data.IsEmpty) dst.Write(data);
            Span<byte> crcBe = stackalloc byte[4];
            BinaryPrimitives.WriteUInt32BigEndian(crcBe, Crc32(type, data));
            dst.Write(crcBe);
        }
    }
}
