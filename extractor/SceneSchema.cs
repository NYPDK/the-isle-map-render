using System.Runtime.InteropServices;
using System.Text.Json.Serialization;
using CUE4Parse.UE4.Objects.Core.Math;

namespace IsleMapExtractor;

public static class SceneConstants
{
    public const uint MeshMagic = 0x48534D49; // "IMSH"
    public const uint TexMagic = 0x58455449;  // "ITEX"
    public const uint FormatVersion = 1;
    public const uint InvalidId = uint.MaxValue;
    public const uint SplineMeshBit = 0x8000_0000u;

    public const ushort FlagCastShadow = 1 << 0;
    public const ushort FlagIsWater = 1 << 1;
    public const ushort FlagIsFoliage = 1 << 2;
    public const ushort FlagNegativeDet = 1 << 3;
    public const ushort FlagIsGrass = 1 << 4;
}

public enum WaterKind : byte
{
    None = 0,
    Ocean = 1,
    Lake = 2,
    Swamp = 3,
    River = 4,
    Mud = 5,
    BeachFoam = 6,
    Waterfall = 7,
}

public enum BlendModeKind : byte
{
    Opaque = 0,
    Masked = 1,
    Translucent = 2,
    Additive = 3,
}

public enum OrmLayoutKind : byte
{
    None = 0,
    ORM = 1, // R=AO, G=Rough, B=Metal
    RMA = 2, // R=Rough, G=Metal, B=AO
    ROM = 3, // R=Rough, G=AO, B=Metal
    RSM = 4, // R=Rough, G=Spec, B=Metal
    MRA = 5, // R=Metal, G=Rough, B=AO
    MRO = 6, // R=Metal, G=Rough, B=AO
    SRM = 7, // R=Spec, G=Rough, B=Metal
    HRM = 8, // R=Height, G=Rough, B=Metal
    MRH = 9, // R=Metal, G=Rough, B=Height (AO=1) — The Isle M_Buildings_Master / M_Props_Master
    SHR = 10, // R=Spec, G=Height, B=Rough (AO=1, Metal=0) — The Isle M_MasterRock / T_*_SHR
    MRS = 11, // R=Metal, G=Rough, B=Spec (AO=1)
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public struct MeshVertexBin
{
    public float PosX, PosY, PosZ;
    public float NormX, NormY, NormZ;
    public float TanX, TanY, TanZ, TanW;
    public float U, V;
    public byte ColR, ColG, ColB, ColA;
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public struct MeshSectionBin
{
    public uint MaterialSlot;
    public uint FirstIndex;
    public uint IndexCount;
    public uint Flags; // bit 0 = cast_shadow
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public struct InstanceRecordBin
{
    public uint MeshId;          // bit 31 set => spline mesh s_<id>, else static mesh m_<id>
    public uint OverrideOffset;  // offset into material_overrides.u32, or u32::MAX if none
    public ushort OverrideCount;
    public ushort Flags;
    public float R00, R01, R02, R03; // world_x = R00*x + R01*y + R02*z + R03
    public float R10, R11, R12, R13; // world_y = R10*x + R11*y + R12*z + R13
    public float R20, R21, R22, R23; // world_z = R20*x + R21*y + R22*z + R23
}

/// <summary>
/// High-precision 3x4 affine matrix (column-vector convention: p' = M * p).
/// Matches Unreal Engine FTransform::ToMatrixWithScale() exactly (which uses row-vector p * M_ue).
/// </summary>
public readonly struct Affine3D
{
    public readonly double M00, M01, M02, M03;
    public readonly double M10, M11, M12, M13;
    public readonly double M20, M21, M22, M23;

    public static readonly Affine3D Identity = new(
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0);

    public Affine3D(
        double m00, double m01, double m02, double m03,
        double m10, double m11, double m12, double m13,
        double m20, double m21, double m22, double m23)
    {
        M00 = m00; M01 = m01; M02 = m02; M03 = m03;
        M10 = m10; M11 = m11; M12 = m12; M13 = m13;
        M20 = m20; M21 = m21; M22 = m22; M23 = m23;
    }

    public static Affine3D FromFTransform(FTransform t)
    {
        // Use exact same formula as FTransform::ToMatrixWithScale() in UE/CUE4Parse,
        // transposed from row-vector (p * M_ue) to column-vector (M * p).
        double qx = t.Rotation.X, qy = t.Rotation.Y, qz = t.Rotation.Z, qw = t.Rotation.W;
        double lenSq = qx * qx + qy * qy + qz * qz + qw * qw;
        if (lenSq > 1e-12)
        {
            double inv = 1.0 / Math.Sqrt(lenSq);
            qx *= inv; qy *= inv; qz *= inv; qw *= inv;
        }
        else
        {
            qx = qy = qz = 0; qw = 1;
        }

        double sx = t.Scale3D.X, sy = t.Scale3D.Y, sz = t.Scale3D.Z;
        double x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
        double xx2 = qx * x2, yy2 = qy * y2, zz2 = qz * z2;
        double yz2 = qy * z2, wx2 = qw * x2;
        double xy2 = qx * y2, wz2 = qw * z2;
        double xz2 = qx * z2, wy2 = qw * y2;

        // UE FMatrix rows (basis vectors for X, Y, Z):
        // X-axis = (m00_ue, m01_ue, m02_ue) = ((1-(yy2+zz2))*sx, (xy2+wz2)*sx, (xz2-wy2)*sx)
        // Y-axis = (m10_ue, m11_ue, m12_ue) = ((xy2-wz2)*sy, (1-(xx2+zz2))*sy, (yz2+wx2)*sy)
        // Z-axis = (m20_ue, m21_ue, m22_ue) = ((xz2+wy2)*sz, (yz2-wx2)*sz, (1-(xx2+yy2))*sz)
        // In column-vector form, columns are X-axis, Y-axis, Z-axis, Translation!
        return new Affine3D(
            (1.0 - (yy2 + zz2)) * sx, (xy2 - wz2) * sy, (xz2 + wy2) * sz, t.Translation.X,
            (xy2 + wz2) * sx, (1.0 - (xx2 + zz2)) * sy, (yz2 - wx2) * sz, t.Translation.Y,
            (xz2 - wy2) * sx, (yz2 + wx2) * sy, (1.0 - (xx2 + yy2)) * sz, t.Translation.Z);
    }

    /// <summary>Returns parent * child (applies child first, then parent).</summary>
    public static Affine3D Multiply(in Affine3D parent, in Affine3D child)
    {
        return new Affine3D(
            parent.M00 * child.M00 + parent.M01 * child.M10 + parent.M02 * child.M20,
            parent.M00 * child.M01 + parent.M01 * child.M11 + parent.M02 * child.M21,
            parent.M00 * child.M02 + parent.M01 * child.M12 + parent.M02 * child.M22,
            parent.M00 * child.M03 + parent.M01 * child.M13 + parent.M02 * child.M23 + parent.M03,

            parent.M10 * child.M00 + parent.M11 * child.M10 + parent.M12 * child.M20,
            parent.M10 * child.M01 + parent.M11 * child.M11 + parent.M12 * child.M21,
            parent.M10 * child.M02 + parent.M11 * child.M12 + parent.M12 * child.M22,
            parent.M10 * child.M03 + parent.M11 * child.M13 + parent.M12 * child.M23 + parent.M13,

            parent.M20 * child.M00 + parent.M21 * child.M10 + parent.M22 * child.M20,
            parent.M20 * child.M01 + parent.M21 * child.M11 + parent.M22 * child.M21,
            parent.M20 * child.M02 + parent.M21 * child.M12 + parent.M22 * child.M22,
            parent.M20 * child.M03 + parent.M21 * child.M13 + parent.M22 * child.M23 + parent.M23);
    }

    public double Determinant3x3()
    {
        return M00 * (M11 * M22 - M12 * M21)
             - M01 * (M10 * M22 - M12 * M20)
             + M02 * (M10 * M21 - M11 * M20);
    }

    public bool IsFiniteAndNonDegenerate()
    {
        if (!double.IsFinite(M00) || !double.IsFinite(M01) || !double.IsFinite(M02) || !double.IsFinite(M03) ||
            !double.IsFinite(M10) || !double.IsFinite(M11) || !double.IsFinite(M12) || !double.IsFinite(M13) ||
            !double.IsFinite(M20) || !double.IsFinite(M21) || !double.IsFinite(M22) || !double.IsFinite(M23))
            return false;

        double det = Determinant3x3();
        return double.IsFinite(det) && Math.Abs(det) > 1e-12;
    }

    public (double X, double Y, double Z) TransformPoint(double x, double y, double z)
    {
        return (
            M00 * x + M01 * y + M02 * z + M03,
            M10 * x + M11 * y + M12 * z + M13,
            M20 * x + M21 * y + M22 * z + M23);
    }
}

public sealed class MaterialEntryJson
{
    public uint Id { get; set; }
    public string Path { get; set; } = "";
    public float[] BaseColor { get; set; } = [1f, 1f, 1f, 1f];
    public float Roughness { get; set; } = 0.85f;
    public float Metallic { get; set; } = 0f;
    public float AlphaCutoff { get; set; } = 0.333f;
    public byte BlendMode { get; set; }
    public bool DoubleSided { get; set; }
    public bool IsFoliage { get; set; }
    public byte WaterKind { get; set; }
    public byte OrmLayout { get; set; }
    public float UvScale { get; set; } = 1f;
    public uint BaseColorTex { get; set; } = SceneConstants.InvalidId;
    public uint NormalTex { get; set; } = SceneConstants.InvalidId;
    public uint OrmTex { get; set; } = SceneConstants.InvalidId;
    public uint OpacityTex { get; set; } = SceneConstants.InvalidId;
    public uint EmissiveTex { get; set; } = SceneConstants.InvalidId;
    public bool BaseColorHasAlpha { get; set; }
    public bool UseOpacity { get; set; }
    public bool IsGlass { get; set; }
    public bool HasMossTop { get; set; }
    public bool SkipRender { get; set; }
    public float SubsurfaceAmount { get; set; }
    public float[] MossColor { get; set; } = [0.22f, 0.30f, 0.14f];
    // Phase 1-3 true UE5 color & multi-layer extensions
    public float Desaturation { get; set; } = 0f;
    public bool IsRock { get; set; }
    public bool UnscaledNormal { get; set; }
    public float WorldAlignedCm { get; set; } = 0f;
    public float UvScaleY { get; set; } = 0f;
    public byte MultiLayerKind { get; set; } = 0; // 0=None, 1=M_RockShader, 2=M_MasterModularBuilding_V2, 3=M_Buildings_Master, 4=M_MasterRock(RegMask/MossTex)
    public uint LayerBTex { get; set; } = SceneConstants.InvalidId;
    public uint LayerCTex { get; set; } = SceneConstants.InvalidId;
    public uint MaskTex { get; set; } = SceneConstants.InvalidId;
    public float[] VariationColor { get; set; } = [0.5f, 0.5f, 0.5f, 0f]; // rgb=tint, a=scale_cm (>0 active; -1 = per-object hash)
    public float[] LayerBColor { get; set; } = [1f, 1f, 1f, 1f]; // rgb=tint, a=tiling
    public float[] LayerCColor { get; set; } = [1f, 1f, 1f, 1f]; // rgb=tint, a=tiling
}

public sealed class LandscapeLayerJson
{
    public int Index { get; set; }
    public string Name { get; set; } = "";
    public uint AlbedoTex { get; set; } = SceneConstants.InvalidId;
    public uint NormalTex { get; set; } = SceneConstants.InvalidId;
    public float[] TintColor { get; set; } = [1f, 1f, 1f];
    public float Brightness { get; set; } = 1f;
    public float Desaturation { get; set; } = 0f;
    public float Roughness { get; set; } = 0.85f;
    public float TilingCm { get; set; } = 400f; // world centimeters per texture tile repeat
}

public sealed class LandscapeManifestJson
{
    public int GridWidth { get; set; }  // 8129
    public int GridHeight { get; set; } // 8129
    public float OriginX { get; set; }
    public float OriginY { get; set; }
    public float OriginZ { get; set; }
    public float ScaleX { get; set; }
    public float ScaleY { get; set; }
    public float ScaleZ { get; set; }
    public float OceanHeight { get; set; } = 20210f;
    public float OceanWetnessBlend { get; set; } = 250f;
    public uint MacroVariationTex { get; set; } = SceneConstants.InvalidId;
    public uint DetailAlbedoTex { get; set; } = SceneConstants.InvalidId;
    public uint DetailNormalTex { get; set; } = SceneConstants.InvalidId;
    public uint CliffAlbedoTex { get; set; } = SceneConstants.InvalidId;
    public uint CliffNormalTex { get; set; } = SceneConstants.InvalidId;
    public float[] CliffTint { get; set; } = [0.67f, 0.67f, 0.74f];
    public float CliffTilingCm { get; set; } = 600f;
    public float CliffRoughness { get; set; } = 0.75f;
    public List<LandscapeLayerJson> Layers { get; set; } = [];
}

public sealed class SceneManifestJson
{
    public uint FormatVersion { get; set; } = SceneConstants.FormatVersion;
    public string MapPath { get; set; } = "";
    public string ExtractedAtUtc { get; set; } = "";
    public float[] WorldMin { get; set; } = [0, 0, 0];
    public float[] WorldMax { get; set; } = [0, 0, 0];
    public float[] LandMin { get; set; } = [0, 0, 0];
    public float[] LandMax { get; set; } = [0, 0, 0];
    public uint StaticMeshCount { get; set; }
    public uint SplineMeshCount { get; set; }
    public uint MaterialCount { get; set; }
    public uint TextureCount { get; set; }
    public ulong InstanceCount { get; set; }
    public ulong MaterialOverrideCount { get; set; }
    public LandscapeManifestJson Landscape { get; set; } = new();
    public Dictionary<string, ulong> Stats { get; set; } = new();
}
