# Build and bundle The Isle Map Studio (native Rust UI + NavMesh + Cycles scripts + optional Extractor)
# into a single portable Windows directory (default: dist\windows\).

[CmdletBinding()]
param(
    [string]$OutDir = "",
    [switch]$SkipExtractor,
    [switch]$SelfContained,
    [ValidateSet("x64", "arm64")]
    [string]$Arch = "x64"
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "dist\windows"
} elseif (-not [System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = Join-Path $RepoRoot $OutDir
}

function Find-CargoExecutable {
    $cmd = Get-Command cargo -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if ($env:USERPROFILE) {
        $userCargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
        if (Test-Path $userCargo) { return $userCargo }
    }
    return $null
}

function Find-DotnetExecutable {
    $cmd = Get-Command dotnet -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @()
    if ($env:ProgramFiles) {
        $candidates += (Join-Path $env:ProgramFiles "dotnet\dotnet.exe")
    }
    if ($env:USERPROFILE) {
        $candidates += (Join-Path $env:USERPROFILE ".dotnet\dotnet.exe")
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { return $c }
    }
    return $null
}

function Find-BlenderExecutable {
    $cmd = Get-Command blender -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $roots = @()
    if ($env:ProgramFiles) {
        $roots += (Join-Path $env:ProgramFiles "Blender Foundation")
    }
    if ($env:LOCALAPPDATA) {
        $roots += (Join-Path $env:LOCALAPPDATA "Programs\Blender Foundation")
    }

    $found = @()
    foreach ($root in $roots) {
        if (Test-Path $root) {
            $found += Get-ChildItem -Path $root -Directory -Filter "Blender*" -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending |
                ForEach-Object { Join-Path $_.FullName "blender.exe" } |
                Where-Object { Test-Path $_ }
        }
    }
    if ($found.Count -gt 0) { return $found[0] }
    return $null
}

function Get-CargoTargetDir {
    param(
        [string]$CargoExe,
        [string]$ManifestPath
    )
    try {
        $json = & $CargoExe metadata --no-deps --format-version 1 --manifest-path $ManifestPath 2>$null
        if ($LASTEXITCODE -eq 0 -and $json) {
            $meta = ($json -join "`n") | ConvertFrom-Json
            if ($meta.target_directory) {
                return $meta.target_directory
            }
        }
    } catch {
        # Fallback below
    }
    $workspaceTarget = Join-Path $RepoRoot "target"
    if ((Test-Path (Join-Path $RepoRoot "Cargo.toml")) -and (Test-Path $workspaceTarget)) {
        return $workspaceTarget
    }
    return Join-Path (Split-Path -Parent $ManifestPath) "target"
}

Write-Host "============================================================"
Write-Host "  The Isle Map Studio - Windows Build & Bundle"
Write-Host "============================================================"
Write-Host "Repo root : $RepoRoot"
Write-Host "Bundle out: $OutDir"

# 1. Check required and optional toolchains
$CargoExe = Find-CargoExecutable
if (-not $CargoExe) {
    throw "Rust toolchain (cargo.exe) not found on PATH. Install from https://rustup.rs and re-run this script."
}
$CargoDir = Split-Path -Parent $CargoExe
if ($env:PATH -notlike "*$CargoDir*") {
    $env:PATH = "$CargoDir;$env:PATH"
}
$CargoVer = (& $CargoExe --version)
Write-Host "Cargo     : $CargoVer"

$BlenderExe = Find-BlenderExecutable
if ($BlenderExe) {
    $BlenderVer = (& $BlenderExe --version 2>$null | Select-Object -First 1)
    Write-Host "Blender   : $BlenderVer ($BlenderExe)"
} else {
    Write-Host "Blender   : NOT FOUND (required at runtime for Cycles rendering; install Blender 5.x)"
}

$DotnetExe = Find-DotnetExecutable
if ($DotnetExe) {
    $DotnetVer = (& $DotnetExe --version 2>$null)
    Write-Host ".NET SDK  : $DotnetVer ($DotnetExe)"
} else {
    Write-Host ".NET SDK  : NOT FOUND (optional; only required to build IsleMapExtractor)"
}

# 2. Build Rust crates (navmesh + unified Studio viewer)
$NavMeshManifest = Join-Path $RepoRoot "navmesh\Cargo.toml"
$ViewerManifest = Join-Path $RepoRoot "viewer\Cargo.toml"

Write-Host ""
Write-Host "[1/4] Building navmesh (release)..."
& $CargoExe build --release --manifest-path $NavMeshManifest
if ($LASTEXITCODE -ne 0) {
    throw "navmesh cargo build failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "[2/4] Building unified Studio app (viewer, release)..."
& $CargoExe build --release --manifest-path $ViewerManifest
if ($LASTEXITCODE -ne 0) {
    throw "viewer cargo build failed with exit code $LASTEXITCODE"
}

# 3. Prepare clean bundle directory
Write-Host ""
Write-Host "[3/4] Assembling portable bundle in $OutDir..."
if (Test-Path $OutDir) {
    Remove-Item -Path $OutDir -Recurse -Force
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$NavMeshTargetDir = Get-CargoTargetDir -CargoExe $CargoExe -ManifestPath $NavMeshManifest
$ViewerTargetDir = Get-CargoTargetDir -CargoExe $CargoExe -ManifestPath $ViewerManifest

# Copy Studio / viewer executables (supports isle-map-studio.exe, isle-map-viewer.exe, or both)
$CopiedViewer = $false
$ViewerSearchDirs = @(
    (Join-Path $ViewerTargetDir "release"),
    (Join-Path $RepoRoot "target\release"),
    (Join-Path $RepoRoot "viewer\target\release")
)
foreach ($binName in @("isle-map-studio.exe", "isle-map-viewer.exe")) {
    foreach ($searchDir in $ViewerSearchDirs) {
        $candidate = Join-Path $searchDir $binName
        if (Test-Path $candidate) {
            Copy-Item -Path $candidate -Destination (Join-Path $OutDir $binName) -Force
            Write-Host "  + $binName"
            $CopiedViewer = $true
            break
        }
    }
}
if (-not $CopiedViewer) {
    throw "Could not locate built viewer executable (isle-map-studio.exe or isle-map-viewer.exe)."
}

# Copy standalone isle-navmesh.exe CLI
$CopiedNavMesh = $false
$NavMeshSearchDirs = @(
    (Join-Path $NavMeshTargetDir "release"),
    (Join-Path $RepoRoot "target\release"),
    (Join-Path $RepoRoot "navmesh\target\release")
)
foreach ($searchDir in $NavMeshSearchDirs) {
    $candidate = Join-Path $searchDir "isle-navmesh.exe"
    if (Test-Path $candidate) {
        Copy-Item -Path $candidate -Destination (Join-Path $OutDir "isle-navmesh.exe") -Force
        Write-Host "  + isle-navmesh.exe"
        $CopiedNavMesh = $true
        break
    }
}
if (-not $CopiedNavMesh) {
    throw "Could not locate built navmesh executable (isle-navmesh.exe)."
}

# Copy Blender Cycles orthographic renderer scripts (excluding caches and large generated .blend outputs)
$BlenderRendererSrc = Join-Path $RepoRoot "blender_renderer"
if (Test-Path $BlenderRendererSrc) {
    $BlenderRendererSrc = (Resolve-Path $BlenderRendererSrc).Path
    $BlenderRendererDst = Join-Path $OutDir "blender_renderer"
    New-Item -ItemType Directory -Path $BlenderRendererDst -Force | Out-Null

    $ExcludedExts = @(".pyc", ".pyo", ".blend1", ".blend2", ".blend@")
    Get-ChildItem -Path $BlenderRendererSrc -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($BlenderRendererSrc.Length).TrimStart('\').TrimStart('/')
        $ext = $_.Extension.ToLowerInvariant()
        $inPyCache = $rel -match '(^|[\\/])__pycache__([\\/]|$)'
        $inTemplates = $rel -match '(^|[\\/])templates[\\/]'
        if (-not $inPyCache -and ($ExcludedExts -notcontains $ext) -and ($ext -ne ".blend" -or $inTemplates)) {
            $dstPath = Join-Path $BlenderRendererDst $rel
            $dstParent = Split-Path -Parent $dstPath
            if (-not (Test-Path $dstParent)) {
                New-Item -ItemType Directory -Path $dstParent -Force | Out-Null
            }
            Copy-Item -Path $_.FullName -Destination $dstPath -Force
        }
    }
    Write-Host "  + blender_renderer\ scripts"
} else {
    Write-Warning "blender_renderer\ directory not found; skipping Cycles scripts."
}

# Copy config template and docs
$ExampleCfg = Join-Path $RepoRoot "MapAES\keys_and_mappings.example.json"
if (Test-Path $ExampleCfg) {
    $MapAesDst = Join-Path $OutDir "MapAES"
    New-Item -ItemType Directory -Path $MapAesDst -Force | Out-Null
    Copy-Item -Path $ExampleCfg -Destination (Join-Path $MapAesDst "keys_and_mappings.example.json") -Force
    Write-Host "  + MapAES\keys_and_mappings.example.json"
}
foreach ($docFile in @("LICENSE", "README.md")) {
    $srcDoc = Join-Path $RepoRoot $docFile
    if (Test-Path $srcDoc) {
        Copy-Item -Path $srcDoc -Destination (Join-Path $OutDir $docFile) -Force
    }
}

# 4. Optional: build and bundle .NET IsleMapExtractor
Write-Host ""
Write-Host "[4/4] Building optional .NET extractor..."
$ExtractorCsproj = Join-Path $RepoRoot "extractor\IsleMapExtractor.csproj"
$Cue4ParseCsproj = Join-Path $RepoRoot "vendor\CUE4Parse\CUE4Parse\CUE4Parse.csproj"
$ExtractorBundled = $false

if ($SkipExtractor) {
    Write-Host "  - Skipped (-SkipExtractor)"
} elseif (-not $DotnetExe) {
    Write-Host "  - Skipped (.NET 10 SDK not found)"
} elseif (-not (Test-Path $Cue4ParseCsproj)) {
    Write-Host "  - Skipped (vendor\CUE4Parse not cloned; run: git clone https://github.com/FabianFG/CUE4Parse.git vendor\CUE4Parse)"
} else {
    $Rid = "win-$Arch"
    $SelfContainedArg = if ($SelfContained) { "--self-contained" } else { "--no-self-contained" }
    $ExtractorOut = Join-Path $OutDir "extractor"
    Write-Host "  Publishing IsleMapExtractor ($Rid, $SelfContainedArg)..."

    $prevSkipNative = $env:CUE4PARSE_SKIP_NATIVE
    try {
        $env:CUE4PARSE_SKIP_NATIVE = "true"
        & $DotnetExe publish $ExtractorCsproj -c Release -r $Rid $SelfContainedArg -o $ExtractorOut -v:minimal
        if ($LASTEXITCODE -ne 0) {
            throw "dotnet publish failed with exit code $LASTEXITCODE"
        }
    } finally {
        $env:CUE4PARSE_SKIP_NATIVE = $prevSkipNative
    }
    $ExtractorBundled = $true
    Write-Host "  + extractor\ (IsleMapExtractor.exe)"
}

$PrimaryExe = if (Test-Path (Join-Path $OutDir "isle-map-studio.exe")) {
    "isle-map-studio.exe"
} else {
    "isle-map-viewer.exe"
}

Write-Host ""
Write-Host "============================================================"
Write-Host "  Windows bundle ready: $OutDir"
Write-Host "============================================================"
Write-Host "Launch Studio:"
Write-Host "  & `"$OutDir\$PrimaryExe`""
if ($ExtractorBundled) {
    Write-Host "Run Extractor:"
    Write-Host "  & `"$OutDir\extractor\IsleMapExtractor.exe`" --help"
}
