# Build and bundle The Isle Map Studio (native Rust UI + Vulkan RT Renderer + NavMesh + optional Extractor)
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

$DotnetExe = Find-DotnetExecutable
if ($DotnetExe) {
    $DotnetVer = (& $DotnetExe --version 2>$null)
    Write-Host ".NET SDK  : $DotnetVer ($DotnetExe)"
} else {
    Write-Host ".NET SDK  : NOT FOUND (optional; only required to build IsleMapExtractor)"
}

# 2. Build Rust crates (navmesh + Vulkan RT renderer + unified Studio viewer)
$NavMeshManifest = Join-Path $RepoRoot "navmesh\Cargo.toml"
$RendererManifest = Join-Path $RepoRoot "renderer\Cargo.toml"
$ViewerManifest = Join-Path $RepoRoot "viewer\Cargo.toml"

Write-Host ""
Write-Host "[1/5] Building navmesh (release)..."
& $CargoExe build --release --manifest-path $NavMeshManifest
if ($LASTEXITCODE -ne 0) {
    throw "navmesh cargo build failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "[2/5] Building native Vulkan RT renderer (release)..."
& $CargoExe build --release --manifest-path $RendererManifest
if ($LASTEXITCODE -ne 0) {
    throw "renderer cargo build failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "[3/5] Building unified Studio app (viewer, release)..."
& $CargoExe build --release --manifest-path $ViewerManifest
if ($LASTEXITCODE -ne 0) {
    throw "viewer cargo build failed with exit code $LASTEXITCODE"
}

# 3. Prepare clean bundle directory
Write-Host ""
Write-Host "[4/5] Assembling portable bundle in $OutDir..."
if (Test-Path $OutDir) {
    Remove-Item -Path $OutDir -Recurse -Force
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$NavMeshTargetDir = Get-CargoTargetDir -CargoExe $CargoExe -ManifestPath $NavMeshManifest
$RendererTargetDir = Get-CargoTargetDir -CargoExe $CargoExe -ManifestPath $RendererManifest
$ViewerTargetDir = Get-CargoTargetDir -CargoExe $CargoExe -ManifestPath $ViewerManifest

# Copy Studio / viewer executables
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

# Copy native Vulkan RT renderer executable
$CopiedRenderer = $false
$RendererSearchDirs = @(
    (Join-Path $RendererTargetDir "release"),
    (Join-Path $RepoRoot "target\release"),
    (Join-Path $RepoRoot "renderer\target\release")
)
foreach ($searchDir in $RendererSearchDirs) {
    $candidate = Join-Path $searchDir "isle-map-render.exe"
    if (Test-Path $candidate) {
        Copy-Item -Path $candidate -Destination (Join-Path $OutDir "isle-map-render.exe") -Force
        Write-Host "  + isle-map-render.exe"
        $CopiedRenderer = $true
        break
    }
}
if (-not $CopiedRenderer) {
    throw "Could not locate built renderer executable (isle-map-render.exe)."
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
Write-Host "[5/5] Building optional .NET extractor..."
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
