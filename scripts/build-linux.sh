#!/usr/bin/env bash
# Build and bundle The Isle Map Studio (native Rust UI + NavMesh + Cycles scripts + optional Extractor)
# into a single portable Linux directory (default: dist/linux/).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR="${REPO_ROOT}/dist/linux"
SKIP_EXTRACTOR=0
SELF_CONTAINED=0

usage() {
    cat <<'EOF'
Usage: scripts/build-linux.sh [options]

Builds the native Linux bundle (Studio viewer, NavMesh CLI, Blender Cycles
scripts, and optional .NET Extractor) into a single portable folder.

Options:
  --out <dir>         Output bundle directory (default: dist/linux)
  --skip-extractor    Skip building the C# / .NET IsleMapExtractor
  --self-contained    Publish IsleMapExtractor with a bundled .NET runtime
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "Error: --out requires a non-empty directory argument" >&2
                exit 1
            fi
            OUT_DIR="$2"
            shift 2
            ;;
        --skip-extractor)
            SKIP_EXTRACTOR=1
            shift
            ;;
        --self-contained)
            SELF_CONTAINED=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# Ensure common user tool locations are visible on PATH
for extra_bin in "${HOME}/.cargo/bin" "${HOME}/.dotnet" "${HOME}/.local/bin"; do
    if [[ -d "${extra_bin}" && ":${PATH}:" != *":${extra_bin}:"* ]]; then
        export PATH="${extra_bin}:${PATH}"
    fi
done

detect_arch_rid() {
    case "$(uname -m)" in
        x86_64|amd64) echo "linux-x64" ;;
        aarch64|arm64) echo "linux-arm64" ;;
        *) echo "linux-x64" ;;
    esac
}

find_cargo_target_dir() {
    local manifest="$1"
    local crate_dir
    crate_dir="$(cd "$(dirname "${manifest}")" && pwd)"
    if command -v python3 >/dev/null 2>&1; then
        local td
        td="$(cargo metadata --no-deps --format-version 1 --manifest-path "${manifest}" 2>/dev/null \
            | python3 -c "import json,sys; print(json.load(sys.stdin).get('target_directory',''))" 2>/dev/null || true)"
        if [[ -n "${td}" ]]; then
            echo "${td}"
            return 0
        fi
    fi
    if [[ -f "${REPO_ROOT}/Cargo.toml" && -d "${REPO_ROOT}/target" ]]; then
        echo "${REPO_ROOT}/target"
    else
        echo "${crate_dir}/target"
    fi
}

find_blender() {
    if command -v blender >/dev/null 2>&1; then
        command -v blender
        return 0
    fi
    for candidate in "${HOME}/.local/bin/blender" "/usr/bin/blender" "/usr/local/bin/blender" "/opt/blender/blender"; do
        if [[ -x "${candidate}" ]]; then
            echo "${candidate}"
            return 0
        fi
    done
    return 1
}

find_dotnet() {
    if command -v dotnet >/dev/null 2>&1; then
        command -v dotnet
        return 0
    fi
    for candidate in "${HOME}/.dotnet/dotnet" "/usr/share/dotnet/dotnet" "/usr/bin/dotnet"; do
        if [[ -x "${candidate}" ]]; then
            echo "${candidate}"
            return 0
        fi
    done
    return 1
}

echo "============================================================"
echo "  The Isle Map Studio - Linux Build & Bundle"
echo "============================================================"
echo "Repo root : ${REPO_ROOT}"
echo "Bundle out: ${OUT_DIR}"

# 1. Check required & optional toolchains
if ! command -v cargo >/dev/null 2>&1; then
    echo "Error: Rust toolchain (cargo) not found on PATH." >&2
    echo "Install from https://rustup.rs and re-run this script." >&2
    exit 1
fi
echo "Cargo     : $(cargo --version)"

BLENDER_BIN=""
if BLENDER_BIN="$(find_blender)"; then
    BLENDER_VER="$("${BLENDER_BIN}" --version 2>/dev/null | head -n 1 || echo "unknown")"
    echo "Blender   : ${BLENDER_VER} (${BLENDER_BIN})"
else
    echo "Blender   : NOT FOUND (required at runtime for Cycles rendering; install Blender 5.x)"
fi

DOTNET_BIN=""
if DOTNET_BIN="$(find_dotnet)"; then
    echo ".NET SDK  : $("${DOTNET_BIN}" --version 2>/dev/null || echo "found") (${DOTNET_BIN})"
else
    echo ".NET SDK  : NOT FOUND (optional; only required to build IsleMapExtractor)"
fi

# 2. Build Rust crates (navmesh + unified Studio viewer)
echo ""
echo "[1/4] Building navmesh (release)..."
cargo build --release --manifest-path "${REPO_ROOT}/navmesh/Cargo.toml"

echo ""
echo "[2/4] Building unified Studio app (viewer, release)..."
cargo build --release --manifest-path "${REPO_ROOT}/viewer/Cargo.toml"

# 3. Prepare clean bundle directory
echo ""
echo "[3/4] Assembling portable bundle in ${OUT_DIR}..."
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

NAVMESH_TARGET_DIR="$(find_cargo_target_dir "${REPO_ROOT}/navmesh/Cargo.toml")"
VIEWER_TARGET_DIR="$(find_cargo_target_dir "${REPO_ROOT}/viewer/Cargo.toml")"

# Copy Studio / viewer binaries (supports isle-map-studio, isle-map-viewer, or both)
COPIED_VIEWER=0
for bin_name in isle-map-studio isle-map-viewer; do
    for search_dir in "${VIEWER_TARGET_DIR}/release" "${REPO_ROOT}/target/release" "${REPO_ROOT}/viewer/target/release"; do
        if [[ -x "${search_dir}/${bin_name}" ]]; then
            cp -f "${search_dir}/${bin_name}" "${OUT_DIR}/${bin_name}"
            chmod +x "${OUT_DIR}/${bin_name}"
            echo "  + ${bin_name}"
            COPIED_VIEWER=1
            break
        fi
    done
done
if [[ "${COPIED_VIEWER}" -eq 0 ]]; then
    echo "Error: could not locate built viewer binary (isle-map-studio or isle-map-viewer)." >&2
    exit 1
fi

# Copy standalone isle-navmesh CLI
COPIED_NAVMESH=0
for search_dir in "${NAVMESH_TARGET_DIR}/release" "${REPO_ROOT}/target/release" "${REPO_ROOT}/navmesh/target/release"; do
    if [[ -x "${search_dir}/isle-navmesh" ]]; then
        cp -f "${search_dir}/isle-navmesh" "${OUT_DIR}/isle-navmesh"
        chmod +x "${OUT_DIR}/isle-navmesh"
        echo "  + isle-navmesh"
        COPIED_NAVMESH=1
        break
    fi
done
if [[ "${COPIED_NAVMESH}" -eq 0 ]]; then
    echo "Error: could not locate built navmesh binary (isle-navmesh)." >&2
    exit 1
fi

# Copy Blender Cycles orthographic renderer scripts (excluding caches & large generated .blend outputs)
if [[ -d "${REPO_ROOT}/blender_renderer" ]]; then
    mkdir -p "${OUT_DIR}/blender_renderer"
    (
        cd "${REPO_ROOT}/blender_renderer"
        find . -type f \
            ! -path '*/__pycache__/*' \
            ! -name '*.pyc' \
            ! -name '*.pyo' \
            ! \( -name '*.blend' ! -path './templates/*' \) \
            ! -name '*.blend1' \
            ! -name '*.blend2' \
            ! -name '*.blend@' \
            -print0
    ) | while IFS= read -r -d '' rel_file; do
        rel_clean="${rel_file#./}"
        mkdir -p "${OUT_DIR}/blender_renderer/$(dirname "${rel_clean}")"
        cp -f "${REPO_ROOT}/blender_renderer/${rel_clean}" "${OUT_DIR}/blender_renderer/${rel_clean}"
    done
    echo "  + blender_renderer/ scripts"
else
    echo "  ! Warning: blender_renderer/ directory not found; skipping Cycles scripts"
fi

# Copy config template and docs
if [[ -f "${REPO_ROOT}/MapAES/keys_and_mappings.example.json" ]]; then
    mkdir -p "${OUT_DIR}/MapAES"
    cp -f "${REPO_ROOT}/MapAES/keys_and_mappings.example.json" "${OUT_DIR}/MapAES/keys_and_mappings.example.json"
    echo "  + MapAES/keys_and_mappings.example.json"
fi
for doc_file in LICENSE README.md; do
    if [[ -f "${REPO_ROOT}/${doc_file}" ]]; then
        cp -f "${REPO_ROOT}/${doc_file}" "${OUT_DIR}/${doc_file}"
    fi
done

# 4. Optional: build and bundle .NET IsleMapExtractor
echo ""
echo "[4/4] Building optional .NET extractor..."
EXTRACTOR_BUNDLED=0
if [[ "${SKIP_EXTRACTOR}" -eq 1 ]]; then
    echo "  - Skipped (--skip-extractor)"
elif [[ -z "${DOTNET_BIN}" ]]; then
    echo "  - Skipped (.NET 10 SDK not found)"
elif [[ ! -f "${REPO_ROOT}/vendor/CUE4Parse/CUE4Parse/CUE4Parse.csproj" ]]; then
    echo "  - Skipped (vendor/CUE4Parse not cloned; run: git clone https://github.com/FabianFG/CUE4Parse.git vendor/CUE4Parse)"
else
    RID="$(detect_arch_rid)"
    SC_FLAG="--no-self-contained"
    if [[ "${SELF_CONTAINED}" -eq 1 ]]; then
        SC_FLAG="--self-contained"
    fi
    echo "  Publishing IsleMapExtractor (${RID}, ${SC_FLAG})..."
    CUE4PARSE_SKIP_NATIVE=true "${DOTNET_BIN}" publish \
        "${REPO_ROOT}/extractor/IsleMapExtractor.csproj" \
        -c Release \
        -r "${RID}" \
        "${SC_FLAG}" \
        -o "${OUT_DIR}/extractor" \
        -v:minimal
    EXTRACTOR_BUNDLED=1
    echo "  + extractor/ (IsleMapExtractor)"
fi

# Determine primary studio binary for summary
PRIMARY_BIN="isle-map-viewer"
if [[ -x "${OUT_DIR}/isle-map-studio" ]]; then
    PRIMARY_BIN="isle-map-studio"
fi

echo ""
echo "============================================================"
echo "  Linux bundle ready: ${OUT_DIR}"
echo "============================================================"
echo "Contents:"
ls -la "${OUT_DIR}"
echo ""
echo "Launch Studio:"
echo "  \"${OUT_DIR}/${PRIMARY_BIN}\""
if [[ "${EXTRACTOR_BUNDLED}" -eq 1 && "${SELF_CONTAINED}" -eq 0 ]]; then
    echo "Run Extractor (requires .NET 10 runtime; set DOTNET_ROOT if installed in ~/.dotnet):"
    echo "  DOTNET_ROOT=\"\${DOTNET_ROOT:-\${HOME}/.dotnet}\" \"${OUT_DIR}/extractor/IsleMapExtractor\" --help"
fi
