#!/usr/bin/env bash
# Produce both x64 launchers from one checkout on Linux.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} DOTNET_PROCESSOR_COUNT=${DOTNET_PROCESSOR_COUNT:-2}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
win=x86_64-pc-windows-gnu
cross="$PWD/target/portable"
out="$PWD/dist/portable"
assets="$PWD/scripts/portable"
mkdir -p scratch
work=$(mktemp -d "$PWD/scratch/portable-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
publish="$work"

build_rust() {
    local package binary
    for package in renderer navmesh viewer; do
        local args=(--locked --release --manifest-path "$package/Cargo.toml")
        case "$package" in
            renderer) binary=isle-map-render ;;
            navmesh) binary=isle-navmesh ;;
            viewer) binary=isle-map-studio ;;
        esac
        args+=(--bin "$binary")
        if [[ $# == 0 && -n "${LINUX_LIBC_DIR:-}" ]]; then
            # Link the final executable against the chosen Linux baseline.
            cargo rustc "${args[@]}" -- -L "native=$LINUX_LIBC_DIR"
        else
            cargo build "${args[@]}" "$@"
        fi
    done
}
case "${1:-}" in
    "")
        unset CARGO_TARGET_DIR
        build_rust
        CARGO_TARGET_DIR="$cross" CARGO_PROFILE_RELEASE_LTO=false \
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_PROFILE_RELEASE_OPT_LEVEL=2 \
            CARGO_PROFILE_RELEASE_STRIP=symbols build_rust --target "$win"
        for rid in linux-x64 win-x64; do
            dotnet publish extractor/IsleMapExtractor.csproj -c Release -r "$rid" \
                --self-contained true -p:CUE4PARSE_SKIP_NATIVE=true \
                -p:UseSharedCompilation=false --disable-build-servers -m:1 \
                --artifacts-path "$work/obj-$rid" -o "$publish/publish-$rid"
        done
        ;;
    --package-only) publish=$(realpath "${2:?Supply the directory with both .NET publishes}") ;;
    *) echo "Usage: $0 [--package-only <publish-root>]" >&2; exit 2 ;;
esac

app="$work/Studio.AppDir"
windows="$work/windows"
stage() {
    local dest=$1 rid=$2 base=$3 suffix=$4
    mkdir -p "$dest/extractor"
    install -m755 "${base:-viewer/target/release}/isle-map-studio$suffix" \
        "${base:-renderer/target/release}/isle-map-render$suffix" \
        "${base:-navmesh/target/release}/isle-navmesh$suffix" "$dest/"
    cp -a "$publish/publish-$rid/." "$dest/extractor/"
    find "$dest/extractor" -type f -iname '*.pdb' -delete
    if [[ "$rid" == win-x64 ]]; then
        find "$dest/extractor" -type f -name '*.so*' -delete
        test -s "$dest/extractor/coreclr.dll"
        test -s "$dest/extractor/libSkiaSharp.dll"
    else
        test -s "$dest/extractor/libcoreclr.so"
        test -s "$dest/extractor/libSkiaSharp.so"
    fi
    test -s "$dest/extractor/IsleMapExtractor$suffix"
    cp LICENSE README.md "$dest/"
    cp vendor/CUE4Parse/LICENSE "$dest/LICENSE-CUE4Parse"
}
stage "$app/usr/bin" linux-x64 '' ''
stage "$windows" win-x64 "$cross/$win/release" .exe
# Load ICU only for the .NET helper. Use the host libraries when building
# natively or select a matching baseline with ICU_DIR and ICU_LICENSE.
if [[ -z "${ICU_DIR:-}" ]]; then
    ICU_DIR=$(ldconfig -p | awk '/libicuuc.so.[0-9]+ .*x86-64/ && !found {print $NF; found=1}')
    ICU_DIR=$(dirname "$ICU_DIR")
fi
icu=$(find "$ICU_DIR" -maxdepth 1 -name 'libicuuc.so.[0-9]*' -printf '%f\n' | sort -Vr | head -1)
version=$(cut -d. -f3 <<< "$icu")
[[ $version =~ ^[0-9]+$ ]] || { echo "Set ICU_DIR to a directory containing ICU" >&2; exit 1; }
for lib in libicudata libicuuc libicui18n; do
    cp -L "$ICU_DIR/$lib.so.$version" "$app/usr/bin/extractor/"
done
for license in "${ICU_LICENSE:-}" /usr/share/licenses/libicu/LICENSE "/usr/share/doc/libicu$version/copyright"; do
    if [[ -f "$license" ]]; then cp "$license" "$app/usr/bin/LICENSE-ICU"; break; fi
done
test -s "$app/usr/bin/LICENSE-ICU" || { echo "Specify ICU_LICENSE" >&2; exit 1; }
echo "$version" > "$app/usr/bin/extractor/icu.version"
install -m755 "$assets/AppRun" "$app/"
cp "$assets/isle-map-studio.desktop" "$app/"
magick -background none "$assets/isle-map-studio.svg" -depth 8 "$app/isle-map-studio.png"
magick "$app/isle-map-studio.png" -define icon:auto-resize=256,128,64,48,32,16 "$work/studio.ico"

linux_file=IsleMapStudio-x86_64.AppImage
win_file=IsleMapStudio-x64.exe
runtime=()
if [[ -n "${APPIMAGE_RUNTIME:-}" ]]; then runtime=(--runtime-file "$APPIMAGE_RUNTIME"); fi
chmod -R a+rX "$app"
ARCH=x86_64 "${APPIMAGETOOL:-appimagetool}" -n "${runtime[@]}" --comp zstd \
    --mksquashfs-opt=-processors --mksquashfs-opt=2 "$app" "$work/$linux_file"
"$work/$linux_file" --appimage-extract-and-run --check-package
"${MAKENSIS:-makensis}" -V2 "-DPAYLOAD=$windows" "-DDEST=$work/$win_file" \
    "-DICON=$work/studio.ico" "$assets/Studio.nsi"
(cd "$work" && sha256sum "$linux_file" "$win_file" > SHA256SUMS)
mkdir -p "$out"
mv "$work/$linux_file" "$work/$win_file" "$work/SHA256SUMS" "$out/"
echo "Built both portable apps in $out"
