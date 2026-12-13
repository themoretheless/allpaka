#!/usr/bin/env bash
# Build Allpaka Studio beside the CLI. Set STUDIO_TARGET for cross builds,
# e.g. STUDIO_TARGET=x86_64-pc-windows-gnu bash scripts/build-studio.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
target="${CARGO_TARGET_DIR:-target}"
platform="${STUDIO_TARGET:-$(rustc -vV | sed -n 's/^host: //p')}"
out="$target"
build=(cargo build --release --locked --target-dir "$target")
if [[ -n "${STUDIO_TARGET:-}" ]]; then
    build+=(--target "$platform")
    out="$target/$platform"
fi
out="$out/release"
"${build[@]}" -p allpaka-cli --bin allpaka
"${build[@]}" --manifest-path apps/studio/Cargo.toml
"${build[@]}" --manifest-path apps/model-manager/Cargo.toml

case "$platform" in
    *-apple-darwin)
        mac=apps/studio/packaging/macos
        art=apps/model-manager/packaging/macos
        bundle="$out/Allpaka Studio.app"
        iconset="$out/Studio.iconset"
        mkdir -p "$iconset" "$bundle/Contents/MacOS" "$bundle/Contents/Resources"
        swift -module-cache-path "$target/SwiftModuleCache" "$art/Icon.swift" "$art/Icon.svg" "$iconset"
        iconutil -c icns -o "$bundle/Contents/Resources/Icon.icns" "$iconset"
        install -m 644 "$mac/Info.plist" "$bundle/Contents/Info.plist"
        for program in allpaka allpaka-model-manager allpaka-studio; do
            install -m 755 "$out/$program" "$bundle/Contents/MacOS/$program"
            codesign --force --sign - "$bundle/Contents/MacOS/$program"
        done
        codesign --force --sign - "$bundle"
        codesign --verify --strict "$bundle"
        printf '%s\n' "$bundle"
        ;;
    x86_64-pc-windows-*)
        # Resolve the exact loader selected by Cargo.lock, not an arbitrary
        # copy left by another SDK/build. MSVC uses the static library.
        extras=(allpaka-model-manager.exe)
        if [[ "$platform" == *-gnu ]]; then
            loader=$(cargo metadata --locked --manifest-path apps/studio/Cargo.toml --format-version 1 --filter-platform "$platform" |
                python3 -c 'from pathlib import Path
import json,sys
[pkg] = [p for p in json.load(sys.stdin)["packages"] if p["name"]=="webview2-com-sys"]
print(Path(pkg["manifest_path"]).parent/"x64"/"WebView2Loader.dll")')
            install -m 644 "$loader" "$out/WebView2Loader.dll"
            extras+=(WebView2Loader.dll)
        fi
        # Include the CLI so the same bundle can run the model locally.
        python3 scripts/package-studio-windows.py "$out" "${extras[@]}"
        ;;
    *) printf '%s\n' "$out/allpaka-studio" ;;
esac
