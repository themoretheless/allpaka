#!/usr/bin/env bash
# Build the CLI and the optional desktop application next to each other.
set -eu
cd "$(dirname "$0")/.."
target="${CARGO_TARGET_DIR:-target}"
app=apps/model-manager
cargo build --locked --release --target-dir "$target" -p allpaka-cli
cargo build --locked --release --target-dir "$target" --manifest-path "$app/Cargo.toml"
if [[ "$(uname -s)" == Darwin ]]; then
    mac="$app/packaging/macos"
    bundle="$target/release/Allpaka Models.app"
    iconset="$target/release/Icon.iconset"
    mkdir -p "$iconset" "$bundle/Contents/MacOS" "$bundle/Contents/Resources"
    swift -module-cache-path "$target/SwiftModuleCache" "$mac/Icon.swift" "$mac/Icon.svg" "$iconset"
    iconutil -c icns -o "$bundle/Contents/Resources/Icon.icns" "$iconset"
    install -m 644 "$mac/Info.plist" "$bundle/Contents/Info.plist"
    install -m 755 "$target/release/allpaka" "$bundle/Contents/MacOS/allpaka"
    codesign --force --sign - "$bundle/Contents/MacOS/allpaka"
    install -m 755 "$target/release/allpaka-model-manager" "$bundle/Contents/MacOS/allpaka-model-manager"
    codesign --force --sign - "$bundle"
    codesign --verify --strict "$bundle"
    printf '%s\n' "$bundle"
fi
