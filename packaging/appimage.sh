#!/bin/bash
# Wraps the PyInstaller Linux build (dist/Hydrogen2026) into
# dist/Hydrogen2026-x86_64.AppImage. The tool and the runtime that goes into
# the AppImage are pinned by version and checksum.
set -euo pipefail
cd "$(dirname "$0")/.."

TOOL_URL=https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage
TOOL_SHA=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
RUNTIME_URL=https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64
RUNTIME_SHA=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d

[ -x dist/Hydrogen2026 ] || { echo "Run 'pyinstaller hydrogen.spec' first." >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl -fsSL --retry 3 -o "$work/appimagetool" "$TOOL_URL"
curl -fsSL --retry 3 -o "$work/runtime" "$RUNTIME_URL"
printf '%s  %s\n' "$TOOL_SHA" "$work/appimagetool" "$RUNTIME_SHA" "$work/runtime" | sha256sum -c -
chmod +x "$work/appimagetool"

app="$work/AppDir"
install -Dm755 dist/Hydrogen2026 "$app/usr/bin/Hydrogen2026"
install -Dm644 packaging/hydrogen2026.png "$app/hydrogen2026.png"
sed -e 's|^Exec=.*|Exec=Hydrogen2026|' -e 's|^Icon=.*|Icon=hydrogen2026|' \
    hydrogen2026.desktop > "$app/hydrogen2026.desktop"
ln -s usr/bin/Hydrogen2026 "$app/AppRun"

# Extract-and-run: build machines often have no FUSE.
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$work/appimagetool" --no-appstream \
    --runtime-file "$work/runtime" "$app" dist/Hydrogen2026-x86_64.AppImage
