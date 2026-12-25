#!/bin/bash
# Builds dist/Hydrogen2026-windows.exe on Linux: the real Windows Python and
# PyInstaller, run under Wine. PyInstaller cannot cross-compile, but it does
# not need to: under Wine it is a Windows program building for Windows.
#
# Needs wine, curl and unzip. Python and a Wine prefix of its own are set up
# once in ~/.cache/Hydrogen2026-winbuild; ~/.wine is never touched.
set -euo pipefail
cd "$(dirname "$0")/.."

PY_VERSION=3.12.10
PY_URL=https://www.nuget.org/api/v2/package/python/$PY_VERSION
PY_SHA512=bbda4dcf688a94211b62d50968a91b38f305d0b8d1ecd90269f74a86f8a0a4fcebb7ca162a0753a47691eb3df0c964009bd3d8194c6fd19afae8d5fd01e1cc0f
home="${XDG_CACHE_HOME:-$HOME/.cache}/Hydrogen2026-winbuild"
python="$home/python-$PY_VERSION/tools/python.exe"

export WINEPREFIX="$home/prefix" WINEDEBUG=-all
export WINEDLLOVERRIDES="winemenubuilder.exe=d;mscoree=d;mshtml=d"
# No window is ever needed.
unset DISPLAY WAYLAND_DISPLAY

mkdir -p "$home"
if [ ! -f "$python" ]; then
    echo "Fetching Windows Python $PY_VERSION..."
    curl -fsSL --retry 3 -o "$home/python.zip" "$PY_URL"
    echo "$PY_SHA512  $home/python.zip" | sha512sum -c -
    rm -rf "$home/python-$PY_VERSION.part"
    unzip -q "$home/python.zip" -d "$home/python-$PY_VERSION.part"
    mv "$home/python-$PY_VERSION.part" "$home/python-$PY_VERSION"
    rm "$home/python.zip"
fi
[ -d "$WINEPREFIX/drive_c" ] || wineboot -i

wine "$python" -m pip install -q --disable-pip-version-check --no-warn-script-location \
    -r requirements.txt pyinstaller
wine "$python" -m PyInstaller --noconfirm --log-level WARN \
    --workpath build/windows --distpath build/windows/dist hydrogen.spec
mkdir -p dist
mv build/windows/dist/Hydrogen2026.exe dist/Hydrogen2026-windows.exe
echo "Built dist/Hydrogen2026-windows.exe"
