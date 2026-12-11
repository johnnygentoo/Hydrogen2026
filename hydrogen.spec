# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for the release builds (Windows .exe and Linux binary).

Build with:   pyinstaller hydrogen.spec
PyInstaller does not cross-compile, so each platform builds its own; the
GitHub Actions release workflow does both.
"""
import os

block_cipher = None

a = Analysis(
    ['qt_main.py'],
    pathex=[],
    binaries=[],
    # poi_db.json is deliberately NOT bundled: it stores absolute paths to
    # whichever machine built it, and is rebuilt on first run anyway. The
    # Konso fonts are: they are the app's typeface.
    datas=[('fonts/*.ttf', 'fonts')],
    hiddenimports=['core', 'paths', 'map_generator', 'poi_packer',
                   'poi_parser', 'boilerplate', 'towns', 'overview',
                   'worldcheck', 'diagnostics', 'wizard'],
    hookspath=[],
    runtime_hooks=[],
    # GTK front end and test suite are Linux-side only.
    excludes=['gi', 'gi.repository', 'tkinter', 'test_regressions',
              'matplotlib', 'scipy', 'pytest'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='Hydrogen2026',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,          # no console window; the app shows its own status
    disable_windowed_traceback=False,
    icon=None,
)
