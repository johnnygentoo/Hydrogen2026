# Hydrogen 2026

A world generator for **7 Days to Die**. Produces a complete world folder —
terrain, biomes, splat maps, roads and POI placement — that the game loads from
its New Game world list.

Two front ends share one engine:

| | |
|---|---|
| `main.py` | GTK4 app, Linux. One page of settings. |
| `wizard.py` | Qt wizard, Windows/Linux/macOS. Step by step, with live previews. |

All generation lives in `core.py`; the front ends are thin shells over it.

---

## Windows

**Just want to use it?** Get `Hydrogen2026.exe` and double-click it. Nothing to
install — no Python, no command line. It finds your game automatically.

**Building the .exe yourself** (must be done on Windows; PyInstaller cannot
build a Windows program from Linux):

1. Install Python 3.10 or newer from <https://www.python.org/downloads/>.
   During setup, tick **"Add python.exe to PATH"**.
2. Double-click **`build_windows.bat`**.
3. Your program appears at `dist\Hydrogen2026.exe`. That one file is all you
   need — copy it anywhere.

## Linux

```sh
make install          # installs a 'hydrogen' launcher and a .desktop entry
hydrogen              # GTK app
python3 wizard.py     # Qt wizard
make test             # 17 regression tests
```

Requires `numpy`, `Pillow`, and either PyGObject/GTK4 (for `main.py`) or PyQt6
(for `wizard.py`).

---

## How it finds your game

Steam's install path comes from the registry on Windows and the usual roots
elsewhere, then `steamapps/libraryfolders.vdf` is parsed for additional library
folders. Libraries whose `apps` block lists appid **251570** are checked first,
so a game on `D:\SteamLibrary` resolves correctly. A folder only counts if it
contains `Data/Prefabs`. If none of that works, the wizard asks you to Browse.

Worlds are written to:

| OS | Path |
|---|---|
| Windows | `%APPDATA%\7DaysToDie\GeneratedWorlds` |
| Linux | `~/.local/share/7DaysToDie/GeneratedWorlds` |
| macOS | `~/Library/Application Support/7DaysToDie/GeneratedWorlds` |

## Settings

- **World size** — 4096 to 16384. A 16384 map takes about 80 seconds and 6 GB
  of RAM.
- **Elevation** — Flat through Extreme; 16 to 233 blocks of relief.
- **Water bodies** — shapes the terrain. Rivers & Lakes carves valleys.
- **Biomes** — relative weights for the five game biomes: forest, burnt forest,
  desert, snow, wasteland.
- **Architectural style** — five road-network layouts, from suburban sprawl to
  a Judge Dredd megacity and a Chicago grid.
- **Cities / Towns** — how much road exists, which is what decides how many
  buildings fit. The wizard shows the estimate live.

## Notes on correctness

Formats were derived from the worlds shipped with the game rather than
guessed — `biomes.png` uses the exact five-colour palette found in
Pregen06k/Pregen08k/Navezgane, `checksums.txt` is a CRC32 of each file's bytes,
the radiation border is one pixel, and spawn heights follow
`dtm[z,x] / 256 + 1`.

Buildings are placed along road kerbs with an occupancy grid, so no two POIs
overlap, and rotated footprints reserve the correct lot. POIs are kept off
terrain low enough to flood.

`make test` covers all of this.
