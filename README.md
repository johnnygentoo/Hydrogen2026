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
make test             # regression tests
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

- **World size** — 4096 to 16384. A 16384 map takes about 90 seconds and 6.5 GB
  of RAM.
- **Elevation** — Flat through Extreme; 8 to 224 blocks of relief, calibrated so Default sits at vanilla's ~50-block lowlands with mountains as the exception rather than the rule.
- **Water bodies** — Ponds, Lakes or Rivers & Lakes (about 3%, 7% or 7% plus
  rivers). Basins are carved into real lakes with a level surface and a rim
  above it, as deep as vanilla's (median ~20 blocks, shallow at the shore).
  Rivers follow the valleys across the map, join one another as tributaries
  and share one level with the lakes they run through. Each body's surface
  level is written to `splat4.png`'s blue channel, which is how every RWG
  world the game ships stores its water, and flood seeds go to
  `water_info.xml` as well. Highways cross water on causeways; no building is
  placed in it.
- **Biomes** — relative weights for the five game biomes: forest, burnt forest,
  desert, snow, wasteland.
- **Architectural style** — five town plans: Standard (the game's own
  settlement counts at vanilla density, ~36-38 POIs per million blocks on
  8192), Morioh
  (suburbs, no skyline), Mega-City One (one city edge to edge, ~150 per
  million blocks, over 4x vanilla), Chicago (one strict grid) and Wasteland
  (a few sparse ruins).
- **Cities / Towns** — scale how many settlements each plan lays down. The
  wizard shows a live estimate of the buildings they hold.

### How towns are built (`towns.py`)

Settlements come in five tiers sized in vanilla's own 150-block tiles —
big city (28–40), city (10–15), town (7–8), village (4–6), hamlet (1–2) — each
with a count, a size multiplier and a **density** from 0 (a few buildings on
mostly vacant lots, ~10% of block ground built on) to 1 (packed, ~75%).
Each settlement picks flat dry ground, lays an axis-aligned street grid inside
an irregular outline, drops blocks that are wet or steep, and eases its ground
into a gentle surface the way vanilla levels its town tiles. Blocks are filled
by choosing buildings that *fit* — rows facing every street, then the interior
— zoned downtown → commercial/industrial → residential from the centre out.
Around the core lies a ring of **rural outskirts**, as vanilla's
`outskirt_district` lays out: bigger blocks with farms, ranches and barns on
whole-block lots, about half the ground built on (in Pregen08k01, 221 of the
468 town tiles are rural). Mega-City and Chicago have none. Every town,
city and village gets a **trader**, with one more per 50 tiles of core, and
the first stands at the **gateway**, where a highway comes into town. That's
where vanilla puts 16–18 of its 20. Highways join the settlements, routed up
gentle slopes and around towns they do not serve, and across a river's
narrows rather than around it.

## Notes on correctness

Formats were derived from the worlds shipped with the game rather than
guessed — `biomes.png` uses the exact five-colour palette found in
Pregen06k/Pregen08k/Navezgane, `checksums.txt` is a CRC32 of each file's bytes,
the radiation border is one pixel, and spawn heights follow
`dtm[z,x] / 256 + 1`.

Buildings are placed along road kerbs with an occupancy grid, so no two POIs
overlap, and rotated footprints reserve the correct lot. POIs are kept out of
the water, and no prefab is sunk so deep (basements reach 44 blocks down) that
its bottom would sit in bedrock.

`make test` covers all of this.
