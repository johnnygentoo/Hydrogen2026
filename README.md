# Hydrogen 2026

A world generator for **7 Days to Die**. Produces a complete world folder —
terrain, biomes, splat maps, roads and POI placement — that the game loads from
its New Game world list.

One window: every setting down the left, the map previews on the right.

| | |
|---|---|
| `qt_main.py` | The app, Qt. Linux and Windows (this is what the releases ship). |
| `main.py` | The same window in GTK4, Linux only. |
| `wizard.py` | The older step-by-step Qt wizard. |

All generation lives in `core.py`; the front ends are thin shells over it.

---

## Download

Get the latest from the
[Releases page](https://github.com/johnnygentoo/Hydrogen2026/releases):

- **Windows:** `Hydrogen2026-windows.exe`. Double-click it. Nothing to
  install — no Python, no command line. It finds your game automatically.
- **Linux:** `Hydrogen2026-x86_64.AppImage`. `chmod +x` it and run it. It
  needs no install and works on most distributions.

Releases are built by GitHub Actions (`.github/workflows/release.yml`) for
every `v*` tag pushed.

## Building it yourself

**Windows** (or, on Linux with Wine, run `packaging/windows.sh`):

1. Install Python 3.10 or newer from <https://www.python.org/downloads/>.
   During setup, tick **"Add python.exe to PATH"**.
2. Double-click **`build_windows.bat`**.
3. Your program appears at `dist\Hydrogen2026.exe`. That one file is all you
   need — copy it anywhere.

**Linux:**

```sh
pip install -r requirements.txt
python3 qt_main.py    # the app
make install          # installs a 'hydrogen' launcher and a .desktop entry (GTK window)
make test             # regression tests
packaging/appimage.sh # the AppImage, after 'pyinstaller hydrogen.spec'
packaging/windows.sh  # the Windows .exe, under Wine
```

Requires `numpy`, `Pillow` and PyQt6; PyGObject/GTK4 for `main.py`.

---

## How it finds your game

Steam's install path comes from the registry on Windows and the usual roots
elsewhere, then `steamapps/libraryfolders.vdf` is parsed for additional library
folders. Libraries whose `apps` block lists appid **251570** are checked first,
so a game on `D:\SteamLibrary` resolves correctly. A folder only counts if it
contains `Data/Prefabs`. If none of that works, Browse next to the 7 Days to Die folder.

Worlds are written to:

| OS | Path |
|---|---|
| Windows | `%APPDATA%\7DaysToDie\GeneratedWorlds` |
| Linux | `~/.local/share/7DaysToDie/GeneratedWorlds` |
| macOS | `~/Library/Application Support/7DaysToDie/GeneratedWorlds` |

## Settings

- **Seed** — leave it empty for a new map every time. The seed used is shown
  when a map is done; the same seed with the same settings and POI folders
  makes the same map again. Numbers or words.
- **World size** — 4096 to 16384. A 16384 map takes about 90 seconds and 6.5 GB
  of RAM.
- **Elevation** — Flat through Extreme; 8 to 224 blocks of relief, calibrated so Default sits at vanilla's ~50-block lowlands with mountains as the exception rather than the rule.
- **Water** — set separately: **Lakes** (None, Few, Default, Many: about 0, 3,
  7 or 12% of the map), **Lake Size** (Ponds scattered in hollows all over
  the map, Mixed sizes, or Big lakes in the lowlands), **Rivers** (None, Few,
  Default, Many), **River Width** (Creeks, Default, Wide) and **River Course**
  (Direct, Winding, Very winding). Basins are carved into real lakes with a
  level surface and a rim that holds it: ankle to waist deep at the edge,
  shelving to vanilla's ~20 blocks in the middle. Rivers follow the valleys, join one
  another as tributaries, and are a few blocks deep so they can be waded or
  swum. A river never runs more than 40 blocks below the ground it passes;
  where a ridge is higher it ends and starts again beyond. Every shore is
  graded so a new character with no tools can swim up to it, stand and walk
  out: the bed slopes up to a bank level with the water, under 30 degrees
  (where the game starts to slide you back) for the first 16 blocks, and never
  over 45 on the way up to the top of whatever stands behind it. Each body's surface level is
  written to `splat4.png`'s blue channel, which is how every RWG world the
  game ships stores its water, and flood seeds go to `water_info.xml` as
  well. Highways cross water on causeways with
  sloped sides you can climb out onto; no building is placed in it.
- **Biomes** — relative weights for the five game biomes: forest, burnt forest,
  desert, snow, wasteland.
- **Architectural style** — five town plans: Standard (the game's own
  settlement counts at vanilla density, ~36-38 POIs per million blocks on
  8192), Morioh
  (suburbs, no skyline), Mega-City One (one city edge to edge, ~150 per
  million blocks, over 4x vanilla), Chicago (one strict grid) and Wasteland
  (a few sparse ruins).
- **Cities / Towns** — scale how many settlements each plan lays down. The
  wizard shows a live estimate of the buildings they hold. Counts grow with
  the map's area from 8192 up, so Standard holds vanilla's ~36 POIs per
  million blocks on a 16384 map (80 settlements) instead of thinning to 16;
  4096 and 6144 keep vanilla's own small-world counts, which are denser.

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

`dtm.raw` runs south to north, but `biomes.png`, `splat3.png` and `splat4.png`
are stored north-up (row 0 is the north edge). Read that way, all of vanilla's
splat4 water lies over low ground and its splat3 roads over graded ground,
so every map image is flipped on the way out.

**Landscape** features are set one by one, like vanilla's sliders: **Mountain
Ranges**, **Mesas** (flat-topped tiers with cliffs), **Canyons** (plateau cut
by winding gorges) and **Craters**, each None, A little, Some or Lots. Ranges,
mesas and canyons each take their share of the map in regions of their own;
craters are scattered over whatever is there. All None is the classic rolling
hills. Turning one on leaves the others where they were.

**Highway Network** (Minimal: just enough for every town to be reachable;
Default; Dense: more loops) and **Highway Routes** (Direct, cutting through
hills; Default, bending to keep the grade; Winding back roads) shape the roads
between towns.

**Town shapes** and **Street layout** (Towns page) vary the settlements: round,
long (strung along the highway to the next town), star or sprawling outlines;
organic, strict-grid or old-town streets (tight blocks at the centre widening
outwards). Mixed picks for each town separately. Chicago keeps its grid.

**Match buildings to biomes** (on by default) keeps the buildings the game
ties to a biome in it: burnt rubble in the burnt forest, craters in the
wasteland. Off, any building may stand anywhere.

**Traders** get their own page: how many (None, Fewer, Vanilla, More), where
they stand (gateway as vanilla, centre, or mixed), a minimum spacing, lone
roadside traders on the highways between towns, which trader buildings may
appear, whether each stands in its own biome, and whether a trader must be within reach of the start area (vanilla:
every spawnpoint within ~940 blocks of one). If no town is close enough, a
trader is added beside the nearest highway in the forest.

Players start in forest, as in every shipped world (all 209 spawnpoints in
Pregen06k/08k and Navezgane), on dry, level ground outside the towns, about
one per million blocks, within reach of a trader. A map with no forest falls back to the next-safest
biome.

Buildings are placed along road kerbs with an occupancy grid, so no two POIs
overlap, and rotated footprints reserve the correct lot. POIs are kept out of
the water, and no prefab is sunk so deep (basements reach 44 blocks down) that
its bottom would sit in bedrock.

`make test` covers all of this.
