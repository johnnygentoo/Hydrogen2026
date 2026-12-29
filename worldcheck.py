"""
Validates a generated world folder against what 7 Days to Die actually needs.

Every rule here was derived from the worlds shipped with the game
(Data/Worlds/Pregen06k*, Pregen08k*, Navezgane) rather than from documentation.
Run it on any world folder:

    python3 worldcheck.py ~/.local/share/7DaysToDie/GeneratedWorlds/MyWorld
"""
import os
import re
import sys
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ERROR, WARN, INFO = "ERROR", "WARN", "INFO"

# Written by core.bake() while a run is in flight and removed on success.
INCOMPLETE_MARKER = ".hydrogen-incomplete"

# Established empirically from New-York-Undead-III-SE, a community-made world
# that the game log confirms loading successfully. Its file dates split cleanly:
# everything the author shipped carries an old date, and everything the game
# wrote on first load shares one timestamp. That world does NOT contain
# splat1.png, splat2.png or water_info.xml and loads regardless, so those are
# not required despite the Valve pregens carrying them.
REQUIRED = [
    "biomes.png", "dtm.raw", "main.ttw", "map_info.xml", "prefabs.xml",
    "radiation.png", "spawnpoints.xml", "splat3.png", "splat4.png",
]

# Present in the shipped pregens but absent from a world that loads fine.
# Harmless to write; not an error to omit.
OPTIONAL = {"splat1.png", "splat2.png", "water_info.xml"}

# Written by the game itself on first load -- in the reference world all of
# these share a single timestamp, hours newer than any authored file.
GAME_DERIVED = {
    "main.ttw.bak", "checksums.txt", "dtm_processed.raw", "splat3_half.png",
    "splat3_processed.png", "splat4_half.png", "splat4_processed.png",
}

# main.ttw is the world header, and it is required. Proven on a dedicated
# server: without it the game logs "Failed loading world header file", never
# emits a single GenWorldFromRaw line so the terrain is never decoded, and stays
# in "still initializing" indefinitely, kicking every joiner. It is listed in
# REQUIRED above.
TILE_WORLD_FILE = "main.ttw"

# The complete biome palette, sampled from all three shipped worlds.
VANILLA_BIOMES = {
    (0, 64, 0): "forest",
    (186, 0, 255): "burnt forest",
    (255, 228, 119): "desert",
    (255, 255, 255): "snow",
    (255, 168, 0): "wasteland",
}


@dataclass
class Problem:
    severity: str
    code: str
    message: str

    def __str__(self):
        return f"[{self.severity}] {self.code}: {self.message}"


def _declared_size(world_dir, problems):
    mi = os.path.join(world_dir, "map_info.xml")
    if not os.path.isfile(mi):
        return None
    try:
        text = open(mi, encoding="utf-8-sig").read()
    except OSError as e:
        problems.append(Problem(ERROR, "map_info-unreadable", str(e)))
        return None
    m = re.search(r'HeightMapSize"\s+value="(\d+)\s*,\s*(\d+)"', text)
    if not m:
        problems.append(Problem(ERROR, "map_info-no-size",
                                "map_info.xml has no HeightMapSize property."))
        return None
    w, h = int(m.group(1)), int(m.group(2))
    if w != h:
        problems.append(Problem(ERROR, "map-not-square",
                                f"HeightMapSize is {w}x{h}; worlds must be square."))
    return w


# A decoration's y is the ground level under it: in Pregen08k01, y equals the
# terrain height at the prefab's corner plus one for 96% of decorations and is
# within a block or two for the rest (sloped lots, tile seams). Anything wider
# than this is a building hanging in the air or buried in a hill.
PREFAB_HEIGHT_TOLERANCE = 4
PREFAB_HEIGHT_MISMATCH_LIMIT = 0.10


def _check_prefab_heights(world_dir, size, positions, deep):
    """positions: [(x, y, z)] of in-bounds decorations."""
    problems = []
    if all(y == 0 for _, y, _ in positions):
        problems.append(Problem(
            ERROR, "prefab-at-bedrock",
            f"all {len(positions)} prefabs have y=0. The game places a "
            f"decoration at the y written here, so every building sits at "
            f"bedrock, buried under the terrain, with only the tallest towers "
            f"showing above ground. y must be the ground level under the lot."))
        return problems
    dtm_path = os.path.join(world_dir, "dtm.raw")
    if not deep or not os.path.isfile(dtm_path):
        return problems
    nbytes = os.path.getsize(dtm_path)
    if nbytes != size * size * 2:
        return problems
    h = np.memmap(dtm_path, dtype=np.uint16, mode="r").reshape(size, size)
    half = size // 2
    off = 0
    for x, y, z in positions:
        ground = int(h[z + half, x + half]) / 256.0 + 1.0
        if abs(y - ground) > PREFAB_HEIGHT_TOLERANCE:
            off += 1
    share = off / len(positions)
    if share > PREFAB_HEIGHT_MISMATCH_LIMIT:
        problems.append(Problem(
            WARN, "prefab-height-mismatch",
            f"{off} of {len(positions)} prefabs ({100 * share:.0f}%) have a y "
            f"more than {PREFAB_HEIGHT_TOLERANCE} blocks from the terrain under "
            f"them; those buildings will float or be buried."))
    return problems


def check_world(world_dir, deep=True):
    """Returns a list of Problem. Empty means the world looks loadable."""
    problems = []

    if not os.path.isdir(world_dir):
        return [Problem(ERROR, "missing-folder", f"No such folder: {world_dir}")]

    present = set(os.listdir(world_dir))

    if INCOMPLETE_MARKER in present:
        problems.append(Problem(
            ERROR, "bake-interrupted",
            "This world is marked as still being generated. The run that "
            "created it crashed or was killed part-way, so the folder is a "
            "half-written world, not a usable one. Delete it and generate "
            "again."))
        present.discard(INCOMPLETE_MARKER)

    missing = [f for f in REQUIRED if f not in present]
    for f in missing:
        problems.append(Problem(ERROR, "missing-file",
                                f"{f} is missing; the game needs it."))

    for f in sorted(OPTIONAL - present):
        problems.append(Problem(
            INFO, "optional-absent",
            f"{f} is absent. The shipped pregens have it, but a community world "
            f"that loads correctly does not, so this is informational."))

    unexpected = (present - set(REQUIRED) - GAME_DERIVED - OPTIONAL
                  - {INCOMPLETE_MARKER})
    for f in sorted(unexpected):
        size = os.path.getsize(os.path.join(world_dir, f))
        problems.append(Problem(
            WARN, "unexpected-file",
            f"{f} ({size / 1048576:.0f} MB) is not part of a world folder."))

    if missing:
        # An incomplete bake: further checks would only produce noise.
        problems.append(Problem(
            ERROR, "incomplete",
            f"{len(missing)} of {len(REQUIRED)} required files are absent. "
            f"This world did not finish generating and the game will not load it."))
        if not deep:
            return problems

    size = _declared_size(world_dir, problems)

    # --- dtm.raw ---
    dtm_path = os.path.join(world_dir, "dtm.raw")
    if os.path.isfile(dtm_path):
        nbytes = os.path.getsize(dtm_path)
        if nbytes % 2:
            problems.append(Problem(ERROR, "dtm-odd-bytes",
                                    "dtm.raw is not a whole number of uint16 values."))
        else:
            side = int(round((nbytes // 2) ** 0.5))
            if side * side * 2 != nbytes:
                problems.append(Problem(ERROR, "dtm-not-square",
                                        f"dtm.raw is {nbytes} bytes, not a square uint16 grid."))
            elif size and side != size:
                problems.append(Problem(
                    ERROR, "dtm-size-mismatch",
                    f"dtm.raw is {side}x{side} but map_info.xml declares {size}x{size}."))
            if deep and side * side * 2 == nbytes:
                # memmap, not fromfile: a 16384 map is a 512 MB read.
                h = np.memmap(dtm_path, dtype=np.uint16, mode="r")
                wrapped = int((h == 65535).sum())
                if wrapped:
                    problems.append(Problem(
                        WARN, "dtm-wraparound",
                        f"{wrapped:,} height values are 65535 (max). This is the "
                        f"signature of a negative float cast to uint16 and shows "
                        f"in game as full-height terrain walls."))

    # --- images ---
    for name in ("biomes.png", "radiation.png", "splat1.png", "splat2.png",
                 "splat3.png", "splat4.png"):
        if name in OPTIONAL and name not in present:
            continue
        p = os.path.join(world_dir, name)
        if not os.path.isfile(p):
            continue
        try:
            im = Image.open(p)
        except Exception as e:
            problems.append(Problem(ERROR, "image-unreadable", f"{name}: {e}"))
            continue
        w, h = im.size
        if w != h:
            problems.append(Problem(ERROR, "image-not-square",
                                    f"{name} is {w}x{h}; must be square."))
        if name.startswith("splat") or name == "radiation.png":
            if size and w != size:
                problems.append(Problem(
                    ERROR, "image-size-mismatch",
                    f"{name} is {w}x{w} but the map is {size}x{size}."))
            if im.mode != "RGBA":
                # The Valve pregens are all RGBA, but the community world that
                # loads correctly ships an RGB radiation.png, so this is a note
                # about consistency rather than a defect.
                problems.append(Problem(INFO, "image-mode",
                                        f"{name} is {im.mode}; the pregens use RGBA."))

    # --- biome palette ---
    bp = os.path.join(world_dir, "biomes.png")
    if deep and os.path.isfile(bp):
        try:
            # Image.getcolors is a C-level exact count and returns None only if
            # there are more than maxcolors distinct values. np.unique over a
            # 268-megapixel array took minutes; this takes about four seconds.
            counts = Image.open(bp).convert("RGB").getcolors(maxcolors=4096)
            if counts is None:
                problems.append(Problem(
                    ERROR, "biome-too-many-colours",
                    "biomes.png has more than 4096 distinct colours. A biome map "
                    "must use only the five exact biome keys; this looks like a "
                    "photo or an anti-aliased render."))
            elif not counts:
                problems.append(Problem(ERROR, "biome-empty", "biomes.png is empty."))
            else:
                total = sum(n for n, _ in counts)
                for n, colour in sorted(counts, reverse=True):
                    if colour in VANILLA_BIOMES:
                        continue
                    problems.append(Problem(
                        ERROR, "biome-unknown-colour",
                        f"biomes.png contains RGB{colour} ({100.0 * n / total:.1f}% "
                        f"of the map), which is not one of the five biome keys the "
                        f"game defines."))
                present = {c for _, c in counts if c in VANILLA_BIOMES}
                absent = set(VANILLA_BIOMES) - present
                if absent:
                    names = ", ".join(sorted(VANILLA_BIOMES[c] for c in absent))
                    problems.append(Problem(
                        INFO, "biome-absent",
                        f"no {names} anywhere on the map."))
        except Exception as e:
            problems.append(Problem(ERROR, "biome-unreadable", str(e)))

    # --- radiation border ---
    rp = os.path.join(world_dir, "radiation.png")
    if deep and os.path.isfile(rp) and size:
        try:
            # Channel histogram is C-level; np.array on a 16384 RGB image is not.
            hist = Image.open(rp).convert("RGB").getchannel(0).histogram()
            red = int(sum(hist[1:]))
            expected = 4 * size - 4
            if red == 0:
                problems.append(Problem(WARN, "radiation-empty",
                                        "radiation.png has no radiation border, so "
                                        "nothing stops players walking off the map."))
            else:
                pct = 100.0 * red / (size * size)
                if pct > 5.0:
                    # Not a defect: the reference community world deliberately
                    # irradiates 11.6% of its area to bound the playable region.
                    problems.append(Problem(
                        INFO, "radiation-thick",
                        f"radiation.png irradiates {pct:.1f}% of the map "
                        f"({red:,} pixels; a 1px frame would be {expected:,}). "
                        f"Intentional on some maps, accidental on others."))
        except Exception as e:
            problems.append(Problem(WARN, "radiation-unreadable", str(e)))

    # --- main.ttw ---
    ttw = os.path.join(world_dir, TILE_WORLD_FILE)
    if os.path.isfile(ttw):
        try:
            blob = open(ttw, "rb").read()
            if blob[:4] != b"ttw\x00":
                problems.append(Problem(ERROR, "ttw-bad-magic",
                                        "main.ttw does not start with the ttw magic."))
            elif len(blob) < 40:
                problems.append(Problem(ERROR, "ttw-truncated",
                                        f"main.ttw is only {len(blob)} bytes."))
        except OSError as e:
            problems.append(Problem(ERROR, "ttw-unreadable", str(e)))

    # --- prefabs.xml ---
    pp = os.path.join(world_dir, "prefabs.xml")
    if os.path.isfile(pp):
        try:
            root = ET.parse(pp).getroot()
            decos = root.findall("decoration")
            if not decos:
                problems.append(Problem(WARN, "no-prefabs",
                                        "prefabs.xml contains no decorations; "
                                        "the world will have no buildings."))
            if size:
                half = size // 2
                oob = 0
                inside = []
                for d in decos:
                    try:
                        x, y, z = (int(float(v)) for v in d.get("position", "").split(","))
                    except Exception:
                        continue
                    if not (-half <= x < half and -half <= z < half):
                        oob += 1
                    else:
                        inside.append((x, y, z))
                if oob:
                    problems.append(Problem(
                        ERROR, "prefab-out-of-bounds",
                        f"{oob} prefabs sit outside the {size}x{size} map."))
                if inside:
                    problems.extend(_check_prefab_heights(world_dir, size, inside, deep))
        except ET.ParseError as e:
            problems.append(Problem(ERROR, "prefabs-malformed", f"prefabs.xml: {e}"))

    # --- spawnpoints ---
    sp = os.path.join(world_dir, "spawnpoints.xml")
    if os.path.isfile(sp):
        try:
            pts = ET.parse(sp).getroot().findall("spawnpoint")
            if not pts:
                problems.append(Problem(ERROR, "no-spawnpoints",
                                        "spawnpoints.xml is empty; nowhere to spawn."))
            elif all(p.get("position", "").split(",")[1] in ("0", "0.0")
                     for p in pts):
                problems.append(Problem(
                    WARN, "spawn-zero-height",
                    "every spawnpoint has Y=0; shipped worlds carry real terrain "
                    "heights."))
        except ET.ParseError as e:
            problems.append(Problem(ERROR, "spawnpoints-malformed", str(e)))

    # --- water seeds ---
    wp = os.path.join(world_dir, "water_info.xml")
    if deep and size and os.path.isfile(wp) and os.path.isfile(
            os.path.join(world_dir, "dtm.raw")):
        try:
            seeds = re.findall(r'pos="(-?\d+),\s*(-?\d+),\s*(-?\d+)"',
                               open(wp, encoding="utf-8-sig").read())
            dtm_path = os.path.join(world_dir, "dtm.raw")
            if seeds and os.path.getsize(dtm_path) == size * size * 2:
                h = np.memmap(dtm_path, dtype=np.uint16, mode="r").reshape(size, size)
                half = size // 2
                dry = 0
                for x, y, z in seeds:
                    x, y, z = int(x), int(y), int(z)
                    if not (-half <= x < half and -half <= z < half):
                        dry += 1
                    # Solid up to floor(h + 0.5); water fills to block y + 1.
                    elif int(int(h[z + half, x + half]) / 256.0 + 0.5) > y:
                        dry += 1
                if dry:
                    problems.append(Problem(
                        WARN, "water-seed-on-land",
                        f"{dry} of {len(seeds)} water seeds sit on terrain above "
                        f"their own surface level; those lakes will not fill."))
        except Exception as e:
            problems.append(Problem(WARN, "water-info-unreadable", str(e)))

    # --- checksums ---
    cp = os.path.join(world_dir, "checksums.txt")
    if deep and os.path.isfile(cp):
        try:
            declared = dict(
                l.strip().split("=", 1)
                for l in open(cp, encoding="utf-8-sig") if "=" in l)
            for name, want in declared.items():
                if name == "checksums.txt":
                    continue
                target = os.path.join(world_dir, name)
                if not os.path.isfile(target):
                    problems.append(Problem(WARN, "checksum-missing-file",
                                            f"checksums.txt lists {name}, which is absent."))
                    continue
                with open(target, "rb") as fh:
                    got = zlib.crc32(fh.read()) & 0xFFFFFFFF
                if str(got) != want:
                    problems.append(Problem(
                        WARN, "checksum-mismatch",
                        f"{name} does not match its recorded CRC32 "
                        f"(file changed after checksums were written)."))
        except Exception as e:
            problems.append(Problem(WARN, "checksums-unreadable", str(e)))

    return problems


def summarise(world_dir, problems):
    errors = [p for p in problems if p.severity == ERROR]
    warns = [p for p in problems if p.severity == WARN]
    lines = [f"World: {world_dir}"]
    if not problems:
        lines.append("  OK - no problems found.")
    for p in problems:
        lines.append(f"  {p}")
    lines.append(f"  -> {len(errors)} error(s), {len(warns)} warning(s)")
    if errors:
        lines.append("  This world will most likely NOT load.")
    return "\n".join(lines)


def main(argv):
    if len(argv) < 2:
        import paths
        d = paths.generated_worlds_dir()
        targets = [os.path.join(d, n) for n in sorted(os.listdir(d))] \
            if os.path.isdir(d) else []
        if not targets:
            print(f"usage: {argv[0]} <world folder>")
            return 2
    else:
        targets = argv[1:]

    worst = 0
    for t in targets:
        problems = check_world(t)
        print(summarise(t, problems))
        print()
        if any(p.severity == ERROR for p in problems):
            worst = 1
    return worst


if __name__ == "__main__":
    sys.exit(main(sys.argv))
