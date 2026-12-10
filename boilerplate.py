import os
import time
import zlib
import numpy as np
from PIL import Image

# dtm.raw stores terrain height as a 16-bit value spanning 256 blocks, so world
# Y = value / 256. Derived by sampling dtm.raw at the 68 spawnpoints of the
# shipped Pregen08k01 world: dtm[z, x] / 256 tracks the stated Y with std 0.93,
# against std 14.5 for the transposed indexing. Terrain arrays are [row=Z, col=X].
DTM_UNITS_PER_BLOCK = 256.0

# Spawnpoints sit one block above the ground they stand on (mean residual -0.95).
SPAWN_HEIGHT_OFFSET = 1.0

# The shipped worlds use a radiation border exactly ONE pixel wide: Pregen08k01
# has 32764 red pixels on an 8192 map, which is 4*8192 - 4. RGBA, red channel.
RADIATION_BORDER_PX = 1


def generate_map_info(world_dir, world_name, size):
    xml_path = os.path.join(world_dir, "map_info.xml")
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<MapInfo>
  <property name="Scale" value="1" />
  <property name="HeightMapSize" value="{size},{size}" />
  <property name="Modes" value="Survival,SurvivalSP,SurvivalMP,Creative" />
  <property name="FixedWaterLevel" value="false" />
  <property name="RandomGeneratedWorld" value="true" />
  <property name="GenerationTool" value="Hydrogen2026" />
</MapInfo>
"""
    with open(xml_path, "w") as f:
        f.write(content)
    return xml_path


# Where players start. Every one of the 209 spawnpoints in Pregen06k01,
# 06k02, 08k01, 08k02 and Navezgane stands in forest, the tier-1 biome, though
# forest is only 13-17% of those maps. Ours were drawn from anywhere, and a
# Flat world dropped a new player straight into the high-tier zones. If a
# map has no forest, the next-safest biome stands in, in the game's own
# difficulty order.
SPAWN_BIOME_ORDER = ("forest", "burnt_forest", "desert", "snow", "wasteland")
# Vanilla carries about one spawnpoint per million blocks (Pregen08k01: 68).
SPAWN_PER_MBLOCK = 1.0
SPAWN_MIN, SPAWN_MAX = 15, 160
# Spawnpoints keep this far apart, so a party respawning is not stacked in
# one clearing, and this far in from the map edge.
SPAWN_SPACING = 160
SPAWN_EDGE = 256
# The ground under a spawnpoint may vary by at most this (blocks) across
# SPAWN_FLAT_RADIUS, so nobody starts on a cliff face.
SPAWN_MAX_RELIEF = 4
SPAWN_FLAT_RADIUS = 4


def spawn_zone(biome_array, prefer="forest"):
    """
    Where players may start: a bool [z, x] map at the biome map's resolution
    of the `prefer` biome, or failing that the first in SPAWN_BIOME_ORDER,
    that covers over 1% of the map, and that biome's name; (None, None) if
    none does.
    """
    from map_generator import BIOME_COLORS
    if biome_array is None:
        return None, None
    b = np.asarray(biome_array)
    order = [prefer] + [n for n in SPAWN_BIOME_ORDER if n != prefer]
    for name in order:
        hit = (b == np.array(BIOME_COLORS[name], dtype=b.dtype)).all(axis=2)
        # A sliver too small to hold a spread of spawnpoints does not count.
        if hit.mean() > 0.01:
            return hit, name
    return None, None


def spawn_count(size):
    return int(min(SPAWN_MAX, max(SPAWN_MIN, round(SPAWN_PER_MBLOCK * size * size / 1e6))))


def generate_spawnpoints(world_dir, size, count=None, height_array=None,
                         water_mask=None, biome_array=None, seed=None, avoid=None,
                         near=None, reach=None, start_biome="forest"):
    """
    Writes spawnpoints.xml with real terrain heights, every spawnpoint in
    forest (see SPAWN_BIOME_ORDER), on dry, level ground.

    biome_array is the biome map as [z, x] RGB (south row first -- the file on
    disk is north-up, so core flips it on reading), at any resolution;
    water_mask and avoid (towns: bool [z, x], any resolution) mark ground no
    spawnpoint may use. near, a list of trader centres (x, z), keeps every
    spawnpoint within `reach` blocks of one where the ground allows.

    The previous version wrote y=0 with a comment claiming the engine snaps
    spawnpoints to ground level. The shipped worlds disagree: every spawnpoint
    carries an explicit fractional Y and a yaw, e.g.
        <spawnpoint position="789,46.81047,289" rotation="0,99,0" />
    """
    xml_path = os.path.join(world_dir, "spawnpoints.xml")
    half = size // 2
    count = spawn_count(size) if count is None else count
    margin = min(SPAWN_EDGE, size // 8)

    def surface_y(x, z):
        if height_array is None:
            return 64.0
        return float(height_array[z + half, x + half]) / DTM_UNITS_PER_BLOCK

    def sample(grid, x, z):
        """Any [z, x] grid, whatever its resolution."""
        n = np.shape(grid)[0]
        iz = min(n - 1, max(0, int((z + half) * n / size)))
        ix = min(n - 1, max(0, int((x + half) * n / size)))
        return grid[iz, ix]

    def is_water(x, z):
        # Water comes from the terrain mask, not the biome map: no shipped
        # biomes.png contains a blue pixel.
        return water_mask is not None and np.shape(water_mask)[0] > 0 and bool(
            sample(water_mask, x, z))

    def level(x, z):
        if height_array is None:
            return True
        r = SPAWN_FLAT_RADIUS
        patch = height_array[max(0, z + half - r):z + half + r + 1,
                             max(0, x + half - r):x + half + r + 1]
        return float(patch.max() - patch.min()) <= SPAWN_MAX_RELIEF * DTM_UNITS_PER_BLOCK

    biome_key, name = spawn_zone(biome_array, start_biome)
    if biome_array is not None:
        if biome_key is None:
            print("[Hydrogen2026] WARNING: no biome covers 1% of the map; "
                  "spawnpoints ignore biome.")
        elif name != start_biome:
            print(f"[Hydrogen2026] No {start_biome} on this map; players start in {name}.")
    near = list(near or [])

    def in_reach(x, z):
        return not near or reach is None or any(
            (x - tx) ** 2 + (z - tz) ** 2 <= reach * reach for tx, tz in near)

    rng = np.random.default_rng(seed)
    picked = []
    attempts = 0
    spacing = SPAWN_SPACING
    # Near a trader first; whatever count is still short after that comes
    # from the whole start zone.
    need_reach = bool(near) and reach is not None
    while len(picked) < count and attempts < count * 400:
        attempts += 1
        # Relax the spacing as the good ground fills up, rather than give up.
        if attempts % (count * 100) == 0:
            spacing //= 2
        if attempts == count * 300:
            need_reach = False
        x = int(rng.integers(-half + margin, half - margin))
        z = int(rng.integers(-half + margin, half - margin))
        if biome_key is not None and not sample(biome_key, x, z):
            continue
        if need_reach and not in_reach(x, z):
            continue
        if is_water(x, z) or (avoid is not None and sample(avoid, x, z)):
            continue
        if not level(x, z):
            continue
        if any(abs(x - px) < spacing and abs(z - pz) < spacing for px, pz in picked):
            continue
        picked.append((x, z))

    if not picked:
        # Never emit an empty spawnpoints.xml -- an unspawnable world is worse
        # than one with a spawn outside the forest.
        while len(picked) < 1 and attempts < count * 800:
            attempts += 1
            x = int(rng.integers(-half + margin, half - margin))
            z = int(rng.integers(-half + margin, half - margin))
            if not is_water(x, z):
                picked.append((x, z))
        picked = picked or [(0, 0)]

    with open(xml_path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write("<spawnpoints>\n")
        for x, z in picked:
            y = surface_y(x, z) + SPAWN_HEIGHT_OFFSET
            yaw = int(rng.integers(0, 360))
            f.write(f'  <spawnpoint position="{x},{y:.5f},{z}" rotation="0,{yaw},0" />\n')
        f.write("</spawnpoints>\n")

    if len(picked) < count:
        print(f"[Hydrogen2026] WARNING: only placed {len(picked)}/{count} spawnpoints "
              f"after {attempts} attempts.")
    return xml_path


def generate_radiation(world_dir, size):
    """Black RGBA map with a 1px red border marking the radiation zone."""
    out_path = os.path.join(world_dir, "radiation.png")
    rad = np.zeros((size, size, 4), dtype=np.uint8)
    b = RADIATION_BORDER_PX
    rad[:b, :, 0] = 255
    rad[-b:, :, 0] = 255
    rad[:, :b, 0] = 255
    rad[:, -b:, 0] = 255
    Image.fromarray(rad, mode="RGBA").save(out_path)
    return out_path


def generate_water_info(world_dir, seeds=None):
    """
    Flood seeds for the game's water system, in Navezgane's format:
        <WaterSources>
            <Water pos="1855, 77, 1406"/>
        </WaterSources>
    Each seed's y is the surface level; the game floods outward from it. With
    no seeds the file is present and empty, which every shipped world without
    water also has. The terrain generator's water setting used to shape the
    heightmap and stop there, so "Lakes" produced dry hollows.
    """
    out_path = os.path.join(world_dir, "water_info.xml")
    with open(out_path, "w") as f:
        f.write("<WaterSources>\n")
        for x, y, z in seeds or []:
            f.write(f'    <Water pos="{int(x)}, {int(y)}, {int(z)}"/>\n')
        f.write("</WaterSources>\n")
    return out_path


def write_checksums(world_dir):
    """
    checksums.txt maps each file in the world folder to the CRC32 of its bytes.
    Verified against Pregen08k01: zlib.crc32 reproduces the shipped values for
    biomes.png, map_info.xml and spawnpoints.xml exactly.
    """
    out_path = os.path.join(world_dir, "checksums.txt")
    # Skip checksums.txt itself, the UI preview, and any dotfile -- notably the
    # .hydrogen-incomplete marker, which is deleted moments later and would
    # otherwise leave checksums.txt referencing a file that no longer exists.
    names = sorted(
        f for f in os.listdir(world_dir)
        if os.path.isfile(os.path.join(world_dir, f))
        and f not in ("checksums.txt", "dtm_preview.png")
        and not f.startswith(".")
    )
    lines = []
    for name in names:
        with open(os.path.join(world_dir, name), "rb") as fh:
            crc = zlib.crc32(fh.read()) & 0xFFFFFFFF
        lines.append(f"{name}={crc}")
    # checksums.txt lists itself, so seed the entry then rewrite with the real CRC.
    body = "\n".join(lines + ["checksums.txt=0"]) + "\n"
    with open(out_path, "w") as f:
        f.write(body)
    self_crc = zlib.crc32(body.replace("checksums.txt=0\n", "").encode()) & 0xFFFFFFFF
    with open(out_path, "w") as f:
        f.write("\n".join(lines + [f"checksums.txt={self_crc}"]) + "\n")
    return out_path


# ---------------------------------------------------------------------------
# main.ttw -- the world header
# ---------------------------------------------------------------------------
#
# Omitting this file does not fail loudly. A dedicated server logs
#     ERR Opening saved game: FileNotFoundException: .../<world>/main.ttw
#     WRN Failed loading world header file: .../<world>/main.ttw
# then carries on, never emits a single GenWorldFromRaw line -- so the terrain
# is never decoded -- and sits in "still initializing" indefinitely, kicking
# every joiner with "Server is still initializing". Ten minutes in it was still
# refusing connections and ChunkCalc had hung. The world is unplayable.
#
# The file is a 238-byte header. Two independently authored worlds were compared
# byte for byte: North Komewi County (10240 blocks, "V 2.6 (b14)") and
# New-York-Undead-III-SE (7168 blocks, "V 2.1 (b10)"). 204 of 238 bytes are
# identical, and every difference is either the version string or a trailing
# 32-character hex GUID. Nothing in it encodes world size, seed or content --
# two maps of different dimensions carry the same header.
#
# So this is not a format synthesised from guesswork. It is a byte-for-byte copy
# of a header known to load on the target server, with the one clearly variable
# field -- the GUID, length-prefixed 0x20 at the tail -- randomised per world so
# two generated maps are not mistaken for each other.
MAIN_TTW_TEMPLATE_B64 = (
    "dHR3ABYAAAALViAyLjYgKGIxNCkBAAAAAgAAAAYAAAAOAAAAAAAAAAAAAAAAAAAAH4V7"
    "QhAAAAAQAAAAEAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD/"
    "/////////wAAAAA8AAAACgAAAAAAAAAAAAAAAAAAAAAAAADgLgAAAAAAAAAAAAAAAAAA"
    "AAAAAAEAAAAAAAAAAAAAAAcAAAAHAAAABAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAABAAA"
    "ACA0Qjc0NTIzMUFENDJENjRGQUFCRkQ5RTZEM0RBRkU3MQ=="
)

MAIN_TTW_GUID_BYTES = 32


def generate_main_ttw(world_dir, rng=None):
    """Writes main.ttw with a fresh world GUID."""
    import base64
    import random as _random

    data = bytearray(base64.b64decode("".join(MAIN_TTW_TEMPLATE_B64)))
    if data[-MAIN_TTW_GUID_BYTES - 1] != MAIN_TTW_GUID_BYTES:
        raise RuntimeError("main.ttw template is not shaped as expected")

    r = rng or _random.Random()
    guid = "".join(r.choice("0123456789ABCDEF") for _ in range(MAIN_TTW_GUID_BYTES))
    data[-MAIN_TTW_GUID_BYTES:] = guid.encode("ascii")

    out_path = os.path.join(world_dir, "main.ttw")
    with open(out_path, "wb") as f:
        f.write(bytes(data))
    return out_path


def bake_boilerplate(world_dir, world_name, size, height_array=None,
                     water_mask=None, biome_array=None, water_seeds=None,
                     seed=None, avoid=None, near=None, reach=None,
                     start_biome="forest"):
    """
    Writes every world file that is not terrain or prefabs. seed fixes the
    spawnpoints; main.ttw's GUID stays random, since it is the world's
    identity and two worlds from one seed must still be told apart.
    """
    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    generate_map_info(world_dir, world_name, size)
    generate_spawnpoints(world_dir, size, height_array=height_array,
                         water_mask=water_mask, biome_array=biome_array,
                         seed=seed, avoid=avoid, near=near, reach=reach,
                         start_biome=start_biome)
    generate_radiation(world_dir, size)
    generate_water_info(world_dir, water_seeds)
    generate_main_ttw(world_dir)
    write_checksums(world_dir)
    print(f"[Hydrogen2026] Boilerplate written in {time.time() - start:.2f}s.")


if __name__ == "__main__":
    import tempfile
    d = tempfile.mkdtemp(prefix="hydrogen_bp_")
    bake_boilerplate(d, "TestWorld", 1024)
    print("Test output:", d)
