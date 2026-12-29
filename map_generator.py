import numpy as np
from PIL import Image
import time
import os

# Pillow refuses to open images above ~179 megapixels as a decompression-bomb
# guard. A 16384 world is 268 megapixels, so reading our own biomes.png back
# raised DecompressionBombError mid-bake. The guard exists for untrusted input;
# every image here is one we just wrote ourselves. Set at the lowest level so
# every front end and test inherits it rather than each remembering to opt in.
Image.MAX_IMAGE_PIXELS = None

# 7DTD reads biomes.png as exact RGB keys. These five are the ONLY colours that
# appear in the shipped Pregen06k/Pregen08k/Navezgane biome maps -- sampling all
# three finds exactly five distinct values and not one blue pixel.
#
# Two of the previous values were wrong (desert was 255,228,181 and wasteland was
# 255,165,0 -- the CSS "moccasin" and "orange", not the game's), and burnt forest
# was missing entirely despite covering 13-20% of every shipped map.
BIOME_COLORS = {
    "forest": [0, 64, 0],
    "burnt_forest": [186, 0, 255],
    "desert": [255, 228, 119],
    "snow": [255, 255, 255],
    "wasteland": [255, 168, 0],
}

# Orientation. dtm.raw and every array in this program are [z, x] with row 0
# at the SOUTH edge (z = -size/2): sampling Pregen08k01's dtm.raw at its
# spawnpoints and prefabs matches only that way up. The PNG world maps --
# biomes.png, splat3.png, splat4.png -- are stored the other way up, row 0 at
# the NORTH edge. Read north-up, 100% of Pregen08k01/08k02/06k02's splat4
# water lies on ground below its level (60-76% read south-up), the ground
# under their splat3 roads is graded smooth (0.03 blocks of step against
# 0.17), and all 209 vanilla spawnpoints across five worlds fall in forest.
# Everything written to or read from those PNGs goes through north_up().
def north_up(a):
    """Flips a [z, x] array (row 0 south) to image rows (row 0 north), and
    back: the operation is its own inverse."""
    return a[::-1]


# Water is deliberately absent. It is not a biome: no shipped biomes.png contains
# a blue pixel. Water comes from terrain sitting below the water level, so the
# Water Bodies setting shapes the heightmap instead of painting the biome map.
# Writing [0,0,255] here was writing a biome key the game does not define.

# dtm.raw is unsigned 16-bit. Bicubic upscaling overshoots the source range at
# sharp edges (river trenches especially), and a negative float cast to uint16
# wraps to 65535 -- a full-height terrain spike. Everything must be clipped.
DTM_MIN = 0
DTM_MAX = 65535

# Blocks per biome noise cell. Biomes are supposed to be continent-scale: the
# shipped Pregen06k/08k/Navezgane worlds average 5-7 colour transitions per row
# when sampled at 320px. The old divisor of 128 gave a 64-cell grid on an 8192
# map and measured 232 transitions -- confetti, not continents. 2048 blocks per
# cell measures 10, which is the closest match while still scaling a little with
# map size so a 16384 world is not just a bigger version of the same four blobs.
BIOME_CELL_BLOCKS = 2048

# biomes.png is written at 1/BIOME_OUTPUT_DIVISOR of the world size. The shipped
# Pregen06k/08k worlds do exactly this -- an 8192 world carries a 1024x1024
# biome map -- and it matters a great deal at load time: a full-size 16384 biome
# map took the dedicated server 79 SECONDS to decode (GenWorldFromRaw biomes
# took 79323ms) out of a 123 second startup. Biome regions are 2048 blocks
# across, so per-block resolution buys nothing at all.
BIOME_OUTPUT_DIVISOR = 8
BIOME_OUTPUT_MIN = 512

# Downsample factor for deciding where water sits. Larger = fewer, bigger lakes.
WATER_BASIN_BLOCKS = 32

# Share of the map given to lake basins per Water Bodies setting (Ponds,
# Lakes, Rivers & Lakes). Rivers come on top of this. The shipped worlds mark
# 5% (Pregen08k01) to 12.5% (Pregen08k02, Pregen06k02) of the map as water in
# splat4. Rivers & Lakes used to spend most of its 12% on four straight
# trenches; the lakes now keep the Lakes share and the rivers add ~2-3%.
WATER_AREA_SHARE = {1: 0.03, 2: 0.07, 3: 0.07}
WATER_TIE_SEED = 7


def _percentile_thresholds(arr, pcts, max_samples=4_000_000):
    """np.percentile promotes to float64 over the whole array, which costs 2 GB
    on a 16384 map. Thresholds only need the distribution, so subsample."""
    flat = arr.ravel()
    if flat.size > max_samples:
        flat = flat[:: flat.size // max_samples]
    return np.percentile(flat, pcts)


def generate_biomes(world_dir, size=8192, weights=None, height_array=None, water_mode=0,
                    detail_size=None, seed=None):
    """
    Generates an organic, blobby biomes.png by upscaling low-resolution noise.
    height_array and water_mode are accepted for call-compatibility; water is
    terrain, not a biome (see BIOME_COLORS).

    detail_size decouples the noise grid from the output resolution so a small
    preview shows the same blob scale as the full map. Rendering a 320px preview
    with the grid derived from 320 gives a 2x2 grid -- two enormous blobs, which
    tells the user nothing about what an 8192 map will look like.
    """
    if weights is None:
        weights = {k: 2 for k in BIOME_COLORS}

    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    out_path = os.path.join(world_dir, "biomes.png")

    print(f"[Hydrogen2026] Baking {size}x{size} biomes.png (water mode {water_mode})...")

    grid_size = max(4, round((detail_size or size) / BIOME_CELL_BLOCKS))
    rng = np.random.default_rng(seed)
    raw_noise = rng.integers(0, 255, (grid_size, grid_size), dtype=np.uint8)

    # Render at the output resolution directly rather than at map scale and
    # downsampling: it is the same picture, but a 16384 world builds a 2048px
    # biome map from 12 MB of arrays instead of 805 MB.
    out_size = max(min(size, BIOME_OUTPUT_MIN), size // BIOME_OUTPUT_DIVISOR)

    smooth_img = Image.fromarray(raw_noise).resize(
        (out_size, out_size), Image.Resampling.BICUBIC)
    smooth_array = np.array(smooth_img)
    color_map = np.zeros((out_size, out_size, 3), dtype=np.uint8)

    active = {b: w for b, w in weights.items() if w > 0}
    if not active:
        active = {"forest": 1}
    total_weight = sum(active.values())

    # Resolve every percentile boundary in one pass over the subsample.
    bounds, acc = [0.0], 0.0
    for weight in active.values():
        acc += (weight / total_weight) * 100.0
        bounds.append(acc)
    interior = [b for b in bounds[1:-1]]
    cuts = list(_percentile_thresholds(smooth_array, interior)) if interior else []
    edges = [-1.0] + cuts + [256.0]

    for i, biome in enumerate(active):
        mask = (smooth_array > edges[i]) & (smooth_array <= edges[i + 1])
        color_map[mask] = BIOME_COLORS[biome]

    # No water pass: see BIOME_COLORS. Water is terrain below the water level,
    # not a biome colour.

    Image.fromarray(color_map).save(out_path)
    print(f"[Hydrogen2026] biomes.png baked in {time.time() - start:.2f}s "
          f"({out_size}x{out_size} for a {size} world).")
    return out_path


# Landscape/Elevation -> (floor, ceiling, feature_blocks, octaves, persistence,
#                         gamma).
# 256 dtm units per block, so (6000, 40000) spans about 133 blocks.
#
# The bands are calibrated against the shipped worlds. Pregen08k01 sits at a
# median of 48 blocks with 5th/95th percentiles of 26 and 134; Pregen06k01 is
# 48 with 37 and 116. The previous Default band ran 19-176 and, because the
# fractal field is symmetric, put its MEDIAN at 98 blocks -- twice vanilla.
# That matters beyond looks: the world is 256 blocks tall, and a 160-block
# New York tower standing on ground at 98 has its roof clipped by the sky.
#
# gamma skews the field toward the floor (field ** gamma), which is how the
# real distribution is shaped: mostly lowland with a mountainous tail, rather
# than a bell curve centred halfway up the band.
#
# feature_blocks is the size of the LARGEST landform. The previous table stored
# a divisor instead, and had it backwards: Flat used the finest grid, giving a
# 16-block bump every 32 blocks -- terrain that read as television static and
# was the bumpiest setting available, while Extreme was the smoothest. Larger
# feature_blocks now means broader landforms, consistently.
#
# octaves/persistence drive fractal detail. One layer of upscaled noise can only
# ever produce lava-lamp blobs; stacking octaves at halving amplitude and
# doubling frequency is what gives ridgelines, valleys and foothills.
ELEVATION_BANDS = {
    0: (10500, 12500, 3000, 3, 0.35, 1.0),   # Flat:          41-49 blocks
    1: (8500, 18000, 2400, 4, 0.42, 1.2),    # Smooth Hills:  33-70
    2: (6000, 40000, 2000, 5, 0.50, 1.8),    # Default:       23-156, median ~55
    3: (4000, 52000, 1600, 6, 0.55, 2.0),    # Mountainous:   16-203
    4: (2500, 60000, 1300, 6, 0.60, 2.2),    # Extreme:       10-234
}

# Octaves are built at this working resolution and upscaled once. Running every
# octave at 16384 would take minutes; terrain detail finer than a few blocks is
# not meaningful in a heightmap anyway.
FBM_WORK_RES = 2048


def _fbm(work, feature_cells, octaves, persistence, rng):
    """Fractal Brownian motion: stacked noise octaves, 0..1."""
    total = np.zeros((work, work), dtype=np.float32)
    amplitude, norm = 1.0, 0.0
    cells = max(2, feature_cells)
    for _ in range(octaves):
        noise = rng.random((cells, cells), dtype=np.float32)
        layer = np.array(Image.fromarray(noise, mode="F").resize(
            (work, work), Image.Resampling.BICUBIC))
        total += layer * amplitude
        norm += amplitude
        amplitude *= persistence
        cells *= 2
        if cells > work:
            break
    total /= max(norm, 1e-6)
    lo, hi = float(total.min()), float(total.max())
    return (total - lo) / max(hi - lo, 1e-6)


# Landforms: what the noise is shaped into before it becomes heights. Rolling
# is the plain fractal hills every map had; the rest reshape the same field.
# A map asks for each feature by itself (LandformMix), so ranges can come
# without canyons and craters without mesas; the single names here are the
# old one-choice setting, still accepted.
LANDFORMS = ("rolling", "ranges", "mesas", "canyons", "craters", "mixed")
LANDFORM_FEATURES = ("ranges", "mesas", "canyons", "craters")
# Share of the map each region-shaped feature takes, by amount
# (None, A little, Some, Lots).
FEATURE_SHARE = (0.0, 0.15, 0.35, 0.65)
# Craters are scattered, not regional: craters per million blocks, by amount.
CRATER_DENSITY = (0.0, 0.15, 0.4, 1.0)
# How far (in 0..1 region-noise units) one landform fades into the next.
FEATURE_BLEND = 0.05
MESA_STEPS = 5
MESA_RISER = 0.22          # share of each step that is cliff, the rest flat top
CANYON_WIDTH = 0.13        # in ridge-noise units; wider is broader canyons
CANYON_DEPTH = 0.7         # share of the relief a canyon cuts
CRATERS_PER_MBLOCK = 0.4
CRATER_RADIUS = (40, 480)
# Ranges: spacing (blocks) between neighbouring mountain chains.
RANGE_SPACING = 1400
# Region size (blocks) over which one landform gives way to another.
MIXED_REGION_BLOCKS = 3000


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _norm01(a):
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def shape_landform(field, landform, world, feature_cells, octaves, persistence, rng,
                   craters_per_mblock=CRATERS_PER_MBLOCK):
    """
    Reshapes a 0..1 fractal field (work x work, spanning `world` blocks) into
    a landform, still 0..1:

      ranges   ridged noise: long mountain chains with valleys between
      mesas    the hills cut into MESA_STEPS flat-topped tiers with cliffs
      canyons  a high plateau cut by a winding network of narrow canyons
      craters  rolling ground pocked with bowl craters and raised rims

    shape_terrain combines them.
    """
    work = field.shape[0]
    if landform == "rolling":
        return field
    if landform == "ranges":
        cells = max(2, round(world / float(RANGE_SPACING)))
        r = _fbm(work, cells, 3, 0.35, rng)
        crest = 1.0 - np.abs(2.0 * r - 1.0)              # 1 along each chain's spine
        rough = _fbm(work, cells * 4, max(2, octaves - 2), persistence, rng)
        ridge = crest ** 1.15 * (0.75 + 0.25 * rough)
        return _norm01(0.25 * field + 0.75 * ridge)
    if landform == "mesas":
        t = field * MESA_STEPS
        step = np.floor(t)
        frac = t - step
        rise = _smoothstep(1.0 - MESA_RISER, 1.0, frac)
        return _norm01(np.minimum(step + rise, MESA_STEPS) / MESA_STEPS)
    if landform == "canyons":
        n = _fbm(work, max(2, feature_cells * 2), 3, 0.4, rng)
        channel = np.abs(2.0 * n - 1.0)           # 0 along the network's lines
        cut = 1.0 - _smoothstep(0.0, CANYON_WIDTH, channel)
        plateau = 0.6 + 0.4 * field
        return _norm01(plateau * (1.0 - CANYON_DEPTH * cut))
    if landform == "craters":
        out = field.copy()
        count = int(max(1, round(craters_per_mblock * world * world / 1e6)))
        scale = work / float(world)
        yy, xx = np.mgrid[0:work, 0:work]
        lo_r, hi_r = CRATER_RADIUS
        for _ in range(count):
            rb = float(np.exp(rng.uniform(np.log(lo_r), np.log(hi_r))))
            r = rb * scale
            cx, cz = rng.uniform(0, work), rng.uniform(0, work)
            depth = 0.08 + 0.22 * (rb - lo_r) / (hi_r - lo_r)
            ext = int(r * 1.8) + 2
            x0, x1 = max(0, int(cx) - ext), min(work, int(cx) + ext)
            z0, z1 = max(0, int(cz) - ext), min(work, int(cz) + ext)
            if x1 <= x0 or z1 <= z0:
                continue
            d = np.hypot(xx[z0:z1, x0:x1] - cx, yy[z0:z1, x0:x1] - cz) / max(r, 0.5)
            bowl = np.where(d < 1.0, -depth * (1.0 - d * d), 0.0)
            rim = 0.35 * depth * np.exp(-((d - 1.0) / 0.3) ** 2)
            out[z0:z1, x0:x1] += (bowl + rim).astype(np.float32)
        # Clipped, not renormalised: a crater should not lift or flatten the
        # rest of the map around it.
        return np.clip(out, 0.0, 1.0).astype(np.float32)
    raise ValueError(f"unknown landform {landform!r}")


def landform_mix(landform):
    """
    {feature: amount index} for a landform setting: a dict is taken as it is
    (missing features are None); one of the LANDFORMS names is the old
    single choice -- one feature over the whole map, or Mixed, some of
    everything.
    """
    if isinstance(landform, dict):
        return {k: int(landform.get(k, 0) or 0) for k in LANDFORM_FEATURES}
    if landform in (None, "rolling"):
        return {k: 0 for k in LANDFORM_FEATURES}
    if landform == "mixed":
        return {k: 2 for k in LANDFORM_FEATURES}
    if landform in LANDFORM_FEATURES:
        mix = {k: 0 for k in LANDFORM_FEATURES}
        mix[landform] = len(FEATURE_SHARE)   # past the last: the whole map
        return mix
    raise ValueError(f"unknown landform {landform!r}")


def shape_terrain(field, mix, world, feature_cells, octaves, persistence, seed_seq):
    """
    Applies each feature of mix ({feature: amount}) to the rolling field,
    independently: ranges, mesas and canyons each take their share of the
    map in regions of their own, fading into whatever is around them, and
    craters are scattered over the result. Each feature draws from its own
    stream, so turning one on or off leaves the others where they were.
    """
    work = field.shape[0]
    streams = seed_seq.spawn(2 * len(LANDFORM_FEATURES))
    out = field
    cells = max(2, round(world / float(MIXED_REGION_BLOCKS)))
    for i, feat in enumerate(LANDFORM_FEATURES):
        amount = int(mix.get(feat, 0) or 0)
        if amount <= 0:
            continue
        shape_rng = np.random.default_rng(streams[2 * i])
        if feat == "craters":
            density = CRATER_DENSITY[min(amount, len(CRATER_DENSITY) - 1)]
            out = shape_landform(out, "craters", world, feature_cells, octaves,
                                 persistence, shape_rng, craters_per_mblock=density)
            continue
        shaped = shape_landform(field, feat, world, feature_cells, octaves,
                                persistence, shape_rng)
        if amount >= len(FEATURE_SHARE):
            out = shaped
            continue
        share = FEATURE_SHARE[amount]
        region = _fbm(work, cells, 2, 0.4, np.random.default_rng(streams[2 * i + 1]))
        cut = float(np.quantile(region[::4, ::4], 1.0 - share))
        m = _smoothstep(cut - FEATURE_BLEND, cut + FEATURE_BLEND, region)
        out = (out + m * (shaped - out)).astype(np.float32)
    return out


def water_mask_from_height(height_array, water_mode, basin_blocks=None, share=None,
                           local_blocks=None):
    """
    Boolean [z, x] mask of terrain low enough to end up underwater.

    Used to keep POIs off ground that will flood. Basins are area-averaged before
    thresholding so a single low pixel is not treated as a lake: testing the raw
    heightmap per-pixel marked thousands of one-block puddles.

    local_blocks, if set, measures each basin against the ground within
    about that many blocks rather than the whole map, so water collects in
    hollows everywhere -- ponds and tarns -- instead of all in the lowest
    region.
    """
    if share is None:
        share = WATER_AREA_SHARE.get(water_mode, 0.0)
    if height_array is None or share <= 0:
        return np.zeros(np.shape(height_array) if height_array is not None else (0, 0),
                        dtype=bool)
    h = height_array.astype(np.float32)
    span = float(h.max() - h.min())
    if span <= 0:
        return np.zeros(h.shape, dtype=bool)
    norm = (h - h.min()) / span
    size = h.shape[0]
    small = max(8, size // (basin_blocks or WATER_BASIN_BLOCKS))
    basin = Image.fromarray(norm, mode="F").resize((small, small), Image.Resampling.BOX)
    # Mesas and canyon plateaus are dead level over whole regions, and a
    # threshold landing on one of those levels took none of it: lakes on a
    # mesa map came out at a tenth of their share. A faint smooth noise,
    # far below a block, breaks the ties so the share holds on any landform
    # and the lakes on a level tier have natural outlines.
    tie = _fbm(small, max(2, small // 8), 3, 0.5, np.random.default_rng(WATER_TIE_SEED))
    basin = np.asarray(basin, dtype=np.float32) + (tie - 0.5) * 1e-3
    if local_blocks:
        coarse = max(2, size // local_blocks)
        trend = Image.fromarray(basin, mode="F").resize((coarse, coarse), Image.Resampling.BOX)
        basin = basin - np.asarray(trend.resize((small, small), Image.Resampling.BICUBIC))
    basin = Image.fromarray(basin, mode="F")
    basin = np.array(basin.resize((size, size), Image.Resampling.BICUBIC))
    # Threshold by AREA, not by a fraction of the height range: the terrain is
    # skewed toward lowland, so "the lowest 15% of the range" was half the map.
    cut = float(_percentile_thresholds(basin, [100.0 * share])[0])
    return basin < cut


# --------------------------------------------------------------------------
# Water
# --------------------------------------------------------------------------
#
# The game does not infer water from terrain. A generated world carries its
# water in splat4.png: the BLUE channel is the water surface height in blocks
# on every water cell and 0 elsewhere, R, G and A all zero. Every world that
# loads without a water_info.xml does this -- Pregen06k/08k (blue 30 on 1-12%
# of the map, RWG's fixed water height) and the third-party Undead-III maps
# (blue 30 on 42-59%, their sea) -- and the open-source Gnostic map editor
# reads and writes it the same way. Water stands only where the ground is
# below that level.
#
# Navezgane, hand-built, instead ships water_info.xml with 39
# <Water pos="x, y, z"/> flood seeds whose y is the surface level. Both are
# written: splat4 is what RWG worlds use, the seeds cost nothing.
#
# Either way a lake is only a lake if (a) the terrain inside sits below the
# level and (b) every cell on its rim sits above it, or the water escapes
# across the map. carve_water() makes both true by construction, and every
# connected body of water -- a river and the lakes it runs through -- gets
# one level, so no surface steps down into another and drains it.

# Coarse grid used to find lake components; the basin field is smoothed at
# 32-block scale so nothing is lost at 4.
LAKE_LABEL_CELL = 4
# How the game reads these files (from its own code, V3.5): a terrain height h
# is solid up to block floor(h + 0.5), its surface at h + 1; a splat4 level L
# fills every column with water up to and including block L + 1, so the
# water's surface is at L + 2. Bed and bank therefore meet the surface at
# h = L + 1, not L. A player swims in more than ~1.2 blocks of water, slides
# back down ground steeper than 30 degrees and cannot stand on ground steeper
# than 63.8.
#
# Bed height below the level (blocks) against distance from the shore
# (blocks); negative is above the level but still under water. Vanilla's
# water is deep: sampling splat4 against dtm.raw in Pregen08k01/08k02 gives a
# median depth of 22 blocks, 9-12 deep one block out from the shore and
# ~0.3 deeper per block after that, down to 29. Copying that edge made every
# shore a wall: a swimmer came up against ground two to four blocks over
# their head and could not climb out. Starting the bed one block under the
# level and the bank one over it was no better: two blocks of sheer wall at
# every shore, met while swimming. Lakes now shelve from ankle depth, under 30
# degrees until the player is well afloat, and reach vanilla's depth in the
# middle.
LAKE_DEPTH_KNOTS = ((1, -0.2), (2, 0.05), (3, 0.4), (6, 1.9), (8, 3.4), (16, 11.0),
                    (30, 19.0), (45, 22.0))
# Rivers are for crossing: shallow at the banks and a few blocks in the
# channel, deepening only on the widest.
# The same as a lake for the first 6 blocks, so there is no ledge where the two
# meet.
RIVER_DEPTH_KNOTS = ((1, -0.2), (2, 0.05), (3, 0.4), (6, 1.9), (10, 3.7), (16, 5.5))
LAKE_MIN_DEPTH = min(LAKE_DEPTH_KNOTS[0][1], RIVER_DEPTH_KNOTS[0][1])
LAKE_MAX_DEPTH = LAKE_DEPTH_KNOTS[-1][1]
LAKE_EROSION_STEPS = LAKE_DEPTH_KNOTS[-1][0]
# Flood seeds are laid on a grid across each lake so a large one is filled
# from many points, as Navezgane's are (4-5 seeds per lake).
LAKE_SEED_SPACING = 96
LAKE_SEEDS_MAX = 200
# A lake whose surface would sit below this is dropped rather than carved to
# bedrock.
LAKE_MIN_LEVEL = 4


def _label_runs(mask):
    """
    Connected-component labels (4-connected) for a 2-D bool mask, without
    scipy. Rows are split into runs, runs are unioned with the runs they
    touch on the row above. A smooth basin mask has ~10 runs per row, so
    this is a few tens of thousands of Python operations even at 16384.
    Returns (labels int32 array, count).
    """
    n_rows, n_cols = mask.shape
    parent = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs_by_row = []
    for r in range(n_rows):
        row = mask[r]
        if not row.any():
            runs_by_row.append([])
            continue
        padded = np.concatenate(([False], row, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        starts, ends = edges[0::2], edges[1::2]
        runs = []
        prev = runs_by_row[r - 1] if r else []
        for a, b in zip(starts, ends):
            idx = len(parent)
            parent.append(idx)
            for pa, pb, pidx in prev:
                if pa < b and a < pb:
                    union(idx, pidx)
            runs.append((int(a), int(b), idx))
        runs_by_row.append(runs)

    roots = {}
    labels = np.zeros(mask.shape, dtype=np.int32)
    for r, runs in enumerate(runs_by_row):
        for a, b, idx in runs:
            root = find(idx)
            lab = roots.setdefault(root, len(roots) + 1)
            labels[r, a:b] = lab
    return labels, len(roots)


def _dilate8(m):
    out = m.copy()
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    out[1:, 1:] |= m[:-1, :-1]
    out[1:, :-1] |= m[:-1, 1:]
    out[:-1, 1:] |= m[1:, :-1]
    out[:-1, :-1] |= m[1:, 1:]
    return out


def _erode4(m):
    out = m.copy()
    out[1:, :] &= m[:-1, :]
    out[:-1, :] &= m[1:, :]
    out[:, 1:] &= m[:, :-1]
    out[:, :-1] &= m[:, 1:]
    out[0, :] = out[-1, :] = False
    out[:, 0] = out[:, -1] = False
    return out


# --------------------------------------------------------------------------
# Rivers (Rivers & Lakes only)
# --------------------------------------------------------------------------
#
# Rivers used to be four straight lines from edge to edge, cut to one fixed
# floor 12 blocks below the lowest terrain whatever they crossed. Every lake
# they touched became one body of water whose level was set by the trench, so
# on an 8192 map 200 of 255 flood seeds sat at y=10 -- lakes 40 blocks down
# at the bottom of cliffs, carved to bedrock. A river now follows the valleys
# from one side of the map to the other, its banks are graded back to the
# land, and it shares one level with every lake it runs through.

# Rivers are routed on this many cells across the map, whatever its size, so a
# preview and the full map route the same way.
RIVER_GRID = 256
# Half-width of the water, in blocks, drawn per river.
RIVER_HALF_WIDTH = (9.0, 15.0)
# How steeply the banks climb back to the land (blocks up per block out), and
# how far out a bank may be cut at most. At 1.5 a bank was a staircase of
# jumps; one up for two across is a walk.
RIVER_BANK_SLOPE = 0.5
RIVER_MAX_BANK = 96
# A river never runs more than this many blocks below the ground it passes
# through. Its level is the lowest ground on its course, so one that crossed
# a ridge cut a gorge through it; where the ground rises further than this
# the river ends, and goes on past the ridge as a river of its own.
RIVER_MAX_CUT = 40
# A stretch shorter than this share of the map's width is not kept.
RIVER_MIN_RUN = 1.0 / 6
# The river's surface sits this far below the lowest ground on its course.
RIVER_FREEBOARD = 2
# Routing: how much more a cell costs per unit of normalised height (so the
# route keeps to the valleys), and how much low-frequency noise bends it.
RIVER_HEIGHT_COST = 14.0
RIVER_MEANDER = 0.8
# A river that comes within this many routing cells of one already laid
# joins it at the nearest point. A cost penalty for running close instead
# held rivers exactly that far apart down the same valley.
RIVER_JOIN_CELLS = 5


def river_count(size, scale=1.0):
    """Rivers per map: 2 on 4096, 4 on 8192, 6 on 12288 and up -- vanilla's
    rwgmixer.xml asks 3-10 (default 6) of a large world -- times scale."""
    if scale <= 0:
        return 0
    return int(max(1, round(scale * min(6, max(2, round(size / 2048))))))


# Lakes, rivers and their shapes, as the GUI asks for them.
LAKE_SHARES = (0.0, 0.03, 0.07, 0.12)          # None, Few, Default, Many
# Lake size: (basin smoothing, blocks; local reach, blocks or None). Ponds
# gather in hollows all over the map, big lakes in its lowest regions.
LAKE_SIZES = ((16, 600), (32, 2000), (64, None))   # Ponds, Mixed sizes, Big lakes
RIVER_SCALES = (0.0, 0.5, 1.0, 2.0)            # None, Few, Default, Many
RIVER_WIDTHS = ((3.0, 6.0), (9.0, 15.0), (18.0, 28.0))   # Creeks, Default, Wide
RIVER_MEANDERS = (0.25, 0.8, 2.5)              # Direct, Winding, Very winding


class WaterPlan:
    """What water a map gets: share of the map under lakes and how big each
    lake is (basin_blocks: the scale the basins are smoothed at), how many
    rivers (a multiple of river_count), how wide, how much they wander."""

    def __init__(self, lake_share=0.07, basin_blocks=WATER_BASIN_BLOCKS, rivers=1.0,
                 river_width=RIVER_HALF_WIDTH, meander=RIVER_MEANDER, local_blocks=None):
        self.lake_share = float(lake_share)
        self.basin_blocks = int(basin_blocks)
        self.local_blocks = local_blocks
        self.rivers = float(rivers)
        self.river_width = tuple(river_width)
        self.meander = float(meander)

    @classmethod
    def from_mode(cls, water_mode):
        """The old single Water setting: None, Ponds only, Lakes, Rivers & Lakes."""
        return cls(lake_share=WATER_AREA_SHARE.get(water_mode, 0.0),
                   rivers=1.0 if water_mode == 3 else 0.0)

    @classmethod
    def from_choices(cls, lakes=2, lake_size=1, rivers=2, river_width=1, course=1):
        """From the GUI's indices into the tables above."""
        def at(table, i, default):
            return table[i] if 0 <= i < len(table) else table[default]
        basin, local = at(LAKE_SIZES, lake_size, 1)
        return cls(lake_share=at(LAKE_SHARES, lakes, 2),
                   basin_blocks=basin, local_blocks=local,
                   rivers=at(RIVER_SCALES, rivers, 2),
                   river_width=at(RIVER_WIDTHS, river_width, 1),
                   meander=at(RIVER_MEANDERS, course, 1))

    def __repr__(self):
        return (f"WaterPlan(lakes={self.lake_share:.0%}, basin={self.basin_blocks}, "
                f"local={self.local_blocks}, "
                f"rivers=x{self.rivers:g}, width={self.river_width}, "
                f"meander={self.meander:g})")


def _route_river(coarse, rng, avoid=None, meander=RIVER_MEANDER):
    """
    Cheapest path across `coarse` (normalised heights, n x n) from a point on
    one edge to a point on the opposite edge, where a cell costs more the
    higher it is. Returns a list of (col, row) cells.
    """
    import heapq
    n = coarse.shape[0]
    noise = _fbm(n, max(2, n // 24), 3, 0.5, rng)
    cost = (1.0 + RIVER_HEIGHT_COST * coarse + meander * noise).astype(np.float64)
    # Ends are drawn clear of `avoid` (rivers already laid): a river starting
    # beside another joined it at once and was thrown away, and each wasted
    # route costs most of a second.
    for _ in range(32):
        a = int(rng.integers(n // 10, n - n // 10))
        b = int(rng.integers(n // 10, n - n // 10))
        if rng.random() < 0.5:
            start, goal = (0, a), (n - 1, b)          # west to east
        else:
            start, goal = (a, 0), (b, n - 1)          # north to south
        if avoid is None or not (avoid[start[1], start[0]] or avoid[goal[1], goal[0]]):
            break
    best = np.full((n, n), np.inf)
    came = {}
    best[start[1], start[0]] = 0.0
    heap = [(0.0, start)]
    steps = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.41421), (1, -1, 1.41421), (-1, 1, 1.41421), (-1, -1, 1.41421))
    while heap:
        f, cur = heapq.heappop(heap)
        if cur == goal:
            break
        cx, cz = cur
        g = best[cz, cx]
        if f > g + max(abs(goal[0] - cx), abs(goal[1] - cz)) + 1e-6:
            continue   # stale: a cheaper way here was queued after this one
        for dx, dz, d in steps:
            nx, nz = cx + dx, cz + dz
            if nx < 0 or nz < 0 or nx >= n or nz >= n:
                continue
            ng = g + d * 0.5 * (cost[cz, cx] + cost[nz, nx])
            if ng < best[nz, nx]:
                best[nz, nx] = ng
                came[(nx, nz)] = cur
                h = max(abs(goal[0] - nx), abs(goal[1] - nz))
                heapq.heappush(heap, (ng + h, (nx, nz)))
    if goal not in came:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(came[path[-1]])
    path.reverse()
    return path


def _chaikin(points, rounds=3):
    """Corner-cutting smoothing; the ends stay put."""
    pts = [tuple(map(float, p)) for p in points]
    for _ in range(rounds):
        if len(pts) < 3:
            break
        out = [pts[0]]
        for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
            out.append((0.75 * x0 + 0.25 * x1, 0.75 * z0 + 0.25 * z1))
            out.append((0.25 * x0 + 0.75 * x1, 0.25 * z0 + 0.75 * z1))
        out.append(pts[-1])
        pts = out
    return pts


def _band_distance(size, line, max_d):
    """uint8 [z, x] distance (blocks, rounded) from the polyline out to max_d;
    255 beyond. line is in image coordinates."""
    from PIL import ImageDraw
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    ends = (line[0], line[-1])
    for k in range(int(max_d), -1, -1):
        draw.line(line, fill=k, width=2 * k + 1, joint="curve")
        # Round caps: a river that ends inside the map (where a ridge broke
        # it) would otherwise stop its banks in a flat wall.
        for x, z in ends:
            draw.ellipse((x - k, z - k, x + k, z + k), fill=k)
    d = np.array(img)
    # Wide lines meeting at the polyline's joints leave gaps a few pixels
    # across that only a wider line (or none) reached, so they read as far
    # from the river and kept their height: pillars and walls standing in
    # the middle of a bank. Nothing is more than a block further than its
    # nearest neighbour; that is enforced, tile by tile where it is broken.
    def fix(a):
        near = (255 - _max3(255 - a)).astype(np.int16) + 1
        return (a > near) & (near <= max_d)
    t = 256
    for _ in range(8):
        bad = fix(d)
        if not bad.any():
            break
        zs, xs = np.nonzero(bad)
        for tz, tx in set(zip((zs // t).tolist(), (xs // t).tolist())):
            z0, x0 = max(0, tz * t - 16), max(0, tx * t - 16)
            sub = d[z0:tz * t + t + 16, x0:tx * t + t + 16]
            for _ in range(64):
                near = (255 - _max3(255 - sub)).astype(np.int16) + 1
                over = (sub > near) & (near <= max_d)
                if not over.any():
                    break
                sub[over] = near[over]
    return d


def carve_rivers(height, rng, count=None, lakes=None, half_width=RIVER_HALF_WIDTH,
                 meander=RIVER_MEANDER):
    """
    Cuts `count` rivers into height (uint16 [z, x], in place) and returns the
    bool [z, x] mask of river water. Each river's channel is cut below the
    lowest ground on its course and its banks graded up at RIVER_BANK_SLOPE,
    so the water is held in; carve_water then sets the final level and bed
    with the lakes.

    Every river's level is taken from the terrain as it was before any river
    was cut, and not from inside the lakes (bool [z, x]) it runs through:
    reading it from ground an earlier river had already carved stepped each
    river below the last, and reading it from a lake's floor drained the lake.
    """
    size = height.shape[0]
    count = river_count(size) if count is None else count
    n = min(RIVER_GRID, size)
    c = size // n
    blocks = height[:n * c, :n * c].reshape(n, c, n, c)
    coarse = blocks.mean(axis=(1, 3), dtype=np.float32)
    floor = blocks.min(axis=(1, 3)).astype(np.float32) / 256.0
    if lakes is not None and lakes.any():
        wet = lakes[:n * c, :n * c].reshape(n, c, n, c).any(axis=(1, 3))
        floor[wet] = np.inf
    lo, hi = float(coarse.min()), float(coarse.max())
    norm = (coarse - lo) / max(hi - lo, 1e-6)
    scale = size / 8192.0
    plans = []
    laid = []          # (col, row) cells of every river laid so far
    joined = np.zeros((n, n), dtype=bool)
    made = 0
    for _ in range(count * 3):
        if made >= count:
            break
        path = _route_river(norm, rng, joined, meander)
        if not path:
            continue
        # A river that nears one already laid joins it there, as a
        # tributary, rather than running alongside it down the same valley.
        for i, (x, z) in enumerate(path):
            if joined[z, x]:
                if i < n // 5:
                    path = None
                    break
                old = np.asarray(laid)
                k = int(np.argmin((old[:, 0] - x) ** 2 + (old[:, 1] - z) ** 2))
                path = path[:i + 1] + [tuple(int(v) for v in old[k])]
                break
        if not path:
            continue
        cols = np.array([p[0] for p in path])
        rows = np.array([p[1] for p in path])
        course = floor[rows, cols]
        dry = np.isfinite(course)
        if not dry.any():
            continue
        # Stretches of the course low enough to hold a river without a
        # gorge. Cells inside a lake are always fine: the river crosses it.
        low = ~dry | (course <= float(course[dry].min()) + RIVER_MAX_CUT)
        runs, i = [], 0
        while i < len(path):
            if not low[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(path) and low[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        hw = float(rng.uniform(*half_width)) * max(0.5, scale ** 0.5)
        kept = False
        for i, j in runs:
            if j - i + 1 < max(4, int(n * RIVER_MIN_RUN)):
                continue
            seg = path[i:j + 1]
            sc = course[i:j + 1]
            sc = sc[np.isfinite(sc)]
            if sc.size == 0:
                continue
            level = int(sc.min()) - RIVER_FREEBOARD
            if level < LAKE_MIN_LEVEL:
                continue
            kept = True
            laid.extend(seg)
            pts = _simplify_cells(seg, 1.0)
            pts = [((x + 0.5) * c, (z + 0.5) * c) for x, z in pts]
            if len(pts) < 2:
                continue
            # Run the ends off the map so the river does not stop at a wall.
            for end, nxt, cell in ((0, 1, seg[0]), (-1, -2, seg[-1])):
                if cell[0] in (0, n - 1) or cell[1] in (0, n - 1):
                    (x0, z0), (x1, z1) = pts[end], pts[nxt]
                    pts[end] = (x0 - (x1 - x0) * 4, z0 - (z1 - z0) * 4)
            plans.append((_chaikin(pts, 3), hw, level))
        if not kept:
            continue
        made += 1
        mark = np.zeros((n, n), dtype=bool)
        mark[rows[low], cols[low]] = True
        for _ in range(RIVER_JOIN_CELLS):
            mark = _dilate8(mark)
        joined |= mark

    rivers = np.zeros(height.shape, dtype=bool)
    for line, hw, level in plans:
        dist = _band_distance(size, line, int(hw + RIVER_MAX_BANK))
        zs, xs = np.nonzero(dist < 255)
        if zs.size == 0:
            continue
        d = dist[zs, xs].astype(np.float32)
        del dist
        ground = height[zs, xs].astype(np.float32)
        target = np.where(d < hw, level - RIVER_DEPTH_KNOTS[0][1],
                          level + 1 + (d - hw) * RIVER_BANK_SLOPE) * 256.0
        # The outer third of the bank fades back into the land, so a valley
        # wall higher than the bank reaches is not left as a cliff.
        keep = np.clip((hw + RIVER_MAX_BANK - d) / (RIVER_MAX_BANK / 3.0), 0.0, 1.0)
        cut = np.maximum(ground - np.clip(target, 0, 65535), 0.0) * keep
        height[zs, xs] = (ground - cut).astype(np.uint16)
        wet = d < hw
        rivers[zs[wet], xs[wet]] = True
    return rivers


def _simplify_cells(path, tolerance):
    """Douglas-Peucker on grid cells, iteratively (a river path can be long)."""
    if len(path) < 3:
        return list(path)
    keep = np.zeros(len(path), dtype=bool)
    keep[0] = keep[-1] = True
    pts = np.asarray(path, dtype=np.float64)
    stack = [(0, len(path) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        norm = float(np.hypot(*ab))
        seg = pts[i + 1:j] - a
        if norm:
            dd = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / norm
        else:
            dd = np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(dd))
        if dd[k] > tolerance:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return [tuple(p) for p in pts[keep]]


# Shore distance is exact out to this many blocks; beyond it, where depth
# changes by a fraction of a block per block, it is measured on a grid this
# much coarser. Eroding a map-wide river system 45 times at full resolution
# took ten seconds on an 8192 map.
SHORE_EXACT = 8
# The bed follows the depth table exactly this far out, hollows filled in;
# further out it is only ever cut deeper.
SHELF_WIDTH = 8
SHORE_COARSE = 4


def _erode_open(m):
    """4-neighbour erosion that takes everything outside the array as set."""
    out = m.copy()
    out[1:] &= m[:-1]
    out[:-1] &= m[1:]
    out[:, 1:] &= m[:, :-1]
    out[:, :-1] &= m[:, 1:]
    return out


def _shore_distance(comp):
    """Blocks from each water cell to the nearest dry cell (4-connected),
    capped at LAKE_EROSION_STEPS + 1. Water that reaches the side of comp runs
    off the map there, which is not shore. The cells along that side are still
    beside whatever dry ground is on it: counting them all as open water cut
    the lake's full depth against the bank at the map's edge."""
    dist = np.zeros(comp.shape, dtype=np.int16)
    cur = comp
    for k in range(1, SHORE_EXACT + 1):
        nxt = _erode_open(cur)
        dist[cur & ~nxt] = k
        cur = nxt
        if not cur.any():
            return dist
    f = SHORE_COARSE
    zn, xn = -(-comp.shape[0] // f), -(-comp.shape[1] // f)
    pad = np.pad(comp, ((0, zn * f - comp.shape[0]), (0, xn * f - comp.shape[1])), mode="edge")
    small = pad.reshape(zn, f, xn, f).all(axis=(1, 3))
    sd = np.zeros(small.shape, dtype=np.int16)
    cur_s = small
    steps = -(-(LAKE_EROSION_STEPS + 1) // f) + 1
    for k in range(1, steps + 1):
        nxt = _erode_open(cur_s)
        sd[cur_s & ~nxt] = k
        cur_s = nxt
        if not cur_s.any():
            break
    sd[cur_s] = steps + 1
    far = np.repeat(np.repeat(sd, f, axis=0), f, axis=1)[:comp.shape[0], :comp.shape[1]]
    far = np.maximum(SHORE_EXACT + 1, far.astype(np.int32) * f - f // 2)
    dist[cur] = np.minimum(far[cur], LAKE_EROSION_STEPS + 1)
    return dist


# Every shore is graded so that wherever a player comes out of the water they
# can walk up the bank: ground beside water is cut to SHORE_LIP above its level
# (level with the surface, and solid high enough to hold the water in), and
# each ring further out may rise only so far above the ring inside it --
# SHORE_RAMP_SLOPE for the first SHORE_FULL blocks, then steeper, up to
# SHORE_MAX_SLOPE by SHORE_RAMP. The ramp follows the ground and stops cutting
# wherever it meets it. Where a wall still stands over it at SHORE_RAMP it goes
# on up until it reaches the top (SHORE_REACH at most): letting it steepen to
# a canyon wall's own pitch instead walled in a quarter of the shore of a map
# with canyons.
SHORE_RAMP = 48
SHORE_FULL = 16
SHORE_LIP = 0.6
SHORE_RAMP_SLOPE = 0.5
SHORE_MAX_SLOPE = 0.95         # under 45 degrees; the game's limit is 63.8
SHORE_REACH = 256


def _max3(a):
    """3x3 maximum filter."""
    h = a.copy()
    np.maximum(h[:, 1:], a[:, :-1], out=h[:, 1:])
    np.maximum(h[:, :-1], a[:, 1:], out=h[:, :-1])
    v = h.copy()
    np.maximum(v[1:], h[:-1], out=v[1:])
    np.maximum(v[:-1], h[1:], out=v[:-1])
    return v


def _grade_shores(height, levels, reach=SHORE_RAMP, full=SHORE_FULL,
                  slope=SHORE_RAMP_SLOPE, steepest=SHORE_MAX_SLOPE):
    """
    Cuts the land around water (levels, uint8 [z, x], 0 on land) down to a
    walkable ramp, in place, ring by ring outward from the water. A cell k
    blocks out is held to its lowest already-graded neighbour plus the
    ring's slope, and never below SHORE_LIP above the highest water within k
    blocks, so every cell beside a body of water stays above it: the ramp
    opens no gap for water to spill through. Only ever lowers ground.

    Works on the rings alone (a few cells wide each), not the whole map.
    """
    wet = levels > 0
    if not wet.any():
        return
    rise = [0.0] + [slope if k <= full else
                    slope + (steepest - slope) * min(1.0, (k - full) / float(reach - full))
                    for k in range(1, SHORE_REACH + 1)]
    nz, nx = levels.shape
    w = nx + 2
    # Padded by one cell all round, flat; the border counts as done so no
    # ring ever steps off the map.
    lev = np.zeros((nz + 2, w), dtype=np.uint8)
    lev[1:-1, 1:-1] = levels
    lev = lev.ravel()
    ramp = np.full(lev.shape, 65535, dtype=np.uint16)
    done = np.ones((nz + 2, w), dtype=bool)
    done[1:-1, 1:-1] = wet
    done = done.ravel()
    offs = np.array([-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1], dtype=np.int64)
    shore = wet & _dilate8(~wet)
    zs, xs = np.nonzero(shore)
    front = (zs + 1).astype(np.int64) * w + (xs + 1)
    flat_h = height.reshape(-1)
    for k in range(1, SHORE_REACH + 1):
        cand = (front[:, None] + offs[None, :]).ravel()
        cand = np.unique(cand[~done[cand]])
        if cand.size == 0:
            break
        around = cand[:, None] + offs[None, :]
        level = lev[around].max(axis=1)
        floor = (level.astype(np.float32) + SHORE_LIP) * 256.0
        if k == 1:
            cap = floor
        else:
            below = ramp[around].min(axis=1).astype(np.float32)
            cap = np.maximum(floor, below + rise[k] * 256.0)
        inner = (cand // w - 1) * nx + (cand % w - 1)
        ground = flat_h[inner]
        got = np.minimum(ground.astype(np.float32), cap).astype(np.uint16)
        ramp[cand] = got
        if k > 1:
            # Once more against the ring itself: a neighbour on the same ring
            # may sit lower (a river bank already cut it).
            side = ramp[around].min(axis=1).astype(np.float32) + rise[k] * 256.0
            got = np.minimum(got, np.maximum(floor, side)).astype(np.uint16)
            ramp[cand] = got
        flat_h[inner] = got
        lev[cand] = level
        done[cand] = True
        # Past the ramp proper, on only where there is still a wall to climb.
        front = cand if k < reach else cand[got < ground]


# Water beside a causeway is made shallow this far out: a shelf like any other
# shore's, then a slope down to the bed the lake already had.
SHELF_REACH = 20
SHELF_DROP = 2.0


def shelve_beside(height, levels, dry):
    """
    Raises the bed beside new dry ground (dry, bool [z, x]) into a shelf a
    swimmer can stand on and walk out of, in place. A causeway laid through
    the middle of a lake otherwise rises sheer from the lake's full depth.
    Only ever raises water cells, and never out of the water.
    """
    size_z, size_x = height.shape
    front = np.flatnonzero((dry & _dilate8(levels > 0)).ravel())
    if front.size == 0:
        return
    flat_h, flat_l = height.reshape(-1), levels.reshape(-1)
    seen = np.zeros(flat_h.size, dtype=bool)
    d = np.array([k[0] for k in LAKE_DEPTH_KNOTS], dtype=np.float32)
    v = np.array([k[1] for k in LAKE_DEPTH_KNOTS], dtype=np.float32)
    for k in range(1, SHELF_REACH + 1):
        z, x = np.divmod(front, size_x)
        near = np.concatenate([(front - size_x)[z > 0], (front + size_x)[z < size_z - 1],
                               (front - 1)[x > 0], (front + 1)[x < size_x - 1]])
        near = np.unique(near[(flat_l[near] > 0) & ~seen[near]])
        if near.size == 0:
            return
        seen[near] = True
        below = np.interp(min(k, SHELF_WIDTH), d, v) + SHELF_DROP * max(0, k - SHELF_WIDTH)
        shelf = np.maximum((flat_l[near] - below) * 256.0, 0.0)
        flat_h[near] = np.maximum(flat_h[near], shelf.astype(np.uint16))
        front = near


def carve_water(height, water_mode, basin_blocks=None, seed=None, plan=None):
    """
    Turns the basin mask, and on Rivers & Lakes the rivers, into water the
    game will actually fill.

    height (uint16 [z, x], dtm units) is modified in place. Returns
    (mask, seeds, levels): mask is the bool [z, x] water mask for the packer
    and the overview; seeds is a list of (x, y, z) world-coordinate flood
    seeds for water_info.xml, y being the surface level in blocks; levels is
    the uint8 [z, x] surface level of every water cell (0 on land), which is
    splat4's blue channel.

    For each connected body of water the surface level is one block below the
    lowest point of its rim, so water cannot spill; the bed is then carved
    below that level along LAKE_DEPTH_KNOTS (RIVER_DEPTH_KNOTS in a river),
    shallow at the shore and deep in the middle, and the shore graded so it
    can be walked out of.

    plan (WaterPlan) says how much water and of what shape; without one it
    follows water_mode, the old single setting.
    """
    plan = plan or WaterPlan.from_mode(water_mode)
    mask = water_mask_from_height(height, water_mode, basin_blocks or plan.basin_blocks,
                                  share=plan.lake_share, local_blocks=plan.local_blocks)
    lakes = mask.copy() if plan.rivers > 0 else None
    river = None
    if plan.rivers > 0:
        rng = np.random.default_rng(seed)
        river = carve_rivers(height, rng, count=river_count(height.shape[0], plan.rivers),
                             lakes=mask, half_width=plan.river_width, meander=plan.meander)
        mask |= river
    levels = np.zeros(height.shape, dtype=np.uint8)
    if not mask.any():
        return mask, [], levels

    size = height.shape[0]
    half = size // 2
    c = LAKE_LABEL_CELL
    coarse = mask.reshape(size // c, c, size // c, c).any(axis=(1, 3))
    labels, count = _label_runs(coarse)
    seeds = []
    kept = 0
    knot_d = np.array([k[0] for k in LAKE_DEPTH_KNOTS], dtype=np.float32)
    knot_v = np.array([k[1] for k in LAKE_DEPTH_KNOTS], dtype=np.float32)
    river_d = np.array([k[0] for k in RIVER_DEPTH_KNOTS], dtype=np.float32)
    river_v = np.array([k[1] for k in RIVER_DEPTH_KNOTS], dtype=np.float32)

    for lab in range(1, count + 1):
        rows, cols = np.nonzero(labels == lab)
        if rows.size == 0:
            continue
        # Bounding box at full resolution, with a one-cell margin for the rim.
        z0 = max(0, int(rows.min()) * c - 1)
        z1 = min(size, (int(rows.max()) + 1) * c + 1)
        x0 = max(0, int(cols.min()) * c - 1)
        x1 = min(size, (int(cols.max()) + 1) * c + 1)
        sub = np.zeros((z1 - z0, x1 - x0), dtype=bool)
        member = (labels[rows.min():rows.max() + 1, cols.min():cols.max() + 1] == lab)
        up = np.repeat(np.repeat(member, c, axis=0), c, axis=1)
        uz0, ux0 = int(rows.min()) * c - z0, int(cols.min()) * c - x0
        sub[uz0:uz0 + up.shape[0], ux0:ux0 + up.shape[1]] = up
        comp = sub & mask[z0:z1, x0:x1]
        if not comp.any():
            continue
        h = height[z0:z1, x0:x1]
        ring = _dilate8(comp) & ~comp
        if not ring.any():
            mask[z0:z1, x0:x1][comp] = False
            continue
        level = int(h[ring].min()) // 256 - 1
        if level < LAKE_MIN_LEVEL:
            mask[z0:z1, x0:x1][comp] = False
            continue
        level = min(level, 255)

        # Distance to the shore, in blocks. comp has a dry margin on every
        # side that is not the map's own edge.
        dist = _shore_distance(comp)
        # Only the water cells: a river system spans the whole map, and full
        # float32 depth and bed arrays over its bounding box cost 2 GB at 16384.
        cz, cx = np.nonzero(comp)
        d = dist[cz, cx]
        depth = np.interp(d, knot_d, knot_v).astype(np.float32)
        if river is not None:
            # River channel outside the lakes: shallow enough to wade.
            in_river = (river[z0:z1, x0:x1][cz, cx] & ~lakes[z0:z1, x0:x1][cz, cx])
            if in_river.any():
                depth[in_river] = np.interp(d[in_river], river_d, river_v)
        bed = np.maximum(level - depth, 1.0) * 256.0
        # Close to the shore the bed is the shelf exactly, filled where a
        # natural hollow or a river's cut had left a drop.
        shelf = d <= SHELF_WIDTH
        bed = np.where(shelf, bed, np.minimum(h[cz, cx].astype(np.float32), bed))
        h[cz, cx] = bed.astype(np.uint16)
        levels[z0:z1, x0:x1][cz, cx] = level
        del depth, bed, shelf

        # Flood seeds: a grid across the interior, or the single deepest cell.
        keep = d >= 3
        zs, xs = cz[keep], cx[keep]
        on_grid = (((zs + z0) % LAKE_SEED_SPACING == LAKE_SEED_SPACING // 2)
                   & ((xs + x0) % LAKE_SEED_SPACING == LAKE_SEED_SPACING // 2))
        picked = list(zip(xs[on_grid].tolist(), zs[on_grid].tolist()))
        if not picked:
            flat = int(np.argmax(dist))
            picked = [(flat % comp.shape[1], flat // comp.shape[1])]
        for x, z in picked[:LAKE_SEEDS_MAX]:
            seeds.append((int(x + x0 - half), int(level), int(z + z0 - half)))
        kept += 1

    _grade_shores(height, levels)
    print(f"[Hydrogen2026] Water: {kept} bodies, {len(seeds)} flood seeds, "
          f"{100.0 * mask.mean():.1f}% of the map.")
    return mask, seeds, levels


def generate_heightmap(world_dir, size=8192, water_mode=0, elev_mode=2,
                       detail_size=None, preview_dir=None, seed=None, landform="rolling"):
    # landform: a LANDFORMS name or a {feature: amount} mix (landform_mix).
    """
    Generates the 16-bit dtm.raw heightmap: the dry land only. Lakes and
    rivers are cut into it afterwards by carve_water, which needs the
    full-resolution ground to grade their banks; water_mode is accepted for
    call-compatibility.

    The same seed gives the same terrain. The noise grids depend on the world
    size (detail_size), not the output resolution, so a small preview drawn
    with the full map's seed and detail_size shows the same landforms.
    """
    rng = np.random.default_rng(seed)
    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    out_path = os.path.join(world_dir, "dtm.raw")
    # The preview is a UI artefact, not a world file. Writing it into the world
    # folder left a 68 MB dtm_preview.png sitting among the real files, which
    # the game does not expect and which no shipped world contains.
    if preview_dir is None:
        preview_dir = world_dir
    os.makedirs(preview_dir, exist_ok=True)
    png_path = os.path.join(preview_dir, "dtm_preview.png")

    floor, ceiling, feature_blocks, octaves, persistence, gamma = ELEVATION_BANDS.get(
        elev_mode, ELEVATION_BANDS[2])
    world = detail_size or size
    print(f"[Hydrogen2026] Baking {size}x{size} dtm.raw "
          f"(elevation {floor}-{ceiling}, ~{(ceiling - floor) / 256:.0f} blocks, "
          f"{octaves} octaves, {feature_blocks}-block landforms)...")

    work = min(size, FBM_WORK_RES)
    # Cells across the world so that each cell spans feature_blocks. Writing
    # this the other way up made the first octave larger than the working
    # resolution, so it downsampled into pure noise and the loop broke out
    # after one layer -- every setting rendered as flat grey static.
    feature_cells = max(2, round(world / float(feature_blocks)))
    field = _fbm(work, feature_cells, octaves, persistence, rng) ** gamma
    mix = landform_mix(landform)
    if any(mix.values()):
        # Their own streams, so Rolling stays the same world it always was for
        # a seed, and a preview at low resolution (where _fbm stops early and
        # draws fewer numbers) still matches the full bake's landforms.
        field = shape_terrain(field, mix, world, feature_cells, octaves, persistence,
                              rng.bit_generator.seed_seq)
    raw_noise = (floor + field * (ceiling - floor)).astype(np.float32)

    smooth_img = Image.fromarray(raw_noise, mode="F").resize(
        (size, size), Image.Resampling.BICUBIC
    )
    smooth_float = np.array(smooth_img)

    # Clip BEFORE the cast, and clip to the *source* elevation band rather than
    # the full uint16 range. Bicubic ringing overshoots on both sides of a sharp
    # edge: undershoot below zero wraps to 65535 on cast (a full-height wall along
    # every riverbank), and overshoot above the source ceiling produces spikes that
    # are in-range but still not terrain anybody asked for.
    lo = max(DTM_MIN, float(raw_noise.min()))
    hi = min(DTM_MAX, float(raw_noise.max()))
    overshoot = int((smooth_float < lo).sum() + (smooth_float > hi).sum())
    if overshoot:
        pct = 100.0 * overshoot / smooth_float.size
        print(f"[Hydrogen2026] Clipped {overshoot} bicubic ringing pixels "
              f"({pct:.2f}%) to [{lo:.0f}, {hi:.0f}].")
    smooth_array = np.clip(smooth_float, lo, hi).astype(np.uint16)

    write_dtm(out_path, smooth_array)

    _write_relief_preview(png_path, smooth_array)

    print(f"[Hydrogen2026] dtm.raw baked in {time.time() - start:.2f}s "
          f"(range {smooth_array.min()}-{smooth_array.max()}).")
    return out_path, png_path, smooth_array


def write_dtm(path, height):
    """
    Writes dtm.raw: little-endian uint16, row-major [z, x], no header.

    Called once when the terrain is first baked and again after the packer has
    flattened the ground under every lot, so the heightmap the game loads is
    the one the prefab heights were taken from.
    """
    np.ascontiguousarray(height, dtype="<u2").tofile(path)
    return path


def _write_relief_preview(png_path, height, max_px=1600):
    """
    Hillshaded relief preview.

    The old preview min-max normalised, so Flat and Extreme rendered at
    identical full contrast and neither told you anything about actual
    elevation. Brightness is now absolute across the whole elevation range the
    tool can produce, and a light source picks out the landforms, so Flat looks
    flat and Mountainous looks mountainous.
    """
    h = height
    if h.shape[0] > max_px:
        step = h.shape[0] // max_px
        h = h[::step, ::step]
    h = h.astype(np.float32)

    lo = float(min(b[0] for b in ELEVATION_BANDS.values()))
    hi = float(max(b[1] for b in ELEVATION_BANDS.values()))
    base = np.clip((h - lo) / max(hi - lo, 1.0), 0.0, 1.0)

    # Light from the north-west, exaggerated so gentle terrain is still visible.
    gy, gx = np.gradient(h / 256.0)
    shade = np.clip(0.5 + (gx + gy) * 0.06, 0.0, 1.0)

    img = np.clip((0.35 + 0.65 * base) * (0.45 + 0.55 * shade), 0, 1)
    Image.fromarray((img * 255).astype(np.uint8)).save(png_path)
    return png_path


def generate_splatmaps(world_dir, size, height_array=None, roads=None,
                       road_width=10, water_levels=None):
    """
    Generates splat1-4.png.

    Channel usage verified against the shipped Pregen06k/Pregen08k worlds:
      splat1  R=255 everywhere (opaque base terrain layer), GBA unused
      splat2  fully zero
      splat3  the ROAD map: R+A = asphalt, G+A = gravel, B always 0
      splat4  the WATER map: B = surface height in blocks on water, else 0
    All four are RGBA.

    splat3 is not a rock overlay. Cropping Pregen08k01 around its POIs shows
    exactly two things drawn in it: ~20px-wide red highways and ~5px-wide green
    country roads, both with alpha 255, and nothing else -- 1.3% of the map.
    The previous version painted steep slopes into the red channel, which the
    game renders as asphalt smeared down every hillside, while the road network
    the packer had laid out was never drawn at all.

    roads is the packer's list of polylines in world coordinates. A
    poi_packer.RoadNetwork also says which polylines are highways, and each is
    painted at the width the packer reserved and graded for it; a plain list
    is painted road_width wide. Painting highways at street width left six
    blocks of every graded highway as bare dirt. height_array is accepted for
    call-compatibility and not needed.

    water_levels is carve_water's uint8 [z, x] level map. splat4 was written
    empty, so a world's lakes existed only as water_info.xml flood seeds,
    which no RWG world uses; every shipped RWG world carries its water here.
    """
    from PIL import ImageDraw

    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    print(f"[Hydrogen2026] Baking {size}x{size} splat maps...")

    # Rasterise the roads once at block resolution. An "L" image is one byte
    # per block, which is 268 MB on a 16384 map -- fine -- where a float mask
    # would not be.
    mask = Image.new("L", (size, size), 0)
    if roads:
        draw = ImageDraw.Draw(mask)
        half = size // 2
        half_width = getattr(roads, "half_width", None)
        for i, line in enumerate(roads):
            pts = [(x + half, z + half) for x, z in line]
            width = 2 * half_width(i) if half_width else road_width
            if len(pts) >= 2:
                draw.line(pts, fill=255, width=width, joint="curve")
    road8 = np.array(mask)
    del mask
    coverage = 100.0 * float((road8 > 0).mean())

    # Build and release one map at a time. Holding all four RGBA arrays at once
    # costs 4 * size^2 * 4 bytes, which is 4.3 GB on a 16384 map before the
    # heightmap and biome arrays are counted.
    def write(name, fill):
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        fill(arr)
        path = os.path.join(world_dir, f"{name}.png")
        Image.fromarray(arr, mode="RGBA").save(path)
        del arr
        return path

    # The roads were drawn at (x + half, z + half), south-up; the file is
    # north-up (see north_up). Written as drawn, every road landed mirrored
    # north-south across the map from the ground graded for it.
    road8 = north_up(road8)

    def fill_splat3(arr):
        arr[:, :, 0] = road8   # asphalt
        arr[:, :, 3] = road8   # coverage/alpha

    write("splat1", lambda a: a[:, :, 0].fill(255))   # opaque base layer
    write("splat2", lambda a: None)                   # zero in every shipped world
    splat3_path = write("splat3", fill_splat3)
    def fill_splat4(arr):
        if water_levels is not None:
            arr[:, :, 2] = north_up(water_levels)   # surface height; R, G, A stay 0

    write("splat4", fill_splat4)

    print(f"[Hydrogen2026] splat maps baked in {time.time() - start:.2f}s "
          f"(roads cover {coverage:.2f}% of splat3).")
    return splat3_path


if __name__ == "__main__":
    import tempfile
    d = tempfile.mkdtemp(prefix="hydrogen_")
    _, _, h = generate_heightmap(d, 1024, water_mode=3, elev_mode=3)
    generate_biomes(d, 1024, height_array=h, water_mode=3)
    generate_splatmaps(d, 1024, h)
    print("Test output:", d)
