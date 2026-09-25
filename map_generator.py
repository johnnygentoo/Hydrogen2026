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

# Share of the map under water per Water Bodies setting (Ponds, Lakes,
# Rivers & Lakes). Pregen08k01 is about 6% water.
WATER_AREA_SHARE = {1: 0.03, 2: 0.07, 3: 0.12}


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


def water_mask_from_height(height_array, water_mode, basin_blocks=None):
    """
    Boolean [z, x] mask of terrain low enough to end up underwater.

    Used to keep POIs off ground that will flood. Basins are area-averaged before
    thresholding so a single low pixel is not treated as a lake: testing the raw
    heightmap per-pixel marked thousands of one-block puddles.
    """
    if height_array is None or water_mode <= 0:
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
    basin = np.array(basin.resize((size, size), Image.Resampling.BICUBIC))
    # Threshold by AREA, not by a fraction of the height range: the terrain is
    # skewed toward lowland, so "the lowest 15% of the range" was half the map.
    share = WATER_AREA_SHARE.get(water_mode, 0.0)
    cut = float(_percentile_thresholds(basin, [100.0 * share])[0])
    return basin < cut


# --------------------------------------------------------------------------
# Water
# --------------------------------------------------------------------------
#
# The game does not infer water from terrain. Navezgane ships water_info.xml
# with 39 <Water pos="x, y, z"/> seeds; sampling its dtm.raw at each one shows
# the seed's y is the SURFACE level (77, 72, 57...) and the terrain under the
# seed is 2-9 blocks lower. The game floods outward from each seed at that
# level, so a lake is only a lake if (a) the terrain inside sits below the
# level and (b) every cell on its rim sits above it, or the flood escapes
# across the map. carve_water() makes both true by construction.

# Coarse grid used to find lake components; the basin field is smoothed at
# 32-block scale so nothing is lost at 4.
LAKE_LABEL_CELL = 4
# Shallowest and deepest water, in blocks, and how fast the bed falls away
# from the shore.
LAKE_MIN_DEPTH = 1.25
LAKE_MAX_DEPTH = 10.0
LAKE_DEPTH_PER_BLOCK = 0.6
LAKE_EROSION_STEPS = 16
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


def carve_water(height, water_mode, basin_blocks=None):
    """
    Turns the basin mask into lakes the game will actually fill.

    height (uint16 [z, x], dtm units) is modified in place. Returns
    (mask, seeds): mask is the bool [z, x] water mask for the packer and the
    overview; seeds is a list of (x, y, z) world-coordinate flood seeds for
    water_info.xml, y being the surface level in blocks.

    For each connected basin the surface level is one block below the lowest
    point of the rim, so water cannot spill; the bed is then carved to a bowl
    below that level, shallow at the shore and up to LAKE_MAX_DEPTH in the
    middle. River trenches (water mode 3) are cut to a constant floor by the
    heightmap generator and so become long level lakes by the same rule.
    """
    mask = water_mask_from_height(height, water_mode, basin_blocks)
    if not mask.any():
        return mask, []

    size = height.shape[0]
    half = size // 2
    c = LAKE_LABEL_CELL
    coarse = mask.reshape(size // c, c, size // c, c).any(axis=(1, 3))
    labels, count = _label_runs(coarse)
    seeds = []
    kept = 0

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

        # Distance to the shore, in blocks, by repeated erosion.
        dist = np.zeros(comp.shape, dtype=np.int16)
        cur = comp
        for k in range(1, LAKE_EROSION_STEPS + 1):
            nxt = _erode4(cur)
            dist[cur & ~nxt] = k
            cur = nxt
            if not cur.any():
                break
        dist[cur] = LAKE_EROSION_STEPS + 1
        depth = np.clip(LAKE_MIN_DEPTH + (dist - 1) * LAKE_DEPTH_PER_BLOCK,
                        LAKE_MIN_DEPTH, LAKE_MAX_DEPTH).astype(np.float32)
        bed = np.maximum(level - depth, 1.0) * 256.0
        h[comp] = np.minimum(h[comp].astype(np.float32), bed[comp]).astype(np.uint16)

        # Flood seeds: a grid across the interior, or the single deepest cell.
        inner = comp & (dist >= 3)
        zs, xs = np.nonzero(inner)
        picked = [(x, z) for z, x in zip(zs, xs)
                  if (z + z0) % LAKE_SEED_SPACING == LAKE_SEED_SPACING // 2
                  and (x + x0) % LAKE_SEED_SPACING == LAKE_SEED_SPACING // 2]
        if not picked:
            flat = int(np.argmax(dist))
            picked = [(flat % comp.shape[1], flat // comp.shape[1])]
        for x, z in picked[:LAKE_SEEDS_MAX]:
            seeds.append((int(x + x0 - half), int(level), int(z + z0 - half)))
        kept += 1

    print(f"[Hydrogen2026] Water: {kept} lakes, {len(seeds)} flood seeds, "
          f"{100.0 * mask.mean():.1f}% of the map.")
    return mask, seeds


def generate_heightmap(world_dir, size=8192, water_mode=0, elev_mode=2,
                       detail_size=None, preview_dir=None, seed=None):
    """
    Generates the 16-bit dtm.raw heightmap. If water_mode == 3, carves river
    trenches into the low-resolution grid before upscaling, so the bicubic pass
    turns 1px trenches into wide smooth canyons.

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
    raw_noise = (floor + field * (ceiling - floor)).astype(np.float32)
    grid_size = work

    if water_mode == 3:
        print("[Hydrogen2026] Carving river trenches into heightmap...")
        for _ in range(4):
            x0, y0 = 0, int(rng.integers(0, grid_size))
            x1, y1 = grid_size - 1, int(rng.integers(0, grid_size))
            dist = int(np.hypot(x1 - x0, y1 - y0)) * 2
            if dist <= 0:
                continue
            for sx, sy in zip(np.linspace(x0, x1, dist), np.linspace(y0, y1, dist)):
                ix = int(sx) + int(rng.integers(-6, 7))
                iy = int(sy) + int(rng.integers(-6, 7))
                if 0 <= ix < grid_size and 0 <= iy < grid_size:
                    # Carve a trench a few cells wide so it survives the upscale
                    # as a river rather than a hairline.
                    lo_i, hi_i = max(0, iy - 2), min(grid_size, iy + 3)
                    lo_j, hi_j = max(0, ix - 2), min(grid_size, ix + 3)
                    raw_noise[lo_i:hi_i, lo_j:hi_j] = max(DTM_MIN, floor - 3000)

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
                       road_width=10):
    """
    Generates splat1-4.png.

    Channel usage verified against the shipped Pregen06k/Pregen08k worlds:
      splat1  R=255 everywhere (opaque base terrain layer), GBA unused
      splat2  fully zero
      splat3  the ROAD map: R+A = asphalt, G+A = gravel, B always 0
      splat4  sparse, B channel only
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

    def fill_splat3(arr):
        arr[:, :, 0] = road8   # asphalt
        arr[:, :, 3] = road8   # coverage/alpha

    write("splat1", lambda a: a[:, :, 0].fill(255))   # opaque base layer
    write("splat2", lambda a: None)                   # zero in every shipped world
    splat3_path = write("splat3", fill_splat3)
    write("splat4", lambda a: None)                   # B channel only, left empty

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
