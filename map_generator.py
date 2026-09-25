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

# Shipped worlds leave splat3 ~98% transparent; it is a detail overlay on top of
# the opaque splat1 base, not a full repaint of the terrain.
SPLAT3_PERCENTILE = 98.0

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


# Landscape/Elevation -> (floor, ceiling, feature_blocks, octaves, persistence).
# 256 dtm units per block, so (5000, 45000) spans about 156 blocks.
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
    0: (19000, 21500, 3000, 3, 0.35),   # Flat
    1: (15000, 30000, 2400, 4, 0.42),   # Smooth Hills
    2: (5000, 45000, 2000, 5, 0.50),    # Default
    3: (3000, 56000, 1600, 6, 0.55),    # Mountainous
    4: (1500, 64000, 1300, 6, 0.60),    # Extreme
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
    threshold = {1: 0.05, 2: 0.15, 3: 0.25}.get(water_mode, 0.0)
    size = h.shape[0]
    small = max(8, size // (basin_blocks or WATER_BASIN_BLOCKS))
    basin = Image.fromarray(norm, mode="F").resize((small, small), Image.Resampling.BOX)
    basin = np.array(basin.resize((size, size), Image.Resampling.BICUBIC))
    return basin < threshold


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

    floor, ceiling, feature_blocks, octaves, persistence = ELEVATION_BANDS.get(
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
    field = _fbm(work, feature_cells, octaves, persistence, rng)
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

    smooth_array.tofile(out_path)

    _write_relief_preview(png_path, smooth_array)

    print(f"[Hydrogen2026] dtm.raw baked in {time.time() - start:.2f}s "
          f"(range {smooth_array.min()}-{smooth_array.max()}).")
    return out_path, png_path, smooth_array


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


def generate_splatmaps(world_dir, size, height_array):
    """
    Generates splat1-4.png.

    Channel usage verified against the shipped Pregen06k/Pregen08k worlds:
      splat1  R=255 everywhere (opaque base terrain layer), GBA unused
      splat2  fully zero
      splat3  sparse RGBA overlay -- R, G and A carry detail, B is always 0
      splat4  sparse, B channel only
    All four are RGBA. splat3 is an overlay, not a full repaint: vanilla leaves
    ~98% of it transparent, so slope detail is applied only to genuinely steep
    terrain rather than painting the whole world.
    """
    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    print(f"[Hydrogen2026] Baking {size}x{size} splat maps...")

    gy, gx = np.gradient(height_array.astype(np.float32))
    slope = np.sqrt(gx ** 2 + gy ** 2)
    max_slope = float(slope.max())
    if max_slope > 0:
        slope /= max_slope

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

    # splat3: sparse rock detail on steep ground only, in the channels vanilla
    # uses. The cut is a percentile, not a fixed slope value, so coverage stays
    # near the ~2% the shipped worlds use whatever the elevation setting.
    cut = float(_percentile_thresholds(slope, [SPLAT3_PERCENTILE])[0])
    ceiling = float(slope.max())
    if ceiling > cut:
        steep = np.clip((slope - cut) / (ceiling - cut), 0.0, 1.0)
    else:
        steep = np.zeros_like(slope)
    del slope
    steep8 = (steep * 255).astype(np.uint8)
    coverage = 100.0 * float((steep > 0).mean())
    del steep

    def fill_splat3(arr):
        arr[:, :, 0] = steep8   # rock
        arr[:, :, 3] = steep8   # coverage/alpha

    write("splat1", lambda a: a[:, :, 0].fill(255))   # opaque base layer
    write("splat2", lambda a: None)                   # zero in every shipped world
    splat3_path = write("splat3", fill_splat3)
    write("splat4", lambda a: None)                   # B channel only, left empty

    print(f"[Hydrogen2026] splat maps baked in {time.time() - start:.2f}s "
          f"(splat3 coverage {coverage:.1f}%).")
    return splat3_path


if __name__ == "__main__":
    import tempfile
    d = tempfile.mkdtemp(prefix="hydrogen_")
    _, _, h = generate_heightmap(d, 1024, water_mode=3, elev_mode=3)
    generate_biomes(d, 1024, height_array=h, water_mode=3)
    generate_splatmaps(d, 1024, h)
    print("Test output:", d)
