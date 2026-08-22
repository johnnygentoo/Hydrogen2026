import numpy as np
from PIL import Image
import time
import os

# 7DTD reads biomes.png as RGB keys. Water is painted by flooding low elevation.
BIOME_COLORS = {
    "snow": [255, 255, 255],
    "forest": [0, 64, 0],
    "desert": [255, 228, 181],
    "wasteland": [255, 165, 0],
    "water": [0, 0, 255],
}

# dtm.raw is unsigned 16-bit. Bicubic upscaling overshoots the source range at
# sharp edges (river trenches especially), and a negative float cast to uint16
# wraps to 65535 -- a full-height terrain spike. Everything must be clipped.
DTM_MIN = 0
DTM_MAX = 65535

# Shipped worlds leave splat3 ~98% transparent; it is a detail overlay on top of
# the opaque splat1 base, not a full repaint of the terrain.
SPLAT3_PERCENTILE = 98.0


def _percentile_thresholds(arr, pcts, max_samples=4_000_000):
    """np.percentile promotes to float64 over the whole array, which costs 2 GB
    on a 16384 map. Thresholds only need the distribution, so subsample."""
    flat = arr.ravel()
    if flat.size > max_samples:
        flat = flat[:: flat.size // max_samples]
    return np.percentile(flat, pcts)


def generate_biomes(world_dir, size=8192, weights=None, height_array=None, water_mode=0):
    """
    Generates an organic, blobby biomes.png by upscaling low-resolution noise.
    If a height_array is provided, floods the lowest elevations with water.
    """
    if weights is None:
        weights = {"snow": 2, "forest": 2, "desert": 2, "wasteland": 2}

    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    out_path = os.path.join(world_dir, "biomes.png")

    print(f"[Hydrogen2026] Baking {size}x{size} biomes.png (water mode {water_mode})...")

    grid_size = max(2, size // 128)
    raw_noise = np.random.randint(0, 255, (grid_size, grid_size), dtype=np.uint8)

    smooth_img = Image.fromarray(raw_noise).resize((size, size), Image.Resampling.BICUBIC)
    smooth_array = np.array(smooth_img)
    color_map = np.zeros((size, size, 3), dtype=np.uint8)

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

    # --- WATER FLOODING PASS ---
    if height_array is not None and water_mode > 0:
        h = height_array.astype(np.float32)
        span = float(h.max() - h.min())
        if span > 0:
            norm_h = (h - h.min()) / span
            threshold = {1: 0.05, 2: 0.15, 3: 0.25}.get(water_mode, 0.0)
            color_map[norm_h < threshold] = BIOME_COLORS["water"]

    Image.fromarray(color_map).save(out_path)
    print(f"[Hydrogen2026] biomes.png baked in {time.time() - start:.2f}s.")
    return out_path


# Landscape/Elevation dropdown -> (floor, ceiling) in dtm units, and the noise
# grid divisor. 256 units per block, so (5000, 45000) spans about 156 blocks.
# The dropdown was read in main.py and discarded; every setting produced the
# same terrain.
ELEVATION_BANDS = {
    0: (18000, 22000, 32),    # Flat
    1: (14000, 30000, 48),    # Smooth Hills
    2: (5000, 45000, 64),     # Default
    3: (3000, 56000, 96),     # Mountainous
    4: (1500, 64000, 128),    # Extreme
}


def generate_heightmap(world_dir, size=8192, water_mode=0, elev_mode=2):
    """
    Generates the 16-bit dtm.raw heightmap. If water_mode == 3, carves river
    trenches into the low-resolution grid before upscaling, so the bicubic pass
    turns 1px trenches into wide smooth canyons.
    """
    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    out_path = os.path.join(world_dir, "dtm.raw")
    png_path = os.path.join(world_dir, "dtm_preview.png")

    floor, ceiling, divisor = ELEVATION_BANDS.get(elev_mode, ELEVATION_BANDS[2])
    print(f"[Hydrogen2026] Baking {size}x{size} dtm.raw "
          f"(elevation {floor}-{ceiling}, ~{(ceiling - floor) / 256:.0f} blocks)...")

    grid_size = max(4, size // divisor)
    raw_noise = np.random.uniform(floor, ceiling, (grid_size, grid_size)).astype(np.float32)

    if water_mode == 3:
        print("[Hydrogen2026] Carving river trenches into heightmap...")
        for _ in range(4):
            x0, y0 = 0, np.random.randint(0, grid_size)
            x1, y1 = grid_size - 1, np.random.randint(0, grid_size)
            dist = int(np.hypot(x1 - x0, y1 - y0))
            if dist <= 0:
                continue
            for sx, sy in zip(np.linspace(x0, x1, dist), np.linspace(y0, y1, dist)):
                ix = int(sx) + np.random.randint(-2, 3)
                iy = int(sy) + np.random.randint(-2, 3)
                if 0 <= ix < grid_size and 0 <= iy < grid_size:
                    raw_noise[iy, ix] = max(DTM_MIN, floor - 3000)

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

    span = float(smooth_array.max() - smooth_array.min())
    if span > 0:
        normalized = ((smooth_array.astype(np.float32) - smooth_array.min()) / span * 255)
    else:
        normalized = np.zeros_like(smooth_array, dtype=np.float32)
    Image.fromarray(normalized.astype(np.uint8)).save(png_path)

    print(f"[Hydrogen2026] dtm.raw baked in {time.time() - start:.2f}s "
          f"(range {smooth_array.min()}-{smooth_array.max()}).")
    return out_path, png_path, smooth_array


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
