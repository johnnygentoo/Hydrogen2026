import numpy as np
from PIL import Image
import time
import os

BIOME_COLORS = {
    "snow": [255, 255, 255],
    "forest": [0, 64, 0],
    "desert": [255, 228, 181],
    "wasteland": [255, 165, 0],
    "water": [0, 0, 255] # Reserved for later when we do DTM intersection
}

def generate_biomes(world_dir, size=8192, weights=None, height_array=None, water_mode=0):
    """
    Generates an organic, blobby biomes.png using a fast numpy/Pillow scaling trick.
    If a height_array is provided, it floods the lowest elevations with water.
    """
    if weights is None:
        weights = {"snow": 2, "forest": 2, "desert": 2, "wasteland": 2}
        
    start = time.time()
    os.makedirs(world_dir, exist_ok=True)
    out_path = os.path.join(world_dir, "biomes.png")
    
    print(f"[Hydrogen2026] Baking {size}x{size} biomes.png with Water Mode {water_mode}...")
    
    grid_size = size // 128 
    raw_noise = np.random.randint(0, 255, (grid_size, grid_size), dtype=np.uint8)
    
    small_img = Image.fromarray(raw_noise)
    smooth_img = small_img.resize((size, size), Image.Resampling.BICUBIC)
    
    smooth_array = np.array(smooth_img)
    color_map = np.zeros((size, size, 3), dtype=np.uint8)
    
    # Calculate thresholds dynamically based on weights
    total_weight = sum(weights.values())
    if total_weight == 0:
        weights = {"forest": 1} # Fallback
        total_weight = 1
        
    current_pct = 0
    for biome, weight in weights.items():
        if weight == 0:
            continue
            
        lower_pct = current_pct
        upper_pct = current_pct + (weight / total_weight) * 100
        
        lower_val = np.percentile(smooth_array, lower_pct) if lower_pct > 0 else -1
        upper_val = np.percentile(smooth_array, upper_pct) if upper_pct < 100 else 256
        
        mask = (smooth_array > lower_val) & (smooth_array <= upper_val)
        color_map[mask] = BIOME_COLORS[biome]
        
        current_pct = upper_pct
        
    # --- WATER FLOODING PASS ---
    if height_array is not None and water_mode > 0:
        # Normalize height array to 0.0 - 1.0 to find the lowest valleys
        norm_h = (height_array.astype(np.float32) - height_array.min()) / (height_array.max() - height_array.min())
        
        water_threshold = 0.0
        if water_mode == 1: # Ponds Only
            water_threshold = 0.05
        elif water_mode == 2: # Lakes
            water_threshold = 0.15
        elif water_mode == 3: # Rivers & Lakes
            water_threshold = 0.25 
            
        color_map[norm_h < water_threshold] = BIOME_COLORS["water"]
        
    final_img = Image.fromarray(color_map)
    final_img.save(out_path)
    
    print(f"[Hydrogen2026] Biome baking completed in {time.time() - start:.2f} seconds.")
    return out_path

def generate_heightmap(world_dir, size=8192, water_mode=0):
    """
    Generates the dtm.raw 16-bit heightmap file for 7DTD using the same upscale smoothing.
    If water_mode == 3 (Rivers), it carves deep trenches into the matrix before smoothing.
    """
    start = time.time()
    out_path = os.path.join(world_dir, "dtm.raw")
    png_path = os.path.join(world_dir, "dtm_preview.png")
    
    print(f"[Hydrogen2026] Baking {size}x{size} dtm.raw...")
    
    grid_size = size // 64
    raw_noise = np.random.uniform(5000, 45000, (grid_size, grid_size)).astype(np.float32)
    
    # --- RIVER CARVING PASS ---
    if water_mode == 3:
        print("[Hydrogen2026] Carving River Trenches into Heightmap...")
        # Draw 3-4 random winding rivers across the tiny grid
        for _ in range(4):
            # Pick a random start and end on opposite edges
            x0, y0 = 0, np.random.randint(0, grid_size)
            x1, y1 = grid_size - 1, np.random.randint(0, grid_size)
            
            dist = int(np.hypot(x1 - x0, y1 - y0))
            if dist > 0:
                x_steps = np.linspace(x0, x1, dist)
                y_steps = np.linspace(y0, y1, dist)
                
                for sx, sy in zip(x_steps, y_steps):
                    ix, iy = int(sx), int(sy)
                    # Add some chaotic wobble to make it snake organically
                    ix += np.random.randint(-2, 3)
                    iy += np.random.randint(-2, 3)
                    
                    if 0 <= ix < grid_size and 0 <= iy < grid_size:
                        # Carve a deep trench down to elevation 2000
                        raw_noise[iy, ix] = 2000.0
    
    # Upscale smoothly via Bicubic (This turns the 1px trenches into massive, smooth canyons!)
    small_img = Image.fromarray(raw_noise, mode='F')
    smooth_img = small_img.resize((size, size), Image.Resampling.BICUBIC)
    
    smooth_array = np.array(smooth_img).astype(np.uint16)
    
    smooth_array.tofile(out_path)
    
    normalized = ((smooth_array.astype(np.float32) - smooth_array.min()) / 
                  (smooth_array.max() - smooth_array.min()) * 255).astype(np.uint8)
    Image.fromarray(normalized).save(png_path)
    
    print(f"[Hydrogen2026] Heightmap baking completed in {time.time() - start:.2f} seconds.")
    return out_path, png_path, smooth_array

def generate_splatmaps(world_dir, size, height_array):
    """
    Generates splat3.png (Terrain textures) by calculating the slope of the heightmap.
    Steep slopes are painted as Stone, flat areas are Grass.
    """
    start = time.time()
    out_path = os.path.join(world_dir, "splat3.png")
    print(f"[Hydrogen2026] Baking {size}x{size} splat3.png...")
    
    # Calculate steepness (slope) using numpy gradient
    gy, gx = np.gradient(height_array.astype(np.float32))
    slope = np.sqrt(gx**2 + gy**2)
    
    max_slope = slope.max()
    if max_slope > 0:
        slope = slope / max_slope
        
    # Splat3 standard mapping: R=Dirt, G=Grass, B=Stone
    splat = np.zeros((size, size, 3), dtype=np.uint8)
    
    # Calculate stone intensity (steep areas)
    stone_intensity = np.clip((slope - 0.02) * 20, 0, 1)
    
    splat[:, :, 2] = (stone_intensity * 255).astype(np.uint8)       # Stone (Blue)
    splat[:, :, 1] = ((1 - stone_intensity) * 255).astype(np.uint8) # Grass (Green)
    
    Image.fromarray(splat).save(out_path)
    print(f"[Hydrogen2026] Splat map baking completed in {time.time() - start:.2f} seconds.")
    
    return out_path

if __name__ == "__main__":
    # Test generation
    generate_biomes("/home/kami/Hydrogen2026/TestWorld", 4096)
