import os
import json
import random
import time
import numpy as np

class OccupancyGrid:
    def __init__(self, size):
        self.size = size
        # 1 pixel = 1 block. True = Occupied (Road or Building)
        self.grid = np.zeros((size, size), dtype=bool)
        self.road_pixels = []
        
    def to_grid_coords(self, x, z):
        half = self.size // 2
        return int(x + half), int(z + half)
        
    def can_place(self, x, z, size_x, size_z):
        gx, gz = self.to_grid_coords(x, z)
        if gx < 0 or gz < 0 or gx + size_x >= self.size or gz + size_z >= self.size:
            return False
        return not np.any(self.grid[gx:gx+size_x, gz:gz+size_z])
        
    def place(self, x, z, size_x, size_z):
        gx, gz = self.to_grid_coords(x, z)
        self.grid[gx:gx+size_x, gz:gz+size_z] = True

def draw_road(grid, x0, z0, x1, z1, width=10):
    dist = int(np.hypot(x1 - x0, z1 - z0))
    if dist == 0: return
        
    x_steps = np.linspace(x0, x1, dist)
    z_steps = np.linspace(z0, z1, dist)
    
    for sx, sz in zip(x_steps, z_steps):
        grid.place(sx - width//2, sz - width//2, width, width)
        # Store a mathematically pure centerline for the Edge-Snapping algorithm
        grid.road_pixels.append((int(sx), int(sz)))

def pack_cities(world_dir, map_size=8192, poi_db_path="poi_db.json", style_preset=0):
    start = time.time()
    out_path = os.path.join(world_dir, "prefabs.xml")
    
    print(f"[Hydrogen2026] Starting Tetris Packer for {map_size}x{map_size} map with Preset {style_preset}...")
    
    with open(poi_db_path, "r") as f:
        pois = json.load(f)
        
    valid_pois = [p for p in pois if p.get("size_x", 0) > 0 and p.get("size_z", 0) > 0]
    
    if style_preset == 1: # Morioh (Suburban)
        valid_pois = [p for p in valid_pois if any(t in p.get("tags", []) for t in ["residential", "commercial", "house", "store"])]
    elif style_preset == 2: # Mega-City One
        valid_pois = [p for p in valid_pois if not any(t in p.get("tags", []) for t in ["rural", "wilderness", "cabin"])]
    elif style_preset == 4: # Wasteland Nightmare
        valid_pois = [p for p in valid_pois if any(t in p.get("tags", []) for t in ["industrial", "wasteland", "military", "ruin"])]
        
    if not valid_pois:
        valid_pois = [p for p in pois if p.get("size_x", 0) > 0 and p.get("size_z", 0) > 0]
        
    trader_pois = [p for p in valid_pois if "trader" in p.get("tags", []) or "trader" in p["name"].lower()]
    regular_pois = [p for p in valid_pois if p not in trader_pois]
    
    grid = OccupancyGrid(map_size)
    
    hubs = []
    hub_count = 5 
    if style_preset == 1: hub_count = 2 
    elif style_preset == 2: hub_count = 1 
    elif style_preset == 4: hub_count = 8 
    
    for _ in range(hub_count):
        if style_preset == 2: 
            hx, hz = 0, 0
        else:
            hx = random.randint(-map_size//3, map_size//3)
            hz = random.randint(-map_size//3, map_size//3)
        hubs.append((hx, hz))
        
    if style_preset == 3: # Chicago Grid
        print("[Hydrogen2026] Drawing Chicago Grid lines...")
        for g in range(-map_size//2 + 500, map_size//2 - 500, 400):
            draw_road(grid, g, -map_size//2, g, map_size//2, width=8)
            draw_road(grid, -map_size//2, g, map_size//2, g, width=8)
    else:
        for i in range(len(hubs) - 1):
            draw_road(grid, hubs[i][0], hubs[i][1], hubs[i+1][0], hubs[i+1][1], width=10)
            
    placed_count = 0
    target_pois = 1500
    attempts = 0
    max_attempts = 15000
    
    with open(out_path, "w") as xml:
        xml.write("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
        xml.write("<prefabs>\n")
        
        # 3. DEDICATED TRADER PASS
        print(f"[Hydrogen2026] Executing Trader Pass...")
        for hx, hz in hubs:
            if not trader_pois: break
            trader = random.choice(trader_pois)
            for _ in range(100):
                tx = hx + random.randint(-200, 200)
                tz = hz + random.randint(-200, 200)
                if grid.can_place(tx, tz, trader["size_x"], trader["size_z"]):
                    grid.place(tx, tz, trader["size_x"], trader["size_z"])
                    xml.write(f'  <decoration type="model" name="{trader["name"]}" position="{int(tx)},0,{int(tz)}" rotation="{random.randint(0,3)}" y_is_groundlevel="true" />\n')
                    placed_count += 1
                    break
        
        # 4. EDGE-SNAPPING POI PASS
        print(f"[Hydrogen2026] Executing Edge-Snapping Tetris Pass...")
        if grid.road_pixels:
            while placed_count < target_pois and attempts < max_attempts:
                attempts += 1
                poi = random.choice(regular_pois)
                sx, sz = poi["size_x"], poi["size_z"]
                
                # Pick a random spot along a road
                rx, rz = random.choice(grid.road_pixels)
                
                # Try the 4 cardinal directions off the edge of the road
                # Push the house precisely half its width away from the road center so it sits flush
                road_w = 5 
                directions = [
                    (rx + road_w + sx//2, rz, 1), # East
                    (rx - road_w - sx//2, rz, 3), # West
                    (rx, rz + road_w + sz//2, 0), # North
                    (rx, rz - road_w - sz//2, 2)  # South
                ]
                random.shuffle(directions)
                
                for px, pz, rot in directions:
                    # Convert center coordinate back to top-left for the bounding box math
                    x = px - sx//2
                    z = pz - sz//2
                    
                    if grid.can_place(x, z, sx, sz):
                        grid.place(x, z, sx, sz)
                        xml.write(f'  <decoration type="model" name="{poi["name"]}" position="{int(x)},0,{int(z)}" rotation="{rot}" y_is_groundlevel="true" />\n')
                        placed_count += 1
                        break
        else:
            # Fallback scatter if no roads exist
            while placed_count < target_pois and attempts < max_attempts:
                attempts += 1
                poi = random.choice(regular_pois)
                sx, sz = poi["size_x"], poi["size_z"]
                x = random.randint(-map_size//2 + 50, map_size//2 - 50)
                z = random.randint(-map_size//2 + 50, map_size//2 - 50)
                if grid.can_place(x, z, sx, sz):
                    grid.place(x, z, sx, sz)
                    xml.write(f'  <decoration type="model" name="{poi["name"]}" position="{int(x)},0,{int(z)}" rotation="{random.randint(0,3)}" y_is_groundlevel="true" />\n')
                    placed_count += 1
                
        xml.write("</prefabs>\n")
        
    print(f"[Hydrogen2026] Successfully packed {placed_count} POIs into strict lots (Failed {attempts - placed_count} clips).")
    return out_path
