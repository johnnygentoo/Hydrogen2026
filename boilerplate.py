import os
import time
import numpy as np
from PIL import Image

def generate_map_info(world_dir, world_name, size):
    xml_path = os.path.join(world_dir, "map_info.xml")
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<MapInfo>
  <property name="Scale" value="1" />
  <property name="HeightMapSize" value="{size},{size}" />
  <property name="Modes" value="Survival,Multiplayer,SurvivalSP,SurvivalMP" />
  <property name="FixedWaterLevel" value="False" />
  <property name="RandomGeneratedWorld" value="true" />
  <property name="GameVersion" value="V1.0" />
  <property name="GenerationTool" value="Hydrogen2026" />
</MapInfo>
"""
    with open(xml_path, "w") as f:
        f.write(content)
    return xml_path

def generate_spawnpoints(world_dir, size, count=15):
    xml_path = os.path.join(world_dir, "spawnpoints.xml")
    
    half = size // 2
    # Ensure players spawn safely inside the map, away from the radiation edges
    margin = size // 4
    
    with open(xml_path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<spawnpoints>\n')
        
        for _ in range(count):
            x = np.random.randint(-half + margin, half - margin)
            z = np.random.randint(-half + margin, half - margin)
            # The engine automatically snaps y=0 to ground level for spawnpoints
            f.write(f'  <spawnpoint position="{x},0,{z}" rotation="0,0,0" />\n')
            
        f.write('</spawnpoints>\n')
        
    return xml_path

def generate_radiation(world_dir, size):
    """
    Creates a black map with a red border. 
    The red pixels tell the game where to apply radiation damage.
    """
    out_path = os.path.join(world_dir, "radiation.png")
    
    rad = np.zeros((size, size, 3), dtype=np.uint8)
    
    border_thickness = 150
    # Paint top, bottom, left, right edges pure Red
    rad[:border_thickness, :, 0] = 255
    rad[-border_thickness:, :, 0] = 255
    rad[:, :border_thickness, 0] = 255
    rad[:, -border_thickness:, 0] = 255
    
    Image.fromarray(rad).save(out_path)
    return out_path
    
def bake_boilerplate(world_dir, world_name, size):
    start = time.time()
    generate_map_info(world_dir, world_name, size)
    generate_spawnpoints(world_dir, size)
    generate_radiation(world_dir, size)
    print(f"[Hydrogen2026] Boilerplate XMLs and Radiation map generated in {time.time() - start:.2f} seconds.")

if __name__ == "__main__":
    bake_boilerplate("/home/kami/Hydrogen2026/TestWorld", "TestWorld", 4096)
