import os
import xml.etree.ElementTree as ET
import json
import logging

logging.basicConfig(level=logging.INFO, format="[Hydrogen2026] %(levelname)s: %(message)s")

def parse_poi_xml(xml_path):
    """Parses a single POI XML and extracts bounding box and zoning data."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # 7DTD Prefab XMLs always have <prefab> as the root tag
        if root.tag != "prefab":
            return None
        
        poi_data = {
            "name": os.path.basename(xml_path).replace(".xml", ""),
            "path": xml_path,
            "size_x": 0, "size_y": 0, "size_z": 0,
            "zoning": "none",
            "townships": "any",
            "tags": []
        }
        
        for prop in root.findall("property"):
            name = prop.get("name")
            value = prop.get("value")
            
            if name == "PrefabSize":
                parts = value.split(",")
                if len(parts) == 3:
                    poi_data["size_x"] = int(parts[0].strip())
                    poi_data["size_y"] = int(parts[1].strip())
                    poi_data["size_z"] = int(parts[2].strip())
            elif name == "Zoning":
                poi_data["zoning"] = value.lower()
            elif name == "AllowedTownships":
                poi_data["townships"] = value.lower()
            elif name == "Tags":
                poi_data["tags"] = [t.strip().lower() for t in value.split(",")]
                
        # If it doesn't have a size, it's a broken prefab or not a real POI
        if poi_data["size_x"] == 0:
            return None
            
        return poi_data
    except Exception as e:
        return None

def build_poi_database(directories, output_file="poi_db.json"):
    """Scans directories for POIs and compiles a master database."""
    all_pois = []
    
    for directory in directories:
        directory = os.path.expanduser(directory)
        if not os.path.exists(directory):
            logging.warning(f"Directory not found: {directory}")
            continue
            
        logging.info(f"Scanning directory for POIs: {directory}")
        for root_dir, _, files in os.walk(directory):
            for file in files:
                if file.endswith(".xml"):
                    xml_path = os.path.join(root_dir, file)
                    poi = parse_poi_xml(xml_path)
                    if poi:
                        all_pois.append(poi)
                        
    logging.info(f"Successfully parsed {len(all_pois)} total POIs.")
    
    with open(output_file, "w") as f:
        json.dump(all_pois, f, indent=4)
    
    logging.info(f"Database saved to {output_file}")
    return all_pois

def scan_for_mod_folders():
    """Scans common 7DTD mod paths and returns a list of mods containing POIs."""
    paths = [
        "/steam/Games/steamapps/common/7 Days To Die/Mods",
        os.path.expanduser("~/7daystojojo/staging/mods"),
        "/steam/Games/steamapps/common/7 Days To Die/Data/Prefabs" # Also include base game as a "mod" for completeness
    ]
    mods = []
    
    # Add base game first so it's always available
    base_prefabs = "/steam/Games/steamapps/common/7 Days To Die/Data/Prefabs"
    if os.path.exists(base_prefabs):
        mods.append({"name": "Vanilla 7DTD POIs", "path": base_prefabs})
        
    for base in paths:
        if os.path.exists(base) and base != base_prefabs:
            for mod in os.listdir(base):
                mod_path = os.path.join(base, mod)
                prefabs_path = os.path.join(mod_path, "Prefabs")
                if os.path.isdir(mod_path) and os.path.exists(prefabs_path):
                    mods.append({"name": f"[Mod] {mod}", "path": prefabs_path})
    return mods

if __name__ == "__main__":
    # Test directories (we will dynamically locate the real game folder later)
    target_dirs = [
        "/steam/Games/steamapps/common/7 Days To Die/Data/Prefabs",
        "~/7daystojojo/staging/mods" # Scan the JoJo mods folder to ensure we catch custom POIs!
    ]
    build_poi_database(target_dirs)
