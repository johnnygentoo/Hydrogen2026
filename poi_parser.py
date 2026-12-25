import os
import xml.etree.ElementTree as ET
import json
import logging

logging.basicConfig(level=logging.INFO, format="[Hydrogen2026] %(levelname)s: %(message)s")

# Prefab XMLs are not all placeable POIs. The vanilla Data/Prefabs tree splits
# into POIs/ (1108 real POIs), Parts/ (570 building sub-pieces), Test/ (94 dev
# assets) and RWGTiles/ (61 street tiles used by the tile-based city generator).
# Placing a Part or an RWGTile as a standalone decoration drops a disembodied
# building fragment or a floating slab of road into the world.
EXCLUDED_DIRS = {"parts", "test", "rwgtiles"}

# Tags that mean "not placeable" no matter who wrote the prefab.
HARD_EXCLUDED_TAGS = {"navonly", "testonly", "devonly"}

# Tags that only mean "not placeable" when the author has NOT already declared
# intent by filing the prefab under POIs/. Vanilla puts 543 of its 552 'part'
# tagged prefabs in Parts/ and only 9 in POIs/, so the directory is the reliable
# signal. The New-York-Undead-III mod tags 63 of its POIs/ prefabs 'part' --
# including "Old Pirate Cave" and "Party Yacht", which are plainly standalone
# POIs -- so a blanket tag filter would silently eat most of that mod.
# 'culdesac' is deliberately absent: it appears on real POIs (remnant_house_09/
# 11/12), so filtering on it would drop valid houses.
SOFT_EXCLUDED_TAGS = {"part", "streettile"}

EXCLUDED_NAME_PREFIXES = ("part_", "rwg_tile")

# A prefab filed here is taken at the author's word.
DECLARED_POI_DIR = "pois"


def _rejection_reason(poi_data, xml_path):
    path_parts = {p.lower() for p in xml_path.split(os.sep)}

    hit = path_parts & EXCLUDED_DIRS
    if hit:
        return f"dir:{sorted(hit)[0]}"

    tags = set(poi_data["tags"])
    tag_hit = tags & HARD_EXCLUDED_TAGS
    if tag_hit:
        return f"tag:{sorted(tag_hit)[0]}"

    declared = DECLARED_POI_DIR in path_parts
    if not declared:
        soft_hit = tags & SOFT_EXCLUDED_TAGS
        if soft_hit:
            return f"tag:{sorted(soft_hit)[0]}"

    lname = poi_data["name"].lower()
    for prefix in EXCLUDED_NAME_PREFIXES:
        if lname.startswith(prefix):
            return f"name:{prefix}*"

    if poi_data["size_x"] <= 0 or poi_data["size_z"] <= 0:
        return "no-size"

    return None


def parse_poi_xml(xml_path):
    """Parses a single prefab XML. Returns None if it is not a placeable POI."""
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return None

    if root.tag != "prefab":
        return None

    poi_data = {
        "name": os.path.basename(xml_path)[:-4],
        "path": xml_path,
        "size_x": 0, "size_y": 0, "size_z": 0,
        # Blocks the prefab sinks below its ground level (negative in almost
        # every vanilla POI: foundations, basements, the sunken part of a
        # quarry). Needed to know how tall a building stands ABOVE the ground.
        "y_offset": 0,
        "zoning": "none",
        "townships": "any",
        "tags": [],
    }

    for prop in root.findall("property"):
        name, value = prop.get("name"), prop.get("value")
        if value is None:
            continue
        if name == "PrefabSize":
            parts = value.split(",")
            if len(parts) == 3:
                try:
                    poi_data["size_x"] = int(parts[0].strip())
                    poi_data["size_y"] = int(parts[1].strip())
                    poi_data["size_z"] = int(parts[2].strip())
                except ValueError:
                    return None
        elif name == "YOffset":
            try:
                poi_data["y_offset"] = int(value.strip())
            except ValueError:
                pass
        elif name == "Zoning":
            poi_data["zoning"] = value.lower()
        elif name == "AllowedTownships":
            poi_data["townships"] = value.lower()
        elif name == "Tags":
            poi_data["tags"] = [t.strip().lower() for t in value.split(",") if t.strip()]

    reason = _rejection_reason(poi_data, xml_path)
    if reason:
        return ("rejected", reason)
    return poi_data


def build_poi_database(directories, output_file="poi_db.json"):
    """
    Scans directories for placeable POIs and compiles a master database.

    Refuses to overwrite an existing database with an empty result: a bad or
    empty directory list would otherwise silently destroy a good database and
    leave the packer with nothing to place.
    """
    all_pois = []
    rejected = {}
    scanned = 0

    for directory in directories:
        directory = os.path.expanduser(directory)
        if not os.path.exists(directory):
            logging.warning(f"Directory not found: {directory}")
            continue

        logging.info(f"Scanning for POIs: {directory}")
        for root_dir, _, files in os.walk(directory):
            for file in files:
                if not file.endswith(".xml"):
                    continue
                scanned += 1
                result = parse_poi_xml(os.path.join(root_dir, file))
                if result is None:
                    rejected["not-a-prefab"] = rejected.get("not-a-prefab", 0) + 1
                elif isinstance(result, tuple):
                    rejected[result[1]] = rejected.get(result[1], 0) + 1
                else:
                    all_pois.append(result)

    # A folder lists its files in whatever order the disk likes, and the packer
    # draws from this list: unsorted, one seed built different towns on
    # different machines.
    all_pois.sort(key=lambda p: (p["name"].lower(), p["name"], p["path"]))

    logging.info(f"Scanned {scanned} XMLs -> {len(all_pois)} placeable POIs.")
    for reason, n in sorted(rejected.items(), key=lambda kv: -kv[1]):
        logging.info(f"    excluded {n:5d}  ({reason})")

    if not all_pois:
        if os.path.exists(output_file) and os.path.getsize(output_file) > 2:
            logging.error(
                f"No POIs found. Keeping the existing {output_file} rather than "
                f"overwriting it with an empty database."
            )
            with open(output_file) as f:
                return json.load(f)
        logging.error("No POIs found and no existing database to fall back on.")

    with open(output_file, "w") as f:
        json.dump(all_pois, f, indent=4)
    logging.info(f"Database saved to {output_file}")
    return all_pois


def scan_for_mod_folders():
    """Every prefab source the game install and Mods folders provide; see
    paths.mod_prefab_dirs, which finds the game on any Steam library."""
    import paths
    return paths.mod_prefab_dirs()


if __name__ == "__main__":
    build_poi_database([m["path"] for m in scan_for_mod_folders()])
