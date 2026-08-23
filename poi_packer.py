import os
import json
import random
import time
import numpy as np

# Gap left between neighbouring lots, in blocks.
LOT_GAP = 4

# Tags that mark a POI as belonging out in the country rather than in a town.
WILDERNESS_TAGS = ("wilderness", "rural", "countryresidential", "countrytown",
                   "oldwest", "farm")

# Wilderness POIs per million blocks when not specified. Real worlds carry
# 79-171 POIs per million blocks in total; this is the out-of-town share.
WILDERNESS_PER_MBLOCK = 22

# Half-width of a road surface, in blocks.
ROAD_HALF_WIDTH = 5

PRESET_STANDARD, PRESET_MORIOH, PRESET_MEGACITY, PRESET_CHICAGO, PRESET_WASTELAND = range(5)


class OccupancyGrid:
    """
    Block-resolution occupancy for the whole map.

    Indexed [z, x] to match the terrain arrays: dtm.raw, biomes.png and the splat
    maps are all [row=Z, col=X], verified by sampling dtm.raw at the spawnpoints
    of the shipped Pregen08k01 world.
    """

    def __init__(self, size):
        self.size = size
        self.grid = np.zeros((size, size), dtype=bool)

    def to_grid(self, x, z):
        half = self.size // 2
        return int(x) + half, int(z) + half

    def can_place(self, x, z, size_x, size_z):
        gx, gz = self.to_grid(x, z)
        if gx < 0 or gz < 0 or gx + size_x > self.size or gz + size_z > self.size:
            return False
        return not self.grid[gz:gz + size_z, gx:gx + size_x].any()

    def place(self, x, z, size_x, size_z):
        """Marks a footprint occupied, clipped to the map. Bounds are clamped
        rather than assumed: a negative index would otherwise produce an empty
        numpy slice and silently mark nothing, which is how the old road drawing
        lost every segment that touched a map edge."""
        gx, gz = self.to_grid(x, z)
        x0, x1 = max(0, gx), min(self.size, gx + size_x)
        z0, z1 = max(0, gz), min(self.size, gz + size_z)
        if x0 < x1 and z0 < z1:
            self.grid[z0:z1, x0:x1] = True


def footprint(poi, rotation):
    """
    World-space extent of a POI at a given rotation.

    Rotations 1 and 3 are 90 and 270 degrees, which swap the X and Z extents.
    The old packer always reserved (size_x, size_z) regardless of rotation, so
    19% of placements (32% of POIs are non-square, half of rotations swap) booked
    the wrong lot and could overlap their neighbours in game.
    """
    if rotation % 2 == 0:
        return poi["size_x"], poi["size_z"]
    return poi["size_z"], poi["size_x"]


def _polyline(points):
    return [(int(x), int(z)) for x, z in points]


# GUI dropdown index -> multiplier. Cities is None/Few/Default/Many/Mega Cities,
# Towns is None/Few/Default/Many. Both were read in main.py and then discarded;
# they now drive how much road network exists, which is what actually determines
# how many POIs a map can hold.
CITY_SCALE = {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.8, 4: 3.0}
TOWN_SCALE = {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.0}


def build_road_network(map_size, style_preset, rng, city_density=2, town_density=2):
    """
    Returns a list of polylines in world coordinates.

    Every preset must produce at least one road. The old code derived roads from
    `range(len(hubs) - 1)`, so the single-hub Mega-City preset drew zero roads,
    fell through to a random-scatter fallback, and produced a 'megacity' that was
    uniform noise with no streets in it.
    """
    half = map_size // 2
    reach = int(map_size * 0.36)
    cities = CITY_SCALE.get(city_density, 1.0)
    towns = TOWN_SCALE.get(town_density, 1.0)
    roads = []

    def branch_streets(trunk, count, spacing):
        """
        Hangs side streets off the existing trunk roads as T junctions.

        Anchoring every side street to the hub itself stacks them all on one
        point: six streets sharing an origin means their first lots all fight for
        the same ground, and on a 4096 map that was 999 of 1503 rejections.
        Spreading the origins along the trunk is both denser and what a street
        network actually looks like.
        """
        anchors = []
        for line in trunk:
            for (ax, az), (bx, bz) in zip(line, line[1:]):
                seg = float(np.hypot(bx - ax, bz - az))
                if seg < 2 * ROAD_HALF_WIDTH:
                    continue
                ux, uz = (bx - ax) / seg, (bz - az) / seg
                # At least two junctions per trunk segment even when the hubs
                # landed close together: a fixed spacing starves short trunks,
                # which is how the suburban preset ended up with 6 roads.
                steps = max(2, int(seg // spacing))
                for i in range(1, steps):
                    t = seg * i / steps
                    anchors.append((ax + ux * t, az + uz * t, -uz, ux))

        if not anchors:
            return []
        rng.shuffle(anchors)
        made = []
        for ax, az, px, pz in anchors[:count]:
            # Branch on both sides: a T junction is two streets, not one, and it
            # doubles the available kerb for free.
            for sign in (1, -1):
                length = rng.randint(map_size // 16, map_size // 7)
                ex = max(-half + 8, min(half - 8, ax + sign * px * length))
                ez = max(-half + 8, min(half - 8, az + sign * pz * length))
                if np.hypot(ex - ax, ez - az) < 3 * ROAD_HALF_WIDTH:
                    continue
                line = _polyline([(ax, az), (ex, ez)])
                roads.append(line)
                made.append(line)
        return made

    if style_preset == PRESET_CHICAGO:
        base = max(140, int(map_size / (10 * max(cities, 0.35))))
        for g in range(-half + base, half - base + 1, base):
            roads.append(_polyline([(g, -half + base), (g, half - base)]))
            roads.append(_polyline([(-half + base, g), (half - base, g)]))
        return roads

    if style_preset == PRESET_MEGACITY:
        # One dense core: concentric ring roads plus radial avenues.
        step_r = max(120, int(map_size / (14 * max(cities, 0.35))))
        for r in range(step_r, reach, step_r):
            ring = [(r * np.cos(np.radians(a)), r * np.sin(np.radians(a)))
                    for a in range(0, 361, 10)]
            roads.append(_polyline(ring))
        spokes = max(4, int(12 * max(cities, 0.35)))
        for i in range(spokes):
            t = np.radians(i * 360.0 / spokes)
            roads.append(_polyline([(0, 0), (reach * np.cos(t), reach * np.sin(t))]))
        return roads

    base_hubs = {PRESET_STANDARD: 5, PRESET_MORIOH: 3, PRESET_WASTELAND: 8}.get(
        style_preset, 5
    )
    hub_count = max(2, int(round(base_hubs * max(cities, 0.35))))
    hubs = [(rng.randint(-reach, reach), rng.randint(-reach, reach))
            for _ in range(hub_count)]

    for i in range(len(hubs) - 1):
        roads.append(_polyline([hubs[i], hubs[i + 1]]))
    if len(hubs) > 2:
        roads.append(_polyline([hubs[-1], hubs[0]]))

    # Through roads alone cannot host a city. Side streets branching off them are
    # what give the packer enough kerb to fill.
    per_hub = {PRESET_MORIOH: 8, PRESET_WASTELAND: 4}.get(style_preset, 6)
    count = max(0, int(round(per_hub * towns * len(hubs))))
    spacing = max(120, map_size // 24)
    streets = branch_streets(list(roads), count, spacing)

    if style_preset == PRESET_MORIOH and streets and towns > 0:
        # Suburbs are mostly cul-de-sacs hanging off other side streets, so give
        # the residential preset a second level of sprawl.
        branch_streets(streets, max(4, count // 2), spacing)

    return roads


def stamp_roads(grid, roads, half_width=ROAD_HALF_WIDTH):
    for line in roads:
        for (x0, z0), (x1, z1) in zip(line, line[1:]):
            steps = max(2, int(np.hypot(x1 - x0, z1 - z0)))
            for sx, sz in zip(np.linspace(x0, x1, steps), np.linspace(z0, z1, steps)):
                grid.place(sx - half_width, sz - half_width, half_width * 2, half_width * 2)


def _segments(roads):
    for line in roads:
        for a, b in zip(line, line[1:]):
            if a != b:
                yield a, b


def pack_cities(world_dir, map_size=8192, poi_db_path="poi_db.json", style_preset=0,
                target_pois=1500, water_mask=None, seed=None,
                city_density=2, town_density=2, wilderness_pois=None,
                road_sink=None):
    """
    Places POIs into lots along the road network and writes prefabs.xml.

    Replaces the previous random-dart approach, which picked a random road pixel
    and a random POI 15000 times and kept whatever stuck. That succeeded 2/1500
    times on the Morioh preset and 46/1500 on Wasteland while reporting
    "Successfully packed". This walks each road with a cursor instead, placing
    lots front-to-back down both kerbs and advancing by the lot it just filled,
    so a rejected candidate costs one slot rather than one of a fixed attempt
    budget.

    water_mask, if given, is a boolean [z, x] array marking tiles a POI must not
    be placed on.
    """
    start = time.time()
    rng = random.Random(seed)
    os.makedirs(world_dir, exist_ok=True)
    out_path = os.path.join(world_dir, "prefabs.xml")

    with open(poi_db_path, "r") as f:
        pois = json.load(f)

    valid = [p for p in pois if p.get("size_x", 0) > 0 and p.get("size_z", 0) > 0]
    if not valid:
        raise ValueError(
            f"{poi_db_path} contains no POIs with a usable footprint. "
            f"Rebuild it with poi_parser.build_poi_database()."
        )

    style_filters = {
        PRESET_MORIOH: lambda p: any(t in p.get("tags", []) for t in
                                     ("residential", "commercial", "countryresidential",
                                      "countrytown", "rural")),
        PRESET_MEGACITY: lambda p: not any(t in p.get("tags", []) for t in
                                           ("rural", "wilderness", "countryresidential")),
        PRESET_WASTELAND: lambda p: any(t in p.get("tags", []) for t in
                                        ("industrial", "wasteland", "military",
                                         "ruin", "remnant", "downtown")),
    }
    pool = valid
    if style_preset in style_filters:
        filtered = [p for p in valid if style_filters[style_preset](p)]
        if filtered:
            pool = filtered
        else:
            print(f"[Hydrogen2026] WARNING: preset {style_preset} matched no POIs; "
                  f"falling back to the full pool of {len(valid)}.")

    trader_names = {id(p) for p in pool
                    if "trader" in p.get("tags", []) or "trader" in p["name"].lower()}
    traders = [p for p in pool if id(p) in trader_names]
    regular = [p for p in pool if id(p) not in trader_names]
    if not regular:
        regular = pool

    print(f"[Hydrogen2026] Packing {map_size}x{map_size}, preset {style_preset}, "
          f"pool {len(pool)} POIs ({len(traders)} traders).")

    if wilderness_pois is None:
        wilderness_pois = int(WILDERNESS_PER_MBLOCK * (map_size ** 2) / 1e6)

    grid = OccupancyGrid(map_size)
    roads = build_road_network(map_size, style_preset, rng,
                               city_density=city_density,
                               town_density=town_density)
    stamp_roads(grid, roads)
    if road_sink is not None:
        # Hand the polylines back so the overview render can draw the street
        # network; nothing else needs them.
        road_sink.extend(roads)
    seg_count = sum(1 for _ in _segments(roads))
    print(f"[Hydrogen2026] Road network: {len(roads)} polylines, {seg_count} segments.")

    half = map_size // 2

    def blocked_by_water(x, z, fx, fz):
        if water_mask is None:
            return False
        # Lot coordinates are floats (perpendicular offsets are trigonometric);
        # numpy slices demand ints.
        gx, gz = int(x) + half, int(z) + half
        fx, fz = int(fx), int(fz)
        if gx < 0 or gz < 0 or gx + fx > map_size or gz + fz > map_size:
            return True
        return bool(water_mask[gz:gz + fz, gx:gx + fx].any())

    placed = []

    def try_place(poi, x, z, rot):
        fx, fz = footprint(poi, rot)
        if not grid.can_place(x, z, fx, fz):
            return False
        if blocked_by_water(x, z, fx, fz):
            return False
        grid.place(x, z, fx, fz)
        placed.append((poi["name"], int(x), int(z), rot))
        return True

    # --- Trader pass: one per road polyline start, near the network ---
    if traders:
        for line in roads[:8]:
            hx, hz = line[0]
            trader = rng.choice(traders)
            for _ in range(60):
                rot = rng.randint(0, 3)
                fx, fz = footprint(trader, rot)
                tx = hx + rng.randint(-250, 250)
                tz = hz + rng.randint(-250, 250)
                if try_place(trader, tx, tz, rot):
                    break

    # --- Lot pass: walk each road segment, filling both kerbs ---
    rejected = 0
    # Shuffle the segment order. Walking segments in generation order means a
    # target reached part-way leaves the network visibly half-built: the Chicago
    # grid filled its top-left densely and left the right side with horizontal
    # streets only. Randomising the order spreads any shortfall evenly instead
    # of concentrating it in one corner.
    ordered = list(_segments(roads))
    rng.shuffle(ordered)
    for (x0, z0), (x1, z1) in ordered:
        if len(placed) >= target_pois:
            break
        dx, dz = x1 - x0, z1 - z0
        length = float(np.hypot(dx, dz))
        if length < 1:
            continue
        ux, uz = dx / length, dz / length
        # True perpendicular. Roads between hubs are diagonal, and offsetting a
        # lot by an axis-aligned distance puts it inside the road band: the road
        # is stamped as axis-aligned squares, whose half-extent along a 45-degree
        # perpendicular is ROAD_HALF_WIDTH * sqrt(2), not ROAD_HALF_WIDTH.
        px, pz = -uz, ux
        kerb = ROAD_HALF_WIDTH * (abs(px) + abs(pz))
        x_dominant = abs(dx) >= abs(dz)

        for side in (+1, -1):
            cursor = 0.0
            guard = 0
            while cursor < length and len(placed) < target_pois:
                guard += 1
                if guard > 4000:
                    break
                poi = rng.choice(regular)
                # Face the building toward the kerb it sits on.
                if x_dominant:
                    rot = 0 if side > 0 else 2
                else:
                    rot = 1 if side > 0 else 3
                fx, fz = footprint(poi, rot)

                # Extent of an axis-aligned fx*fz box measured along an arbitrary
                # unit direction, used both to clear the kerb and to advance.
                depth = abs(px) * fx + abs(pz) * fz
                along = abs(ux) * fx + abs(uz) * fz

                cx = x0 + ux * cursor
                cz = z0 + uz * cursor
                dist = kerb + depth / 2.0 + 1.0
                lot_x = cx + side * px * dist - fx / 2.0
                lot_z = cz + side * pz * dist - fz / 2.0

                if try_place(poi, lot_x, lot_z, rot):
                    cursor += along + LOT_GAP
                else:
                    rejected += 1
                    cursor += max(8.0, along / 2.0)

    # --- Wilderness pass ---
    # Road-side lots alone leave a dead ring around every map: measured p95
    # radial spread was 0.72 against 0.98 in Pregen08k01 and New-York-Undead-III,
    # both of which carry POIs right out to the edge. Real maps scatter
    # wilderness POIs across everything the road network does not reach.
    wilderness = [p for p in valid
                  if any(t in p.get("tags", []) for t in WILDERNESS_TAGS)]
    if not wilderness:
        wilderness = regular
    scattered = 0
    if wilderness and wilderness_pois > 0:
        margin = 64
        limit = half - margin
        for _ in range(wilderness_pois * 12):
            if scattered >= wilderness_pois:
                break
            poi = rng.choice(wilderness)
            rot = rng.randint(0, 3)
            fx, fz = footprint(poi, rot)
            x = rng.randint(-limit, limit - fx)
            z = rng.randint(-limit, limit - fz)
            # Keep a little clear space so wilderness POIs do not butt up against
            # town lots or each other.
            if not grid.can_place(x - 8, z - 8, fx + 16, fz + 16):
                continue
            if try_place(poi, x, z, rot):
                scattered += 1
        print(f"[Hydrogen2026] Wilderness pass placed {scattered} POIs.")

    with open(out_path, "w") as xml:
        xml.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        xml.write("<prefabs>\n")
        for name, x, z, rot in placed:
            xml.write(f'  <decoration type="model" name="{name}" '
                      f'position="{x},0,{z}" rotation="{rot}" y_is_groundlevel="true" />\n')
        xml.write("</prefabs>\n")

    # Report against what the road network can physically hold, not a constant.
    # "placed 256/1500" is not a failure if the chosen preset only laid down
    # enough kerb for 300 lots -- but it IS a failure if it laid down enough for
    # 1200. Capacity is total kerb length (both sides) over mean lot pitch.
    total_road = sum(float(np.hypot(b[0] - a[0], b[1] - a[1]))
                     for a, b in _segments(roads))
    mean_extent = float(np.mean([(p["size_x"] + p["size_z"]) / 2.0 for p in regular]))
    capacity = int(2.0 * total_road / (mean_extent + LOT_GAP)) if mean_extent else 0
    reachable = max(1, min(target_pois, capacity))
    fill = 100.0 * len(placed) / reachable

    verdict = "OK" if fill >= 70 else "SHORT"
    print(f"[Hydrogen2026] {verdict}: placed {len(placed)} POIs "
          f"({fill:.0f}% of the {reachable} this road network can hold; "
          f"target was {target_pois}; {rejected} lots rejected) "
          f"in {time.time() - start:.2f}s.")
    if capacity < target_pois:
        print(f"[Hydrogen2026] Note: {len(roads)} roads over {total_road:.0f} blocks "
              f"caps this map at ~{capacity} lots. Raise Cities/Towns, enlarge the "
              f"map, or pick a denser preset to reach {target_pois}.")

    return out_path
