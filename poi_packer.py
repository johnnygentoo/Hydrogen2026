import os
import json
import math
import random
import time
import numpy as np

import map_generator
import towns

# Tags that mark a POI as belonging out in the country rather than in a town.
WILDERNESS_TAGS = ("wilderness", "rural", "countryresidential", "countrytown",
                   "oldwest", "farm")

# Half-width of a road surface, in blocks. Streets are 10 wide; the highways
# between hubs are 16, close to the ~20-block asphalt in Pregen08k01's splat3.
ROAD_HALF_WIDTH = 5
TRUNK_HALF_WIDTH = 8

# Trunk roads are routed on a coarse grid: one cell per this many blocks,
# never finer than ROUTE_CELL_MIN. Water is impassable; climbing costs extra.
ROUTE_CELL_MIN = 8
ROUTE_GRID = 512
ROUTE_SLOPE_COST = 6.0
# Extra cost of a routing cell of water. Highways used to treat water as
# impassable, so once rivers crossed the map the towns either side of one were
# joined by a straight line clipped to land -- a highway with a gap in it.
# Water is now crossed on a causeway, at a price that makes a road prefer a
# river's narrows to a lake and a detour to a long crossing.
ROUTE_WATER_COST = 30.0
# Simplification tolerance for the routed path, in cells.
ROUTE_SIMPLIFY = 1.5
# Per towns.HIGHWAY_ROUTES: (cost of climbing, cost of the wander noise,
# simplify tolerance in cells). Direct barely minds hills and is drawn with
# few vertices; winding minds them a lot and is pushed about by noise.
ROUTE_STYLES = {"direct": (0.5, 0.0, 4.0),
                "default": (ROUTE_SLOPE_COST, 0.0, ROUTE_SIMPLIFY),
                "winding": (14.0, 3.0, 0.75)}

# The terrain under a road is smoothed along its length with this window
# (blocks) and blended out to this many half-widths either side.
ROAD_PROFILE_WINDOW = 48
ROAD_SKIRT_HALF_WIDTHS = 3
# Road grading works tile by tile so a long diagonal road never materialises
# its whole bounding box.
ROAD_TILE = 128

# Steepest a graded road may climb, in blocks per block of travel. Smoothing
# alone left 1.6 on Extreme terrain -- a wall, not a road. A road that has to
# climb faster than this is cut into the hill (or built up on a fill) instead.
MAX_ROAD_GRADE = 0.5

# Buildings keep this many blocks clear of any lake. The lake and its rim are
# never regraded (see pack_cities), so a lot needs a little dry ground between
# its edge and the shore to blend its skirt into.
LAKE_SHORE_GAP = 4

# dtm.raw stores 256 units per block (see boilerplate.DTM_UNITS_PER_BLOCK).
DTM_UNITS_PER_BLOCK = 256

# Every shipped world flattens the terrain under a POI to exactly one level and
# writes the decoration's y as that level plus one: sampling Pregen08k01 gives
# terrain 47.2 under a house whose y is 48, 40.2 under a quarry at 41, and so
# on for 96% of its 5302 decorations. The 0.2-block remainder is what the
# game's own generator leaves, so it is reproduced rather than rounded away.
GROUND_FRACTION = int(0.2 * DTM_UNITS_PER_BLOCK)

# A lot whose ground varies more than this (in blocks) is not built on: the
# flattening would carve a cliff into a hillside. Vanilla's steepest lots
# (army_camp_02 in Pregen08k01) span about six blocks; eight keeps the ramps
# between neighbouring lots walkable.
MAX_LOT_SLOPE_BLOCKS = 8

# Flattening a lot on sloping ground leaves a step at its edge; the surrounding
# terrain is blended out to meet it. Run (blocks of horizontal blend) per block
# of vertical difference, with bounds.
SKIRT_RUN_PER_BLOCK = 3
SKIRT_MIN, SKIRT_MAX = 4, 64

# Where two lots sit close together their skirts fight over the gap and the
# later one wins, leaving a step at the earlier lot's edge. After every lot is
# stamped, the free cells within this margin of each lot are relaxed toward
# the mean of their neighbours, which turns the gap into a ramp.
RELAX_MARGIN = 8
RELAX_ITERATIONS = 12

# The world is 256 blocks tall. A skyscraper whose roof would poke through that
# ceiling gets clipped by the game, so it is refused instead.
WORLD_HEIGHT = 255
# And it has a floor. A prefab's YOffset sinks it below the ground it stands
# on -- house_old_ranch_13's basement goes 44 blocks down, bunker_00 and the
# deepest caves 30 -- so on low ground near deep water the bottom of the
# prefab would sit in or under bedrock (y=0). Its lowest block must clear this.
MIN_POI_BOTTOM = 3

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


class RoadNetwork(list):
    """
    A list of polylines in world coordinates, plus what the packer needs to
    know about them: the first `trunk_count` polylines are highways, the rest
    are streets; `hubs` are the settlement centres; `settlements` the
    towns.Settlement layouts the streets belong to; `half_widths`, when set,
    the half-width of each polyline (streets differ by settlement kind).
    """
    trunk_count = 0
    hubs = ()
    settlements = ()
    half_widths = None

    def half_width(self, index):
        if self.half_widths is not None and index < len(self.half_widths):
            return self.half_widths[index]
        return TRUNK_HALF_WIDTH if index < self.trunk_count else ROAD_HALF_WIDTH

    def adopt(self, other):
        """Copies everything but the polylines from another network."""
        self.trunk_count = other.trunk_count
        self.hubs = other.hubs
        self.settlements = other.settlements
        self.half_widths = other.half_widths


class _Terrain:
    """
    Coarse view of the map for routing: which cells are water, and the mean
    height of each cell in blocks. None of the full-resolution arrays are
    touched again after construction.
    """

    def __init__(self, map_size, water_mask, height_array):
        self.size = map_size
        self.cell = max(ROUTE_CELL_MIN, map_size // ROUTE_GRID)
        n = map_size // self.cell
        self.n = n
        c = self.cell
        if water_mask is not None and water_mask.shape[0] == map_size:
            self.water = water_mask.reshape(n, c, n, c).any(axis=(1, 3))
        else:
            self.water = np.zeros((n, n), dtype=bool)
        if height_array is not None and height_array.shape[0] == map_size:
            self.height = (height_array.reshape(n, c, n, c)
                           .mean(axis=(1, 3), dtype=np.float32) / 256.0)
        else:
            self.height = np.zeros((n, n), dtype=np.float32)

    def to_cell(self, x, z):
        half = self.size // 2
        cx = min(self.n - 1, max(0, int(x + half) // self.cell))
        cz = min(self.n - 1, max(0, int(z + half) // self.cell))
        return cx, cz

    def to_world(self, cx, cz):
        half = self.size // 2
        return (cx * self.cell + self.cell // 2 - half,
                cz * self.cell + self.cell // 2 - half)

    def is_water(self, x, z):
        cx, cz = self.to_cell(x, z)
        return bool(self.water[cz, cx])

    def nearest_land(self, x, z):
        """The dry cell centre closest to (x, z), or (x, z) if it is dry."""
        if not self.is_water(x, z):
            return int(x), int(z)
        dry_z, dry_x = np.nonzero(~self.water)
        if dry_z.size == 0:
            return int(x), int(z)
        cx, cz = self.to_cell(x, z)
        i = int(np.argmin((dry_x - cx) ** 2 + (dry_z - cz) ** 2))
        return self.to_world(int(dry_x[i]), int(dry_z[i]))

    def route(self, a, b, avoid=None, style="default", wander=None):
        """
        A* from world point a to world point b, 8-connected, paying extra to
        climb and a lot extra to cross water (see build_crossings). Returns a polyline in world coordinates, or
        None if b cannot be reached (an island, or a hub ringed by water).
        avoid, a coarse bool grid like self.water, marks cells the route may
        not cross (other towns); the cells around both ends are always open.
        style is a ROUTE_STYLES key; wander, a 0..1 noise grid like
        self.height, is what a winding road is pushed about by.
        """
        slope_cost, wander_cost, tolerance = ROUTE_STYLES.get(style, ROUTE_STYLES["default"])
        if wander is None:
            wander_cost = 0.0
        import heapq
        sa, sb = self.to_cell(*a), self.to_cell(*b)
        if self.water[sa[1], sa[0]] or self.water[sb[1], sb[0]]:
            return None
        n = self.n
        h = self.height
        wet = self.water
        blocked = np.zeros_like(wet)
        if avoid is not None:
            blocked = avoid.copy()
            for cx, cz in (sa, sb):
                blocked[max(0, cz - 2):cz + 3, max(0, cx - 2):cx + 3] = False
        best = {sa: 0.0}
        came = {}
        heap = [(0.0, sa)]
        steps = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 1.41421), (1, -1, 1.41421), (-1, 1, 1.41421), (-1, -1, 1.41421))
        cell = float(self.cell)
        while heap:
            f, cur = heapq.heappop(heap)
            if cur == sb:
                break
            g = best[cur]
            if f - g > 1e-9 and f > g + np.hypot(sb[0] - cur[0], sb[1] - cur[1]) + 1e-6:
                continue
            cx, cz = cur
            hc = h[cz, cx]
            for dx, dz, d in steps:
                nx, nz = cx + dx, cz + dz
                if nx < 0 or nz < 0 or nx >= n or nz >= n or blocked[nz, nx]:
                    continue
                if wet[nz, nx]:
                    ng = g + d * (1.0 + ROUTE_WATER_COST)
                else:
                    slope = abs(float(h[nz, nx]) - float(hc)) / (d * cell)
                    ng = g + d * (1.0 + slope_cost * slope)
                if wander_cost:
                    ng += d * wander_cost * float(wander[nz, nx])
                nxt = (nx, nz)
                if ng < best.get(nxt, float("inf")):
                    best[nxt] = ng
                    came[nxt] = cur
                    heapq.heappush(heap, (ng + np.hypot(sb[0] - nx, sb[1] - nz), nxt))
        if sb not in best:
            return None
        path = [sb]
        while path[-1] != sa:
            path.append(came[path[-1]])
        path.reverse()
        pts = _simplify(path, tolerance)
        line = [self.to_world(cx, cz) for cx, cz in pts]
        # Snap the ends onto the hubs themselves so streets and traders that
        # anchor on the hub meet the road.
        line[0], line[-1] = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
        return _polyline(line)

    def clip_to_land(self, line):
        """
        Splits a polyline wherever it crosses water, dropping the wet parts.
        Returns a list of polylines (possibly empty).
        """
        pieces, cur = [], []
        for (x0, z0), (x1, z1) in zip(line, line[1:]):
            steps = max(2, int(np.hypot(x1 - x0, z1 - z0) / self.cell * 2) + 1)
            for t in np.linspace(0.0, 1.0, steps):
                x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
                if self.is_water(x, z):
                    if len(cur) >= 2:
                        pieces.append(_polyline(_simplify(cur, 0.5)))
                    cur = []
                else:
                    if not cur or (int(x), int(z)) != cur[-1]:
                        cur.append((x, z))
        # Only the shoreline ends are new vertices. Keeping every sample
        # turned each street into a chain of 4-block segments, which the lot
        # pass walked one lot attempt per segment.
        if len(cur) >= 2:
            pieces.append(_polyline(_simplify(cur, 0.5)))
        return [p for p in pieces if _length(p) >= 6 * ROAD_HALF_WIDTH]


def _length(line):
    return sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(line, line[1:]))


def _simplify(points, tolerance):
    """Douglas-Peucker on a list of (x, z)."""
    if len(points) < 3:
        return list(points)
    (x0, z0), (x1, z1) = points[0], points[-1]
    dx, dz = x1 - x0, z1 - z0
    norm = np.hypot(dx, dz)
    best, index = 0.0, 0
    for i in range(1, len(points) - 1):
        px, pz = points[i]
        d = (abs(dx * (z0 - pz) - dz * (x0 - px)) / norm if norm
             else np.hypot(px - x0, pz - z0))
        if d > best:
            best, index = d, i
    if best <= tolerance:
        return [points[0], points[-1]]
    left = _simplify(points[:index + 1], tolerance)
    right = _simplify(points[index:], tolerance)
    return left[:-1] + right


def build_road_network(map_size, style_preset, rng, city_density=2, town_density=2,
                       water_mask=None, height_array=None, plan=None):
    """
    Lays out every settlement of the plan (towns.TownPlan; derived from the
    style preset and the Cities/Towns dropdowns when not given) and joins
    them with highways. Returns a RoadNetwork: highways first, then every
    settlement's streets, with the layouts in .settlements.

    With a water mask and heightmap, settlements pick flat dry ground, drop
    blocks that are wet or steep, and highways are routed around water, up
    gentle slopes, and around the towns they do not serve. Without them (the
    wizard's live estimate) the map is treated as flat dry land.
    """
    plan = plan or towns.plan_for_preset(style_preset, map_size, city_density, town_density)
    terrain = _Terrain(map_size, water_mask, height_array)
    settlements = towns.lay_out(rng, plan, map_size, terrain)

    # Highways may not cut across a town they are not joining.
    avoid = np.zeros_like(terrain.water)
    for st in settlements:
        for b in st.blocks:
            c0 = terrain.to_cell(b.x0, b.z0)
            c1 = terrain.to_cell(b.x1, b.z1)
            avoid[c0[1]:c1[1] + 1, c0[0]:c1[0] + 1] = True

    highways = []
    wander = None
    if plan.routes == "winding":
        wander = map_generator._fbm(terrain.n, max(2, terrain.n // 10), 3, 0.5,
                                    np.random.default_rng(rng.getrandbits(32)))
    for i, j in towns.highway_links(settlements, plan.highways):
        a = towns.gateway(settlements[i], settlements[j].centre)
        b = towns.gateway(settlements[j], settlements[i].centre)
        # Where a highway comes into town is where vanilla puts the trader.
        settlements[i].gateways.append(a)
        settlements[j].gateways.append(b)
        line = terrain.route(a, b, avoid=avoid, style=plan.routes, wander=wander)
        if line is None:
            highways.extend(terrain.clip_to_land(_polyline([a, b])))
        else:
            highways.append(line)

    roads = RoadNetwork(highways)
    widths = [TRUNK_HALF_WIDTH] * len(highways)
    for st in settlements:
        for street in st.streets:
            for piece in terrain.clip_to_land(_polyline(street)):
                roads.append(piece)
                widths.append(st.kind.street_half_width)
    roads.trunk_count = len(highways)
    roads.half_widths = widths
    roads.hubs = tuple(st.centre for st in settlements) or ((0, 0),)
    roads.settlements = tuple(settlements)
    return roads


# A causeway stands this many blocks wide either side of the road surface.
CAUSEWAY_SHOULDER = 3

# Lone traders. Roadside ones keep at least ROADSIDE_SPACING (vanilla's closest
# pair, in Pregen08k02, is 463 apart) from every other
# trader and stand this far clear of any town's outer edge.
ROADSIDE_SPACING = 500
ROADSIDE_TOWN_CLEARANCE = 200
ROADSIDE_STEP = 160
# Players start within reach of a trader: in Pregen06k01-08k02 every one of
# 201 spawnpoints is within 940 blocks of one (median 420-680).
SPAWN_TRADER_REACH = 900
# Starter traders are added until this much of the start zone (blocks^2,
# per spawnpoint wanted) lies within reach, or STARTER_TRADERS_MAX are in.
STARTER_AREA_PER_SPAWN = 40000
STARTER_TRADERS_MAX = 6
# How far from the point it wants a lone trader may look for flat ground,
# and how near a highway it must be to stand beside it instead.
LONE_SEARCH = 240
LONE_ROAD_SNAP = 400
# A biome covering less of the map than this is not somewhere to send a
# trader, and how many spots to try for a trader no town had room for.
TRADER_BIOME_MIN_SHARE = 0.01
CHAIN_ROAD_TRIES = 60
CHAIN_OPEN_TRIES = 60


def build_crossings(height, water_mask, water_levels, roads):
    """
    Raises a causeway wherever a highway crosses water: the road and its
    shoulders become dry ground just above the surface they cross, and leave
    the water mask and the level map. Its sides slope into the water and the
    bed beside it is raised into a shelf, so a swimmer can climb out onto it.
    Both sides of a causeway keep the same level, so neither drains into the
    other. Returns cells filled.
    """
    from PIL import Image, ImageDraw
    if water_mask is None or not water_mask.any() or not roads.trunk_count:
        return 0
    size = height.shape[0]
    half = size // 2
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for i in range(roads.trunk_count):
        line = roads[i]
        hw = roads.half_width(i) + CAUSEWAY_SHOULDER
        pts = [(x + half, z + half) for x, z in line]
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=2 * hw, joint="curve")
    road = np.asarray(img) > 0
    del img
    zs, xs = np.nonzero(road & water_mask)
    if zs.size == 0:
        return 0
    if water_levels is not None:
        lv = water_levels[zs, xs].astype(np.int32)
    else:
        # No level map: the shore around the crossing is the best guess.
        lv = np.full(zs.size, int(np.median(height[~water_mask][::97])) // DTM_UNITS_PER_BLOCK)
    deck = (lv + 1) * DTM_UNITS_PER_BLOCK + GROUND_FRACTION
    height[zs, xs] = np.maximum(height[zs, xs], deck).astype(np.uint16)
    water_mask[zs, xs] = False
    if water_levels is not None:
        water_levels[zs, xs] = 0
        # Outermost cells first: the lip a bank has, then up to the deck.
        filled = np.zeros(height.shape, dtype=bool)
        filled[zs, xs] = True
        edge = map_generator._dilate8(water_mask)[zs, xs]
        lip = ((lv[edge] + map_generator.SHORE_LIP) * DTM_UNITS_PER_BLOCK).astype(np.uint16)
        height[zs[edge], xs[edge]] = np.minimum(height[zs[edge], xs[edge]], lip)
        map_generator.shelve_beside(height, water_levels, filled)
    return int(zs.size)


def _road_half_width(roads, index):
    return roads.half_width(index) if isinstance(roads, RoadNetwork) else ROAD_HALF_WIDTH


def stamp_roads(grid, roads, half_width=None):
    """
    Marks every road surface in the occupancy grid, each [c - hw, c + hw)
    either side of its centreline. Rasterised in one pass with PIL: a Python
    loop over every block of road took seconds per city at 16384.
    """
    from PIL import Image, ImageDraw
    size = grid.size
    half = size // 2
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(roads):
        hw = half_width if half_width is not None else _road_half_width(roads, i)
        pts = [(x + half, z + half) for x, z in line]
        for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
            if x0 == x1 or z0 == z1:
                draw.rectangle([min(x0, x1) - hw, min(z0, z1) - hw,
                                max(x0, x1) + hw - 1, max(z0, z1) + hw - 1], fill=255)
            else:
                draw.line([(x0, z0), (x1, z1)], fill=255, width=int(2 * hw * 1.42) + 1)
        for x, z in pts:
            draw.rectangle([x - hw, z - hw, x + hw - 1, z + hw - 1], fill=255)
    grid.grid |= np.asarray(img) > 0


def _limit_grade(prof, step):
    """
    Caps the slope of a profile at `step` per sample. A forward pass lets the
    profile rise or fall at most `step` from the sample before it, a backward
    pass does the same from the far end, and the mean of the two -- each of
    which obeys the cap -- obeys it too without favouring either direction.
    """
    fwd = prof.copy()
    for i in range(1, len(fwd)):
        fwd[i] = min(max(fwd[i], fwd[i - 1] - step), fwd[i - 1] + step)
    bwd = prof.copy()
    for i in range(len(bwd) - 2, -1, -1):
        bwd[i] = min(max(bwd[i], bwd[i + 1] - step), bwd[i + 1] + step)
    return (fwd + bwd) * 0.5


def settle_roads(height, roads, frozen=None):
    """
    Smooths the terrain under every road.

    The height along each polyline is sampled block by block, run through a
    moving average and capped at MAX_ROAD_GRADE, then the road surface is set
    to that profile and the ground either side blended out to it, so a road
    climbs a hill as a graded cut rather than a ribbon of asphalt painted over
    every bump. Highways are done first so the streets that branch off them
    start at the highway's level.

    Each cell takes the profile interpolated at its own position along the
    road. Looking it up by truncated index turned the smooth profile back into
    a staircase: the profile measured 0.012 blocks of roughness, the road
    written from it 0.17.

    frozen, a bool [z, x] array, marks cells that must not change (lakes and
    their rims).
    """
    size = height.shape[0]
    half = size // 2
    win = ROAD_PROFILE_WINDOW
    for i, line in enumerate(roads):
        if len(line) < 2:
            continue
        hw = _road_half_width(roads, i)
        # Cumulative profile along the polyline at one-block spacing.
        seg_len = [float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(line, line[1:])]
        total = sum(seg_len)
        if total < 2:
            continue
        n = int(total) + 1
        ts = np.linspace(0.0, total, n)
        prof = np.empty(n, dtype=np.float32)
        acc = 0.0
        j = 0
        for (x0, z0), (x1, z1), L in zip(line, line[1:], seg_len):
            while j < n and ts[j] <= acc + L + 1e-6:
                f = (ts[j] - acc) / L if L else 0.0
                x = min(size - 1, max(0, int(x0 + (x1 - x0) * f) + half))
                z = min(size - 1, max(0, int(z0 + (z1 - z0) * f) + half))
                prof[j] = height[z, x]
                j += 1
            acc += L
        while j < n:
            prof[j] = prof[j - 1] if j else 0.0
            j += 1
        ground = prof.copy()
        if n > win:
            pad = np.pad(prof, win // 2, mode="edge")
            kernel = np.ones(win, dtype=np.float32) / win
            prof = np.convolve(pad, kernel, mode="same")[win // 2:win // 2 + n]
        spacing = total / (n - 1) if n > 1 else 1.0
        prof = _limit_grade(prof.astype(np.float64),
                            MAX_ROAD_GRADE * DTM_UNITS_PER_BLOCK * spacing)
        # Each cell is pulled as hard as the strongest segment pulls it (the
        # smallest blend weight), toward the average of every segment's
        # target weighted by how hard each pulls, and the road is written
        # once. Blending segment after segment compounded wherever skirts
        # overlapped and squeezed them into a step; taking only the strongest
        # segment's target jumped 3 blocks on the outside of every bend, where
        # neighbouring cells are nearest to different segments.
        tiles = {}
        T = ROAD_TILE
        acc = 0.0
        for (x0, z0), (x1, z1), L in zip(line, line[1:], seg_len):
            if L < 1:
                acc += L
                continue
            # The skirt widens with the cut or fill it has to hide, at the same
            # run per block as a lot's skirt. A fixed three half-widths blended
            # a 34-block cut out over 10 blocks: a 7.5-block cliff.
            i0 = int(np.searchsorted(ts, acc))
            i1 = max(i0 + 1, int(np.searchsorted(ts, acc + L, side="right")))
            dev = float(np.abs(prof[i0:i1] - ground[i0:i1]).max())
            reach = int(min(hw + SKIRT_MAX, max(
                hw * ROAD_SKIRT_HALF_WIDTHS,
                hw + dev / DTM_UNITS_PER_BLOCK * SKIRT_RUN_PER_BLOCK)))
            bx0 = max(0, int(min(x0, x1)) + half - reach)
            bx1 = min(size, int(max(x0, x1)) + half + reach + 1)
            bz0 = max(0, int(min(z0, z1)) + half - reach)
            bz1 = min(size, int(max(z0, z1)) + half + reach + 1)
            ux, uz = (x1 - x0) / L, (z1 - z0) / L
            for tz in range(bz0 // T, (bz1 - 1) // T + 1):
                for tx in range(bx0 // T, (bx1 - 1) // T + 1):
                    # Skip tiles the capsule cannot reach: a long diagonal
                    # segment's bounding box is mostly far from the segment.
                    cx, cz = tx * T + T / 2 - half - x0, tz * T + T / 2 - half - z0
                    ct = min(max(cx * ux + cz * uz, 0.0), L)
                    if np.hypot(cx - ct * ux, cz - ct * uz) > reach + T * 0.71:
                        continue
                    cz0, cz1 = max(bz0, tz * T), min(bz1, tz * T + T)
                    cx0, cx1 = max(bx0, tx * T), min(bx1, tx * T + T)
                    xs = np.arange(cx0, cx1, dtype=np.float32) - half - x0
                    zs = np.arange(cz0, cz1, dtype=np.float32) - half - z0
                    # Distance to the nearest point ON the segment, so its
                    # influence is a capsule. A strip (0 <= t <= L) stopped
                    # dead at the segment's ends and left every dead end and
                    # the outside of every bend as a cut face.
                    t = np.clip(xs[None, :] * ux + zs[:, None] * uz, 0.0, L)
                    d = np.hypot(xs[None, :] - t * ux, zs[:, None] - t * uz)
                    w = np.clip((d - hw) / float(reach - hw), 0.0, 1.0)
                    if w.min() >= 1.0:
                        continue
                    w = w * w * (3.0 - 2.0 * w)
                    tile = tiles.get((tz, tx))
                    if tile is None:
                        tile = tiles[(tz, tx)] = (np.ones((T, T), dtype=np.float32),
                                                  np.zeros((T, T), dtype=np.float64),
                                                  np.zeros((T, T), dtype=np.float64))
                    best_w, sum_k, sum_kt = tile
                    sub = (slice(cz0 - tz * T, cz1 - tz * T),
                           slice(cx0 - tx * T, cx1 - tx * T))
                    k = (1.0 - w) ** 2
                    best_w[sub] = np.minimum(best_w[sub], w)
                    sum_k[sub] += k
                    sum_kt[sub] += k * np.interp(acc + t, ts, prof)
            acc += L

        for (tz, tx), (best_w, sum_k, sum_kt) in tiles.items():
            z0_, x0_ = tz * T, tx * T
            z1_, x1_ = min(size, z0_ + T), min(size, x0_ + T)
            best_w = best_w[:z1_ - z0_, :x1_ - x0_]
            sum_k = sum_k[:z1_ - z0_, :x1_ - x0_]
            best_t = (sum_kt[:z1_ - z0_, :x1_ - x0_] / np.maximum(sum_k, 1e-12)).astype(np.float32)
            touch = best_w < 1.0
            if frozen is not None:
                touch &= ~frozen[z0_:z1_, x0_:x1_]
            if not touch.any():
                continue
            block = height[z0_:z1_, x0_:x1_]
            blended = best_t + (block.astype(np.float32) - best_t) * best_w
            block[touch] = np.clip(np.rint(blended[touch]), 0, 65535).astype(np.uint16)

# Settlement ground is eased into a surface no steeper than this (blocks per
# block) before anything is built, so neighbouring lots a gap apart settle
# within a block of each other. Levelling each lot on its own left 5-block
# cliffs in the 1-2 block strips between packed lots on a hillside.
TOWN_MAX_SLOPE = 1.0 / 48
# The eased surface is built on a coarse grid (blocks per cell) from the
# terrain averaged over this radius, and blended back to natural ground over
# this many blocks outside the town.
TOWN_CELL = 8
TOWN_BLUR = 48
TOWN_SKIRT = 64
# Lakes and this much of their shore keep their natural ground.
TOWN_SHORE_KEEP = 4


def _box_blur(a, r):
    """Mean over a (2r+1)^2 window, edges clamped, via summed-area tables."""
    if r <= 0:
        return a.copy()
    p = np.pad(a, r, mode="edge").astype(np.float64)
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    n, m = a.shape
    return ((c[k:k + n, k:k + m] - c[:n, k:k + m] - c[k:k + n, :m] + c[:n, :m])
            / (k * k)).astype(np.float32)


def _sweep(a, step, op):
    """Min-plus (op=np.minimum, +step) or max-minus (op=np.maximum, -step)
    sweeps along both axes: the L1 envelope of a with slope `step`."""
    out = a.copy()
    for axis in (1, 0):
        v = np.moveaxis(out, axis, 0)
        for i in range(1, v.shape[0]):
            v[i] = op(v[i], v[i - 1] + step)
        for i in range(v.shape[0] - 2, -1, -1):
            v[i] = op(v[i], v[i + 1] + step)
    return out


def _lipschitz(a, g):
    """Nearest-ish surface to a whose slope never exceeds g per cell: the
    mean of its upper and lower g-envelopes, each of which obeys g."""
    return (_sweep(a, g, np.minimum) + _sweep(a, -g, np.maximum)) * 0.5


def _upsample_rows(coarse, cell, rows, cols):
    """Bilinear sample of a coarse grid (cell blocks per sample, sample k at
    block k*cell + cell/2) at full-resolution rows x cols."""
    def axis_weights(n_full, n_coarse):
        f = (np.arange(n_full) + 0.5) / cell - 0.5
        f = np.clip(f, 0, n_coarse - 1)
        i0 = np.floor(f).astype(np.int32)
        i1 = np.minimum(i0 + 1, n_coarse - 1)
        return i0, i1, (f - i0).astype(np.float32)
    ci0, ci1, ct = axis_weights(cols, coarse.shape[1])
    ri0, ri1, rt = axis_weights(rows, coarse.shape[0])
    by_col = coarse[:, ci0] * (1 - ct) + coarse[:, ci1] * ct
    return by_col, ri0, ri1, rt


def flatten_settlements(height, settlements, frozen=None):
    """
    Eases the ground under every settlement, outskirts included, into a
    gently sloping surface before streets and lots are graded, the way the
    game's own generator levels its town tiles (rural ones too). Leaving the
    outskirts to level lot by lot left 3-block steps between neighbouring
    farms on Mountainous ground. Inside the town the terrain becomes the heavily
    averaged ground, limited to TOWN_MAX_SLOPE; outside it blends back to
    natural terrain over TOWN_SKIRT blocks. Lakes and their shores are
    untouched.
    """
    size = height.shape[0]
    half = size // 2
    c = TOWN_CELL
    for st in settlements:
        core = st.blocks
        if not core:
            continue
        inset = st.kind.street_half_width + towns.KERB
        pad = inset + TOWN_SKIRT + TOWN_BLUR
        x0 = max(0, (min(b.x0 for b in core) + half - pad) // c * c)
        z0 = max(0, (min(b.z0 for b in core) + half - pad) // c * c)
        x1 = min(size, -(-(max(b.x1 for b in core) + half + pad) // c) * c)
        z1 = min(size, -(-(max(b.z1 for b in core) + half + pad) // c) * c)
        nx, nz = (x1 - x0) // c, (z1 - z0) // c
        if nx < 2 or nz < 2:
            continue
        natural = height[z0:z0 + nz * c, x0:x0 + nx * c]
        coarse = natural.reshape(nz, c, nx, c).mean(axis=(1, 3), dtype=np.float32)

        town = np.zeros((nz, nx), dtype=bool)
        for b in core:
            bx0 = (b.x0 + half - inset - x0) // c
            bz0 = (b.z0 + half - inset - z0) // c
            bx1 = -(-(b.x1 + half + inset - x0) // c)
            bz1 = -(-(b.z1 + half + inset - z0) // c)
            town[max(0, bz0):bz1, max(0, bx0):bx1] = True

        surface = _lipschitz(_box_blur(coarse, max(1, TOWN_BLUR // c)),
                             TOWN_MAX_SLOPE * DTM_UNITS_PER_BLOCK * c)
        dist = np.where(town, 0.0, np.inf).astype(np.float32)
        dist = _sweep(dist, float(c), np.minimum)
        w = np.clip(dist / TOWN_SKIRT, 0.0, 1.0)
        w = (w * w * (3.0 - 2.0 * w)).astype(np.float32)
        if not (w < 1).any():
            continue

        keep = None
        if frozen is not None:
            keep = frozen[z0:z0 + nz * c, x0:x0 + nx * c]
            if keep.any():
                for _ in range(TOWN_SHORE_KEEP):
                    keep = map_generator._dilate8(keep)
            else:
                keep = None

        s_cols, ri0, ri1, rt = _upsample_rows(surface, c, nz * c, nx * c)
        w_cols, _, _, _ = _upsample_rows(w, c, nz * c, nx * c)
        for r0 in range(0, nz * c, 512):
            r1 = min(nz * c, r0 + 512)
            sl = slice(r0, r1)
            t = rt[sl, None]
            surf = s_cols[ri0[sl]] * (1 - t) + s_cols[ri1[sl]] * t
            ww = w_cols[ri0[sl]] * (1 - t) + w_cols[ri1[sl]] * t
            nat = natural[sl].astype(np.float32)
            new = surf + (nat - surf) * ww
            if keep is not None:
                new = np.where(keep[sl], nat, new)
            natural[sl] = np.clip(np.rint(new), 0, 65535).astype(np.uint16)


def _segments(roads):
    for line in roads:
        for a, b in zip(line, line[1:]):
            if a != b:
                yield a, b


def settle_terrain(height, lots, fixed_extra=None, frozen=None):
    """
    Flattens the terrain under every lot and returns each lot's decoration y.

    lots is a list of (x, z, size_x, size_z) in world coordinates; height is the
    uint16 [z, x] terrain and is modified in place. Each lot is levelled to the
    block its median ground sits on, the ring around it is blended out over a
    run proportional to the step it would otherwise leave, and the returned y
    is that level plus one -- the convention every shipped world follows.

    Skirts are blended first and footprints stamped last, so a neighbour's
    skirt can never tilt a lot that has already been levelled.

    fixed_extra marks cells the gap-ramping may not move (road surfaces);
    frozen marks cells nothing here may move (lakes and their rims).
    """
    size = height.shape[0]
    half = size // 2
    levels = []
    for x, z, fx, fz in lots:
        gx, gz = x + half, z + half
        patch = height[gz:gz + fz, gx:gx + fx]
        ground = int(np.median(patch)) // DTM_UNITS_PER_BLOCK if patch.size else 0
        levels.append(ground)

    for (x, z, fx, fz), ground in zip(lots, levels):
        level = ground * DTM_UNITS_PER_BLOCK + GROUND_FRACTION
        gx, gz = x + half, z + half
        patch = height[gz:gz + fz, gx:gx + fx]
        if patch.size == 0:
            continue
        step = max(abs(int(patch.max()) - level), abs(int(patch.min()) - level))
        run = int(min(SKIRT_MAX, max(SKIRT_MIN,
                                     step / DTM_UNITS_PER_BLOCK * SKIRT_RUN_PER_BLOCK)))
        x0, x1 = max(0, gx - run), min(size, gx + fx + run)
        z0, z1 = max(0, gz - run), min(size, gz + fz + run)
        if x0 >= x1 or z0 >= z1:
            continue
        window = height[z0:z1, x0:x1].astype(np.float32)
        xs = np.arange(x0, x1)
        zs = np.arange(z0, z1)
        # Chebyshev distance from each cell to the lot rectangle: 0 inside.
        dx = np.maximum(np.maximum(gx - xs, xs - (gx + fx - 1)), 0)
        dz = np.maximum(np.maximum(gz - zs, zs - (gz + fz - 1)), 0)
        d = np.maximum(dx[None, :], dz[:, None]).astype(np.float32)
        t = np.clip(d / float(run), 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)   # smoothstep: no crease at either end
        blended = np.clip(np.rint(level + (window - level) * t), 0, 65535)
        if frozen is not None:
            blended = np.where(frozen[z0:z1, x0:x1], window, blended)
        height[z0:z1, x0:x1] = blended.astype(np.uint16)

    fixed = (fixed_extra.copy() if fixed_extra is not None
             else np.zeros(height.shape, dtype=bool))
    if frozen is not None:
        fixed |= frozen
    for (x, z, fx, fz), ground in zip(lots, levels):
        gx, gz = x + half, z + half
        height[gz:gz + fz, gx:gx + fx] = ground * DTM_UNITS_PER_BLOCK + GROUND_FRACTION
        fixed[gz:gz + fz, gx:gx + fx] = True

    # Ramp the gaps. Lots are fixed; everything else near a lot drifts toward
    # the average of its four neighbours, which converges on a straight ramp
    # between two lots at different levels and leaves already-smooth ground
    # alone.
    m = RELAX_MARGIN
    for x, z, fx, fz in lots:
        gx, gz = x + half, z + half
        x0, x1 = max(0, gx - m), min(size, gx + fx + m)
        z0, z1 = max(0, gz - m), min(size, gz + fz + m)
        if x1 - x0 < 3 or z1 - z0 < 3:
            continue
        win = height[z0:z1, x0:x1].astype(np.float32)
        keep = fixed[z0:z1, x0:x1][1:-1, 1:-1]
        for _ in range(RELAX_ITERATIONS):
            avg = (win[:-2, 1:-1] + win[2:, 1:-1] + win[1:-1, :-2] + win[1:-1, 2:]) * 0.25
            win[1:-1, 1:-1] = np.where(keep, win[1:-1, 1:-1], avg)
        height[z0:z1, x0:x1] = np.clip(np.rint(win), 0, 65535).astype(np.uint16)

    return [ground + 1 for ground in levels]


def pack_cities(world_dir, map_size=8192, poi_db_path="poi_db.json", style_preset=0,
                target_pois=None, water_mask=None, seed=None,
                city_density=2, town_density=2, wilderness_pois=None,
                road_sink=None, height_array=None, plan=None, water_levels=None,
                start_zone=None, spawn_wanted=None, trader_sink=None,
                biome_array=None, start_biome="forest", warnings=None,
                max_counts=None, biome_ties=None):
    """
    Lays out the settlements, fills them with buildings, scatters the
    wilderness, and writes prefabs.xml.

    plan is a towns.TownPlan: settlement counts, sizes and densities per tier
    and the wilderness density. Without one it is derived from style_preset
    and the Cities/Towns dropdown indices. target_pois, if given, caps the
    number of town buildings; settlements are filled largest first and
    centre-out, so a cap leaves compact towns rather than scattered ones.

    height_array is the uint16 [z, x] terrain (the dtm.raw contents). It is
    REQUIRED for a world that works: each decoration's y is the ground level
    under its lot, and the terrain under every lot is flattened in place to
    that level, exactly as the game's own generator does. Without it every
    building is written at y=0 -- bedrock -- and lies buried under the terrain
    with only the tallest towers poking out.

    water_mask, if given, is a boolean [z, x] array marking tiles a POI must not
    be placed on. With a heightmap it is also treated as lakes already carved
    (map_generator.carve_water): the lake and its one-cell rim are never
    regraded, because a rim lowered below the surface lets the flood escape
    and a bed raised above it leaves dry ground in the lake.

    road_sink, if given, receives the road polylines; a RoadNetwork sink also
    receives which are highways and how wide each is, for the splat map.

    water_levels, carve_water's uint8 level map, is updated in place along
    with water_mask where a highway crosses water on a causeway.

    start_zone, a bool [z, x] map (any resolution) of where players may
    start, and spawn_wanted, how many spawnpoints, let plan.traders.near_spawn
    add traders until enough of the start zone is within reach of one.
    trader_sink, if given, receives the centre (x, z) of every trader players
    may start near: all of them, or with plan.traders.by_biome those standing
    in start_biome, whenever there are any.

    biome_array is the [z, x] RGB biome map (south row first, any resolution)
    plan.traders.by_biome reads; without it traders ignore biome. warnings, if
    given, is a list that receives anything the player should be told.

    max_counts, {part of a prefab name: most allowed on the map}, are the
    game's own limits on one-off buildings (core.game_max_counts). Traders
    are not held to it: plan.traders says how many there are.

    biome_ties, {part of a prefab name: biomes it may stand in}, are the
    game's own rules on which buildings belong where (core.game_biome_ties),
    read against biome_array. Traders follow plan.traders.by_biome instead.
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
    plan = plan or towns.plan_for_preset(style_preset, map_size, city_density, town_density)

    def is_trader(p):
        return "trader" in p.get("tags", []) or "trader" in p["name"].lower()

    tplan = plan.traders
    traders = [p for p in valid if is_trader(p)]
    regular = [p for p in valid if not is_trader(p)] or valid
    if tplan.names is not None:
        allowed = {n.lower() for n in tplan.names}
        picked = [p for p in traders if p["name"].lower() in allowed]
        if not picked and tplan.names:
            print("[Hydrogen2026] WARNING: none of the chosen traders is in the "
                  "building database; using all of them.")
        traders = picked if (picked or not tplan.names) else traders
    if tplan.count == "none":
        traders = []
    limits = {}
    for p in regular:
        caps = [n for part, n in (max_counts or {}).items() if part in p["name"].lower()]
        if caps:
            limits[p["name"]] = min(caps)
    limited_placed = {}
    uses = {}
    trader_names = {p["name"] for p in traders}
    trader_at = []

    biome_grid, trader_allowed = None, None
    if biome_array is not None:
        rgb = np.asarray(biome_array)
        biome_grid = np.full(rgb.shape[:2], -1, dtype=np.int8)
        for i, b in enumerate(towns.BIOME_TIERS):
            colour = np.array(map_generator.BIOME_COLORS[b], dtype=rgb.dtype)
            biome_grid[(rgb == colour).all(axis=2)] = i
    if biome_grid is not None and tplan.by_biome and traders:
        present = {b for i, b in enumerate(towns.BIOME_TIERS)
                   if (biome_grid == i).mean() > TRADER_BIOME_MIN_SHARE}
        trader_allowed = towns.trader_biomes(trader_names, present)
        # A patch of a biome too small to count follows the same rules.
        for b in towns.BIOME_TIERS:
            if b not in trader_allowed and present:
                near = min(present, key=lambda p: (
                    abs(towns.BIOME_TIERS.index(p) - towns.BIOME_TIERS.index(b)),
                    towns.BIOME_TIERS.index(p)))
                trader_allowed[b] = trader_allowed[near]

    def biome_at(x, z):
        n, m = biome_grid.shape
        i = biome_grid[min(n - 1, max(0, int((z + map_size / 2) * n / map_size))),
                       min(m - 1, max(0, int((x + map_size / 2) * m / map_size)))]
        return towns.BIOME_TIERS[i] if i >= 0 else None

    ties = {}
    if biome_grid is not None:
        for p in regular:
            for part, homes in (biome_ties or {}).items():
                if part in p["name"].lower():
                    ties[p["name"]] = ties.get(p["name"], frozenset()) | frozenset(homes)
    biome_rules = towns.BiomeRules(ties, biome_at) if ties else None

    trader_pool = towns.TraderPool(traders, uses, biome_at, trader_allowed)

    if wilderness_pois is None:
        wilderness_pois = int(plan.wilderness * (map_size ** 2) / 1e6)

    grid = OccupancyGrid(map_size)
    roads = build_road_network(map_size, style_preset, rng, water_mask=water_mask,
                               height_array=height_array, plan=plan)
    stamp_roads(grid, roads)
    if height_array is not None and water_mask is not None:
        filled = build_crossings(height_array, water_mask, water_levels, roads)
        if filled:
            print(f"[Hydrogen2026] Highways cross water on {filled} blocks of causeway.")
    frozen = None
    if height_array is not None and water_mask is not None and water_mask.any():
        frozen = map_generator._dilate8(water_mask)
    if height_array is not None:
        flatten_settlements(height_array, roads.settlements, frozen=frozen)
        settle_roads(height_array, roads, frozen=frozen)
        # Roads keep their graded surface when the lots beside them are
        # levelled; only the ground between is free to ramp.
        road_cells = grid.grid.copy()
    else:
        road_cells = None
    if road_sink is not None:
        # Hand the polylines back so the overview and splat maps can draw the
        # street network; nothing else needs them.
        road_sink.extend(roads)
        if isinstance(road_sink, RoadNetwork):
            road_sink.adopt(roads)
    settlements = roads.settlements
    print(f"[Hydrogen2026] Laid out {len(settlements)} settlements "
          f"({', '.join(f'{n} {k}' for k, n in _count_kinds(settlements))}), "
          f"{sum(len(s.blocks) for s in settlements)} blocks, "
          f"{roads.trunk_count} highways, {len(roads) - roads.trunk_count} streets.")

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
        g = LAKE_SHORE_GAP
        return bool(water_mask[max(0, gz - g):gz + fz + g,
                               max(0, gx - g):gx + fx + g].any())

    if height_array is None:
        print("[Hydrogen2026] WARNING: packing without a heightmap; every "
              "prefab will be written at y=0 and the world will not be playable.")

    def blocked_by_terrain(poi, x, z, fx, fz):
        if height_array is None:
            return False
        gx, gz = int(x) + half, int(z) + half
        patch = height_array[gz:gz + fz, gx:gx + fx]
        if patch.size == 0:
            return True
        lo, hi = int(patch.min()), int(patch.max())
        if (hi - lo) > MAX_LOT_SLOPE_BLOCKS * DTM_UNITS_PER_BLOCK:
            return True
        ground = int(np.median(patch)) // DTM_UNITS_PER_BLOCK
        bottom = ground + 1 + poi.get("y_offset", 0)
        roof = bottom + poi.get("size_y", 0)
        return roof > WORLD_HEIGHT or bottom < MIN_POI_BOTTOM

    placed = []
    c = towns.CLEARANCE

    def try_place(poi, x, z, rot, spacing=None):
        x, z = int(x), int(z)
        fx, fz = footprint(poi, rot)
        if poi["name"] in limits and limited_placed.get(poi["name"], 0) >= limits[poi["name"]]:
            return False
        if biome_rules and not biome_rules.allows_at(poi["name"], x + fx / 2, z + fz / 2):
            return False
        trader = poi["name"] in trader_names
        if trader:
            gap = tplan.spacing if spacing is None else spacing
            mx, mz = x + fx / 2, z + fz / 2
            if not trader_pool.fits_biome(poi["name"], mx, mz):
                return False
            if gap and any(math.hypot(mx - tx, mz - tz) < gap for tx, tz in trader_at):
                return False
        if not grid.can_place(x - c, z - c, fx + 2 * c, fz + 2 * c):
            return False
        if blocked_by_water(x, z, fx, fz):
            return False
        if blocked_by_terrain(poi, x, z, fx, fz):
            return False
        grid.place(x, z, fx, fz)
        placed.append((poi["name"], x, z, rot, fx, fz))
        if poi["name"] in limits:
            limited_placed[poi["name"]] = limited_placed.get(poi["name"], 0) + 1
        if trader:
            trader_at.append((x + fx / 2, z + fz / 2))
            uses[poi["name"]] = uses.get(poi["name"], 0) + 1
        return True

    highways = [roads[i] for i in range(roads.trunk_count)]

    def nearest_highway(x, z, within):
        """(point on a highway nearest (x, z), the road's direction there as a
        unit vector, its half-width), or None if none is within reach."""
        best, best_d = None, within
        for i, line in enumerate(highways):
            for (ax, az), (bx, bz) in zip(line, line[1:]):
                dx, dz = bx - ax, bz - az
                ll = dx * dx + dz * dz
                if ll == 0:
                    continue
                t = max(0.0, min(1.0, ((x - ax) * dx + (z - az) * dz) / ll))
                px, pz = ax + t * dx, az + t * dz
                d = math.hypot(x - px, z - pz)
                if d < best_d:
                    norm = math.sqrt(ll)
                    best, best_d = ((px, pz), (dx / norm, dz / norm), roads.half_width(i)), d
        return best

    def place_lone_trader(x, z, spacing=None, road=True, poi=None):
        """A trader on its own near (x, z): beside the nearest highway, its
        front to the road, when one passes close; otherwise on open ground
        nearby. poi asks for one trader in particular. Returns True if one
        went down."""
        if not len(trader_pool):
            return False
        poi = poi or trader_pool.pick(rng, 999, 999, at=(x, z))
        if poi is None:
            return False
        hw = nearest_highway(x, z, LONE_ROAD_SNAP) if road else None
        tries = []
        if hw is not None:
            (px, pz), (ux, uz), half_w = hw
            for along in (0, 40, -40, 80, -80, 140, -140, 200, -200):
                for side in (1, -1):
                    rx, rz = px + ux * along, pz + uz * along
                    # Buildings face the four compass points only, so the lot
                    # stands square to whichever axis the road mostly crosses.
                    if abs(uz) >= abs(ux):      # road runs north-south: lot east/west
                        rot = 3 if side > 0 else 1   # front toward the road
                        fx, fz = footprint(poi, rot)
                        cx, cz = rx + side * (half_w + 3 + fx / 2), rz
                    else:                       # road runs east-west: lot north/south
                        rot = 0 if side > 0 else 2
                        fx, fz = footprint(poi, rot)
                        cx, cz = rx, rz + side * (half_w + 3 + fz / 2)
                    tries.append((cx, cz, rot))
        else:
            for r in range(0, LONE_SEARCH + 1, 40):
                ring = max(1, r // 20)
                for k in range(ring):
                    a = 2 * math.pi * k / ring
                    tries.append((x + r * math.cos(a), z + r * math.sin(a), rng.randint(0, 3)))
        for cx, cz, rot in tries:
            fx, fz = footprint(poi, rot)
            if abs(cx) > half - 96 or abs(cz) > half - 96:
                continue
            if try_place(poi, cx - fx / 2, cz - fz / 2, rot, spacing):
                return True
        return False

    def highway_points():
        spots = []
        for line in highways:
            for (ax, az), (bx, bz) in zip(line, line[1:]):
                n = max(1, int(math.hypot(bx - ax, bz - az) // ROADSIDE_STEP))
                spots += [(ax + (bx - ax) * k / n, az + (bz - az) * k / n) for k in range(n)]
        rng.shuffle(spots)
        return spots

    def place_chain_trader(poi):
        """Stands one particular trader somewhere on the map: in the biome it
        belongs to, or if nothing there will take it, the next nearest tier.
        Beside a highway if possible, else in open country."""
        home = [b for b in towns.BIOME_TIERS if poi["name"] in trader_allowed.get(b, ())]
        own = towns.BIOME_TIERS.index(dict(towns.TRADER_HOMES)[poi["name"].lower()])
        order = sorted(present, key=lambda b: (
            b not in home, abs(towns.BIOME_TIERS.index(b) - own), towns.BIOME_TIERS.index(b)))
        roadside_spots = highway_points()
        for b in order:
            trader_allowed[b] = trader_allowed[b] | {poi["name"]}
            on_road = [s for s in roadside_spots if biome_at(*s) == b][:CHAIN_ROAD_TRIES]
            if any(place_lone_trader(x, z, poi=poi) for x, z in on_road):
                return True
            iz, ix = np.nonzero(biome_grid == towns.BIOME_TIERS.index(b))
            for _ in range(CHAIN_OPEN_TRIES if len(iz) else 0):
                k = rng.randrange(len(iz))
                x = (ix[k] + 0.5) * map_size / biome_grid.shape[1] - half
                z = (iz[k] + 0.5) * map_size / biome_grid.shape[0] - half
                if place_lone_trader(float(x), float(z), road=False, poi=poi):
                    return True
            if b not in home:
                trader_allowed[b] = trader_allowed[b] - {poi["name"]}
        return False

    # --- Towns: every settlement, largest first ---
    for st in settlements:
        budget = None if target_pois is None else target_pois - len(placed)
        if budget is not None and budget <= 0:
            break
        pools = towns.district_pools(regular, st.kind, uses, plan.tags, limits, biome_rules)
        towns.fill_settlement(rng, st, pools, try_place, traders=trader_pool, budget=budget,
                              trader_plan=tplan)
    in_town = len(placed)
    town_traders = len(trader_at)

    # --- The quest chain: every chosen trader stands somewhere ---
    chain = 0
    if trader_allowed:
        homes = dict(towns.TRADER_HOMES)
        for poi in sorted(traders, key=lambda p: p["name"].lower()):
            if poi["name"].lower() in homes and not uses.get(poi["name"]):
                chain += place_chain_trader(poi)

    # --- Roadside traders: alone on the highways between towns ---
    roadside = 0
    want_roadside = int(round(tplan.roadside * map_size * map_size / 1e6))
    if want_roadside and highways and len(trader_pool):
        spots = highway_points()
        clear = [(st.centre, st.radius * st.outskirt_scale + ROADSIDE_TOWN_CLEARANCE)
                 for st in settlements]
        for x, z in spots:
            if roadside >= want_roadside:
                break
            if any(math.hypot(x - cx, z - cz) < r for (cx, cz), r in clear):
                continue
            if any(math.hypot(x - tx, z - tz) < max(tplan.spacing, ROADSIDE_SPACING)
                   for tx, tz in trader_at):
                continue
            if place_lone_trader(x, z, spacing=max(tplan.spacing, ROADSIDE_SPACING)):
                roadside += 1

    # --- Starter traders: within reach of where players spawn ---
    def start_traders():
        """The traders a new player is sent to: the first quest looks for one
        in the start biome only."""
        if not trader_allowed:
            return trader_at
        return [t for t in trader_at if biome_at(*t) == start_biome]

    starters = 0
    if tplan.near_spawn and start_zone is not None and len(trader_pool):
        zone = np.asarray(start_zone, dtype=bool)
        n = zone.shape[0]
        cell = map_size / float(n)
        coords = (np.arange(n) + 0.5) * cell - half
        gz, gx = np.meshgrid(coords, coords, indexing="ij")
        # Start where a party can fan out: not on the zone's ragged edge.
        inner = zone.copy()
        for _ in range(max(1, int(round(200 / cell)))):
            inner = map_generator._erode4(inner) if inner.any() else inner
        if not inner.any():
            inner = zone
        want_area = STARTER_AREA_PER_SPAWN * max(1, spawn_wanted or 1)
        want_area = min(want_area, 0.5 * float(zone.sum()) * cell * cell)
        for _ in range(STARTER_TRADERS_MAX * 3):
            if starters >= STARTER_TRADERS_MAX:
                break
            if start_traders():
                t = np.asarray(start_traders())
                d = np.full(zone.shape, np.inf, dtype=np.float32)
                for tx, tz in t:
                    np.minimum(d, np.hypot(gx - tx, gz - tz), out=d)
            else:
                d = np.full(zone.shape, np.inf, dtype=np.float32)
            covered = float((zone & (d <= SPAWN_TRADER_REACH)).sum()) * cell * cell
            if covered >= want_area:
                break
            # The open start ground furthest from any trader, but not so far
            # in that a trader there would reach only forest edge.
            score = np.where(inner, np.minimum(d, 2 * SPAWN_TRADER_REACH), -1)
            k = int(np.argmax(score))
            if score.flat[k] < 0:
                break
            x, z = float(gx.flat[k]), float(gz.flat[k])
            if place_lone_trader(x, z) or place_lone_trader(x, z, road=False):
                starters += 1
            else:
                # Nothing fits there; never ask for that spot again.
                r = int(LONE_SEARCH / cell) + 1
                iz, ix = divmod(k, n)
                inner[max(0, iz - r):iz + r + 1, max(0, ix - r):ix + r + 1] = False
                if not inner.any():
                    break
    if trader_sink is not None:
        trader_sink.extend(start_traders() or trader_at)
    if trader_allowed and warnings is not None:
        missing = [n for n, _ in towns.TRADER_HOMES
                   if n not in {k.lower() for k, v in uses.items() if v}]
        if missing:
            warnings.append(
                "The trader quest chain is incomplete: "
                + ", ".join(n[7:].capitalize() for n in missing)
                + (" is" if len(missing) == 1 else " are")
                + " not on this map.")
        if "forest" not in present:
            warnings.append("This map has no forest, and the game's first quest "
                            "only looks for a trader there.")
    print(f"[Hydrogen2026] Traders: {town_traders} in towns, {chain} added to "
          f"complete the quest chain, {roadside} by the roadside, "
          f"{starters} added near the start area.")

    # --- Wilderness pass ---
    # Town lots alone leave a dead ring around every map: measured p95 radial
    # spread was 0.72 against 0.98 in Pregen08k01 and New-York-Undead-III,
    # both of which carry POIs right out to the edge.
    wilderness = [p for p in regular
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

    if height_array is not None:
        levels = settle_terrain(
            height_array, [(x, z, fx, fz) for _, x, z, _, fx, fz in placed],
            fixed_extra=road_cells, frozen=frozen)
    else:
        levels = [0] * len(placed)

    with open(out_path, "w") as xml:
        xml.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        xml.write("<prefabs>\n")
        for (name, x, z, rot, _, _), y in zip(placed, levels):
            xml.write(f'  <decoration type="model" name="{name}" '
                      f'position="{x},{y},{z}" rotation="{rot}" y_is_groundlevel="true" />\n')
        xml.write("</prefabs>\n")

    mblocks = map_size * map_size / 1e6
    print(f"[Hydrogen2026] Placed {in_town} town buildings and {scattered} in the "
          f"wilderness: {len(placed) / mblocks:.0f} POIs per million blocks "
          f"(vanilla Pregen08k01: 36), in {time.time() - start:.2f}s.")
    return out_path


def _count_kinds(settlements):
    counts = {}
    for st in settlements:
        counts[st.kind.name] = counts.get(st.kind.name, 0) + 1
    return [(k, counts[k]) for k in towns.TIER_ORDER if k in counts]
