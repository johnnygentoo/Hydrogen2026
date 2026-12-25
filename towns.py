"""
Settlements: where towns go, what their streets look like, and the buildings
that fill them.

The old packer walked a kerb, picked a building at random and then checked
whether it fitted. On a 4096 map 65-77% of those attempts overlapped a road
or a neighbour, and no setting could get it past ~580 buildings: density was
capped by the method, not by anything the user chose.

Here a settlement is laid out first -- an axis-aligned street grid inside an
irregular outline -- and every block is then filled by choosing buildings
that FIT the space left: rows facing each street, then the block interior
when the density asks for it. Density is a real control (0..1) over lot gap,
vacant lots and interior fill, and settlement counts and sizes are set per
tier, the way Nitrogen and the game's own rwgmixer.xml describe towns.

Streets are axis-aligned because buildings are: a prefab can only be rotated
in quarter turns, so a rotated grid could never have buildings square to it.
Facing, measured from the 1554 driveways attached to buildings in the shipped
Pregen08k01: rotation 0 faces -z, 1 faces +x, 2 faces +z, 3 faces -x. A
building's street frontage is therefore always its size_x, and its depth
size_z, whichever side of a block it stands on.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np

# Edge of one vanilla RWG street tile, in blocks. Settlement sizes are given in
# tiles so they compare directly with rwgmixer.xml (city 10-15 tiles, citybig
# 28-40, town 7-8, countrytown 5-6).
TILE = 150

# Clear ground between a street's edge and the first lot.
KERB = 1
# Clear ground kept around every building (in addition to the lot gap along a
# row), so neighbouring footprints never touch.
CLEARANCE = 1
# Minimum space between two settlements' outlines.
SETTLEMENT_SPACING = 160
# A block whose ground varies more than this (blocks) is left out of the town:
# its lots would all fail the packer's slope test anyway.
BLOCK_MAX_RELIEF = 24
# A block more than this share water is left out; lots on a partly wet block
# are kept off the water one by one. Dropping any block with a wet cell in it
# cut a 4096 Mega-City from 416 blocks to 25 on a Rivers & Lakes map.
BLOCK_MAX_WATER = 0.35
# Pieces of a settlement cut off from the rest (by a river, a ridge) are kept
# if they hold at least this many blocks, or this share of the largest piece.
MIN_PIECE_BLOCKS = 3
MIN_PIECE_SHARE = 0.05
# Every settlement whose kind has traders gets one, plus one more per this
# many tiles of core. Vanilla gives every township a trader except oldwest
# and roadside: Pregen08k01 and 08k02 carry 20 each (Pregen06k02: 17). The
# old rule of one per 160 tiles, with villages getting none, put 9 on an 8192
# map.
TILES_PER_EXTRA_TRADER = 50
# Vanilla stands its traders at a town's gateway, the tile where a highway
# comes in: 16 of Pregen08k01's 20 and 18 of 08k02's are on gateway tiles.
# A trader goes on the block nearest the gateway, or failing that one of the
# next nearest.
TRADER_BLOCK_TRIES = 12
TRADER_COUNTS = ("none", "fewer", "vanilla", "more")
TRADER_PLACES = ("gateway", "centre", "mixed")
# The game's trader progression, in quest order: each tier's "Opening Trade
# Routes" quest (quests.xml tier2..5_nexttrader) sends the player on to the
# next trader by name, and rwgmixer.xml ties each to one biome. All 92 traders
# in Pregen06k01-08k02 stand in the biome given here.
TRADER_HOMES = (("trader_rekt", "forest"), ("trader_jen", "burnt_forest"),
                ("trader_bob", "desert"), ("trader_hugh", "snow"),
                ("trader_joel", "wasteland"))
BIOME_TIERS = tuple(b for _, b in TRADER_HOMES)
# "More": one extra trader per this many tiles instead, and villages too.
TILES_PER_EXTRA_TRADER_MORE = 20

# Town outlines. Vanilla townships are irregular blobs; ours were all one
# wobbly ellipse. Mixed draws each settlement's shape from SHAPE_MIX.
TOWN_SHAPES = ("round", "long", "star", "sprawl")
SHAPE_MIX = {"round": 0.40, "long": 0.25, "star": 0.15, "sprawl": 0.20}
# A long town is strung along the highway to its nearest neighbour.
LONG_ASPECT = (2.5, 4.0)
STAR_ARMS = (3, 5)
STAR_DEPTH = 0.5
SPRAWL_DEPTH = 0.38
# Street grids: organic (jittered pitch, superblocks), grid (one pitch, no
# superblocks) and oldtown (tight blocks at the centre widening outwards).
STREET_PATTERNS = ("organic", "grid", "oldtown")
STREET_MIX = {"organic": 0.5, "grid": 0.2, "oldtown": 0.3}
OLDTOWN_PITCH = (0.6, 1.4)
OLDTOWN_MIN_STEP = 64

# Outskirts. Every vanilla township but oldwest has an outskirt district of
# rural lots around its core (rwgmixer.xml: outskirt_district rural .65 for
# towns and cities, .35-.45 for country towns), and it is most of the ground:
# 221 of Pregen08k01's 468 town tiles are rural against 170 of core. Rural
# tiles hold ~3 big buildings each (farms, homesteads) with half the ground
# built on, where a core tile holds 4-11. Without them a Hydrogen town was a
# dense core and nothing else: the same building count as vanilla on half the
# ground.
#
# A kind's outskirt share s gives an outskirt ring of OUTSKIRT_AREA_PER_SHARE
# * s times the core's area; 2.0 reproduces vanilla's rural-to-core ratio.
OUTSKIRT_AREA_PER_SHARE = 2.0
# Outskirt lots are built at this share of the settlement's density, and
# streets there are dropped this often to make the bigger rural blocks.
OUTSKIRT_DENSITY_SCALE = 0.9
OUTSKIRT_MERGE = 0.45
# Every one of the 688 buildings on Pregen08k01's rural tiles carries the
# rural tag (farms, ranches, barns, rural fillers; mean footprint 3865).
OUTSKIRT_TAGS = ("rural",)
# Rural-tagged utilities (cell towers, water towers) are small enough to fit
# anywhere, and they filled the first outskirts at 400 apiece; a rural lot is
# a farm or a homestead. Below this footprint edge, a rural POI is left out
# of the outskirts (unless that would leave the pool nearly empty).
OUTSKIRT_MIN_EDGE = 30
# Interior fill probes the block on a lattice this fine.
INTERIOR_STEP = 8


@dataclass(frozen=True)
class Kind:
    """What a tier of settlement looks like. districts is a list of
    (outer radius as a fraction of the settlement's, tags drawn from there)."""
    name: str
    tiles: tuple
    pitch: tuple
    aspect: tuple
    districts: tuple
    street_half_width: int
    trader: bool
    merge: float
    outskirts: float = 0.0


_CITY_DISTRICTS = ((0.35, ("downtown",)),
                   (0.65, ("commercial", "industrial", "downtown")),
                   (9.0, ("residential", "commercial", "industrial")))

KINDS = {
    "citybig": Kind("citybig", (28, 40), (110, 140), (1.0, 1.3), _CITY_DISTRICTS, 6, True, 0.05,
                    0.65),
    "city": Kind("city", (10, 15), (100, 130), (1.0, 1.5), _CITY_DISTRICTS, 6, True, 0.08, 0.65),
    "town": Kind("town", (7, 8), (90, 120), (1.0, 2.0),
                 ((0.35, ("commercial", "residential")),
                  (9.0, ("residential", "countrytown", "commercial"))), 5, True, 0.12, 0.65),
    "village": Kind("village", (4, 6), (80, 110), (2.0, 4.0),
                    ((0.4, ("countrytown", "commercial")),
                     (9.0, ("countryresidential", "countrytown", "residential"))), 5, True, 0.15,
                    0.4),
    "hamlet": Kind("hamlet", (1, 2), (70, 90), (1.0, 2.5),
                   ((9.0, ("countryresidential", "rural", "countrytown")),), 4, False, 0.0),
}
TIER_ORDER = ("citybig", "city", "town", "village", "hamlet")


@dataclass
class Tier:
    """How many of one kind of settlement, how big (area multiplier, where
    1.0 is vanilla's size for that kind) and how densely built (0..1)."""
    count: int = 0
    size: float = 1.0
    density: float = 0.6


@dataclass
class TraderPlan:
    """
    count:     none | fewer (cities and towns only, one each) | vanilla |
               more (villages too, an extra one per 20 tiles of core)
    placement: gateway (where a highway enters, as vanilla) | centre | mixed
    spacing:   no two traders closer than this many blocks (0: no rule)
    roadside:  lone traders along highways between towns, per million blocks
    names:     the trader prefabs allowed (None: all of them)
    near_spawn: make sure players start within reach of a trader
    by_biome:  each trader stands in its own biome (TRADER_HOMES), so the
               game's trader quests lead from one biome to the next
    """
    count: str = "vanilla"
    placement: str = "gateway"
    spacing: int = 0
    roadside: float = 0.0
    names: tuple = None
    near_spawn: bool = True
    by_biome: bool = True

    def wants(self, settlement):
        kind = settlement.kind
        if self.count == "none":
            return 0
        if self.count == "fewer":
            return 1 if kind.name in ("citybig", "city", "town") else 0
        if self.count == "more":
            if kind.name == "hamlet":
                return 0
            return 1 + int(settlement.tiles // TILES_PER_EXTRA_TRADER_MORE)
        return (1 + int(settlement.tiles // TILES_PER_EXTRA_TRADER)) if kind.trader else 0


@dataclass
class TownPlan:
    """
    Everything about where people built. tiers maps a KINDS name to a Tier.
    regular turns off jitter, superblocks and the wobbly outline (Chicago).
    tags, if set, restricts every district to POIs carrying one of them.
    wilderness is out-of-town POIs per million blocks.
    outskirts scales every kind's rural outskirt ring (0 for none).
    shape is one of TOWN_SHAPES or "mixed"; streets one of STREET_PATTERNS or
    "mixed". traders is a TraderPlan. highways is one of HIGHWAY_NETWORKS
    (which towns are joined), routes one of HIGHWAY_ROUTES (how the road
    between them runs).
    """
    tiers: dict = field(default_factory=dict)
    wilderness: float = 22.0
    regular: bool = False
    centre_first: bool = False
    tags: tuple = None
    outskirts: float = 1.0
    shape: str = "mixed"
    streets: str = "mixed"
    traders: TraderPlan = field(default_factory=TraderPlan)
    highways: str = "default"
    routes: str = "default"


# minimal: just enough highway that every town can be driven to (a tree);
# default: that, plus a road to the second-nearest town where it closes a
# short loop; dense: roads to the second and third nearest, so most towns
# have three or four ways out.
HIGHWAY_NETWORKS = ("minimal", "default", "dense")
# direct: highways keep close to a straight line and cut through hills;
# default: they bend to keep their grade; winding: they follow the contours
# and wander, back-road style.
HIGHWAY_ROUTES = ("direct", "default", "winding")


def lot_rules(density):
    """
    What a density of 0..1 means on the ground.

    gap:      blocks left between neighbours along a row (12 -> 1)
    keep:     share of street lots built on; the rest stay vacant (0.1 -> 1)
    interior: share of a block's middle built up behind its street rows
              (none below 0.3, all of it at 1)

    Every term moves continuously. Switching interior fill on at a threshold
    made the building count jump 45% between 0.5 and 0.6 and barely move
    either side of it; and a floor of 35% kept lots meant "desolate" still
    built on a third of every block.
    """
    d = min(1.0, max(0.0, float(density)))
    return {"gap": int(round(12 - 11 * d)),
            "keep": 0.1 + 0.9 * d,
            "interior": min(1.0, max(0.0, (d - 0.3) / 0.7)) * (0.1 + 0.9 * d)}


# --------------------------------------------------------------------------
# Plans for the style presets
# --------------------------------------------------------------------------

# rwgmixer.xml's Default counts per world size class, folded into our tiers:
# city+wasteland_city -> city, town+bforest_town -> town, the three kinds of
# country town -> village, oldwest -> hamlet.
_VANILLA_COUNTS = [
    # (max world size, citybig, city, town, village, hamlet)
    (5000, 0, 4, 2, 8, 1),
    (7000, 0, 4, 2, 8, 1),
    (10000, 1, 5, 3, 10, 1),
    (10 ** 9, 2, 5, 4, 13, 2),
]

CITY_SCALE = {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.8, 4: 3.0}
TOWN_SCALE = {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.0}


def vanilla_counts(map_size):
    """rwgmixer.xml's Default settlement counts for a world of this size."""
    for limit, *counts in _VANILLA_COUNTS:
        if map_size < limit:
            return dict(zip(TIER_ORDER, counts))
    return dict(zip(TIER_ORDER, _VANILLA_COUNTS[-1][1:]))


# Settlement counts grow with the map's AREA from this size up. vanilla's
# counts stop growing at its "large" class (10000+), so a 16384 map -- four
# times the ground of an 8192 -- got 26 settlements against 8192's 20 and
# came out at 16 POIs per million blocks against 36. 8192 is the anchor
# because that is where Standard is calibrated against Pregen08k01.
AREA_ANCHOR = 8192


def settlement_counts(map_size):
    """
    Settlements per tier for a map: vanilla's counts at the anchor size scaled
    by area, never fewer than vanilla's own counts for this size. Below the
    anchor vanilla's small-world counts are already denser than area alone
    would give (a 4096 map would drop from 15 settlements to 4), so they stand.
    Counts are fractional; plan_for_preset rounds them after its own scaling.
    """
    own = vanilla_counts(map_size)
    anchor = vanilla_counts(AREA_ANCHOR)
    ratio = (map_size / float(AREA_ANCHOR)) ** 2
    return {k: max(float(own[k]), anchor[k] * ratio) for k in TIER_ORDER}


def plan_for_preset(preset, map_size, city_density=2, town_density=2):
    """The TownPlan behind each of the five named styles. cities/towns are
    the old dropdown indices and scale the settlement counts."""
    cities = CITY_SCALE.get(city_density, 1.0)
    towns = TOWN_SCALE.get(town_density, 1.0)
    base = settlement_counts(map_size)

    def n(kind, scale):
        return int(round(base[kind] * scale))

    if preset == 2:   # Mega-City One: one city from edge to edge
        return TownPlan(tiers={"citybig": Tier(1 if cities else 0, size=_fill_map(map_size, 0.80),
                                               density=1.0)},
                        wilderness=6.0, centre_first=True, outskirts=0.0)
    if preset == 3:   # Chicago: one strict grid, uniform blocks
        return TownPlan(tiers={"citybig": Tier(1 if cities else 0, size=_fill_map(map_size, 0.62),
                                               density=0.85)},
                        wilderness=10.0, regular=True, centre_first=True, outskirts=0.0)
    if preset == 1:   # Morioh: suburbs, no skyline
        return TownPlan(tiers={"town": Tier(n("town", towns * 2) + n("city", cities), 1.3, 0.75),
                               "village": Tier(n("village", towns * 1.5), 1.2, 0.7),
                               "hamlet": Tier(n("hamlet", towns * 3), 1.0, 0.6)},
                        wilderness=16.0,
                        tags=("residential", "commercial", "countryresidential",
                              "countrytown", "rural"))
    if preset == 4:   # Wasteland: few, sparse, ruined
        return TownPlan(tiers={"city": Tier(max(0, n("city", cities * 0.4)), 0.8, 0.3),
                               "town": Tier(n("town", towns * 0.7), 0.8, 0.25),
                               "hamlet": Tier(n("hamlet", towns * 2), 1.0, 0.25)},
                        wilderness=10.0,
                        tags=("industrial", "wasteland", "military", "ruin", "remnant",
                              "downtown", "commercial", "rural"))
    # Standard: the game's own Default counts (grown with area past 8192),
    # built up to vanilla's density.
    # Pregen08k01 carries ~1990 town POIs (1300 in town cores, 690 on rural
    # outskirts) and ~430 wilderness ones on 8192; these land close to that.
    return TownPlan(tiers={"citybig": Tier(n("citybig", cities), 1.1, 0.52),
                           "city": Tier(n("city", cities), 1.1, 0.52),
                           "town": Tier(n("town", towns), 1.1, 0.52),
                           "village": Tier(n("village", towns), 1.1, 0.5),
                           "hamlet": Tier(n("hamlet", towns), 1.1, 0.45)},
                    wilderness=6.5)


def _fill_map(map_size, share):
    """Area multiplier that makes a citybig span `share` of the map's width."""
    radius = share * map_size / 2.0
    tiles = math.pi * radius * radius / (TILE * TILE)
    return tiles / float(np.mean(KINDS["citybig"].tiles))


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

@dataclass
class Block:
    """Buildable ground inside the kerbs, world coordinates, x0 <= x < x1."""
    x0: int
    z0: int
    x1: int
    z1: int
    outskirt: bool = False


@dataclass
class Settlement:
    kind: Kind
    tier: Tier
    centre: tuple
    radius: float
    tiles: float = 0.0
    blocks: list = field(default_factory=list)
    streets: list = field(default_factory=list)
    outskirt_scale: float = 1.0
    gateways: list = field(default_factory=list)


def _pick(rng, choice, mix):
    """choice itself, or for "mixed" a draw from the mix's weights."""
    if choice in mix:
        return choice
    names = list(mix)
    r = rng.random() * sum(mix.values())
    for name in names:
        r -= mix[name]
        if r <= 0:
            return name
    return names[-1]


class _Outline:
    """
    A settlement's edge: a rectangle for a regular plan, otherwise an ellipse
    whose radius is modulated around the compass by its shape -- a gentle
    wobble (round, long), deep regular arms (star) or a few big lobes
    (sprawl). Each modulation is scaled so the area stays that of the
    ellipse, and `reach` is the furthest the edge goes, in ellipse radii.
    """

    def __init__(self, rng, a, b, regular, shape="round", theta=None):
        self.a, self.b = a, b
        self.regular = regular
        self.shape = shape
        if regular:
            self.theta = 0.0
        elif theta is not None:
            self.theta = theta
        else:
            self.theta = rng.uniform(0, math.pi)
        self.phase = [rng.uniform(0, 2 * math.pi) for _ in range(3)]
        self.arms = rng.randint(*STAR_ARMS) if hasattr(rng, "randint") else int(
            rng.integers(STAR_ARMS[0], STAR_ARMS[1] + 1))
        samples = [self._raw(2 * math.pi * k / 360) for k in range(360)]
        self.norm = 1.0 / math.sqrt(sum(r * r for r in samples) / len(samples))
        self.reach = max(samples) * self.norm

    def _raw(self, ang):
        p = self.phase
        if self.shape == "star":
            return 1.0 + STAR_DEPTH * math.cos(self.arms * ang + p[0])
        if self.shape == "sprawl":
            return max(0.25, 1.0 + SPRAWL_DEPTH * (0.6 * math.sin(2 * ang + p[0])
                                                   + 0.4 * math.sin(3 * ang + p[1]))
                       + 0.1 * math.sin(5 * ang + p[2]))
        return 1.0 + 0.18 * (0.5 * math.sin(3 * ang + p[0]) + 0.3 * math.sin(5 * ang + p[1])
                             + 0.2 * math.sin(7 * ang + p[2]))

    def inside(self, dx, dz, scale=1.0):
        c, s = math.cos(self.theta), math.sin(self.theta)
        u, v = (dx * c + dz * s) / scale, (-dx * s + dz * c) / scale
        if self.regular:
            return max(abs(u) / self.a, abs(v) / self.b) <= 1.0
        ang = math.atan2(v / self.b, u / self.a)
        return math.hypot(u / self.a, v / self.b) <= self._raw(ang) * self.norm


def _grid_lines(rng, centre, extent, pitch, pattern, core=None):
    """Street coordinates across [centre - extent, centre + extent]. core is
    the town core's radius, over which an old town's blocks widen."""
    if pattern == "oldtown":
        # Out from a street through the centre, each block wider than the
        # one inside it.
        lo_f, hi_f = OLDTOWN_PITCH
        lines = [int(round(centre))]
        for sign in (1, -1):
            at = float(centre)
            while abs(at - centre) < extent:
                t = min(1.0, abs(at - centre) / max(1.0, core or extent * 0.7))
                at += sign * max(OLDTOWN_MIN_STEP,
                                 pitch * (lo_f + (hi_f - lo_f) * t) * rng.uniform(0.9, 1.1))
                lines.append(int(round(at)))
        return sorted(set(lines))
    lo = centre - extent
    lines = [int(round(lo))]
    while lines[-1] < centre + extent:
        step = pitch if pattern == "grid" else pitch * rng.uniform(0.8, 1.25)
        lines.append(int(round(lines[-1] + step)))
    return lines


def _terrain_ok(terrain, x0, z0, x1, z1):
    """A block is buildable if it is mostly dry and its dry ground is not
    steep."""
    if terrain is None:
        return True
    cx0, cz0 = terrain.to_cell(x0, z0)
    cx1, cz1 = terrain.to_cell(x1, z1)
    wet = terrain.water[cz0:cz1 + 1, cx0:cx1 + 1]
    if float(wet.mean()) > BLOCK_MAX_WATER:
        return False
    h = terrain.height[cz0:cz1 + 1, cx0:cx1 + 1][~wet]
    return h.size == 0 or float(h.max() - h.min()) <= BLOCK_MAX_RELIEF


def outskirt_factor(kind, outskirts=1.0, regular=False):
    """How much wider than its core a settlement's outline is once the rural
    outskirt ring is added: the square root of (1 + ring area / core area)."""
    if regular:
        return 1.0
    return math.sqrt(1.0 + OUTSKIRT_AREA_PER_SHARE * kind.outskirts * max(0.0, outskirts))


def lay_out_settlement(rng, kind, tier, centre, map_size, terrain=None, regular=False,
                       outskirts=1.0, shape="round", streets="organic", toward=None):
    """Streets and blocks for one settlement: a core sized from the kind's
    tile range and, around it, the rural outskirt ring. shape and streets
    are a TOWN_SHAPES and a STREET_PATTERNS name; toward, the direction (in
    radians) a long town is strung along. Returns a Settlement (possibly
    with no blocks, if the ground refused everything)."""
    if regular:
        shape, streets = "round", "grid"
    elif streets == "oldtown" and kind.name in ("village", "hamlet"):
        # Too small to have an old centre: its few blocks would all be the
        # tight ones, with no room for a trader or anything larger than a shed.
        streets = "organic"
    half = map_size // 2
    tiles = rng.uniform(*kind.tiles) * max(0.05, tier.size)
    area = tiles * TILE * TILE
    if regular:
        aspect = 1.0
    elif shape == "long":
        aspect = rng.uniform(*LONG_ASPECT)
    else:
        aspect = rng.uniform(*kind.aspect)
    b = math.sqrt(area / (math.pi * aspect)) if not regular else math.sqrt(area) / 2.0
    a = b * aspect
    f = outskirt_factor(kind, outskirts, regular)
    # Never larger than the map allows around its centre.
    room = half - 48 - max(abs(centre[0]), abs(centre[1]))
    scale = min(1.0, room / (max(a, b) * f)) if room > 0 else 0.0
    a, b = a * scale, b * scale
    radius = math.sqrt(a * b)
    theta = None
    if shape == "long" and toward is not None:
        theta = toward + rng.uniform(-0.2, 0.2)
    outline = _Outline(rng, a, b, regular, shape, theta)
    pitch = int(rng.uniform(*kind.pitch)) if streets != "grid" else int(np.mean(kind.pitch))
    extent = max(a, b) * f * max(1.25, outline.reach * 1.1)
    xs = _grid_lines(rng, centre[0], extent, pitch, streets, core=max(a, b))
    zs = _grid_lines(rng, centre[1], extent, pitch, streets, core=max(a, b))
    nx, nz = len(xs) - 1, len(zs) - 1
    hw = kind.street_half_width
    inset = hw + KERB

    active = np.zeros((nz, nx), dtype=bool)
    rural = np.zeros((nz, nx), dtype=bool)
    for j in range(nz):
        for i in range(nx):
            x0, x1, z0, z1 = xs[i], xs[i + 1], zs[j], zs[j + 1]
            if x0 <= -half + 16 or z0 <= -half + 16 or x1 >= half - 16 or z1 >= half - 16:
                continue
            dx, dz = (x0 + x1) / 2 - centre[0], (z0 + z1) / 2 - centre[1]
            if not outline.inside(dx, dz, f):
                continue
            if not _terrain_ok(terrain, x0 + inset, z0 + inset, x1 - inset, z1 - inset):
                continue
            active[j, i] = True
            rural[j, i] = not outline.inside(dx, dz)

    settlement = Settlement(kind=kind, tier=tier, centre=tuple(centre), radius=radius,
                            tiles=math.pi * a * b / (TILE * TILE), outskirt_scale=f)
    if not active.any():
        return settlement

    # A river through a city leaves it in pieces, and the pieces are still
    # the city. Only scraps -- a block or two stranded past a ridge -- are
    # dropped.
    label = np.zeros(active.shape, dtype=np.int32)
    sizes = []
    for j0, i0 in zip(*np.nonzero(active)):
        if label[j0, i0]:
            continue
        sizes.append(0)
        label[j0, i0] = len(sizes)
        stack = [(j0, i0)]
        while stack:
            j, i = stack.pop()
            sizes[-1] += 1
            for q, r in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                if 0 <= q < nz and 0 <= r < nx and active[q, r] and not label[q, r]:
                    label[q, r] = len(sizes)
                    stack.append((q, r))
    floor = max(MIN_PIECE_BLOCKS, MIN_PIECE_SHARE * max(sizes))
    keep_labels = [k + 1 for k, n in enumerate(sizes) if n >= floor]
    active = np.isin(label, keep_labels)

    # Superblocks: drop the street between two side-by-side blocks now and
    # then, so a town is not a perfect chessboard.
    merged = np.zeros((nz, nx), dtype=bool)   # merged[j, i]: cell i joined to i+1
    used = np.zeros_like(active)
    core_merge = 0.0 if streets == "grid" else kind.merge
    if not regular and (core_merge > 0 or rural.any()):
        for j in range(nz):
            for i in range(nx - 1):
                chance = OUTSKIRT_MERGE if rural[j, i] and rural[j, i + 1] else core_merge
                if (active[j, i] and active[j, i + 1] and not used[j, i]
                        and not used[j, i + 1] and rng.random() < chance):
                    merged[j, i] = True
                    used[j, i] = used[j, i + 1] = True

    for j in range(nz):
        for i in range(nx):
            if not active[j, i] or (i > 0 and merged[j, i - 1]):
                continue
            right = xs[i + 2] if merged[j, i] else xs[i + 1]
            outskirt = bool(rural[j, i] and (not merged[j, i] or rural[j, i + 1]))
            settlement.blocks.append(Block(xs[i] + inset, zs[j] + inset,
                                           right - inset, zs[j + 1] - inset, outskirt))

    # Streets run along every block edge; collinear edges are joined into
    # one polyline so a street is one road, not a chain of stubs.
    for i in range(nx + 1):
        run = None
        for j in range(nz + 1):
            left = i > 0 and j < nz and active[j, i - 1]
            right = i < nx and j < nz and active[j, i]
            crossing_merge = i > 0 and j < nz and merged[j, i - 1]
            edge = (left or right) and not crossing_merge
            if edge and run is None:
                run = j
            elif not edge and run is not None:
                settlement.streets.append([(xs[i], zs[run]), (xs[i], zs[j])])
                run = None
    for j in range(nz + 1):
        run = None
        for i in range(nx + 1):
            below = j > 0 and i < nx and active[j - 1, i]
            above = j < nz and i < nx and active[j, i]
            edge = below or above
            if edge and run is None:
                run = i
            elif not edge and run is not None:
                settlement.streets.append([(xs[run], zs[j]), (xs[i], zs[j])])
                run = None
    return settlement


def choose_sites(rng, plan, map_size, terrain=None):
    """
    Settlement centres, largest kinds first, each on flat dry ground and clear
    of the others. Returns a list of (kind, tier, centre, radius_guess).
    Settlements that find no room are dropped, not squeezed in.
    """
    half = map_size // 2
    wanted = []
    for name in TIER_ORDER:
        tier = plan.tiers.get(name)
        if tier and tier.count > 0:
            wanted += [(KINDS[name], tier)] * int(tier.count)
    sites = []
    for kind, tier in wanted:
        r = math.sqrt(np.mean(kind.tiles) * max(0.05, tier.size) * TILE * TILE / math.pi)
        r *= outskirt_factor(kind, plan.outskirts, plan.regular)
        r = min(r, half * 0.95)
        margin = min(half - 64, r * 0.8 + 64)
        best, best_score = None, -1e9
        tries = 1 if (plan.centre_first and not sites) else 48
        for attempt in range(tries):
            if plan.centre_first and not sites:
                cx, cz = (0, 0)
                if terrain is not None:
                    cx, cz = terrain.nearest_land(0, 0)
            else:
                lim = max(1, int(half - margin))
                cx, cz = rng.randint(-lim, lim), rng.randint(-lim, lim)
            if any(math.hypot(cx - sx, cz - sz) < r + sr + SETTLEMENT_SPACING
                   for _, _, (sx, sz), sr in sites):
                continue
            score = rng.random() * 0.2
            if terrain is not None:
                c0x, c0z = terrain.to_cell(cx - r, cz - r)
                c1x, c1z = terrain.to_cell(cx + r, cz + r)
                water = terrain.water[c0z:c1z + 1, c0x:c1x + 1]
                h = terrain.height[c0z:c1z + 1, c0x:c1x + 1]
                land = 1.0 - float(water.mean())
                if land < 0.6 and not (plan.centre_first and not sites):
                    continue
                relief = float(np.percentile(h, 90) - np.percentile(h, 10))
                score += 2.0 * land - relief / 40.0
            if score > best_score:
                best, best_score = (cx, cz), score
        if best is not None:
            sites.append((kind, tier, best, r))
    return sites


def lay_out(rng, plan, map_size, terrain=None):
    """Every settlement of a plan, laid out."""
    out = []
    sites = choose_sites(rng, plan, map_size, terrain)
    for kind, tier, centre, _ in sites:
        # A long town runs along the road to its nearest neighbour, which is
        # where minimum spanning tree's highway will come from.
        others = [c for _, _, c, _ in sites if c != centre]
        toward = None
        if others:
            nx, nz = min(others, key=lambda c: math.hypot(c[0] - centre[0], c[1] - centre[1]))
            toward = math.atan2(nz - centre[1], nx - centre[0])
        s = lay_out_settlement(rng, kind, tier, centre, map_size, terrain, plan.regular,
                               plan.outskirts, shape=_pick(rng, plan.shape, SHAPE_MIX),
                               streets=_pick(rng, plan.streets, STREET_MIX), toward=toward)
        if s.blocks:
            out.append(s)
    return out


def highway_links(settlements, network="default"):
    """
    Which settlements a highway joins: a minimum spanning tree over their
    centres, so every town is reachable, plus (network default) each
    settlement's second nearest neighbour where that closes a short loop,
    or (dense) its second and third nearest within a longer reach.
    """
    n = len(settlements)
    if n < 2:
        return []
    pts = [s.centre for s in settlements]

    def dist(i, j):
        return math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])

    inside, links = {0}, []
    while len(inside) < n:
        i, j = min(((i, j) for i in inside for j in range(n) if j not in inside),
                   key=lambda p: dist(*p))
        links.append((i, j))
        inside.add(j)
    if network == "minimal":
        return links
    extra, reach = ((1,), 1.6) if network != "dense" else ((1, 2), 2.4)
    have = {frozenset(l) for l in links}
    for i in range(n):
        near = sorted((j for j in range(n) if j != i), key=lambda j: dist(i, j))
        for e in extra:
            if len(near) > e:
                j = near[e]
                if frozenset((i, j)) not in have and dist(i, j) < reach * dist(i, near[0]):
                    links.append((i, j))
                    have.add(frozenset((i, j)))
    return links


def gateway(settlement, toward):
    """The end of a street on the settlement's edge closest to `toward`."""
    ends = [p for line in settlement.streets for p in (line[0], line[-1])]
    return min(ends, key=lambda p: math.hypot(p[0] - toward[0], p[1] - toward[1]))


# --------------------------------------------------------------------------
# Filling blocks
# --------------------------------------------------------------------------

class Pool:
    """
    Buildings to choose from, indexed by footprint so a pick can be asked to
    fit: frontage (size_x) no wider than the space left along the street,
    depth (size_z) no deeper than the lot. Wider buildings are preferred so a
    row fills with few gaps, and each use of a building makes it less likely,
    so a big town is not forty copies of the same house. limits, {name: most
    allowed on the map}, takes a building out once it has been used that often.
    biomes, a BiomeRules, keeps those tied to a biome out of the others.
    """

    def __init__(self, pois, uses, limits=None, biomes=None):
        self.pois = list(pois)
        self.sx = np.array([p["size_x"] for p in self.pois], dtype=np.int32)
        self.sz = np.array([p["size_z"] for p in self.pois], dtype=np.int32)
        self.names = [p["name"] for p in self.pois]
        self.uses = uses
        self.limited = [(i, limits[n]) for i, n in enumerate(self.names)
                        if limits and n in limits]
        self.biomes = biomes
        self.at_home = {} if biomes is None else {
            b: np.array([biomes.allows(n, b) for n in self.names], dtype=bool)
            for b in BIOME_TIERS}

    def __len__(self):
        return len(self.pois)

    def pick(self, rng, max_along, max_depth, at=None):
        if not self.pois:
            return None
        fit = (self.sx <= max_along) & (self.sz <= max_depth)
        for i, most in self.limited:
            if self.uses.get(self.names[i], 0) >= most:
                fit[i] = False
        if at is not None and self.at_home:
            home = self.at_home.get(self.biomes.biome_at(*at))
            if home is not None:
                fit &= home
        idx = np.flatnonzero(fit)
        if idx.size == 0:
            return None
        w = self.sx[idx].astype(np.float64)
        w /= 1.0 + np.array([self.uses.get(self.names[i], 0) for i in idx], dtype=np.float64)
        c = np.cumsum(w)
        k = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
        return self.pois[int(idx[min(k, idx.size - 1)])]


def trader_biomes(names, present):
    """
    Which of the trader prefabs `names` may stand in each biome of `present`:
    {biome: set of names}.

    A trader belongs to its own biome. If that biome is not on the map it
    moves to the nearest tier that is, the easier one on a tie, so the quest
    chain can still reach it. A biome left with no trader takes the ones
    nearest it in tier. Traders the game does not know (from mods) may stand
    anywhere.
    """
    present = [b for b in BIOME_TIERS if b in present]
    homes = dict(TRADER_HOMES)
    known = {n: BIOME_TIERS.index(homes[n.lower()]) for n in names if n.lower() in homes}
    extra = {n for n in names if n not in known}
    out = {b: set() for b in present}
    if not present:
        return out
    tier = {b: BIOME_TIERS.index(b) for b in present}
    for n, t in known.items():
        out[min(present, key=lambda b: (abs(tier[b] - t), tier[b]))].add(n)
    for b in present:
        if not out[b] and known:
            gap = min(abs(t - tier[b]) for t in known.values())
            out[b] = {n for n, t in known.items() if abs(t - tier[b]) == gap}
        out[b] |= extra
    return out


class BiomeRules:
    """Which buildings the game ties to a biome: ties is {prefab name: the
    biomes it may stand in}, biome_at(x, z) names the biome at a point or
    None. A building with no tie, or ground of no known biome, is free."""

    def __init__(self, ties, biome_at):
        self.ties = ties
        self.biome_at = biome_at

    def allows(self, name, biome):
        return biome is None or name not in self.ties or biome in self.ties[name]

    def allows_at(self, name, x, z):
        return name not in self.ties or self.allows(name, self.biome_at(x, z))


class TraderPool(Pool):
    """
    The traders to choose from. biome_at(x, z) names the biome at a point (or
    None) and allowed is trader_biomes()'s map; without them any trader may
    stand anywhere. The least used of those that fit is picked, so the
    traders share a biome evenly.
    """

    def __init__(self, pois, uses, biome_at=None, allowed=None):
        super().__init__(pois, uses)
        self.biome_at = biome_at
        self.allowed = allowed

    def fits_biome(self, name, x, z):
        if self.allowed is None:
            return True
        names = self.allowed.get(self.biome_at(x, z))
        return names is None or name in names

    def pick(self, rng, max_along, max_depth, at=None):
        fit = [p for p in self.pois
               if p["size_x"] <= max_along and p["size_z"] <= max_depth
               and (at is None or self.fits_biome(p["name"], *at))]
        if not fit:
            return None
        least = min(self.uses.get(p["name"], 0) for p in fit)
        return rng.choice([p for p in fit if self.uses.get(p["name"], 0) == least])


class Districts(list):
    """(outer radius, Pool) per district, centre outwards, plus .rural: the
    Pool the outskirts draw from."""
    rural = None


def district_pools(pois, kind, uses, tags=None, limits=None, biomes=None):
    """One Pool per district of a kind, each falling back to the broader
    pool when the tag filter leaves it empty, and the outskirts' rural
    pool."""
    def carries(p, wanted):
        return any(t in p.get("tags", ()) for t in wanted)

    base = [p for p in pois if not tags or carries(p, tags)] or list(pois)
    town = [p for p in base if not carries(p, ("wilderness",)) or carries(
        p, ("downtown", "commercial", "industrial", "residential", "countrytown",
            "countryresidential", "rural"))] or base
    out = Districts()
    for outer, wanted in kind.districts:
        members = [p for p in town if carries(p, wanted)] or town
        out.append((outer, Pool(members, uses, limits, biomes)))
    rural = [p for p in town if carries(p, OUTSKIRT_TAGS)]
    big = [p for p in rural if min(p["size_x"], p["size_z"]) >= OUTSKIRT_MIN_EDGE]
    if len(big) >= 8:
        rural = big
    out.rural = Pool(rural, uses, limits, biomes) if rural else out[-1][1]
    return out


def _district(pools, settlement, x, z, block=None):
    if block is not None and block.outskirt and getattr(pools, "rural", None) is not None:
        return pools.rural
    d = math.hypot(x - settlement.centre[0], z - settlement.centre[1]) / max(1.0, settlement.radius)
    for outer, pool in pools:
        if d < outer:
            return pool
    return pools[-1][1]


def fill_settlement(rng, settlement, pools, place, rules=None, traders=None, budget=None,
                    trader_plan=None):
    """
    Builds on every block of a settlement. place(poi, x, z, rot) tries one
    footprint (min corner, world coords) and returns True if it went down.
    Blocks are filled centre-out, so a budget that runs short leaves a
    compact town rather than a scattered one. Returns buildings placed.
    """
    rules = rules or lot_rules(settlement.tier.density)
    rural_rules = lot_rules(settlement.tier.density * OUTSKIRT_DENSITY_SCALE)
    cx, cz = settlement.centre
    blocks = sorted(settlement.blocks,
                    key=lambda b: ((b.x0 + b.x1) / 2 - cx) ** 2 + ((b.z0 + b.z1) / 2 - cz) ** 2)
    placed = 0

    def room():
        return budget is None or placed < budget

    # Traders: at the gateways, where highways come into town, as vanilla
    # stands them; any more spread as far from those and each other as the
    # town allows. A town no highway reaches has its trader near the centre.
    trader_plan = trader_plan or TraderPlan()
    want = trader_plan.wants(settlement)
    if traders is not None and len(traders) and want and blocks:
        mids = np.array([((b.x0 + b.x1) / 2, (b.z0 + b.z1) / 2) for b in blocks])
        gates = [tuple(g) for g in settlement.gateways]
        middle = tuple(mids[0])          # blocks are sorted centre-out
        if trader_plan.placement == "centre":
            targets = [middle]
        elif trader_plan.placement == "mixed":
            if want == 1:
                targets = [middle] if (not gates or rng.random() < 0.5) else gates[:1]
            else:
                targets = gates[:1] + [middle]
        else:
            targets = gates[:want] or [middle]
        far = np.min([np.hypot(*(mids - np.asarray(t)).T) for t in targets], axis=0)
        while len(targets) < min(want, len(blocks)):
            k = int(np.argmax(far))
            targets.append(tuple(mids[k]))
            far = np.minimum(far, np.hypot(*(mids - mids[k]).T))
        # Only blocks a trader fits in are candidates: an old town's centre
        # blocks are smaller than any trader.
        roomy = np.array([(b.x1 - b.x0) >= traders.sx.min() and (b.z1 - b.z0) >= traders.sz.min()
                          for b in blocks])
        for t in targets:
            # The nearest block may be too steep or too wet for a trader; the
            # next few stand in rather than the trader going missing.
            done = False
            dist = np.hypot(*(mids - np.asarray(t)).T)
            dist[~roomy] = np.inf
            for n in np.argsort(dist)[:TRADER_BLOCK_TRIES]:
                if not np.isfinite(dist[n]):
                    break
                b = blocks[int(n)]
                poi = traders.pick(rng, b.x1 - b.x0, b.z1 - b.z0, at=mids[int(n)])
                if poi is None:
                    continue
                # The corner nearest the gateway is where the highway's last
                # stretch runs, so every corner of the block is tried.
                fx, fz = poi["size_x"], poi["size_z"]
                for x, z in ((b.x0, b.z0), (b.x1 - fx, b.z0), (b.x0, b.z1 - fz),
                             (b.x1 - fx, b.z1 - fz)):
                    if place(poi, x, z, 0):
                        placed += 1
                        done = True
                        break
                if done:
                    break

    for b in blocks:
        if not room():
            break
        block_rules = rural_rules if b.outskirt else rules
        gap, keep = block_rules["gap"], block_rules["keep"]
        w, d = b.x1 - b.x0, b.z1 - b.z0
        if w < 8 or d < 8:
            continue
        # Rows on opposite sides meet back to back in the middle; whatever
        # they leave is the interior. A rural lot takes the block's whole
        # depth, as a farm does on a vanilla rural tile: halving it left room
        # for nothing bigger than a cell tower.
        if b.outskirt:
            row_depth_ns, row_depth_ew = d, w
        else:
            row_depth_ns = max(8, d // 2)
            row_depth_ew = max(8, w // 2)
        # (side, rotation, along-axis start/end, depth limit)
        sides = [("s", 0, b.x0, b.x1, row_depth_ns), ("n", 2, b.x0, b.x1, row_depth_ns),
                 ("w", 3, b.z0, b.z1, row_depth_ew), ("e", 1, b.z0, b.z1, row_depth_ew)]
        if d > w:
            sides = sides[2:] + sides[:2]
        for side, rot, start, end, depth in sides:
            cursor = start
            while cursor < end - 8 and room():
                at = (cursor, b.z0) if side in "sn" else (b.x0, cursor)
                pool = _district(pools, settlement, *at, block=b)
                poi = pool.pick(rng, end - cursor, depth, at=at)
                if poi is None:
                    cursor += 4
                    continue
                along, deep = poi["size_x"], poi["size_z"]
                if rng.random() > keep:
                    cursor += along + gap        # a vacant lot
                    continue
                if side == "s":
                    x, z = cursor, b.z0
                elif side == "n":
                    x, z = cursor, b.z1 - deep
                elif side == "w":
                    x, z = b.x0, cursor
                else:
                    x, z = b.x1 - deep, cursor
                if place(poi, x, z, rot):
                    placed += 1
                    pool.uses[poi["name"]] = pool.uses.get(poi["name"], 0) + 1
                    cursor += along + gap
                else:
                    cursor += 4

        if block_rules["interior"] > 0 and room():
            placed += _fill_interior(rng, settlement, pools, place, b,
                                     block_rules["interior"], room)
    return placed


def _fill_interior(rng, settlement, pools, place, b, keep, room):
    """Buildings behind the street rows, facing whichever side is nearest."""
    placed = 0
    for z in range(b.z0 + CLEARANCE, b.z1 - 8, INTERIOR_STEP):
        for x in range(b.x0 + CLEARANCE, b.x1 - 8, INTERIOR_STEP):
            if not room():
                return placed
            near = min((z - b.z0, 0), (b.z1 - z, 2), (x - b.x0, 3), (b.x1 - x, 1))
            rot = near[1]
            span_x, span_z = b.x1 - x, b.z1 - z
            # size_x runs along x for rotations 0/2 and along z for 1/3.
            along, deep = (span_x, span_z) if rot % 2 == 0 else (span_z, span_x)
            pool = _district(pools, settlement, x, z, block=b)
            poi = pool.pick(rng, along, deep, at=(x, z))
            if poi is None or rng.random() > keep:
                continue
            if place(poi, x, z, rot):
                placed += 1
                pool.uses[poi["name"]] = pool.uses.get(poi["name"], 0) + 1
    return placed


# Share of block ground built on against density, and the mean footprint a
# kind of settlement ends up choosing, both measured by filling three of each
# kind on flat 4096 terrain with the vanilla + New York pool. The estimate
# using the mean of the whole pool (2024) instead undercounted by 40-60%:
# towns choose smaller buildings than the wilderness has.
COVERAGE_KNOTS = ((0.0, 0.105), (0.2, 0.22), (0.5, 0.525), (0.7, 0.62), (1.0, 0.70))
MEAN_FOOTPRINT = {"citybig": 1400, "city": 1300, "town": 1080, "village": 1000,
                  "hamlet": 625}
# Outskirts draw from the rural pool, whose farms and homesteads are big.
OUTSKIRT_FOOTPRINT = 3900


def estimate_buildings(settlements):
    """
    Roughly how many buildings a layout holds, without filling it: each
    block's ground times the share its density builds on, over the mean
    footprint for that kind of settlement. Cheap enough for the wizard to
    call on every change.
    """
    xs, ys = zip(*COVERAGE_KNOTS)
    total = 0.0
    for s in settlements:
        share = float(np.interp(s.tier.density, xs, ys))
        rural_share = float(np.interp(s.tier.density * OUTSKIRT_DENSITY_SCALE, xs, ys))
        for b in s.blocks:
            ground = (b.x1 - b.x0) * (b.z1 - b.z0)
            if b.outskirt:
                total += ground * rural_share / OUTSKIRT_FOOTPRINT
            else:
                total += ground * share / MEAN_FOOTPRINT.get(s.kind.name, 1100)
    return int(total)
