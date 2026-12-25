"""
UI-agnostic map generation.

Both front ends -- the GTK app on Linux and the Qt wizard -- are thin shells
over BakeSettings and bake(). Keeping the pipeline out of the widget code is
what lets a second UI exist without forking the logic.
"""
import logging
import os
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image

import boilerplate
import diagnostics
import map_generator
import paths
import overview
import poi_packer
import poi_parser
import towns
import worldcheck

log = diagnostics.get_logger("core")

# Dropped into a world folder while a bake is in flight and removed on success,
# so an interrupted or crashed run leaves an unmistakable marker instead of a
# folder that merely looks finished.
INCOMPLETE_MARKER = ".hydrogen-incomplete"

Image.MAX_IMAGE_PIXELS = None

WORLD_SIZES = [4096, 6144, 8192, 10240, 12288, 16384]
ELEVATION_LABELS = ["Flat", "Smooth Hills", "Default", "Mountainous", "Extreme"]
WATER_LABELS = ["None", "Ponds Only", "Lakes", "Rivers & Lakes"]
PRESET_LABELS = ["Standard Generation", "Morioh (Suburban Paradise)",
                 "Mega-City One (Judge Dredd)", "Chicago (Grid Block)",
                 "Wasteland Nightmare"]
CITY_LABELS = ["None", "Few", "Default", "Many", "Mega Cities"]
TOWN_LABELS = ["None", "Few", "Default", "Many"]
BIOME_LABELS = ["None", "Sparse", "Normal", "Heavy", "All"]
# Index i of each label list is the value stored in BakeSettings.
LANDFORM_LABELS = ["Rolling hills", "Mountain ranges", "Mesas", "Canyons",
                   "Craters", "Mixed (all of them, region by region)"]
# Each landform feature on its own (BakeSettings.landforms), as vanilla's
# separate sliders: how much of the map it takes.
LANDFORM_FEATURES = list(map_generator.LANDFORM_FEATURES)
LANDFORM_FEATURE_LABELS = {"ranges": "Mountain Ranges", "mesas": "Mesas",
                           "canyons": "Canyons", "craters": "Craters"}
LANDFORM_AMOUNT_LABELS = ["None", "A little", "Some", "Lots"]
LAKE_LABELS = ["None", "Few", "Default", "Many"]
LAKE_SIZE_LABELS = ["Ponds", "Mixed sizes", "Big lakes"]
RIVER_LABELS = ["None", "Few", "Default", "Many"]
RIVER_WIDTH_LABELS = ["Creeks", "Default", "Wide"]
RIVER_COURSE_LABELS = ["Direct", "Winding", "Very winding"]
HIGHWAY_LABELS = ["Minimal (every town reachable)", "Default", "Dense (more loops)"]
ROUTE_LABELS = ["Direct (cuts through hills)", "Default (keeps its grade)",
                "Winding back roads"]
TOWN_SHAPE_LABELS = ["Mixed", "Round", "Long (along the highway)", "Star", "Sprawling"]
TOWN_SHAPES = ["mixed", "round", "long", "star", "sprawl"]
STREET_LABELS = ["Mixed", "Organic", "Strict grid", "Old town (tight centre)"]
STREET_PATTERNS = ["mixed", "organic", "grid", "oldtown"]
TRADER_COUNT_LABELS = ["None", "Fewer (cities and towns only)", "Vanilla", "More"]
TRADER_PLACE_LABELS = ["At the town gateway (vanilla)", "In the town centre", "Mixed"]
TRADER_PLACES = ["gateway", "centre", "mixed"]
TRADER_SPACING_LABELS = ["No minimum", "500 blocks", "1000 blocks", "1500 blocks"]
TRADER_SPACINGS = [0, 500, 1000, 1500]
ROADSIDE_LABELS = ["None", "A few", "Many"]
ROADSIDE_PER_MBLOCK = [0.0, 0.08, 0.2]
# Where players start; every shipped world uses forest.
START_BIOME_LABELS = ["Forest (vanilla)", "Burnt Forest", "Desert", "Snow", "Wasteland"]
BIOME_KEYS = ["forest", "burnt_forest", "desert", "snow", "wasteland"]
BIOME_DISPLAY = {"forest": "Forest", "burnt_forest": "Burnt Forest",
                 "desert": "Desert", "snow": "Snow", "wasteland": "Wasteland"}

# Measured on a 4096 and an 8192 bake; used for the size estimates the wizard
# shows so nobody starts a 16384 map without knowing what they signed up for.
_SECONDS_PER_MPIXEL = 21.0 / (8192 * 8192 / 1e6)


@dataclass
class BakeSettings:
    world_name: str = "Hydrogen_World_01"
    size: int = 8192
    elevation: int = 2
    water: int = 3
    preset: int = 0
    cities: int = 2
    towns: int = 2
    biomes: dict = field(default_factory=lambda: {k: 2 for k in BIOME_KEYS})
    # Indices into the *_LABELS lists above.
    landform: int = 0
    # {feature: index into LANDFORM_AMOUNT_LABELS}; when set it replaces
    # the single landform choice above.
    landforms: dict = None
    # Water, each on its own. None follows the single `water` setting.
    lakes: int = None
    lake_size: int = 1
    rivers: int = None
    river_width: int = 1
    river_course: int = 1
    highways: int = 1
    routes: int = 1
    town_shape: int = 0
    streets: int = 0
    traders: int = 2
    trader_place: int = 0
    trader_spacing: int = 0
    roadside_traders: int = 0
    # Trader prefab names allowed; None for all.
    trader_names: list = None
    trader_near_spawn: bool = True
    # Each trader in its own biome, as the game's quest chain expects.
    trader_by_biome: bool = True
    # Buildings the game ties to a biome (burnt rubble, craters) stay in it.
    pois_by_biome: bool = True
    start_biome: int = 0          # index into BIOME_KEYS
    mod_paths: list = field(default_factory=list)
    # None means "fill whatever the road network can hold". A constant 1500 was
    # far below what a real map carries: the shipped Pregen08k01 has 5302
    # decorations and Pregen06k01 has 3469.
    target_pois: int = None
    seed: int = None
    output_dir: str = None

    def resolved_output_dir(self):
        return self.output_dir or paths.world_dir(self.world_name)

    def estimated_seconds(self):
        return max(2.0, _SECONDS_PER_MPIXEL * (self.size ** 2) / 1e6)

    def estimated_disk_mb(self):
        # dtm.raw is 2 bytes/px; the four splats and biomes compress hard but
        # radiation and splat1 are large flat images.
        return (self.size ** 2 * 2) / 1048576 * 1.6


@dataclass
class BakeResult:
    world_dir: str
    biome_png: str
    dtm_png: str
    splat_png: str
    prefabs_xml: str
    poi_count: int
    poi_capacity: int
    elapsed: float
    warnings: list = field(default_factory=list)
    overview_png: str = None
    seed: int = None


def done_message(result, most=5):
    """What a window says when a bake is finished: the counts, the seed that
    makes the same map again, and every warning in full."""
    lines = [f"Done. {result.poi_count:,} POIs in {result.elapsed:.0f}s "
             f"-> {result.world_dir}"]
    if result.seed is not None:
        lines.append(f"Seed: {result.seed}")
    lines += [f"\u26a0 {w}" for w in result.warnings[:most]]
    if len(result.warnings) > most:
        lines.append(f"\u26a0 and {len(result.warnings) - most} more, in {diagnostics.log_path()}")
    return "\n".join(lines)


class BakeCancelled(Exception):
    pass


class WorldInvalid(RuntimeError):
    """Raised when a bake completes but the output would not load."""

    def __init__(self, message, problems=None):
        super().__init__(message)
        self.problems = problems or []


def _require_disk_space(settings, warnings):
    """A 16384 world is well over half a gigabyte; warn before, not after."""
    need = settings.estimated_disk_mb()
    try:
        free = shutil.disk_usage(paths.generated_worlds_dir()).free / 1048576
    except OSError:
        return
    if free < need * 1.2:
        warnings.append(
            f"Only {free / 1024:.1f} GB free where worlds are written, and this "
            f"map needs about {need / 1024:.1f} GB.")
        log.warning("low disk: %.0f MB free, need ~%.0f MB", free, need)


def validate(settings):
    """Returns a list of human-readable problems, empty if good to go."""
    problems = []
    name = (settings.world_name or "").strip()
    if not name:
        problems.append("Enter a world name.")
    elif any(c in name for c in '\\/:*?"<>|'):
        problems.append('World name cannot contain \\ / : * ? " < > |')
    elif name.strip(".") == "" or name.endswith("."):
        # "." and ".." pass the character check but resolve to the worlds
        # folder and its parent, so the world files would be written straight
        # into 7DaysToDie/. Windows also silently drops a trailing dot.
        problems.append("World name cannot be dots only or end with a dot.")
    if settings.size not in WORLD_SIZES:
        problems.append(f"World size must be one of {WORLD_SIZES}.")
    if not settings.mod_paths:
        problems.append("Select at least one POI source.")
    if sum(settings.biomes.values()) == 0:
        problems.append("At least one biome must be above None.")
    return problems


# A ceiling on town buildings, only so a runaway plan cannot write a world
# the game chokes on. A 16384 Mega-City at full density comes to ~47000.
MAX_POIS = 60000


def parse_seed(text):
    """The seed typed into a window: None for an empty box (a new map every
    time), a number as it is, and anything else turned into a number that is
    the same every time."""
    text = (text or "").strip()
    if not text:
        return None
    if text.isascii() and text.isdigit() and len(text) <= 18:
        return int(text)
    return zlib.crc32(text.encode("utf-8"))


def resolve_seed(settings):
    """The seed a bake will use: the one asked for, or a fresh one to log."""
    if settings.seed is not None:
        return int(settings.seed)
    return random.SystemRandom().randrange(1 << 31)


def _stage_seed(seed, stage):
    """Independent numpy seed per stage, so changing how much randomness one
    stage draws cannot reshuffle the next."""
    return None if seed is None else [int(seed), stage]


SEED_TERRAIN, SEED_BIOMES, SEED_SPAWNS, SEED_WATER = 1, 2, 3, 4


def resolve_target(settings):
    """The cap on town buildings: the one asked for, or MAX_POIS."""
    return settings.target_pois or MAX_POIS


def _pick(labels, i, default=0):
    return labels[i] if 0 <= i < len(labels) else labels[default]


def landform(settings):
    """The landform map_generator is given: the per-feature mix if one is
    set, else the single choice."""
    if settings.landforms is not None:
        return {k: int(settings.landforms.get(k, 0) or 0) for k in LANDFORM_FEATURES}
    return _pick(map_generator.LANDFORMS, settings.landform)


def water_plan(settings):
    """The map_generator.WaterPlan a bake uses. Lakes and rivers left as None
    follow the old single Water setting (None, Ponds, Lakes, Rivers & Lakes)."""
    if settings.lakes is None and settings.rivers is None:
        return map_generator.WaterPlan.from_mode(settings.water)
    lakes = settings.lakes
    if lakes is None:
        lakes = (0, 1, 2, 2)[settings.water] if 0 <= settings.water < 4 else 2
    rivers = settings.rivers
    if rivers is None:
        rivers = 2 if settings.water == 3 else 0
    return map_generator.WaterPlan.from_choices(
        lakes=lakes, lake_size=settings.lake_size, rivers=rivers,
        river_width=settings.river_width, course=settings.river_course)


def town_plan(settings):
    """The TownPlan a bake uses: the preset's, with the shape, street and
    trader choices applied."""
    plan = towns.plan_for_preset(settings.preset, settings.size,
                                 settings.cities, settings.towns)
    plan.shape = _pick(TOWN_SHAPES, settings.town_shape)
    plan.streets = _pick(STREET_PATTERNS, settings.streets)
    plan.highways = _pick(towns.HIGHWAY_NETWORKS, settings.highways, 1)
    plan.routes = _pick(towns.HIGHWAY_ROUTES, settings.routes, 1)
    plan.traders = towns.TraderPlan(
        count=_pick(towns.TRADER_COUNTS, settings.traders, 2),
        placement=_pick(TRADER_PLACES, settings.trader_place),
        spacing=_pick(TRADER_SPACINGS, settings.trader_spacing),
        roadside=_pick(ROADSIDE_PER_MBLOCK, settings.roadside_traders),
        names=tuple(settings.trader_names) if settings.trader_names is not None else None,
        near_spawn=bool(settings.trader_near_spawn),
        by_biome=bool(settings.trader_by_biome))
    return plan


def _game_prefab_rules(mod_paths):
    """Every prefab_spawn_adjust rule in the rwgmixer.xml beside any Prefabs
    folder that has one, as (part of a prefab name, the rule's element)."""
    rules = []
    for d in mod_paths or []:
        path = os.path.join(os.path.dirname(os.path.expanduser(d).rstrip("/\\")),
                            "Config", "rwgmixer.xml")
        if not os.path.isfile(path):
            continue
        try:
            rules += [(r.get("partial_name").lower(), r)
                      for r in ET.parse(path).getroot().iter("prefab_spawn_adjust")
                      if r.get("partial_name")]
        except (ET.ParseError, OSError) as exc:
            log.warning("could not read building rules from %s: %s", path, exc)
    return rules


def game_max_counts(mod_paths):
    """{part of a prefab name: most the game allows on one map}."""
    return {part: int(r.get("max_count")) for part, r in _game_prefab_rules(mod_paths)
            if (r.get("max_count") or "").strip().isdigit()}


def game_biome_ties(mod_paths):
    """{part of a prefab name: the BIOME_KEYS the game lets it stand in}."""
    keys = {k.replace("_", ""): k for k in BIOME_KEYS}      # the game: burntforest
    ties = {}
    for part, r in _game_prefab_rules(mod_paths):
        homes = {keys[t.strip().lower()] for t in (r.get("biomeTags") or "").split(",")
                 if t.strip().lower() in keys}
        if homes:
            ties[part] = ties.get(part, set()) | homes
    return ties


def find_traders(mod_paths):
    """Trader prefab names under the given folders, for the trader picker:
    every prefab whose name says trader and that the POI scan would accept as
    a building (trader_hugh_signs, a set of signs, is not)."""
    names = set()
    for d in mod_paths or []:
        for root, _, files in os.walk(os.path.expanduser(d)):
            for f in files:
                if f.lower().endswith(".xml") and "trader" in f.lower():
                    if isinstance(poi_parser.parse_poi_xml(os.path.join(root, f)), dict):
                        names.add(f[:-4])
    return sorted(names, key=str.lower)


def _coarse(mask, cells=256):
    """A bool map reduced to at most cells x cells: a coarse cell is set if
    most of what it covers is."""
    n = mask.shape[0]
    k = max(1, n // cells)
    m = n // k
    return mask[:m * k, :m * k].reshape(m, k, m, k).mean(axis=(1, 3)) > 0.5


def estimate_poi_capacity(settings):
    """
    Roughly how many buildings the chosen settlements will hold, plus the
    wilderness scatter. Lays the towns out on flat dry ground (no terrain),
    so it is cheap enough to call on every dropdown change; real terrain
    only ever removes blocks, so this is an upper estimate.
    """
    rng = random.Random(settings.seed)
    plan = town_plan(settings)
    roads = poi_packer.build_road_network(
        settings.size, settings.preset, rng,
        city_density=settings.cities, town_density=settings.towns, plan=plan)
    town = towns.estimate_buildings(roads.settlements)
    wild = int(plan.wilderness * settings.size ** 2 / 1e6)
    return min(MAX_POIS, town) + wild


def preview_biomes(settings, size=512):
    """Fast thumbnail for the wizard's live preview. Returns (dtm, biome) arrays."""
    scratch = None
    import tempfile
    scratch = tempfile.mkdtemp(prefix="hydrogen_preview_")
    try:
        # With a seed set, the preview draws the same noise grids as the bake,
        # so it shows the same landforms and biome layout at low resolution.
        _, _, h = map_generator.generate_heightmap(
            scratch, size=size, water_mode=settings.water,
            elev_mode=settings.elevation, detail_size=settings.size,
            seed=_stage_seed(settings.seed, SEED_TERRAIN), landform=landform(settings))
        bp = map_generator.generate_biomes(
            scratch, size=size, weights=dict(settings.biomes),
            height_array=h, water_mode=settings.water,
            detail_size=settings.size,
            seed=_stage_seed(settings.seed, SEED_BIOMES))
        biome = np.array(Image.open(bp).convert("RGB"))
        return h, biome
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)


def _town_mask(size, settlements, cell=16):
    """Coarse bool [z, x] map (cell blocks per sample) of settlement ground,
    padded by a street, so spawnpoints start players out in the country."""
    n = size // cell
    half = size // 2
    mask = np.zeros((n, n), dtype=bool)
    for st in settlements:
        for b in st.blocks:
            mask[max(0, (b.z0 + half) // cell - 1):(b.z1 + half) // cell + 2,
                 max(0, (b.x0 + half) // cell - 1):(b.x1 + half) // cell + 2] = True
    return mask


def bake(settings, on_progress=None, should_cancel=None, poi_db_path=None):
    """
    Runs the full pipeline. on_progress(step, total, message) is called before
    each stage; should_cancel() is polled between stages and raises
    BakeCancelled if it returns True.
    """
    problems = validate(settings)
    if problems:
        raise ValueError("; ".join(problems))

    start = time.time()
    warnings = []

    def warn(message):
        warnings.append(message)
        log.warning("%s", message)

    target = settings.resolved_output_dir()
    # A frozen release unpacks into a temporary folder that is gone after
    # each run, so its POI cache lives with the other caches.
    poi_db_path = poi_db_path or os.path.join(
        paths.cache_dir() if getattr(sys, "frozen", False)
        else os.path.dirname(os.path.abspath(__file__)), "poi_db.json")

    steps = ["Scanning POIs", "Baking heightmap", "Baking biomes",
             "Packing cities", "Baking splat maps", "Writing world files",
             "Checking the world"]
    total = len(steps)

    def step(i):
        if should_cancel and should_cancel():
            raise BakeCancelled()
        if on_progress:
            on_progress(i, total, steps[i])

    # Every random choice in the bake derives from this one number, so the
    # same seed and settings rebuild the same world. It is logged so a world
    # someone reports can be regenerated.
    seed = resolve_seed(settings)
    settings = replace(settings, seed=seed)

    diagnostics.reset_stages()
    log.info("bake start: %s %dx%d preset=%d water=%d elev=%d landform=%d cities=%d "
             "towns=%d shape=%d streets=%d traders=%d/%d/%d/%d seed=%d",
             settings.world_name, settings.size, settings.size, settings.preset,
             settings.water, settings.elevation, settings.landform, settings.cities,
             settings.towns, settings.town_shape, settings.streets, settings.traders,
             settings.trader_place, settings.trader_spacing, settings.roadside_traders,
             seed)
    log.info("bake pois_by_biome=%s trader names=%s by_biome=%s near_spawn=%s start=%s",
             settings.pois_by_biome,
             "all" if settings.trader_names is None else ",".join(settings.trader_names),
             settings.trader_by_biome, settings.trader_near_spawn,
             _pick(BIOME_KEYS, settings.start_biome))
    log.info("bake landforms=%s water=%r roads=%s/%s", landform(settings),
             water_plan(settings), _pick(towns.HIGHWAY_NETWORKS, settings.highways, 1),
             _pick(towns.HIGHWAY_ROUTES, settings.routes, 1))

    os.makedirs(target, exist_ok=True)
    marker = os.path.join(target, INCOMPLETE_MARKER)
    try:
        with open(marker, "w") as f:
            f.write(f"Bake in progress since {time.strftime('%Y-%m-%d %H:%M:%S')}.\n"
                    f"If this file is still here, the run did not finish and the\n"
                    f"world is not loadable.\n")
    except OSError:
        pass

    _require_disk_space(settings, warnings)

    step(0)
    with diagnostics.stage("scan-pois", sources=len(settings.mod_paths)):
        pois = poi_parser.build_poi_database(settings.mod_paths, poi_db_path)
        if not pois:
            raise RuntimeError(
                "No usable POIs were found in the selected folders. Check that "
                "the game install path is correct and that mods contain a "
                "Prefabs folder.")

    step(1)
    with diagnostics.stage("heightmap", size=settings.size, elev=settings.elevation):
        _, dtm_png, height = map_generator.generate_heightmap(
            target, size=settings.size, water_mode=settings.water,
            elev_mode=settings.elevation, preview_dir=paths.cache_dir(),
            seed=_stage_seed(seed, SEED_TERRAIN), landform=landform(settings))

    step(2)
    with diagnostics.stage("biomes", size=settings.size):
        biome_png = map_generator.generate_biomes(
            target, size=settings.size, weights=dict(settings.biomes),
            height_array=height, water_mode=settings.water,
            seed=_stage_seed(seed, SEED_BIOMES))

    with diagnostics.stage("water", size=settings.size):
        # biomes.png is north-up; everything downstream is [z, x], south-up.
        biome_rgb = map_generator.north_up(
            np.array(Image.open(biome_png).convert("RGB"))).copy()
        # Water is terrain, not a biome colour. Basins and rivers are carved
        # here; their levels go into splat4 and the flood seeds into
        # water_info.xml later.
        water, water_seeds, water_levels = map_generator.carve_water(
            height, settings.water, seed=_stage_seed(seed, SEED_WATER),
            plan=water_plan(settings))

    # Cities are packed BEFORE the splat maps and world files are written, and
    # with the live heightmap: the packer levels the ground under every lot and
    # takes each prefab's y from it, the splat maps draw the road network it
    # laid out, and the spawnpoints read the settled terrain. dtm.raw is then
    # rewritten so the file on disk is the terrain the prefab heights describe.
    step(3)
    roads = poi_packer.RoadNetwork()
    trader_at = []
    plan = town_plan(settings)
    start_biome = _pick(BIOME_KEYS, settings.start_biome)
    zone, zone_biome = boilerplate.spawn_zone(biome_rgb, start_biome)
    trader_warnings = []
    with diagnostics.stage("pack-cities", size=settings.size,
                           preset=settings.preset, pois=len(pois)):
        prefabs = poi_packer.pack_cities(
            target, map_size=settings.size, poi_db_path=poi_db_path,
            style_preset=settings.preset, target_pois=resolve_target(settings),
            water_mask=water, seed=seed,
            city_density=settings.cities, town_density=settings.towns,
            road_sink=roads, height_array=height, water_levels=water_levels,
            plan=plan, start_zone=None if zone is None else _coarse(zone),
            spawn_wanted=boilerplate.spawn_count(settings.size), trader_sink=trader_at,
            biome_array=biome_rgb, start_biome=zone_biome or start_biome,
            warnings=trader_warnings, max_counts=game_max_counts(settings.mod_paths),
            biome_ties=game_biome_ties(settings.mod_paths) if settings.pois_by_biome else None)
        for w in trader_warnings:
            warn(w)
        # A causeway may have been built over a flood seed.
        half = settings.size // 2
        water_seeds = [s for s in water_seeds if water[s[2] + half, s[0] + half]]
        with open(prefabs) as f:
            placed = sum(1 for line in f if "<decoration" in line)
        map_generator.write_dtm(os.path.join(target, "dtm.raw"), height)

    step(4)
    with diagnostics.stage("splats", size=settings.size):
        splat_png = map_generator.generate_splatmaps(
            target, size=settings.size, height_array=height, roads=roads,
            water_levels=water_levels)
        del water_levels

    step(5)
    with diagnostics.stage("world-files", size=settings.size):
        boilerplate.bake_boilerplate(
            target, settings.world_name, size=settings.size,
            height_array=height, water_mask=water, biome_array=biome_rgb,
            water_seeds=water_seeds, seed=_stage_seed(seed, SEED_SPAWNS),
            avoid=_town_mask(settings.size, roads.settlements),
            near=trader_at if plan.traders.near_spawn else None,
            reach=poi_packer.SPAWN_TRADER_REACH, start_biome=start_biome)

    with diagnostics.stage("overview", size=settings.size):
        # A legible picture of the world, kept out of the world folder.
        os.makedirs(paths.cache_dir(), exist_ok=True)
        overview_png = os.path.join(paths.cache_dir(),
                                    f"overview-{settings.world_name}.png")
        try:
            overview.render(
                overview_png, settings.size, biome_rgb=biome_rgb,
                water_mask=water, prefabs_xml=prefabs,
                poi_db=overview.load_poi_db(poi_db_path), roads=roads,
                title=settings.world_name)
        except Exception as exc:
            log.warning("overview render failed: %s", exc)
            overview_png = None

    step(6)
    with diagnostics.stage("verify", world=target):
        # The marker stays until the world has passed. Removing it first left
        # a world that failed validation looking exactly like a finished one.
        problems = [p for p in worldcheck.check_world(target)
                    if p.code != "bake-interrupted"]
        errors = [p for p in problems if p.severity == worldcheck.ERROR]
        for p in problems:
            log.log(logging.ERROR if p.severity == worldcheck.ERROR
                    else logging.WARNING, "worldcheck %s", p)
        if errors:
            try:
                with open(marker, "w") as f:
                    f.write("This world was generated but failed validation and "
                            "will not load:\n"
                            + "".join(f"  {p}\n" for p in errors))
            except OSError:
                pass
            raise WorldInvalid(
                "The world was generated but failed validation:\n  "
                + "\n  ".join(str(p) for p in errors), problems)
        try:
            os.remove(marker)
        except OSError:
            pass
        warnings.extend(str(p) for p in problems
                        if p.severity == worldcheck.WARN)

    capacity = estimate_poi_capacity(settings)
    if placed < min(resolve_target(settings), capacity) * 0.6:
        warn(
            f"Only {placed} POIs were placed of the ~{capacity} these settlements "
            f"hold on open ground; the terrain (water, steep slopes) took the "
            f"rest. Flatter terrain or less water leaves more room for towns.")
    if float(water.mean()) > 0.35:
        warn(
            f"Water covers {100 * water.mean():.0f}% of the map, which leaves "
            f"less room for towns. Lower the Water Bodies setting for more land.")

    return BakeResult(
        world_dir=target, biome_png=biome_png, dtm_png=dtm_png,
        splat_png=splat_png, prefabs_xml=prefabs, overview_png=overview_png,
        poi_count=placed,
        poi_capacity=capacity, elapsed=time.time() - start, warnings=warnings,
        seed=seed)
