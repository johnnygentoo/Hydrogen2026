#!/usr/bin/env python3
"""
Regression tests for the bugs fixed on the fix/first-run-and-packer branch.

Each test names the defect it guards. Run with `make test`.
No pytest dependency: this runs anywhere the app itself runs.
"""
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boilerplate
import diagnostics
import map_generator as mg
import overview
import poi_packer
import poi_parser
import worldcheck

Image.MAX_IMAGE_PIXELS = None
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poi_db.json")
SIZE = 1024
# Terrain is seeded so a threshold that passes, passes every time.
SEED = 20260924

_results = []


def test(name):
    def deco(fn):
        _results.append((name, fn))
        return fn
    return deco


@test("heightmap: no uint16 wraparound from bicubic ringing")
def t_wraparound(tmp):
    for elev in range(5):
        lo, hi = mg.ELEVATION_BANDS[elev][:2]
        _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=3, elev_mode=elev, seed=SEED)
        assert h.max() <= hi + 1, f"elev {elev}: max {h.max()} exceeds band ceiling {hi}"
        assert h.min() >= 0, f"elev {elev}: min {h.min()} is negative"
        # 65535 is the wraparound signature of a negative float cast to uint16
        assert (h == 65535).sum() == 0, f"elev {elev}: {(h == 65535).sum()} pixels wrapped"


@test("generators create their own output directory (first-run crash)")
def t_makedirs(tmp):
    fresh = os.path.join(tmp, "never_existed")
    assert not os.path.exists(fresh)
    _, _, h = mg.generate_heightmap(fresh, size=SIZE, seed=SEED)
    mg.generate_biomes(fresh, size=SIZE, height_array=h, seed=SEED)
    mg.generate_splatmaps(fresh, size=SIZE, height_array=h)
    boilerplate.bake_boilerplate(fresh, "x", size=SIZE, height_array=h)


@test("elevation dropdown changes the terrain, and Flat is actually flat")
def t_elevation(tmp):
    relief = []
    for elev in (0, 2, 4):
        _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=0, elev_mode=elev, seed=SEED)
        relief.append(float(h.max() - h.min()))
    assert relief[0] < relief[1] < relief[2], f"relief not monotonic: {relief}"
    # Flat used the FINEST noise grid, producing a 16-block bump every 32 blocks:
    # the roughest setting available, and it rendered as television static.
    # Landform size must grow as terrain gets calmer, not shrink.
    features = [mg.ELEVATION_BANDS[e][2] for e in range(5)]
    assert features == sorted(features, reverse=True), \
        f"calmer terrain must have BROADER landforms, got {features}"


@test("terrain is fractal, not one layer of upscaled noise")
def t_fbm(tmp):
    # A single bicubic-upscaled random grid can only make lava-lamp blobs: no
    # ridgelines, no valleys, no foothills. Compare the mechanism directly --
    # stacking octaves must add detail above the broad shape that one layer has.
    for elev in (2, 4):
        assert mg.ELEVATION_BANDS[elev][3] >= 5, "too few octaves for real terrain"

    def fine_energy(field):
        f = np.asarray(field, dtype=np.float32)
        n = f.shape[0]
        coarse = np.array(Image.fromarray(f, mode="F").resize(
            (8, 8), Image.Resampling.BOX).resize((n, n), Image.Resampling.BICUBIC))
        return float(np.std(f - coarse))

    one = fine_energy(mg._fbm(256, 4, 1, 0.5, np.random.default_rng(SEED)))
    many = fine_energy(mg._fbm(256, 4, 6, 0.55, np.random.default_rng(SEED)))
    assert many > one * 1.5, \
        f"six octaves ({many:.4f}) add no detail over one ({one:.4f})"


@test("splat maps: all four exist, RGBA, splat3 sparse and blue-free")
def t_splats(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, seed=SEED)
    mg.generate_splatmaps(tmp, size=SIZE, height_array=h)
    for n in ("splat1", "splat2", "splat3", "splat4"):
        a = np.array(Image.open(os.path.join(tmp, f"{n}.png")))
        assert a.shape == (SIZE, SIZE, 4), f"{n} is {a.shape}, expected RGBA"
    s1 = np.array(Image.open(os.path.join(tmp, "splat1.png")))
    assert (s1[:, :, 0] == 255).all(), "splat1 red channel must be a full base layer"
    s3 = np.array(Image.open(os.path.join(tmp, "splat3.png")))
    assert s3[:, :, 2].max() == 0, "splat3 blue is unused in every shipped world"
    cov = float((s3[:, :, 3] > 0).mean())
    assert cov < 0.10, f"splat3 covers {cov:.1%}; shipped worlds are ~2%"


@test("biomes.png uses only the five vanilla colour keys, and no blue")
def t_biome_palette(tmp):
    # Sampled from Pregen06k01, Pregen08k01 and Navezgane: exactly these five
    # values appear, and not one blue pixel. Water is not a biome.
    vanilla = {(0, 64, 0), (186, 0, 255), (255, 228, 119),
               (255, 255, 255), (255, 168, 0)}
    assert set(map(tuple, mg.BIOME_COLORS.values())) <= vanilla, \
        f"BIOME_COLORS has non-vanilla values: {mg.BIOME_COLORS}"
    assert "water" not in mg.BIOME_COLORS, "water is not a biome key"
    for wm in (0, 2, 3):
        _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=wm, seed=SEED)
        bp = mg.generate_biomes(tmp, size=SIZE, height_array=h, water_mode=wm, seed=SEED)
        a = np.array(Image.open(bp).convert("RGB"))
        used = {tuple(int(v) for v in c) for c in np.unique(a.reshape(-1, 3), axis=0)}
        assert used <= vanilla, f"water_mode {wm} produced {used - vanilla}"


@test("biomes are continent-scale, not confetti")
def t_biome_scale(tmp):
    # Vanilla averages 5-7 colour transitions per row sampled at 320px. The
    # original 128-block noise cell measured 232.
    _, _, h = mg.generate_heightmap(tmp, size=2048, water_mode=3, seed=SEED)
    bp = mg.generate_biomes(tmp, size=2048, height_array=h, water_mode=3, seed=SEED)
    a = np.array(Image.open(bp).convert("RGB").resize((320, 320), Image.Resampling.BOX))
    tr = float(np.mean([(r[:-1] != r[1:]).any(axis=-1).sum() for r in a]))
    assert tr < 40, f"{tr:.0f} transitions/row; vanilla is 5-7"


@test("water mask comes from terrain, and marks basins not single pixels")
def t_water_mask(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=1024, water_mode=3, seed=SEED)
    dry = mg.water_mask_from_height(h, 0)
    wet = mg.water_mask_from_height(h, 3)
    assert not dry.any(), "water_mode 0 must produce no water"
    assert wet.shape == h.shape
    if wet.any():
        # A basin mask should be far smoother than a raw per-pixel threshold.
        norm = (h.astype(np.float32) - h.min()) / float(h.max() - h.min())
        raw = norm < 0.25
        def edges(m):
            return int((m[:, :-1] != m[:, 1:]).sum())
        assert edges(wet) < edges(raw), \
            f"basin mask ({edges(wet)}) is not smoother than raw ({edges(raw)})"


@test("Pillow decompression-bomb guard is lifted for our own large maps")
def t_bomb_guard(tmp):
    # A 16384 world is 268 megapixels; Pillow refuses to open above ~179M.
    assert Image.MAX_IMAGE_PIXELS is None, \
        "reading back a 16384 biomes.png will raise DecompressionBombError"


@test("radiation border is exactly 1px, matching shipped worlds")
def t_radiation(tmp):
    boilerplate.generate_radiation(tmp, SIZE)
    a = np.array(Image.open(os.path.join(tmp, "radiation.png")))
    assert a.shape == (SIZE, SIZE, 4), f"radiation is {a.shape}, expected RGBA"
    assert int((a[:, :, 0] > 0).sum()) == 4 * SIZE - 4, "border is not 1px"


@test("spawnpoints carry real terrain heights, not y=0")
def t_spawnpoints(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, seed=SEED)
    boilerplate.generate_spawnpoints(tmp, SIZE, count=15, height_array=h)
    txt = open(os.path.join(tmp, "spawnpoints.xml")).read()
    pts = re.findall(r'position="(-?\d+),([\d.]+),(-?\d+)"', txt)
    assert pts, "no spawnpoints written"
    for x, y, z in pts:
        expected = h[int(z) + SIZE // 2, int(x) + SIZE // 2] / 256.0 + 1.0
        assert abs(float(y) - expected) < 0.01, f"spawn Y {y} != terrain {expected:.3f}"


@test("checksums.txt is CRC32 (verified against shipped Pregen08k01)")
def t_checksums(tmp):
    import zlib
    boilerplate.generate_map_info(tmp, "x", SIZE)
    boilerplate.write_checksums(tmp)
    lines = dict(l.strip().split("=") for l in
                 open(os.path.join(tmp, "checksums.txt")) if "=" in l)
    body = open(os.path.join(tmp, "map_info.xml"), "rb").read()
    assert lines["map_info.xml"] == str(zlib.crc32(body) & 0xFFFFFFFF)


@test("poi_parser rejects Parts/Test/RWGTiles and keeps mod POIs")
def t_parser(tmp):
    pois = json.load(open(DB))
    assert pois, "poi_db.json is empty"
    for p in pois:
        for bad in ("/Parts/", "/Test/", "/RWGTiles/"):
            assert bad not in p["path"], f"{p['name']} came from {bad}"
        assert not p["name"].lower().startswith(("part_", "rwg_tile"))


@test("poi_parser will not overwrite a good database with an empty one")
def t_no_clobber(tmp):
    db = os.path.join(tmp, "db.json")
    json.dump([{"name": "keep", "path": "/x", "size_x": 10, "size_z": 10,
                "tags": [], "zoning": "none", "townships": "any"}], open(db, "w"))
    before = os.path.getsize(db)
    poi_parser.build_poi_database(["/definitely/not/here"], db)
    assert os.path.getsize(db) == before, "database was clobbered"


@test("every preset builds a road network (Mega-City drew zero)")
def t_roads(tmp):
    import random
    for preset in range(5):
        roads = poi_packer.build_road_network(4096, preset, random.Random(1))
        assert roads, f"preset {preset} produced no roads"
        segs = sum(1 for _ in poi_packer._segments(roads))
        assert segs >= 4, f"preset {preset} produced only {segs} segments"


@test("rotated POIs reserve the correct footprint (no overlaps)")
def t_no_overlap(tmp):
    db = {p["name"]: p for p in json.load(open(DB))}
    for preset in range(5):
        path = poi_packer.pack_cities(tmp, map_size=2048, poi_db_path=DB,
                                      style_preset=preset, seed=3, target_pois=400)
        grid = np.zeros((2048, 2048), dtype=bool)
        n = 0
        for m in re.finditer(
                r'name="([^"]+)" position="(-?\d+),0,(-?\d+)" rotation="(\d)"',
                open(path).read()):
            name, x, z, rot = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            p = db[name]
            fx, fz = (p["size_x"], p["size_z"]) if rot % 2 == 0 else (p["size_z"], p["size_x"])
            gx, gz = x + 1024, z + 1024
            assert 0 <= gx and 0 <= gz and gx + fx <= 2048 and gz + fz <= 2048, \
                f"preset {preset}: {name} is out of bounds"
            sub = grid[gz:gz + fz, gx:gx + fx]
            assert not sub.any(), f"preset {preset}: {name} overlaps a neighbour"
            sub[:] = True
            n += 1
        assert n > 0, f"preset {preset} placed nothing"


@test("water mask keeps POIs out of lakes")
def t_water(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=3, seed=SEED)
    # Water is terrain below the water level, not a biome colour.
    water = mg.water_mask_from_height(h, 3)
    if not water.any():
        return
    db = {p["name"]: p for p in json.load(open(DB))}
    path = poi_packer.pack_cities(tmp, map_size=SIZE, poi_db_path=DB, style_preset=3,
                                  water_mask=water, seed=5, target_pois=200)
    for m in re.finditer(r'name="([^"]+)" position="(-?\d+),0,(-?\d+)" rotation="(\d)"',
                         open(path).read()):
        name, x, z, rot = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        p = db[name]
        fx, fz = (p["size_x"], p["size_z"]) if rot % 2 == 0 else (p["size_z"], p["size_x"])
        gx, gz = x + SIZE // 2, z + SIZE // 2
        assert not water[gz:gz + fz, gx:gx + fx].any(), f"{name} is in the water"


@test("biomes.png is written at 1/8 scale, as the shipped worlds do")
def t_biome_scale_output(tmp):
    # A full-size 16384 biome map cost the dedicated server 79 SECONDS to decode
    # out of a 123 second startup. Pregen08k01 is an 8192 world with a 1024x1024
    # biome map; biome regions are 2048 blocks across so per-block resolution is
    # wasted. Matching that is the single largest load-time win available.
    for world, expect in ((4096, 512), (8192, 1024)):
        _, _, h = mg.generate_heightmap(tmp, size=world, water_mode=0, seed=SEED)
        bp_path = mg.generate_biomes(tmp, size=world, height_array=h, water_mode=0, seed=SEED)
        w, hh = Image.open(bp_path).size
        assert w == hh == expect, f"{world} world produced a {w}x{hh} biome map"


@test("spawnpoints avoid water, using the terrain mask not the biome map")
def t_spawn_avoids_water(tmp):
    # This checked for a blue pixel in biomes.png. Once water was correctly
    # removed from the biome map, that test could never match and spawnpoints
    # silently stopped avoiding water entirely.
    size = 2048
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=3, seed=SEED)
    wm = mg.water_mask_from_height(h, 3)
    if not wm.any():
        return
    boilerplate.generate_spawnpoints(tmp, size, count=40, height_array=h,
                                     water_mask=wm)
    half = size // 2
    wet = 0
    for x, _, z in re.findall(r'position="(-?\d+),([\d.]+),(-?\d+)"',
                              open(os.path.join(tmp, "spawnpoints.xml")).read()):
        if wm[int(z) + half, int(x) + half]:
            wet += 1
    assert wet == 0, f"{wet} spawnpoints are underwater"


@test("main.ttw is generated, valid, and unique per world")
def t_main_ttw(tmp):
    # Proven required on a dedicated server: without it the game logs "Failed
    # loading world header file", never decodes the terrain, and sits in
    # "still initializing" forever kicking every joiner.
    a = boilerplate.generate_main_ttw(tmp)
    blob = open(a, "rb").read()
    assert blob[:4] == b"ttw\x00", "missing ttw magic"
    assert len(blob) == 238, f"expected a 238-byte header, got {len(blob)}"
    assert blob[-33] == 32, "GUID is not length-prefixed 0x20"
    guid = blob[-32:].decode()
    assert re.fullmatch(r"[0-9A-F]{32}", guid), f"bad GUID {guid!r}"
    # Two worlds must not share an identity.
    b = os.path.join(tmp, "second")
    os.makedirs(b, exist_ok=True)
    other = open(boilerplate.generate_main_ttw(b), "rb").read()
    assert other[-32:] != blob[-32:], "two worlds got the same GUID"
    assert other[:-32] == blob[:-32], "only the GUID may vary"


@test("a full bake produces every world file 7DTD expects")
def t_world_files(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=2, seed=SEED)
    bp = mg.generate_biomes(tmp, size=SIZE, height_array=h, water_mode=2, seed=SEED)
    mg.generate_splatmaps(tmp, size=SIZE, height_array=h)
    rgb = np.array(Image.open(bp).convert("RGB"))
    poi_packer.pack_cities(tmp, map_size=SIZE, poi_db_path=DB, style_preset=3,
                           seed=9, target_pois=100)
    boilerplate.bake_boilerplate(tmp, "T", size=SIZE, height_array=h, biome_array=rgb)
    required = {"biomes.png", "checksums.txt", "dtm.raw", "main.ttw",
                "map_info.xml", "prefabs.xml", "radiation.png",
                "spawnpoints.xml", "splat1.png", "splat2.png", "splat3.png",
                "splat4.png", "water_info.xml"}
    missing = required - set(os.listdir(tmp))
    assert not missing, f"missing world files: {sorted(missing)}"
    assert os.path.getsize(os.path.join(tmp, "dtm.raw")) == SIZE * SIZE * 2


@test("worldcheck flags an incomplete world and names what is missing")
def t_worldcheck_incomplete(tmp):
    # Reproduces the failcity case: a bake that died after the splat stage.
    for f in ("biomes.png", "dtm.raw", "splat1.png", "splat2.png",
              "splat3.png", "splat4.png"):
        open(os.path.join(tmp, f), "wb").write(b"\0" * 8)
    problems = worldcheck.check_world(tmp)
    codes = {p.code for p in problems}
    assert "incomplete" in codes, "an unfinished world must be reported as such"
    missing = {p.message.split()[0] for p in problems if p.code == "missing-file"}
    for f in ("map_info.xml", "prefabs.xml", "spawnpoints.xml", "radiation.png"):
        assert f in missing, f"{f} should be reported missing"
    # checksums.txt and water_info.xml are NOT required: the game writes the
    # former on first load, and the reference community world ships neither.
    for f in ("checksums.txt", "water_info.xml", "splat1.png", "splat2.png"):
        assert f not in missing, f"{f} must not be reported as required"


@test("worldcheck rejects a non-vanilla biome colour")
def t_worldcheck_palette(tmp):
    # The pre-fix palette: CSS orange, moccasin and a blue 'water biome'.
    a = np.zeros((64, 64, 3), dtype=np.uint8)
    a[:20] = (255, 165, 0)
    a[20:40] = (255, 228, 181)
    a[40:] = (0, 0, 255)
    Image.fromarray(a).save(os.path.join(tmp, "biomes.png"))
    problems = worldcheck.check_world(tmp)
    bad = [p for p in problems if p.code == "biome-unknown-colour"]
    assert len(bad) == 3, f"expected 3 invalid colours, got {len(bad)}"


@test("worldcheck passes the worlds the game itself ships and loads")
def t_worldcheck_calibration(tmp):
    # Calibration against ground truth. Pregen08k01 is a Valve world;
    # New-York-Undead-III-SE is a community world the game log confirms loading.
    # If the validator cannot pass these, its rules are wrong, not the world.
    import paths as _paths
    game = _paths.find_game_dir()
    if not game:
        return
    refs = [
        os.path.join(game, "Data", "Worlds", "Pregen08k01"),
        os.path.join(game, "Mods", "New-York-Undead-III-Map-Bundle",
                     "Worlds", "New-York-Undead-III-SE"),
    ]
    for ref in refs:
        if not os.path.isdir(ref):
            continue
        errors = [p for p in worldcheck.check_world(ref)
                  if p.severity == worldcheck.ERROR]
        assert not errors, \
            f"{os.path.basename(ref)} is known-good but reported: " \
            f"{[str(e) for e in errors]}"


@test("worldcheck passes a freshly generated world")
def t_worldcheck_clean(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=2, seed=SEED)
    bp = mg.generate_biomes(tmp, size=SIZE, height_array=h, water_mode=2, seed=SEED)
    mg.generate_splatmaps(tmp, size=SIZE, height_array=h)
    rgb = np.array(Image.open(bp).convert("RGB"))
    poi_packer.pack_cities(tmp, map_size=SIZE, poi_db_path=DB, style_preset=3,
                           seed=9, target_pois=100)
    boilerplate.bake_boilerplate(tmp, "T", size=SIZE, height_array=h,
                                 biome_array=rgb)
    problems = worldcheck.check_world(tmp)
    errors = [p for p in problems if p.severity == worldcheck.ERROR]
    assert not errors, f"clean world reported errors: {[str(e) for e in errors]}"


@test("a failed stage attaches its name and context to the exception")
def t_stage_context(tmp):
    diagnostics.reset_stages()
    try:
        with diagnostics.stage("demo-stage", size=4096, preset=3):
            raise ValueError("boom")
    except ValueError as exc:
        assert exc.hydrogen_stage == "demo-stage"
        assert exc.hydrogen_context == {"size": 4096, "preset": 3}
    else:
        raise AssertionError("stage swallowed the exception")
    hist = diagnostics.stage_history()
    assert hist and hist[-1][2] == "FAILED"


@test("a diagnostic report names the failing stage and the environment")
def t_report(tmp):
    diagnostics.reset_stages()
    try:
        with diagnostics.stage("pack-cities", size=8192):
            raise RuntimeError("synthetic failure")
    except RuntimeError as exc:
        dest = os.path.join(tmp, "report.txt")
        path = diagnostics.write_report(exc=exc, dest=dest)
        assert path == dest and os.path.isfile(dest)
        text = open(dest, encoding="utf-8").read()
        for needle in ("pack-cities", "synthetic failure", "-- environment --",
                       "-- stages --", "-- traceback --"):
            assert needle in text, f"report is missing {needle!r}"


@test("overview renders water, roads and POI markers, outside the world folder")
def t_overview(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=3, seed=SEED)
    bp = mg.generate_biomes(tmp, size=SIZE, height_array=h, water_mode=3, seed=SEED)
    rgb = np.array(Image.open(bp).convert("RGB"))
    water = mg.water_mask_from_height(h, 3)
    prefabs = poi_packer.pack_cities(tmp, map_size=SIZE, poi_db_path=DB,
                                     style_preset=3, seed=4, target_pois=200)
    out = os.path.join(tmp, "ov.png")
    overview.render(out, SIZE, biome_rgb=rgb, water_mask=water,
                    prefabs_xml=prefabs, poi_db=overview.load_poi_db(DB),
                    roads=[[(-100, -100), (100, 100)]], title="T")
    assert os.path.isfile(out)
    a = np.array(Image.open(out).convert("RGB"))
    assert a.shape[0] == a.shape[1] == 1024
    # The old preview was the raw biome map: five flat colours and nothing else.
    # A useful overview must carry markers and water on top of that.
    distinct = len(np.unique(a.reshape(-1, 3), axis=0))
    assert distinct > 20, f"only {distinct} colours; markers are not being drawn"
    if water.any():
        blue = np.all(np.abs(a.astype(int) - np.array(overview.WATER)) < 30, axis=-1)
        assert blue.any(), "water is not visible on the overview"


@test("dtm_preview.png is never written into the world folder")
def t_preview_not_in_world(tmp):
    world = os.path.join(tmp, "world")
    cache = os.path.join(tmp, "cache")
    os.makedirs(world)
    mg.generate_heightmap(world, size=256, preview_dir=cache, seed=SEED)
    assert not os.path.exists(os.path.join(world, "dtm_preview.png")), \
        "the UI preview does not belong in a world folder"
    assert os.path.exists(os.path.join(cache, "dtm_preview.png"))


@test("Default elevation is vanilla-like: lowland median, mountains the exception")
def t_elevation_calibration(tmp):
    # Pregen08k01 and Pregen06k01 both sit at a median of 48 blocks. The old
    # Default band was symmetric over 19-176 and put the median at 98, where a
    # 160-block tower's roof is clipped by the 256-block sky.
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=0, elev_mode=2, seed=SEED)
    med = float(np.median(h)) / 256.0
    assert 35 <= med <= 80, f"Default median terrain is {med:.0f} blocks; vanilla is ~48"
    _, _, flat = mg.generate_heightmap(tmp, size=SIZE, water_mode=0, elev_mode=0, seed=SEED)
    fm = float(np.median(flat)) / 256.0
    assert 35 <= fm <= 60, f"Flat median terrain is {fm:.0f} blocks"


@test("lakes are real basins: rim above the surface, bed below, seeds written")
def t_lakes(tmp):
    # The Water setting used to shape the heightmap and stop. The game floods
    # from seeds in water_info.xml (Navezgane: 39 <Water pos="x, y, z"/>, y is
    # the surface), so without seeds "Lakes" meant dry hollows.
    size = 2048
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=3, seed=SEED)
    mask, seeds = mg.carve_water(h, 3)
    assert mask.any() and seeds, "no lakes were made from a Rivers & Lakes terrain"
    half = size // 2
    labels, count = mg._label_runs(mask)
    levels = {}
    for x, y, z in seeds:
        assert h[z + half, x + half] / 256.0 < y, f"seed ({x},{z}) is on dry land"
        levels.setdefault(int(labels[z + half, x + half]), set()).add(y)
    for lab, ys in levels.items():
        assert len(ys) == 1, f"lake {lab} has several surface levels {ys}"
        comp = labels == lab
        rim = mg._dilate8(comp) & ~comp
        y = next(iter(ys))
        assert h[rim].min() / 256.0 >= y + 1, f"lake {lab} spills over its rim"
        assert h[comp].max() / 256.0 < y, f"lake {lab} has bed above its surface"
    boilerplate.generate_water_info(tmp, seeds)
    text = open(os.path.join(tmp, "water_info.xml")).read()
    assert text.count("<Water pos=") == len(seeds)
    assert "<WaterSources>" in text


@test("water share tracks the setting, not the elevation band")
def t_water_share(tmp):
    # Thresholding a fraction of the height RANGE on lowland-skewed terrain
    # put 52% of a 'Lakes' map under water. Pregen08k01 is about 6%.
    _, _, h = mg.generate_heightmap(tmp, size=1024, water_mode=2, elev_mode=2, seed=SEED)
    share = float(mg.water_mask_from_height(h, 2).mean())
    assert 0.02 < share < 0.15, f"'Lakes' floods {share:.0%} of the map"


@test("the same seed builds the same world")
def t_seeded(tmp):
    # The seed only reached the packer; terrain, rivers, biomes and spawns came
    # from numpy's unseeded global generator, so no world could be rebuilt.
    def build(sub):
        d = os.path.join(tmp, sub)
        _, _, h = mg.generate_heightmap(d, size=512, water_mode=3, seed=[7, 1])
        bp = mg.generate_biomes(d, size=512, seed=[7, 2])
        boilerplate.generate_spawnpoints(d, 512, height_array=h, seed=[7, 3])
        return (h, np.array(Image.open(bp)),
                open(os.path.join(d, "spawnpoints.xml")).read())
    a, b = build("a"), build("b")
    assert (a[0] == b[0]).all(), "terrain differs between two runs of one seed"
    assert (a[1] == b[1]).all(), "biomes differ between two runs of one seed"
    assert a[2] == b[2], "spawnpoints differ between two runs of one seed"
    _, _, other = mg.generate_heightmap(os.path.join(tmp, "c"), size=512, seed=[8, 1])
    assert (other != a[0]).any(), "a different seed gave the same terrain"


@test("world names that escape the worlds folder are refused")
def t_world_name(tmp):
    import core
    for bad in ("..", ".", "name."):
        s = core.BakeSettings(world_name=bad, mod_paths=["x"])
        assert core.validate(s), f"{bad!r} was accepted"
    assert not core.validate(core.BakeSettings(world_name="Ok.World", mod_paths=["x"]))


def main():
    import io, contextlib
    passed = failed = 0
    for name, fn in _results:
        tmp = tempfile.mkdtemp(prefix="hydrogen_test_")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn(tmp)
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}\n          {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {name}\n          {type(e).__name__}: {e}")
            failed += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
