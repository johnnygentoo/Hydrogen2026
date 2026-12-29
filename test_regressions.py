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
import towns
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


def solid_to(h):
    """The top solid block at a terrain height (dtm units), as the game
    computes it. A splat4 level L is water up to and including block L + 1,
    so ground holds water in from solid_to >= L + 1 and is under water below
    that."""
    return np.floor(np.asarray(h) / 256.0 + 0.5)


def shore_steps(h, levels):
    """The step (blocks) between every water cell and the dry ground beside
    it, and between neighbouring water cells within three of the shore."""
    b, wet = h / 256.0, levels > 0
    near = mg._dilate8(mg._dilate8(mg._dilate8(~wet)))
    out, bed = [], []
    for p, q in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                 ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        step = np.abs(b[p] - b[q])
        out.append(step[wet[p] != wet[q]])
        bed.append(step[wet[p] & wet[q] & near[p] & near[q]])
    return np.concatenate(out), np.concatenate(bed)


def stranded(h, levels, far=60, step=1.0):
    """Share of shore ground from which nobody can walk `far` blocks inland
    without a step steeper than `step` (45 degrees). An island or spit with
    no ground that far from water is not counted: the sea is its only way
    off whatever its shores are like."""
    b, dry = h / 256.0, levels == 0
    ring = mg._dilate8(~dry) & dry
    near = ~dry
    for _ in range(far):
        near = mg._dilate8(near)
    if not (~near).any():
        return 0.0

    def reach(limit):
        n = b.shape[1]
        flat, ok = b.ravel(), dry.ravel()
        got = (~near).ravel().copy()
        # Only the walking front moves; every cell is stepped from once.
        front = np.flatnonzero((~near) & mg._dilate8(near))
        while front.size:
            z, x = np.divmod(front, n)
            new = []
            for keep, off in ((z > 0, -n), (z < b.shape[0] - 1, n), (x > 0, -1), (x < n - 1, 1)):
                p = front[keep]
                q = p + off
                q = q[ok[q] & ~got[q] & (np.abs(flat[q] - flat[p]) <= limit)]
                got[q] = True
                new.append(q)
            front = np.concatenate(new)
        return got.reshape(b.shape)
    main = ring & reach(1e9)
    assert main.any(), "no shore to walk away from"
    return float((main & ~reach(step)).sum()) / max(1, int(main.sum()))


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
    _, _, h = mg.generate_heightmap(tmp, size=2048, water_mode=0, elev_mode=0, seed=SEED)
    for preset in range(5):
        path = poi_packer.pack_cities(tmp, map_size=2048, poi_db_path=DB,
                                      style_preset=preset, seed=3, target_pois=400,
                                      height_array=h)
        grid = np.zeros((2048, 2048), dtype=bool)
        n = 0
        for m in re.finditer(
                r'name="([^"]+)" position="(-?\d+),\d+,(-?\d+)" rotation="(\d)"',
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
                                  water_mask=water, seed=5, target_pois=200,
                                  height_array=h)
    for m in re.finditer(r'name="([^"]+)" position="(-?\d+),\d+,(-?\d+)" rotation="(\d)"',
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
                           seed=9, target_pois=100, height_array=h)
    mg.write_dtm(os.path.join(tmp, "dtm.raw"), h)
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
                           seed=9, target_pois=100, height_array=h)
    mg.write_dtm(os.path.join(tmp, "dtm.raw"), h)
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


@test("prefabs stand on the ground: y is the levelled terrain plus one")
def t_prefab_heights(tmp):
    # Every decoration used to be written at y=0. The game puts the prefab at
    # the y it is given, so every building sat at bedrock under 40-90 blocks of
    # terrain and only the 130-160-block New York towers showed above ground:
    # "giant buildings sprouting from bedrock". The shipped worlds level the
    # ground under each lot and write y = level + 1 (Pregen08k01: 47.2 -> 48).
    import towns
    db = {p["name"]: p for p in json.load(open(DB))}
    size = 2048
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=0, elev_mode=3, seed=SEED)
    before = h.copy()
    plan = towns.TownPlan(tiers={"town": towns.Tier(4, 1.0, 0.7)}, wilderness=10)
    path = poi_packer.pack_cities(tmp, map_size=size, poi_db_path=DB, seed=11,
                                  height_array=h, plan=plan)
    half = size // 2
    n = 0
    for m in re.finditer(
            r'name="([^"]+)" position="(-?\d+),(-?\d+),(-?\d+)" rotation="(\d)"',
            open(path).read()):
        name, x, y, z, rot = m.group(1), *map(int, m.group(2, 3, 4, 5))
        p = db[name]
        fx, fz = (p["size_x"], p["size_z"]) if rot % 2 == 0 else (p["size_z"], p["size_x"])
        lot = h[z + half:z + half + fz, x + half:x + half + fx]
        assert y > 0, f"{name} is at bedrock"
        assert lot.min() == lot.max(), f"{name}: lot is not level ({lot.min()}-{lot.max()})"
        assert lot[0, 0] // 256 + 1 == y, \
            f"{name}: y={y} but the levelled ground is {lot[0, 0] / 256:.2f}"
        roof = y + p.get("y_offset", 0) + p["size_y"]
        assert roof <= 255, f"{name}: roof at {roof} pokes through the 255 sky"
        n += 1
    assert n > 20, f"only {n} prefabs placed"
    assert (h != before).any(), "the heightmap was never touched"
    # The skirt must blend, not cliff: settling may not leave a step taller
    # than the roughest step already in the raw terrain, plus one block.
    def worst(a):
        a = a.astype(np.int32)
        return max(np.abs(np.diff(a, axis=0)).max(), np.abs(np.diff(a, axis=1)).max())
    raw, after = worst(before), worst(h)
    assert after <= raw + 256, \
        f"settling left a {after / 256:.1f}-block cliff (raw terrain: {raw / 256:.1f})"


@test("worldcheck rejects a world whose prefabs are all at bedrock")
def t_worldcheck_bedrock(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=0, seed=SEED)
    bp = mg.generate_biomes(tmp, size=SIZE, height_array=h, seed=SEED)
    mg.generate_splatmaps(tmp, size=SIZE, height_array=h)
    rgb = np.array(Image.open(bp).convert("RGB"))
    # No heightmap given: the packer falls back to y=0, exactly the old output.
    poi_packer.pack_cities(tmp, map_size=SIZE, poi_db_path=DB, style_preset=3,
                           seed=9, target_pois=100)
    boilerplate.bake_boilerplate(tmp, "T", size=SIZE, height_array=h, biome_array=rgb)
    codes = {p.code for p in worldcheck.check_world(tmp)
             if p.severity == worldcheck.ERROR}
    assert "prefab-at-bedrock" in codes, f"bedrock prefabs passed validation: {codes}"


@test("splat3 paints the road network as asphalt, not slopes as rock")
def t_road_splat(tmp):
    # Pregen08k01's splat3 holds exactly two things: red+alpha highways and
    # green+alpha country roads. Slopes painted red render as asphalt on every
    # hillside, and the packer's roads were never drawn at all.
    _, _, h = mg.generate_heightmap(tmp, size=SIZE, water_mode=0, elev_mode=4, seed=SEED)
    roads = [[(-300, -300), (300, 300)], [(-400, 200), (400, 200)]]
    mg.generate_splatmaps(tmp, size=SIZE, height_array=h, roads=roads)
    # splat3 is north-up: world z maps to image row SIZE-1-(z+half).
    s3 = mg.north_up(np.array(Image.open(os.path.join(tmp, "splat3.png"))))
    half = SIZE // 2
    for x, z in ((0, 0), (0, 200), (250, 200), (-200, -200)):
        px = s3[z + half, x + half]
        assert px[0] == 255 and px[3] == 255, f"no asphalt at ({x},{z}): {px}"
    off = s3[half - 300, half + 300]
    assert off[0] == 0 and off[3] == 0, f"asphalt off-road: {off}"
    assert s3[:, :, 1].max() == 0 and s3[:, :, 2].max() == 0, "G/B must be untouched"
    cov = float((s3[:, :, 3] > 0).mean())
    assert 0 < cov < 0.05, f"road coverage {cov:.1%} is implausible"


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
    mask, seeds, _ = mg.carve_water(h, 3, seed=SEED)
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
        assert solid_to(h[rim]).min() >= y + 1, f"lake {lab} spills over its rim"
        assert solid_to(h[comp]).max() <= y, f"lake {lab} has bed above its surface"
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


@test("roads stay out of the water: streets end at it, highways cross on causeways")
def t_roads_dry(tmp):
    # Highways once treated water as impassable; when rivers split the map the
    # towns either side were joined by a straight line clipped to land, a
    # highway with a gap in it. They now cross on a causeway, and once packed
    # no road stands in water.
    import random
    size = 2048
    _, _, h0 = mg.generate_heightmap(tmp, size=size, water_mode=3, seed=SEED)
    mask0, _, levels0 = mg.carve_water(h0, 3, seed=SEED)
    if not mask0.any():
        return
    half = size // 2

    def wet_samples(roads, mask):
        wet = total = 0
        for line in roads:
            for (x0, z0), (x1, z1) in zip(line, line[1:]):
                n = max(2, int(np.hypot(x1 - x0, z1 - z0)))
                for sx, sz in zip(np.linspace(x0, x1, n), np.linspace(z0, z1, n)):
                    total += 1
                    wet += bool(mask[int(sz) + half, int(sx) + half])
        return wet, total

    for preset in range(5):
        mask, h, levels = mask0.copy(), h0.copy(), levels0.copy()
        sink = poi_packer.RoadNetwork()
        poi_packer.pack_cities(tmp, map_size=size, poi_db_path=DB, style_preset=preset,
                               seed=2, target_pois=300, water_mask=mask, height_array=h,
                               road_sink=sink, water_levels=levels)
        assert sink, f"preset {preset} has no roads"
        streets = poi_packer.RoadNetwork(sink[sink.trunk_count:])
        wet, total = wet_samples(streets, mask0)
        assert wet <= 0.01 * total, f"preset {preset}: {wet}/{total} street samples in water"
        wet, total = wet_samples(sink, mask)
        assert wet == 0, f"preset {preset}: {wet}/{total} road samples still in water"
        assert not (levels[~mask]).any(), f"preset {preset}: a causeway kept its water level"
        for hx, hz in sink.hubs:
            assert not mask0[hz + half, hx + half], f"preset {preset}: hub in a lake"
    mask = mask0
    # Every settlement is joined: a spanning tree needs n - 1 highways.
    routed = poi_packer.build_road_network(size, 0, random.Random(2),
                                           water_mask=mask, height_array=h0)
    assert routed.trunk_count >= len(routed.settlements) - 1, \
        f"{len(routed.settlements)} settlements but only {routed.trunk_count} highways"


@test("terrain under a road is graded, not painted over every bump")
def t_road_grading(tmp):
    size = 1024
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=0, elev_mode=4, seed=SEED)
    roads = poi_packer.RoadNetwork([[(-400, -300), (350, 380)]])
    roads.trunk_count = 1
    half = size // 2
    line = roads[0]
    (x0, z0), (x1, z1) = line
    n = int(np.hypot(x1 - x0, z1 - z0))
    def profile(arr):
        return np.array([arr[int(z0 + (z1 - z0) * i / n) + half,
                             int(x0 + (x1 - x0) * i / n) + half]
                         for i in range(n)], dtype=np.float32) / 256.0
    before = profile(h)
    poi_packer.settle_roads(h, roads)
    after = profile(h)
    rough_before = float(np.abs(np.diff(before, 2)).mean())
    rough_after = float(np.abs(np.diff(after, 2)).mean())
    assert rough_after < rough_before * 0.5, \
        f"road profile roughness {rough_before:.3f} -> {rough_after:.3f}"
    # Across the road the surface is level: same height 4 blocks either side.
    mid = n // 2
    cx, cz = int(x0 + (x1 - x0) * mid / n) + half, int(z0 + (z1 - z0) * mid / n) + half
    ux, uz = (x1 - x0) / n, (z1 - z0) / n
    a = h[int(cz + ux * 4), int(cx - uz * 4)] / 256.0
    b = h[int(cz - ux * 4), int(cx + uz * 4)] / 256.0
    assert abs(a - b) < 0.6, f"road is cambered {a:.2f} vs {b:.2f}"


@test("POIs are zoned by distance from the city core")
def t_districts(tmp):
    # Downtown tags at a city's core, homes at its edge. A random draw from
    # the whole pool put skyscrapers beside farms.
    import towns
    db = {p["name"]: p for p in json.load(open(DB))}
    _, _, h = mg.generate_heightmap(tmp, size=4096, water_mode=0, elev_mode=0, seed=SEED)
    plan = towns.TownPlan(tiers={"city": towns.Tier(3, 1.5, 0.8)}, wilderness=0)
    sink = poi_packer.RoadNetwork()
    path = poi_packer.pack_cities(tmp, map_size=4096, poi_db_path=DB, seed=3,
                                  height_array=h, plan=plan, road_sink=sink)
    core_tags, edge_tags = [], []
    for m in re.finditer(r'name="([^"]+)" position="(-?\d+),\d+,(-?\d+)"',
                         open(path).read()):
        p = db[m.group(1)]
        x, z = int(m.group(2)) + p["size_x"] / 2, int(m.group(3)) + p["size_z"] / 2
        d = min(np.hypot(x - s.centre[0], z - s.centre[1]) / s.radius
                for s in sink.settlements)
        if d < 0.3:
            core_tags.extend(p["tags"])
        elif d > 0.7:
            edge_tags.extend(p["tags"])
    assert core_tags and edge_tags
    core_share = core_tags.count("downtown") / len(core_tags)
    edge_share = edge_tags.count("downtown") / len(edge_tags)
    assert core_share > edge_share * 2, \
        f"downtown share at core {core_share:.2f} vs edge {edge_share:.2f}"
    # Mega-City is one city: its buildings are city buildings. With districts
    # sized for towns, 604 of 639 were zoned country.
    path = poi_packer.pack_cities(tmp, map_size=2048, poi_db_path=DB, style_preset=2,
                                  seed=3, height_array=h[:2048, :2048].copy(),
                                  wilderness_pois=0)
    names = re.findall(r'name="([^"]+)"', open(path).read())
    rural = sum(1 for n in names
                if set(db[n]["tags"]) & {"rural", "countryresidential", "wilderness"}
                and not set(db[n]["tags"]) & {"downtown", "commercial", "industrial",
                                              "residential"})
    assert names and rural / len(names) < 0.05, \
        f"{rural} of Mega-City's {len(names)} buildings are country buildings"


@test("the density control spans desolate to packed, smoothly")
def t_density(tmp):
    # The old packer could not get past ~580 buildings on a 4096 map whatever
    # it was asked for: 65-77% of its attempts overlapped a road or a lot.
    import towns
    _, _, h0 = mg.generate_heightmap(tmp, size=2048, water_mode=0, elev_mode=0, seed=SEED)
    counts = []
    for d in (0.0, 0.25, 0.5, 0.75, 1.0):
        plan = towns.TownPlan(tiers={"city": towns.Tier(2, 1.0, d)}, wilderness=0)
        path = poi_packer.pack_cities(tmp, map_size=2048, poi_db_path=DB, seed=1,
                                      height_array=h0.copy(), plan=plan)
        counts.append(open(path).read().count("<decoration"))
    assert counts == sorted(counts), f"density is not monotonic: {counts}"
    assert counts[-1] >= 4 * counts[0], f"density 0..1 only spans {counts}"
    steps = np.diff(counts) / max(1, counts[-1] - counts[0])
    assert steps.max() < 0.6, f"density jumps at one step: {counts}"


@test("Mega-City out-builds the game's own densest generation")
def t_beats_vanilla(tmp):
    # Pregen08k01: 2422 real POIs on 8192^2 = 36 per million blocks.
    size = 2048
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=0, elev_mode=2, seed=SEED)
    path = poi_packer.pack_cities(tmp, map_size=size, poi_db_path=DB, style_preset=2,
                                  seed=1, height_array=h)
    per_mblock = open(path).read().count("<decoration") / (size * size / 1e6)
    assert per_mblock > 3 * 36, f"Mega-City is only {per_mblock:.0f} POIs per million blocks"


@test("packing never breaks a lake: rims stay above the surface, beds below")
def t_lakes_survive_packing(tmp):
    # Lakes were carved, then the road and lot grading reshaped the ground
    # around them with no regard for either: rims lowered below the surface let
    # the flood escape, and up to 5144 bed cells were raised out of the water.
    size = 2048
    for preset in (0, 2, 3):
        _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=3, seed=SEED + preset)
        mask, seeds, levels = mg.carve_water(h, 3, seed=SEED + preset)
        assert seeds, "no lakes to test with"
        poi_packer.pack_cities(tmp, map_size=size, poi_db_path=DB, style_preset=preset,
                               seed=preset, target_pois=800, water_mask=mask,
                               height_array=h, water_levels=levels)
        half = size // 2
        labels, _ = mg._label_runs(mask)
        for x, y, z in seeds:
            if not mask[z + half, x + half]:
                continue   # under a causeway
            comp = labels == labels[z + half, x + half]
            rim = mg._dilate8(comp) & ~comp
            assert solid_to(h[rim]).min() >= y + 1, \
                f"preset {preset}: a lake at y={y} spills over its rim"
            assert solid_to(h[comp]).max() <= y, \
                f"preset {preset}: a lake at y={y} has bed above its surface"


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


@test("roads never climb faster than MAX_ROAD_GRADE")
def t_road_grade(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=1024, water_mode=0, elev_mode=4, seed=SEED)
    roads = poi_packer.RoadNetwork([[(-400, -300), (350, 380)]])
    roads.trunk_count = 1
    poi_packer.settle_roads(h, roads)
    (x0, z0), (x1, z1) = roads[0]
    n = int(np.hypot(x1 - x0, z1 - z0))
    prof = np.array([h[int(z0 + (z1 - z0) * i / n) + 512, int(x0 + (x1 - x0) * i / n) + 512]
                     for i in range(0, n, 8)], dtype=np.float32) / 256.0
    step = 8 * np.hypot(x1 - x0, z1 - z0) / n
    grade = float(np.abs(np.diff(prof)).max()) / step
    assert grade <= poi_packer.MAX_ROAD_GRADE + 0.1, f"road climbs {grade:.2f} blocks per block"


@test("splat3 paints highways at the width they were graded")
def t_highway_width(tmp):
    roads = poi_packer.RoadNetwork([[(-300, 0), (300, 0)], [(0, -300), (0, -100)]])
    roads.trunk_count = 1
    mg.generate_splatmaps(tmp, size=1024, roads=roads)
    a = np.array(Image.open(os.path.join(tmp, "splat3.png")))[:, :, 3]
    trunk = int((a[:, 512 + 200] > 0).sum())
    street = int((a[512 - 200, :] > 0).sum())
    assert trunk >= 2 * poi_packer.TRUNK_HALF_WIDTH - 1, f"highway painted {trunk} wide"
    assert street < trunk, f"street ({street}) painted as wide as a highway ({trunk})"


@test("single-city presets never centre on a lake")
def t_centre_dry(tmp):
    import random
    size = 1024
    mask = np.zeros((size, size), dtype=bool)
    mask[size // 2 - 80:size // 2 + 80, size // 2 - 80:size // 2 + 80] = True
    for preset in (poi_packer.PRESET_MEGACITY, poi_packer.PRESET_CHICAGO):
        roads = poi_packer.build_road_network(size, preset, random.Random(1), water_mask=mask)
        (hx, hz), = roads.hubs
        assert not mask[hz + size // 2, hx + size // 2], f"preset {preset}: centre in the lake"


@test("world names that escape the worlds folder are refused")
def t_world_name(tmp):
    import core
    for bad in ("..", ".", "name."):
        s = core.BakeSettings(world_name=bad, mod_paths=["x"])
        assert core.validate(s), f"{bad!r} was accepted"
    assert not core.validate(core.BakeSettings(world_name="Ok.World", mod_paths=["x"]))


@test("core.bake runs end to end, reproducibly, and leaves a valid world")
def t_core_bake(tmp):
    # Nothing else drives the whole pipeline: a name deleted from core.py
    # (resolve_seed, once) passed every other test and crashed every bake.
    import core
    prefabs = os.path.join(tmp, "Prefabs", "POIs")
    os.makedirs(prefabs)
    rng = np.random.default_rng(0)
    tags = ["downtown", "commercial", "industrial", "residential", "countrytown",
            "countryresidential", "rural", "wilderness"]
    for i in range(60):
        sx, sz = (int(v) for v in rng.integers(12, 40, 2))
        with open(os.path.join(prefabs, f"poi_{i:02d}.xml"), "w") as f:
            f.write(f'<prefab><property name="PrefabSize" value="{sx}, 12, {sz}"/>'
                    f'<property name="YOffset" value="-1"/>'
                    f'<property name="Tags" value="{tags[i % len(tags)]}"/></prefab>')
    with open(os.path.join(prefabs, "trader_test.xml"), "w") as f:
        f.write('<prefab><property name="PrefabSize" value="40, 20, 40"/>'
                '<property name="Tags" value="trader"/></prefab>')
    digests = []
    for run in ("a", "b"):
        st = core.BakeSettings(world_name=f"hydrogen_selftest_{run}", size=4096, water=2,
                               mod_paths=[os.path.join(tmp, "Prefabs")], seed=7,
                               output_dir=os.path.join(tmp, run))
        r = core.bake(st, poi_db_path=os.path.join(tmp, "db.json"))
        if r.overview_png and os.path.exists(r.overview_png):
            os.remove(r.overview_png)
        assert r.poi_count > 100, f"only {r.poi_count} POIs"
        assert r.seed == 7
        assert not os.path.exists(os.path.join(r.world_dir, core.INCOMPLETE_MARKER))
        digests.append(open(os.path.join(r.world_dir, "prefabs.xml")).read())
    assert digests[0] == digests[1], "one seed baked two different worlds"


@test("splat4 carries the water: blue is each body's surface level, nothing else")
def t_splat4_water(tmp):
    # Every RWG world the game ships (and every third-party map that loads
    # without a water_info.xml) marks its water as splat4 blue = surface
    # height, 30 for RWG. splat4 was written empty, so the only water a
    # Hydrogen world had was flood seeds.
    size = 1024
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=3, seed=SEED)
    mask, seeds, levels = mg.carve_water(h, 3, seed=SEED)
    assert mask.any(), "no water to test with"
    mg.generate_splatmaps(tmp, size=size, height_array=h, water_levels=levels)
    s4 = np.array(Image.open(os.path.join(tmp, "splat4.png")))
    assert s4.shape == (size, size, 4)
    assert not s4[:, :, [0, 1, 3]].any(), "splat4 R, G and A must stay 0"
    blue = mg.north_up(s4[:, :, 2])   # the file is north-up
    assert ((blue > 0) == mask).all(), "splat4 water differs from the water mask"
    assert (solid_to(h[mask]) <= blue[mask]).all(), "splat4 marks water on dry ground"
    half = size // 2
    for x, y, z in seeds:
        assert blue[z + half, x + half] == y, "a flood seed disagrees with splat4's level"


@test("water is vanilla-deep and no river drags its lakes into a pit")
def t_water_depth(tmp):
    # Lakes were 1.25 blocks deep at the shore and 10 at most; vanilla's
    # median is 22. And each river took its level from ground an earlier
    # river had already cut, and from the floors of the lakes it crossed, so
    # an 8192 map's water stood at y=10, forty blocks below the land.
    size = 2048
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=3, seed=SEED)
    basins = mg.water_mask_from_height(h, 3)
    floor = float(h[~basins].min()) / 256.0
    mask, _, levels = mg.carve_water(h, 3, seed=SEED)
    wet = levels > 0
    assert wet.any()
    lowest = int(levels[wet].min())
    assert lowest >= floor - mg.RIVER_FREEBOARD - 1, \
        f"water stands at y={lowest}, below the lowest dry ground ({floor:.0f})"
    depth = levels[wet] - h[wet] / 256.0
    assert np.median(depth) >= 15, f"median water depth is {np.median(depth):.1f} blocks"
    assert depth.min() >= mg.LAKE_MIN_DEPTH - 0.01, "a water cell is shallower than the shore"


@test("rivers wind through the valleys and join, instead of ruling lines")
def t_rivers(tmp):
    size = 2048
    _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=0, seed=SEED)
    before = h.copy()
    rivers = mg.carve_rivers(h, np.random.default_rng(SEED))
    assert rivers.any(), "no rivers"
    # Valleys: river water runs over ground lower than the map's typical.
    assert np.median(before[rivers]) < np.median(before), \
        "rivers do not keep to low ground"
    # One connected system or a few, never a hairline per river.
    labels, count = mg._label_runs(rivers)
    assert count <= mg.river_count(size) + 2, f"rivers broke into {count} pieces"


@test("towns have vanilla's rural outskirts, built with rural lots")
def t_outskirts(tmp):
    # Every vanilla township has an outskirt district of rural tiles: 221 of
    # Pregen08k01's 468 town tiles, holding ~3 farms and homesteads apiece.
    # Hydrogen towns were the dense core alone.
    import towns
    db = {p["name"]: p for p in json.load(open(DB))}
    _, _, h = mg.generate_heightmap(tmp, size=4096, water_mode=0, elev_mode=0, seed=SEED)
    sink = poi_packer.RoadNetwork()
    path = poi_packer.pack_cities(tmp, map_size=4096, poi_db_path=DB, seed=3,
                                  height_array=h, road_sink=sink, wilderness_pois=0)
    rural_ground = core_ground = 0
    rural = []
    placed = [(m.group(1), int(m.group(2)), int(m.group(3))) for m in re.finditer(
        r'name="([^"]+)" position="(-?\d+),\d+,(-?\d+)"', open(path).read())]
    for s in sink.settlements:
        for b in s.blocks:
            area = (b.x1 - b.x0) * (b.z1 - b.z0)
            if b.outskirt:
                rural_ground += area
                rural += [n for n, x, z in placed if b.x0 <= x < b.x1 and b.z0 <= z < b.z1
                          and "trader" not in n]
            else:
                core_ground += area
    share = rural_ground / max(1, rural_ground + core_ground)
    assert 0.3 < share < 0.7, f"outskirts are {share:.0%} of town ground"
    assert rural, "nothing was built on the outskirts"
    tagged = sum("rural" in db[n]["tags"] for n in rural) / len(rural)
    assert tagged > 0.9, f"only {tagged:.0%} of outskirt buildings are rural"
    mean = np.mean([db[n]["size_x"] * db[n]["size_z"] for n in rural])
    assert mean > 2000, f"outskirt lots average {mean:.0f}; vanilla's farms average 3865"
    # Mega-City is one city edge to edge: no fields in it.
    roads = poi_packer.build_road_network(2048, poi_packer.PRESET_MEGACITY,
                                          __import__("random").Random(1))
    assert not any(b.outskirt for s in roads.settlements for b in s.blocks)


@test("every town gets a trader, at the gateway where its highway comes in")
def t_traders(tmp):
    # Vanilla: every township but oldwest has a trader (Pregen08k01 and 08k02
    # carry 20), and 16-18 of them stand on gateway tiles. Villages got none
    # and the rest stood in the centre: 9 traders on an 8192 map.
    _, _, h = mg.generate_heightmap(tmp, size=4096, water_mode=0, elev_mode=0, seed=SEED)
    sink = poi_packer.RoadNetwork()
    path = poi_packer.pack_cities(tmp, map_size=4096, poi_db_path=DB, seed=4,
                                  height_array=h, road_sink=sink, wilderness_pois=0)
    traders = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(
        r'name="[^"]*[Tt]rader[^"]*" position="(-?\d+),\d+,(-?\d+)"', open(path).read())]
    want = [s for s in sink.settlements if s.kind.trader]
    assert len(traders) >= len(want), f"{len(traders)} traders for {len(want)} towns"
    for s in want:
        if not s.gateways:
            continue
        gx, gz = s.gateways[0]
        tx, tz = min(traders, key=lambda t: np.hypot(t[0] - gx, t[1] - gz))
        to_gate = np.hypot(tx - gx, tz - gz)
        to_centre = np.hypot(tx - s.centre[0], tz - s.centre[1])
        # Within one vanilla tile of the gateway, or at least nearer it than
        # the centre (a village's centre is barely a tile from its edge).
        assert to_gate <= 150 or to_gate < to_centre, \
            f"a {s.kind.name}'s trader is {to_gate:.0f} from its gateway, {to_centre:.0f} from its centre"


@test("every landform bakes inside its elevation band and keeps its character")
def t_landforms(tmp):
    import map_generator as m
    stats = {}
    for lf in m.LANDFORMS:
        _, _, h = m.generate_heightmap(tmp, size=512, elev_mode=2, detail_size=8192,
                                       seed=[SEED], landform=lf)
        lo, hi = m.ELEVATION_BANDS[2][:2]
        assert h.dtype == np.uint16 and lo <= h.min() and h.max() <= hi, lf
        b = h / 256.0
        gz, gx = np.gradient(b)
        stats[lf] = float((np.abs(gx) + np.abs(gz) < 0.6).mean())
        _, _, h2 = m.generate_heightmap(tmp, size=512, elev_mode=2, detail_size=8192,
                                        seed=[SEED], landform=lf)
        assert (h == h2).all(), f"{lf} is not reproducible from its seed"
    # Mesas are mostly flat tops; canyon country is mostly plateau.
    assert stats["mesas"] > stats["rolling"] + 0.15, stats
    assert stats["canyons"] > stats["rolling"], stats
    # Rolling is the terrain every seed always made.
    _, _, plain = m.generate_heightmap(tmp, size=512, elev_mode=2, detail_size=8192,
                                       seed=[SEED])
    _, _, roll = m.generate_heightmap(tmp, size=512, elev_mode=2, detail_size=8192,
                                      seed=[SEED], landform="rolling")
    assert (plain == roll).all()


@test("town shapes: long towns run along their highway, old towns tighten at the centre")
def t_town_shapes(tmp):
    import random as _r
    kind, tier = towns.KINDS["city"], towns.Tier(1, 1.0, 0.5)
    areas = {}
    for shape in towns.TOWN_SHAPES:
        s = towns.lay_out_settlement(_r.Random(3), kind, tier, (0, 0), 8192, shape=shape,
                                     streets="organic", toward=0.0)
        assert s.blocks, shape
        core_blocks = [b for b in s.blocks if not b.outskirt]
        areas[shape] = sum((b.x1 - b.x0) * (b.z1 - b.z0) for b in core_blocks)
        if shape == "long":
            xs = [x for b in core_blocks for x in (b.x0, b.x1)]
            zs = [z for b in core_blocks for z in (b.z0, b.z1)]
            assert (max(xs) - min(xs)) > 1.8 * (max(zs) - min(zs)), "long town is not long"
    # Shapes change the outline, not how much town there is.
    lo, hi = min(areas.values()), max(areas.values())
    assert hi < 1.8 * lo, areas
    s = towns.lay_out_settlement(_r.Random(3), kind, tier, (0, 0), 8192, shape="round",
                                 streets="oldtown")
    # z depth: superblocks only ever join blocks along x.
    widths = sorted((np.hypot((b.x0 + b.x1) / 2, (b.z0 + b.z1) / 2), b.z1 - b.z0)
                    for b in s.blocks if not b.outskirt)
    k = max(1, len(widths) // 4)
    inner = np.mean([w for _, w in widths[:k]])
    outer = np.mean([w for _, w in widths[-k:]])
    assert inner < 0.8 * outer, f"old town blocks {inner:.0f} at the centre, {outer:.0f} outside"


def _pack_traders(tmp, h, plan, **kw):
    sink = poi_packer.RoadNetwork()
    at = []
    path = poi_packer.pack_cities(tmp, map_size=4096, poi_db_path=DB, seed=4,
                                  height_array=h, road_sink=sink, wilderness_pois=0,
                                  plan=plan, trader_sink=at, **kw)
    names = re.findall(r'name="([^"]*[Tt]rader[^"]*)"', open(path).read())
    return names, at, sink


@test("trader controls: none, which ones, spacing, centre, roadside")
def t_trader_controls(tmp):
    _, _, h0 = mg.generate_heightmap(tmp, size=4096, water_mode=0, elev_mode=0, seed=SEED)

    def plan(**tp):
        p = towns.plan_for_preset(0, 4096)
        p.traders = towns.TraderPlan(**tp)
        return p
    names, at, _ = _pack_traders(tmp, h0.copy(), plan(count="none"))
    assert not names, f"{len(names)} traders with traders set to none"
    names, at, _ = _pack_traders(tmp, h0.copy(), plan(names=("trader_jen",)))
    assert names and set(names) == {"trader_jen"}, set(names)
    names, at, _ = _pack_traders(tmp, h0.copy(), plan(count="more", spacing=700))
    d = [np.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(at) for b in at[i + 1:]]
    assert len(at) >= 2 and min(d) >= 700, f"traders {min(d):.0f} apart under a 700 rule"
    names, at, sink = _pack_traders(tmp, h0.copy(), plan(placement="centre"))
    for s in sink.settlements:
        if s.kind.trader and len(s.blocks) > 6:
            near = min(np.hypot(t[0] - s.centre[0], t[1] - s.centre[1]) for t in at)
            assert near < max(250, s.radius * 0.6), f"{s.kind.name} trader {near:.0f} from centre"
    # A 4096 map's highways are short and every village has a trader, so
    # there is only room by the roadside once villages go without.
    base, _, _ = _pack_traders(tmp, h0.copy(), plan(count="fewer"))
    more, at, sink = _pack_traders(tmp, h0.copy(), plan(count="fewer", roadside=1.0))
    assert len(more) > len(base), "roadside traders added nothing"


@test("one-off buildings keep to the game's limit, in towns and wilderness")
def t_max_counts(tmp):
    import core
    os.makedirs(os.path.join(tmp, "Data", "Config"))
    os.makedirs(os.path.join(tmp, "Data", "Prefabs"))
    with open(os.path.join(tmp, "Data", "Config", "rwgmixer.xml"), "w") as f:
        f.write('<rwgmixer><prefab_spawn_adjust partial_name="Wedding" max_count="1"/>'
                '<prefab_spawn_adjust partial_name="gas" min_count="5"/></rwgmixer>')
    rules = core.game_max_counts([os.path.join(tmp, "Data", "Prefabs")])
    assert rules == {"wedding": 1}, rules
    db = os.path.join(tmp, "db.json")
    with open(db, "w") as f:
        json.dump([{"name": n, "path": "", "size_x": 30, "size_y": 10, "size_z": 30,
                    "y_offset": 0, "tags": ["rural", "wilderness", "residential"]}
                   for n in ("wedding_01", "house_01")], f)
    for wild in (0, 200):
        out = poi_packer.pack_cities(tmp, map_size=4096, poi_db_path=db, seed=4,
                                     wilderness_pois=wild, max_counts=rules)
        text = open(out).read()
        assert text.count('"wedding_01"') == 1, (wild, text.count('"wedding_01"'))
        assert text.count('"house_01"') > 50


@test("buildings the game ties to a biome stay in it, and the switch frees them")
def t_poi_biomes(tmp):
    import core
    os.makedirs(os.path.join(tmp, "Data", "Config"))
    with open(os.path.join(tmp, "Data", "Config", "rwgmixer.xml"), "w") as f:
        f.write('<rwgmixer><prefab_spawn_adjust partial_name="Rubble_" biomeTags="burntforest"/>'
                '<prefab_spawn_adjust partial_name="mill" biomeTags="forest,snow, wasteland"/>'
                '<prefab_spawn_adjust partial_name="gas" min_count="5"/></rwgmixer>')
    ties = core.game_biome_ties([os.path.join(tmp, "Data", "Prefabs")])
    assert ties == {"rubble_": {"burnt_forest"}, "mill": {"forest", "snow", "wasteland"}}, ties
    db = os.path.join(tmp, "db.json")
    with open(db, "w") as f:
        json.dump([{"name": n, "path": "", "size_x": 30, "size_y": 10, "size_z": 30,
                    "y_offset": 0, "tags": ["rural", "wilderness", "residential"]}
                   for n in ("rubble_01", "mill_01", "house_01")], f)
    bands = np.zeros((512, 512, 3), dtype=np.uint8)
    for i, b in enumerate(towns.BIOME_TIERS):
        bands[:, i * 512 // 5:(i + 1) * 512 // 5] = mg.BIOME_COLORS[b]

    def where(rules):
        out = poi_packer.pack_cities(tmp, map_size=4096, poi_db_path=db, seed=4,
                                     wilderness_pois=300, biome_array=bands, biome_ties=rules)
        got = {}
        for n, x in re.findall(r'name="(\w+)_01" position="(-?\d+),', open(out).read()):
            px = bands[0, (int(x) + 15 + 2048) // 8]
            got.setdefault(n, set()).add(next(
                b for b in towns.BIOME_TIERS if (px == mg.BIOME_COLORS[b]).all()))
        return got
    got = where(ties)
    assert got == {"rubble": {"burnt_forest"}, "mill": {"forest", "snow", "wasteland"},
                   "house": set(towns.BIOME_TIERS)}, got
    assert where(None)["rubble"] == set(towns.BIOME_TIERS)


@test("the building list does not depend on the order the disk lists files in")
def t_scan_order(tmp):
    import poi_parser
    for n in ("b_house", "A_barn", "c_shed"):
        with open(os.path.join(tmp, n + ".xml"), "w") as f:
            f.write('<prefab><property name="PrefabSize" value="20, 9, 20"/></prefab>')
    real, seen = os.walk, []
    try:
        for flip in (False, True):
            os.walk = lambda d: ((r, ds, sorted(fs, reverse=flip)) for r, ds, fs in real(d))
            seen.append([p["name"] for p in poi_parser.build_poi_database(
                [tmp], os.path.join(tmp, "db.json"))])
    finally:
        os.walk = real
    assert seen[0] == seen[1] == ["A_barn", "b_house", "c_shed"], seen


@test("seed box: empty is random, numbers stay, words always give the same number")
def t_seed_and_message(tmp):
    import core
    assert core.parse_seed("") is None and core.parse_seed("  ") is None
    assert core.parse_seed(" 1774301975 ") == 1774301975 and core.parse_seed("0") == 0
    assert core.parse_seed("Diovania") == core.parse_seed("Diovania") >= 0
    assert core.parse_seed("Diovania") != core.parse_seed("diovania")
    assert core.parse_seed("-5") >= 0 and core.parse_seed("9" * 40) >= 0
    r = core.BakeResult("w", "", "", "", "", 5, 5, 1.0, warnings=[f"warn {i}" for i in range(7)],
                        seed=42)
    msg = core.done_message(r)
    assert "Seed: 42" in msg and "warn 4" in msg and "warn 5" not in msg and "2 more" in msg, msg


@test("each trader stands in its own biome, and every chosen one is on the map")
def t_trader_biomes(tmp):
    # The quest chain runs Rekt, Jen, Bob, Hugh, Joel, a biome each. Traders
    # used to be drawn with no regard to biome: TheFlats had 8 Hughs in forest.
    tb = towns.trader_biomes
    every = {n for n, _ in towns.TRADER_HOMES}
    assert tb(every, towns.BIOME_TIERS) == {b: {n} for n, b in towns.TRADER_HOMES}
    # Unticked: the nearest ticked ones fill in. No such biome: nearest tier.
    assert tb(every - {"trader_bob"}, towns.BIOME_TIERS)["desert"] == {"trader_jen", "trader_hugh"}
    assert tb(every, {"forest", "burnt_forest", "desert", "wasteland"})["desert"] == \
        {"trader_bob", "trader_hugh"}

    _, _, h0 = mg.generate_heightmap(tmp, size=4096, water_mode=0, elev_mode=0, seed=SEED)
    bands = np.zeros((512, 512, 3), dtype=np.uint8)
    for i, b in enumerate(towns.BIOME_TIERS):
        bands[:, i * 512 // 5:(i + 1) * 512 // 5] = mg.BIOME_COLORS[b]

    def where(biomes, **tp):
        p = towns.plan_for_preset(0, 4096)
        p.traders = towns.TraderPlan(**tp)
        warn = []
        out = poi_packer.pack_cities(tmp, map_size=4096, poi_db_path=DB, seed=4, plan=p,
                                     height_array=h0.copy(), wilderness_pois=0,
                                     biome_array=biomes, warnings=warn)
        got = []
        for n, x, z in re.findall(r'name="(trader_[a-z]+)" position="(-?\d+),\d+,(-?\d+)"',
                                  open(out).read()):
            px = biomes[(int(z) + 30 + 2048) // 8, (int(x) + 30 + 2048) // 8]
            got.append((n, next(b for b in towns.BIOME_TIERS
                                if (px == mg.BIOME_COLORS[b]).all())))
        return got, warn
    homes = dict(towns.TRADER_HOMES)
    for count in ("fewer", "vanilla", "more"):
        got, warn = where(bands, count=count, roadside=0.2)
        assert {n for n, _ in got} == every and not warn, (count, got, warn)
        assert all(homes[n] == b for n, b in got), (count, got)
    got, warn = where(bands, names=tuple(every - {"trader_bob"}))
    assert {n for n, _ in got} == every - {"trader_bob"}, got
    assert all(homes[n] == b or b == "desert" for n, b in got), got
    assert any("Bob" in w for w in warn), warn
    # Snow missing: Hugh is still on the map, in the desert.
    no_snow = bands.copy()
    no_snow[(bands == mg.BIOME_COLORS["snow"]).all(axis=2)] = mg.BIOME_COLORS["wasteland"]
    got, warn = where(no_snow)
    assert {n for n, _ in got} == every and not warn, (got, warn)
    assert {b for n, b in got if n == "trader_hugh"} == {"desert"}, got
    # The switch turns all of it off, but the traders still share evenly.
    got, _ = where(bands, by_biome=False, count="more")
    assert any(homes[n] != b for n, b in got), got
    n = [sum(1 for g, _ in got if g == t) for t in every]
    assert max(n) - min(n) <= 1, got


@test("players start within reach of a trader; one is added if no town is near")
def t_starter_trader(tmp):
    _, _, h = mg.generate_heightmap(tmp, size=4096, water_mode=0, elev_mode=0, seed=SEED)
    p = towns.plan_for_preset(0, 4096)
    # A start zone in the far north-west corner, where no town is planned.
    zone = np.zeros((128, 128), dtype=bool)
    zone[96:124, 4:32] = True
    p.traders = towns.TraderPlan(near_spawn=True)
    names, at, sink = _pack_traders(tmp, h, p, start_zone=zone, spawn_wanted=15)
    cell = 4096 / 128
    zx, zz = (18 * cell - 2048), (110 * cell - 2048)
    near = min(np.hypot(t[0] - zx, t[1] - zz) for t in at)
    assert near <= poi_packer.SPAWN_TRADER_REACH + 300, f"nearest trader {near:.0f} from the start"
    # And the spawnpoints use it.
    biome = np.zeros((128, 128, 3), dtype=np.uint8)
    biome[:, :] = mg.BIOME_COLORS["wasteland"]
    biome[zone] = mg.BIOME_COLORS["forest"]
    boilerplate.generate_spawnpoints(tmp, 4096, count=10, height_array=h, biome_array=biome,
                                     seed=2, near=at, reach=poi_packer.SPAWN_TRADER_REACH)
    pts = [(int(x), int(z)) for x, z in re.findall(
        r'position="(-?\d+),[\d.]+,(-?\d+)"', open(os.path.join(tmp, "spawnpoints.xml")).read())]
    far = [q for q in pts if min(np.hypot(q[0] - t[0], q[1] - t[1]) for t in at)
           > poi_packer.SPAWN_TRADER_REACH]
    assert pts and not far, f"{len(far)} of {len(pts)} spawnpoints out of a trader's reach"


@test("Standard lands on vanilla's density")
def t_standard_density(tmp):
    import core
    st = core.BakeSettings(size=8192, preset=0, mod_paths=["x"], seed=5)
    per = core.estimate_poi_capacity(st) / (8192 * 8192 / 1e6)
    assert 28 < per < 45, f"Standard estimates {per:.1f} POIs per million blocks; vanilla 36"


@test("settlement counts grow with map area, so big maps keep their density")
def t_area_counts(tmp):
    # Vanilla's counts stop growing at its large class, so a 16384 map had
    # 26 settlements to 8192's 20 on four times the ground: 16 POIs per
    # million blocks against 36.
    import core, towns
    def total(size):
        return sum(t.count for t in towns.plan_for_preset(0, size).tiers.values())
    assert total(16384) >= 3.5 * total(8192), \
        f"16384 has {total(16384)} settlements to 8192's {total(8192)}"
    # Small maps keep vanilla's own (denser) counts rather than shrinking.
    v = towns.vanilla_counts(4096)
    assert total(4096) == sum(v.values()), "a 4096 map lost settlements"
    per = {s: core.estimate_poi_capacity(core.BakeSettings(
        size=s, preset=0, mod_paths=["x"], seed=5)) / (s * s / 1e6) for s in (8192, 16384)}
    assert per[16384] > 0.8 * per[8192], f"density falls off with size: {per}"


@test("world PNGs are north-up: a road in the north is in the image's top half")
def t_north_up(tmp):
    # dtm.raw's row 0 is the south edge; biomes/splat3/splat4 are stored with
    # row 0 at the north edge (vanilla's splat4 water lies 100% over low
    # ground read that way, 60-76% the other). Written south-up, every road
    # and lake landed mirrored north-south from the ground made for it.
    size = 512
    roads = [[(-200, 180), (200, 180)]]          # z = +180: well north
    levels = np.zeros((size, size), dtype=np.uint8)
    levels[size // 2 + 150:size // 2 + 170, 100:140] = 30   # water north too
    mg.generate_splatmaps(tmp, size=size, roads=roads, water_levels=levels)
    s3 = np.array(Image.open(os.path.join(tmp, "splat3.png")))[:, :, 3]
    s4 = np.array(Image.open(os.path.join(tmp, "splat4.png")))[:, :, 2]
    top, bottom = slice(0, size // 2), slice(size // 2, size)
    assert s3[top].any() and not s3[bottom].any(), "a north road was drawn in the south"
    assert s4[top].any() and not s4[bottom].any(), "north water was drawn in the south"


@test("players start in forest, as in every shipped world")
def t_spawn_forest(tmp):
    # All 209 spawnpoints in five shipped worlds are in forest. Ours were
    # drawn anywhere, and a Flat world put a new player in the death zones.
    size = 2048
    h = np.full((size, size), 40 * 256, dtype=np.uint16)
    biome = np.zeros((256, 256, 3), dtype=np.uint8)
    biome[:, :] = mg.BIOME_COLORS["wasteland"]
    biome[:, :64] = mg.BIOME_COLORS["forest"]      # the west quarter, [z, x]
    biome[:64, 64:] = mg.BIOME_COLORS["snow"]
    boilerplate.generate_spawnpoints(tmp, size, height_array=h, biome_array=biome, seed=1)
    pts = [(int(x), int(z)) for x, z in re.findall(
        r'position="(-?\d+),[\d.]+,(-?\d+)"', open(os.path.join(tmp, "spawnpoints.xml")).read())]
    assert len(pts) >= 15, f"only {len(pts)} spawnpoints"
    assert all(x < -size // 4 for x, _ in pts), "a spawnpoint is outside the forest"
    # No forest at all: the next-safest biome, never the wasteland.
    biome[:, :64] = mg.BIOME_COLORS["burnt_forest"]
    boilerplate.generate_spawnpoints(tmp, size, height_array=h, biome_array=biome, seed=1)
    pts = [(int(x), int(z)) for x, z in re.findall(
        r'position="(-?\d+),[\d.]+,(-?\d+)"', open(os.path.join(tmp, "spawnpoints.xml")).read())]
    assert all(x < -size // 4 for x, _ in pts), "no forest, and players started in wasteland"
    # A chosen start biome is honoured: the snow strip along the south edge.
    boilerplate.generate_spawnpoints(tmp, size, height_array=h, biome_array=biome, seed=1,
                                     start_biome="snow")
    pts = [(int(x), int(z)) for x, z in re.findall(
        r'position="(-?\d+),[\d.]+,(-?\d+)"', open(os.path.join(tmp, "spawnpoints.xml")).read())]
    assert pts and all(z < -size // 4 and x >= -size // 4 for x, z in pts), \
        "start biome snow ignored"


@test("no prefab is sunk into bedrock")
def t_bedrock_floor(tmp):
    # house_old_ranch_13's basement is 44 blocks deep; on low ground beside
    # deep water its bottom would sit under y=0.
    size = 1024
    h = np.full((size, size), 30 * 256, dtype=np.uint16)
    db = os.path.join(tmp, "db.json")
    for offset, expect in ((-44, False), (-10, True)):
        json.dump([{"name": "deep_test", "size_x": 20, "size_y": 50, "size_z": 20,
                    "y_offset": offset, "tags": ["wilderness"]}], open(db, "w"))
        path = poi_packer.pack_cities(tmp, map_size=size, poi_db_path=db, seed=1,
                                      height_array=h.copy(), wilderness_pois=20,
                                      plan=__import__("towns").TownPlan(tiers={}))
        n = open(path).read().count("<decoration")
        assert (n > 0) == expect, f"y_offset {offset}: {n} placed"


@test("shores are walkable: a swimmer wades out and walks inland, no wall anywhere")
def t_walkable_shores(tmp):
    # Rivers took the level of the lowest ground on their whole course and
    # climbed out at 1.5 blocks per block, and lakes dropped two to four
    # blocks at the edge. The fix graded the bank and never looked at the
    # waterline: bed one block under the level, bank one over it, a sheer two
    # block wall at every shore of every map, met while swimming.
    size = 2048
    _, _, h = mg.generate_heightmap(tmp, size=size, elev_mode=3, seed=[SEED],
                                    landform={"ranges": 2, "canyons": 3})
    plan = mg.WaterPlan.from_choices(lakes=2, rivers=3)
    before = h / 256.0
    mask, _, levels = mg.carve_water(h, 3, seed=[SEED, 4], plan=plan)
    wet = levels > 0
    assert wet.any()
    hb = h / 256.0
    # Out of the water: under 30 degrees, where the game starts to slide a
    # player back, from the bed to the bank and along the wading shelf.
    out, bed = shore_steps(h, levels)
    assert out.max() <= 0.57, f"a {out.max():.2f} block step at the water's edge"
    assert bed.max() <= 0.75, f"a {bed.max():.2f} block step on the wading shelf"
    # The shelf: at least a block of water, and shallow enough to stand in
    # (a player swims in more than 1.2 blocks) at the very edge.
    surface = levels[wet] + 1.0
    assert (solid_to(h[wet]) <= levels[wet]).all(), "a bed cell stands out of the water"
    edge = (wet & mg._dilate8(~wet))[wet]
    assert (surface - hb[wet])[edge].max() <= 1.2, "the water's edge is too deep to stand in"
    # Ring by ring from the water's edge.
    cur, done = levels.copy(), wet.copy()
    ring = np.zeros(h.shape, dtype=np.int16)
    for k in range(1, 13):
        cur = mg._max3(cur)
        new = (cur > 0) & ~done
        done |= new
        ring[new] = k
        if k == 1:
            assert (solid_to(h[new]) >= cur[new] + 1).all(), "a shore is too low: it would spill"
            assert (hb[new] <= cur[new] + mg.SHORE_LIP + 0.01).all(), "a shore stands over its water"
    near = (ring > 0)
    for a, b in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                 ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        both = near[a] & near[b]
        # Steeper than walking only where the ground already was (a canyon
        # wall the ramp did not need to touch).
        step = np.abs(hb[a] - hb[b])[both]
        was = np.abs(before[a] - before[b])[both]
        worst = float((step - np.maximum(1.0, was)).max())
        assert worst <= 0.01, f"water carving made a step {worst:.1f} blocks too steep to walk"
    lost = stranded(h, levels)
    assert lost < 0.01, f"{lost:.1%} of the shore has no way inland on foot"


@test("a finished map keeps its shores: towns, roads and causeways leave no wall")
def t_walkable_after_packing(tmp):
    # A causeway stood straight up out of whatever depth it crossed: 23
    # blocks on a 16384 map.
    size = 2048
    crossed = 0
    for seed in (SEED, SEED + 3):
        _, _, h = mg.generate_heightmap(tmp, size=size, water_mode=3, seed=seed)
        mask, _, levels = mg.carve_water(h, 3, seed=seed)
        before = mask.copy()
        poi_packer.pack_cities(tmp, map_size=size, poi_db_path=DB, seed=2, target_pois=600,
                               water_mask=mask, height_array=h, water_levels=levels)
        crossed += int((before & ~mask).sum())
        out, bed = shore_steps(h, levels)
        assert out.max() <= 0.57, f"a {out.max():.2f} block step at the water's edge"
        assert bed.max() <= 0.75, f"a {bed.max():.2f} block step on the wading shelf"
        lost = stranded(h, levels)
        assert lost < 0.01, f"{lost:.1%} of the shore has no way inland on foot"
    assert crossed, "no causeway to test with"


@test("landforms are independent: each on its own, none forced, craters alone")
def t_landform_mix(tmp):
    def bake(mix):
        return mg.generate_heightmap(tmp, size=512, elev_mode=2, detail_size=8192,
                                     seed=[SEED], landform=mix)[2].astype(np.int32)
    roll = bake("rolling")
    assert (bake({}) == roll).all() and (bake({"canyons": 0}) == roll).all(), \
        "all features None must be the plain rolling hills"
    ranges = bake({"ranges": 2})
    changed = (ranges != roll).mean()
    assert 0.2 < changed < 0.7, f"Some ranges reshaped {changed:.0%} of the map"
    lots = (bake({"ranges": 3}) != roll).mean()
    assert lots > changed + 0.15, (changed, lots)
    # Adding craters leaves the ranges where they were: only the craters
    # themselves differ.
    both = bake({"ranges": 2, "craters": 1})
    assert (both != ranges).mean() < 0.15, "craters moved the ranges"
    # Craters alone, with no other feature dragged in.
    craters = bake({"craters": 2})
    assert 0 < (craters != roll).mean() < 0.3


@test("lakes keep their share on any landform, and lake size changes the lakes")
def t_lake_controls(tmp):
    # Mesas are dead level over whole tiers, and the lake threshold took
    # none of a tier it landed on: a mesa map got a tenth of its lakes.
    _, _, h = mg.generate_heightmap(tmp, size=1024, elev_mode=0, detail_size=8192,
                                    seed=[SEED], landform={"mesas": 3})
    m = mg.water_mask_from_height(h, 2, share=0.07)
    assert m.mean() > 0.06, f"lakes cover {m.mean():.1%} of a mesa map, asked 7%"
    _, _, h = mg.generate_heightmap(tmp, size=4096, elev_mode=2, seed=[SEED])
    counts = {}
    for size_i in (0, 2):
        plan = mg.WaterPlan.from_choices(lakes=2, lake_size=size_i, rivers=0)
        mask, _, _ = mg.carve_water(h.copy(), 2, seed=[SEED], plan=plan)
        counts[size_i] = mg._label_runs(mask[::4, ::4])[1]
        assert mask.mean() > 0.05
    assert counts[0] > counts[2] + 3, f"ponds {counts[0]} bodies, big lakes {counts[2]}"
    none = mg.WaterPlan.from_choices(lakes=0, rivers=0)
    mask, _, _ = mg.carve_water(h.copy(), 3, plan=none)
    assert not mask.any()


@test("highway network and route controls change the roads")
def t_road_controls(tmp):
    import random
    _, _, h = mg.generate_heightmap(tmp, size=4096, elev_mode=3, seed=[SEED])
    links, length = {}, {}
    for net in towns.HIGHWAY_NETWORKS:
        plan = towns.plan_for_preset(0, 4096, 3, 3)
        plan.highways = net
        r = poi_packer.build_road_network(4096, 0, random.Random(SEED), plan=plan,
                                          height_array=h)
        links[net] = r.trunk_count
    assert links["minimal"] < links["default"] <= links["dense"], links
    assert links["dense"] > links["default"], links
    for route in ("direct", "winding"):
        plan = towns.plan_for_preset(0, 4096, 3, 3)
        plan.routes = route
        r = poi_packer.build_road_network(4096, 0, random.Random(SEED), plan=plan,
                                          height_array=h)
        length[route] = sum(poi_packer._length(l) for l in list(r)[:r.trunk_count])
    assert length["winding"] > length["direct"] * 1.05, length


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
