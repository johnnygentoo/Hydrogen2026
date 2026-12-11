"""
Renders a readable map overview.

The old preview was the raw biomes.png: correct data, but as a picture of a
world it is unreadable. It shows five flat colours with no water, no roads, no
towns and no scale, so there is no way to tell a good map from a bad one by
looking at it. This composites the same data into something you can actually
judge before committing to a 90 second bake.
"""
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import paths

Image.MAX_IMAGE_PIXELS = None

# Biome colours are exact game keys and are far too saturated to read markers
# against, so the base layer is mixed toward grey.
BIOME_WASH = 0.78
# Biomes are only context here; markers have to win. The base is washed toward
# grey and darkened so white dots and red traders read against every biome,
# including snow.
BIOME_DIM = 0.42

WATER = (46, 92, 158)
ROAD = (150, 150, 158)
POI = (245, 245, 245)
POI_BIG = (255, 206, 92)
TRADER = (255, 70, 70)
GRID = (255, 255, 255, 20)

# A POI at least this many blocks on a side gets the larger marker.
BIG_POI_BLOCKS = 60


def _wash(rgb, amount=BIOME_WASH):
    grey = rgb.mean(axis=-1, keepdims=True)
    mixed = rgb * (1 - amount) + grey * amount
    return np.clip(mixed * BIOME_DIM, 0, 255).astype(np.uint8)


def render(out_path, size, biome_rgb=None, water_mask=None, prefabs_xml=None,
           poi_db=None, roads=None, px=1024, title=None):
    """
    Composites biomes, water, roads and POI markers into one legible image.

    Everything is optional: the wizard calls this mid-settings with only biomes
    and water, and again after a bake with the full set.
    """
    # Drawn north-up, as the game's own map shows it. The arrays are [z, x]
    # with row 0 at the south edge, so they are flipped and z is drawn
    # downward from the top; the picture used to be upside down.
    if biome_rgb is not None:
        base = _wash(np.asarray(biome_rgb, dtype=np.float32)[::-1])
        img = Image.fromarray(base).resize((px, px), Image.Resampling.BOX)
    else:
        img = Image.new("RGB", (px, px), (32, 34, 38))

    if water_mask is not None and np.any(water_mask):
        wm = Image.fromarray((np.asarray(water_mask)[::-1] * 255).astype(np.uint8))
        wm = wm.resize((px, px), Image.Resampling.BOX)
        water_layer = Image.new("RGB", (px, px), WATER)
        img = Image.composite(water_layer, img, wm.point(lambda v: 255 if v > 110 else 0))

    img = img.convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    scale = px / float(size)
    half = size // 2

    # Adaptive graticule: aim for roughly eight lines, whatever the map size.
    step = 1000
    while size / step > 10:
        step *= 2
    g = step
    while g < half:
        for v in (half + g, half - g):
            p = v * scale
            draw.line([(p, 0), (p, px)], fill=GRID, width=1)
            draw.line([(0, p), (px, p)], fill=GRID, width=1)
        g += step
    draw.line([(px / 2, 0), (px / 2, px)], fill=(255, 255, 255, 46), width=1)
    draw.line([(0, px / 2), (px, px / 2)], fill=(255, 255, 255, 46), width=1)

    if roads:
        trunks = getattr(roads, "trunk_count", 0)
        for i, line in enumerate(roads):
            pts = [((x + half) * scale, (half - z) * scale) for x, z in line]
            if len(pts) > 1:
                # Highways are drawn heavier than the streets that hang off them.
                draw.line(pts, fill=ROAD + (200 if i < trunks else 150,),
                          width=3 if i < trunks else 2, joint="curve")

    counts = {"poi": 0, "trader": 0}
    if prefabs_xml and os.path.isfile(prefabs_xml):
        db = poi_db or {}
        text = open(prefabs_xml, encoding="utf-8-sig").read()
        # Tens of thousands of opaque dots saturate into a solid sheet and hide
        # the very structure the picture exists to show, so both size and
        # opacity back off as the map gets busier.
        n_total = text.count("<decoration")
        crowd = min(1.0, n_total / 12000.0)
        dot_a = int(235 - 130 * crowd)
        big_r = 2.4 - 1.2 * crowd
        small_r = 1.3 - 0.6 * crowd
        for m in re.finditer(
                r'name="([^"]+)"\s+position="(-?\d+),[-\d.]+,(-?\d+)"\s+rotation="(\d)"',
                text):
            name, x, z, rot = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            entry = db.get(name)
            sx = max(entry["size_x"], entry["size_z"]) if entry else 25
            is_trader = "trader" in name.lower() or (
                entry and "trader" in entry.get("tags", []))
            cx = (x + half) * scale
            cz = (half - z) * scale
            if is_trader:
                r = 5
                draw.ellipse([cx - r, cz - r, cx + r, cz + r],
                             fill=TRADER + (255,), outline=(255, 255, 255, 235),
                             width=2)
                counts["trader"] += 1
            else:
                big = sx >= BIG_POI_BLOCKS
                r = big_r if big else small_r
                col = POI_BIG if big else POI
                draw.ellipse([cx - r, cz - r, cx + r, cz + r],
                             fill=col + (dot_a if not big else min(255, dot_a + 50),))
                counts["poi"] += 1

    _legend(draw, px, size, counts, title)
    img.convert("RGB").save(out_path)
    return out_path


def _font(size=11):
    """Konso, the project typeface, if it can be found; PIL's own otherwise."""
    for f in paths.font_files():
        if os.path.basename(f).lower() == "konso-regular.ttf":
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                break
    try:
        return ImageFont.truetype("Konso-Regular.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _legend(draw, px, size, counts, title):
    pad = 8
    lines = [f"{size} x {size} blocks"]
    if counts["poi"]:
        lines.append(f"{counts['poi']:,} buildings")
    if counts["trader"]:
        lines.append(f"{counts['trader']} traders")
    if title:
        lines.insert(0, title)

    h = 13 * len(lines) + pad * 2
    w = 8 + max(len(s) for s in lines) * 7
    draw.rectangle([pad, pad, pad + w, pad + h], fill=(12, 12, 16, 190))
    y = pad + 7
    font = _font()
    for s in lines:
        draw.text((pad + 8, y), s, fill=(226, 226, 226, 255), font=font)
        y += 13

    # Scale bar: the largest round number of blocks that fits in a quarter width.
    target = size / 4.0
    nice = 10 ** int(np.log10(target))
    for mult in (5, 2, 1):
        if nice * mult <= target:
            nice *= mult
            break
    blocks = int(nice)
    bar = blocks * (px / float(size))
    x0 = px - pad - bar
    y0 = px - pad - 16
    draw.rectangle([x0 - 6, y0 - 6, px - pad, y0 + 14], fill=(12, 12, 16, 190))
    draw.line([(x0, y0 + 6), (x0 + bar, y0 + 6)], fill=(230, 230, 230, 255), width=2)
    for xt in (x0, x0 + bar):
        draw.line([(xt, y0 + 2), (xt, y0 + 10)], fill=(230, 230, 230, 255), width=2)
    draw.text((x0 + 3, y0 - 6), f"{blocks} blocks", fill=(226, 226, 226, 255), font=_font())


def load_poi_db(path):
    try:
        with open(path) as f:
            return {p["name"]: p for p in json.load(f)}
    except Exception:
        return {}
