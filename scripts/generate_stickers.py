#!/usr/bin/env python3
"""Generate DoomFilter die-cut PNG stickers (256x256, transparent) with Pillow.

Four bold comic-poster stickers rendered at 1024px supersampling and
downscaled to 256px: a thick white die-cut keyline plus black comic outline
is derived from each design's alpha silhouette, so the art pops on dark
video. Palette is strictly obsidian/gunmetal, off-white, crimson (#E11D48)
and emerald (#10B981 / #00E59B) -- no orange anywhere.

Usage: python3 scripts/generate_stickers.py
Requires Pillow. Re-running regenerates extension/assets/stickers/*.png.
Dropping replacement PNGs with the same filenames into that folder makes
the extension use them with zero code changes (see extension/stickers.js).
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "extension" / "assets" / "stickers"
S = 1024

OBSIDIAN = (7, 9, 11, 255)
GUNMETAL = (23, 26, 31, 255)
GUNMETAL_LIGHT = (38, 43, 52, 255)
STEEL_LIGHT = (199, 204, 212, 255)
STEEL = (139, 148, 160, 255)
STEEL_DARK = (82, 90, 102, 255)
OFFWHITE = (245, 245, 247, 255)
CRIMSON = (225, 29, 72, 255)
CRIMSON_DARK = (146, 12, 44, 255)
EMERALD = (16, 185, 129, 255)
EMERALD_DARK = (4, 95, 70, 255)
EMERALD_GLOW = (0, 229, 155, 255)
INK = (5, 7, 9, 255)

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    try:
        return ImageFont.load_default(size=size)  # type: ignore[return-value]
    except TypeError:
        return ImageFont.load_default()  # type: ignore[return-value]


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start: int) -> ImageFont.FreeTypeFont:
    size = start
    while size > 24:
        font = load_font(size)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size -= 6
    return load_font(size)


def gradient_fill(size: int, top: tuple, bottom: tuple, box: tuple) -> Image.Image:
    """Vertical gradient strip cropped to `box` (for masked shading)."""
    x0, y0, x1, y1 = box
    height = max(2, y1 - y0)
    strip = Image.new("RGBA", (max(2, x1 - x0), height))
    px = strip.load()
    for y in range(height):
        t = y / (height - 1)
        color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)) + (255,)
        for x in range(strip.width):
            px[x, y] = color
    return strip


def shade_polygon(base: Image.Image, polygon: list, top: tuple, bottom: tuple, alpha: int = 110) -> None:
    """Overlay a vertical gradient clipped to `polygon` for facet shading.

    Composited (not pasted) so the base alpha is preserved -- a paste with
    a translucent source would silently drop shaded areas to that alpha.
    """
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    box = (int(min(xs)), int(min(ys)), int(max(xs)) + 1, int(max(ys)) + 1)
    grad = gradient_fill(base.width, top, bottom, box).convert("RGBA")
    mask = Image.new("L", base.size, 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    region_alpha = mask.crop(box).point(lambda m: alpha * m // 255)
    grad.putalpha(region_alpha)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay.paste(grad, (box[0], box[1]))
    base.alpha_composite(overlay)


def glow_layer(base: Image.Image, shapes: list, color: tuple, blur: int = 26) -> None:
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for kind, coords in shapes:
        if kind == "poly":
            d.polygon(coords, fill=color)
        else:
            d.ellipse(coords, fill=color)
    base.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))


def banner(base: Image.Image, text: str, fill: tuple, text_fill: tuple, y_center: int = 838, angle: float = -4.0) -> None:
    """Die-cut ribbon banner with folded tails, fitted bold text, slight tilt."""
    tile_w, tile_h = 1060, 280
    tile = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    cy = tile_h // 2
    tail = (fill[0] * 55 // 100, fill[1] * 55 // 100, fill[2] * 55 // 100, 255)
    # Folded tails behind the main ribbon.
    d.polygon([(92, cy - 74), (0, cy - 104), (26, cy), (0, cy + 104), (92, cy + 74)], fill=tail, outline=INK, width=7)
    d.polygon([(968, cy - 74), (1060, cy - 104), (1034, cy), (1060, cy + 104), (968, cy + 74)], fill=tail, outline=INK, width=7)
    # Main ribbon body with a vertical sheen gradient.
    body = (92, cy - 88, 968, cy + 88)
    d.rounded_rectangle(body, radius=26, fill=fill, outline=INK, width=9)
    sheen = Image.new("RGBA", (body[2] - body[0], 70), (255, 255, 255, 46))
    shade_mask = Image.new("L", tile.size, 0)
    ImageDraw.Draw(shade_mask).rounded_rectangle(body, radius=26, fill=255)
    tile.paste(sheen, (body[0], body[1] + 8), shade_mask.crop((body[0], body[1] + 8, body[2], body[1] + 78)))
    font = fit_font(d, text, 760, 104)
    d.text((tile_w // 2, cy), text, font=font, fill=text_fill, anchor="mm", stroke_width=3, stroke_fill=INK)
    rotated = tile.rotate(angle, expand=True, resample=Image.BICUBIC)
    base.alpha_composite(rotated, ((base.width - rotated.width) // 2, y_center - rotated.height // 2))


def finish(art: Image.Image) -> Image.Image:
    """Add drop shadow + white die-cut keyline + black comic outline; downscale to 256."""
    mask = art.getchannel("A").point(lambda a: 255 if a > 12 else 0).resize((512, 512), Image.LANCZOS)
    white = mask.filter(ImageFilter.MaxFilter(51))
    black = mask.filter(ImageFilter.MaxFilter(25))

    canvas = Image.new("RGBA", art.size, (0, 0, 0, 0))
    shadow = Image.new("L", (512, 512), 0)
    shadow.paste(white, (10, 16))
    shadow_img = Image.new("RGBA", art.size, (0, 0, 0, 150))
    shadow_img.putalpha(shadow.filter(ImageFilter.GaussianBlur(6)).resize(art.size, Image.LANCZOS))
    canvas.alpha_composite(shadow_img)
    for layer_mask, color in ((white, (255, 255, 255, 255)), (black, INK)):
        layer = Image.new("RGBA", (512, 512), color)
        layer.putalpha(layer_mask)
        canvas.alpha_composite(layer.resize(art.size, Image.LANCZOS))
    canvas.alpha_composite(art)
    return canvas.resize((256, 256), Image.LANCZOS)


def doom_context() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Gunmetal halo disc behind the hood.
    d.ellipse([128, 84, 896, 852], fill=GUNMETAL, outline=OFFWHITE, width=10)
    d.ellipse([168, 124, 856, 812], outline=CRIMSON, width=6)
    # Hood mass.
    hood = [(512, 120), (712, 190), (812, 420), (768, 668), (512, 780), (256, 668), (212, 420), (312, 190)]
    d.polygon(hood, fill=(28, 32, 40, 255), outline=OFFWHITE, width=9)
    shade_polygon(img, hood, (255, 255, 255), (0, 0, 0), alpha=52)
    d = ImageDraw.Draw(img)
    # Hood opening (dark cavity with crimson lining).
    opening = [(512, 212), (668, 282), (724, 470), (664, 668), (512, 736), (360, 668), (300, 470), (356, 282)]
    d.polygon(opening, fill=OBSIDIAN, outline=CRIMSON, width=8)
    # Iron faceplate with metallic gradient.
    face = [(512, 268), (636, 332), (668, 500), (616, 668), (512, 716), (408, 668), (356, 500), (388, 332)]
    d.polygon(face, fill=STEEL_LIGHT)
    shade_polygon(img, face, (255, 255, 255), (96, 104, 116), alpha=78)
    d = ImageDraw.Draw(img)
    d.polygon(face, outline=INK, width=8)
    # Facet seams.
    d.line([(512, 268), (512, 716)], fill=INK, width=5)
    d.line([(388, 332), (512, 430), (636, 332)], fill=STEEL_DARK, width=6)
    # Emerald visor glow + hard slits.
    glow_layer(img, [
        ("poly", [(408, 462), (492, 484), (486, 512), (402, 492)]),
        ("poly", [(616, 462), (532, 484), (538, 512), (622, 492)]),
    ], (0, 229, 155, 170))
    d = ImageDraw.Draw(img)
    d.polygon([(408, 462), (492, 484), (486, 512), (402, 492)], fill=EMERALD_GLOW, outline=INK, width=5)
    d.polygon([(616, 462), (532, 484), (538, 512), (622, 492)], fill=EMERALD_GLOW, outline=INK, width=5)
    # Mask grille.
    for i, (y, half) in enumerate(((566, 78), (602, 62), (636, 44))):
        d.line([(512 - half, y), (512 + half, y)], fill=INK, width=10)
    # Hood rivets + top highlight.
    for x in (262, 762):
        d.ellipse([x - 13, 452, x + 13, 478], fill=CRIMSON, outline=INK, width=4)
    d.line([(360, 196), (512, 140), (664, 196)], fill=OFFWHITE, width=8)
    banner(img, "OUT OF CONTEXT", CRIMSON, OFFWHITE)
    return finish(img)


def tony_dont_lie() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([128, 84, 896, 852], fill=GUNMETAL_LIGHT, outline=OFFWHITE, width=10)
    d.ellipse([168, 124, 856, 812], outline=CRIMSON, width=6)
    # Crest fin.
    d.polygon([(512, 104), (584, 238), (512, 300), (440, 238)], fill=CRIMSON_DARK, outline=INK, width=7)
    # Angular helmet shell.
    helmet = [(512, 196), (716, 272), (788, 470), (716, 690), (512, 776), (308, 690), (236, 470), (308, 272)]
    d.polygon(helmet, fill=CRIMSON, outline=OFFWHITE, width=9)
    shade_polygon(img, helmet, (255, 255, 255), (60, 4, 18), alpha=66)
    d = ImageDraw.Draw(img)
    # Titanium side panels (facets).
    d.polygon([(308, 272), (420, 238), (404, 690), (308, 690), (236, 470)], fill=STEEL, outline=INK, width=7)
    d.polygon([(716, 272), (604, 238), (620, 690), (716, 690), (788, 470)], fill=STEEL, outline=INK, width=7)
    # Faceplate.
    face = [(512, 288), (628, 348), (636, 520), (580, 664), (512, 700), (444, 664), (388, 520), (396, 348)]
    d.polygon(face, fill=(215, 219, 224, 255), outline=INK, width=8)
    shade_polygon(img, face, (255, 255, 255), (120, 128, 140), alpha=52)
    d = ImageDraw.Draw(img)
    # Brow ridge + angry eye slits.
    d.polygon([(396, 396), (512, 436), (628, 396), (628, 430), (512, 472), (396, 430)], fill=CRIMSON_DARK, outline=INK, width=6)
    d.polygon([(416, 486), (492, 502), (486, 532), (410, 518)], fill=OBSIDIAN)
    d.polygon([(608, 486), (532, 502), (538, 532), (614, 518)], fill=OBSIDIAN)
    # Mouth vents.
    for y, half in ((588, 52), (620, 38)):
        d.line([(512 - half, y), (512 + half, y)], fill=INK, width=9)
    # Metallic highlights.
    d.line([(330, 300), (420, 250)], fill=OFFWHITE, width=10)
    d.line([(700, 340), (740, 470)], fill=OFFWHITE, width=8)
    banner(img, "DON'T LIE", CRIMSON, OFFWHITE)
    return finish(img)


def hulk_no_cap() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Comic impact starburst.
    cx, cy = 512, 430
    points = []
    for i in range(32):
        r = 400 if i % 2 == 0 else 268
        a = math.pi * i / 16 - math.pi / 2
        points.append((cx + r * math.cos(a), cy + r * math.sin(a) * 0.92))
    d.polygon(points, fill=EMERALD_DARK, outline=OFFWHITE, width=10)
    for i in range(0, 32, 4):
        tip = points[i]
        d.line([(cx, cy), tip], fill=EMERALD, width=16)
    # Clenched fist: palm + four fingers + thumb.
    d.rounded_rectangle([300, 470, 724, 660], radius=60, fill=EMERALD, outline=INK, width=10)
    shade_polygon(img, [(300, 470), (724, 470), (724, 660), (300, 660)], (190, 255, 225), (8, 120, 92), alpha=44)
    d = ImageDraw.Draw(img)
    for x in (316, 440, 564, 678):
        d.rounded_rectangle([x, 226, x + 108, 500], radius=52, fill=EMERALD, outline=INK, width=10)
        shade_polygon(img, [(x, 226), (x + 108, 226), (x + 108, 500), (x, 500)], (210, 255, 235), (10, 140, 108), alpha=38)
        d = ImageDraw.Draw(img)
        d.line([(x + 22, 470), (x + 22, 300)], fill=(4, 60, 44, 255), width=9)
    # Thumb sweeping across the palm.
    d.rounded_rectangle([272, 500, 640, 604], radius=52, fill=(8, 150, 110, 255), outline=INK, width=10)
    d.line([(320, 560), (590, 548)], fill=OFFWHITE, width=10)
    # Impact ticks.
    for (x1, y1, x2, y2) in ((196, 280, 252, 318), (172, 430, 240, 430), (828, 280, 772, 318), (852, 430, 784, 430)):
        d.line([(x1, y1), (x2, y2)], fill=OFFWHITE, width=14)
    banner(img, "NO MORE CAP", EMERALD_DARK, OFFWHITE)
    return finish(img)


def verified_shield() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([128, 84, 896, 852], fill=GUNMETAL, outline=OFFWHITE, width=10)

    def shield(cx: int, top: int, w: int, h: int) -> list:
        return [
            (cx, top), (cx + w // 2, top + 90), (cx + w // 2, top + h // 2),
            (cx, top + h), (cx - w // 2, top + h // 2), (cx - w // 2, top + 90),
        ]

    outer = shield(512, 132, 560, 620)
    d.polygon(outer, fill=STEEL_LIGHT, outline=OFFWHITE, width=10)
    shade_polygon(img, outer, (255, 255, 255), (120, 128, 142), alpha=58)
    d = ImageDraw.Draw(img)
    mid = shield(512, 188, 448, 508)
    d.polygon(mid, fill=EMERALD, outline=INK, width=9)
    shade_polygon(img, mid, (190, 255, 225), (6, 110, 84), alpha=52)
    d = ImageDraw.Draw(img)
    inner = shield(512, 244, 336, 400)
    d.polygon(inner, fill=OBSIDIAN, outline=(4, 40, 30, 255), width=7)
    # Bold check mark.
    d.line([(392, 452), (478, 546), (648, 330)], fill=OFFWHITE, width=62, joint="curve")
    d.line([(392, 452), (478, 546), (648, 330)], fill=EMERALD_GLOW, width=16, joint="curve")
    # Diagonal steel sheen (composited overlay; ImageDraw alpha replaces).
    sheen_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sheen_layer).polygon(
        [(300, 220), (420, 180), (330, 520), (240, 480)], fill=(255, 255, 255, 52)
    )
    img.alpha_composite(sheen_layer)
    banner(img, "FACTS CHECKED", EMERALD, OFFWHITE)
    return finish(img)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stickers = {
        "doom_context.png": doom_context,
        "tony_dont_lie.png": tony_dont_lie,
        "hulk_no_cap.png": hulk_no_cap,
        "verified_shield.png": verified_shield,
    }
    for name, builder in stickers.items():
        path = OUT / name
        builder().save(path, optimize=True)
        print("wrote", path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
