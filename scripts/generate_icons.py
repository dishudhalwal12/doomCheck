#!/usr/bin/env python3
"""Generate DoomFilter extension PNG icons (16/32/48/128) with Pillow.

Matches extension/assets/icon.svg: #111111 rounded squircle with a subtle
top sheen, containing a bold white 6-petal geometric bloom (one ellipse
petal rotated in 60-degree steps) and a small #111111 center dot.
Supersampled at 512px. Usage: python3 scripts/generate_icons.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "extension" / "icons"
BG = (17, 17, 17, 255)
WHITE = (255, 255, 255, 255)


def draw_icon(size: int) -> Image.Image:
    s = 512
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Rounded #111111 squircle tile (rx=32 at 128 -> 128 at 512).
    tile = [4, 4, s - 4, s - 4]
    d.rounded_rectangle(tile, radius=126, fill=BG)
    # Top sheen: translucent white band clipped to the tile, fading down.
    sheen = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sd.rounded_rectangle([4, 4, s - 4, 300], radius=126, fill=(255, 255, 255, 36))
    tile_mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(tile_mask).rounded_rectangle(tile, radius=126, fill=255)
    img.paste(sheen, (0, 0), Image.composite(sheen.split()[3], Image.new("L", (s, s), 0), tile_mask))
    # 6-petal white bloom: one ellipse petal rotated every 60 degrees.
    bloom = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    petal = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    pd = ImageDraw.Draw(petal)
    pd.ellipse([206, 30, 306, 250], fill=WHITE)
    for angle in (0, 60, 120, 180, 240, 300):
        rotated = petal if angle == 0 else petal.rotate(angle, resample=Image.BICUBIC, center=(s // 2, s // 2))
        bloom.alpha_composite(rotated)
    img.alpha_composite(bloom)
    # Center cutout dot.
    d = ImageDraw.Draw(img)
    r = 25
    c = s // 2
    d.ellipse([c - r, c - r, c + r, c + r], fill=BG)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for size in (16, 32, 48, 128):
        path = OUT / f"icon{size}.png"
        draw_icon(size).save(path, optimize=True)
        print("wrote", path)


if __name__ == "__main__":
    main()
