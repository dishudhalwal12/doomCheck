#!/usr/bin/env python3
"""Generate DoomFilter extension PNG icons (16/32/48/128) with Pillow.

Dark #0B0B0D rounded background, crimson (#E11D48) shield, off-white mask
eye-slits/grille — matching the popup brand mark. Supersampled at 512px.
Usage: python3 scripts/generate_icons.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "extension" / "icons"
BG = (11, 11, 13, 255)
CRIMSON = (225, 29, 72, 255)
CRIMSON_DARK = (190, 18, 60, 255)
WHITE = (245, 245, 247, 255)
DARK = (27, 27, 34, 255)


def draw_icon(size: int) -> Image.Image:
    s = 512
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Rounded dark tile
    d.rounded_rectangle([8, 8, s - 8, s - 8], radius=96, fill=BG, outline=CRIMSON, width=10)
    # Shield
    shield = [
        (256, 84), (392, 132), (392, 252), (256, 428), (120, 252), (120, 132),
    ]
    d.polygon(shield, fill=CRIMSON)
    inner = [
        (256, 122), (360, 162), (360, 246), (256, 384), (152, 246), (152, 162),
    ]
    d.polygon(inner, fill=CRIMSON_DARK)
    # Mask face plate
    d.rounded_rectangle([196, 168, 316, 300], radius=42, fill=WHITE)
    # Angry eye slits
    d.polygon([(214, 214), (248, 224), (248, 238), (214, 230)], fill=DARK)
    d.polygon([(298, 214), (264, 224), (264, 238), (298, 230)], fill=DARK)
    # Brow ridge
    d.line([(206, 198), (248, 212)], fill=DARK, width=12)
    d.line([(306, 198), (264, 212)], fill=DARK, width=12)
    # Mouth grille
    for i, y in enumerate((262, 274)):
        half = 26 - i * 5
        d.line([(256 - half, y), (256 + half, y)], fill=DARK, width=9)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for size in (16, 32, 48, 128):
        path = OUT / f"icon{size}.png"
        draw_icon(size).save(path, optimize=True)
        print("wrote", path)


if __name__ == "__main__":
    main()
