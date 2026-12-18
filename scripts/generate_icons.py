#!/usr/bin/env python3
"""Generate DoomFilter extension PNG icons (16/32/48/128) with Pillow.

Matches extension/assets/icon.svg: glossy obsidian squircle (vertical
gradient #34343A -> #18181C -> #09090B with a fading specular rim) holding
a bold white bloom of six plump capsule lobes (24x36 at 128px, rotated in
60-degree steps) around a tiny #0C0C0E center dot. Supersampled at 512px.
Usage: python3 scripts/generate_icons.py
"""
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "extension" / "icons"
TOP = (52, 52, 58)      # #34343A
MID = (24, 24, 28)      # #18181C
BOTTOM = (9, 9, 11)     # #09090B
DOT = (12, 12, 14, 255)  # #0C0C0E
WHITE = (255, 255, 255, 255)


def _lerp(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _tile_gradient(s: int) -> Image.Image:
    """Vertical metallic tile gradient with the 38% mid stop."""
    grad = Image.new("RGB", (1, s))
    for y in range(s):
        t = y / max(1, s - 1)
        if t <= 0.38:
            color = _lerp(TOP, MID, t / 0.38)
        else:
            color = _lerp(MID, BOTTOM, (t - 0.38) / 0.62)
        grad.putpixel((0, y), color)
    return grad.resize((s, s))


def draw_icon(size: int) -> Image.Image:
    s = 512
    # Glossy gradient squircle tile (rx=32 at 128 -> 128 at 512).
    tile_mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(tile_mask).rounded_rectangle([2, 2, s - 2, s - 2], radius=126, fill=255)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    img.paste(_tile_gradient(s), (0, 0), tile_mask)
    # Six plump capsule lobes: 24x36 at 128px (96x144 at 512), tips at
    # radius 42*4=168 from center; rotated every 60 degrees.
    bloom = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    petal = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(petal).rounded_rectangle([208, 88, 304, 248], radius=48, fill=WHITE)
    for angle in (0, 60, 120, 180, 240, 300):
        rotated = petal if angle == 0 else petal.rotate(angle, resample=Image.BICUBIC, center=(s // 2, s // 2))
        bloom.alpha_composite(rotated)
    img.alpha_composite(bloom)
    # Tiny center cutout dot.
    d = ImageDraw.Draw(img)
    r = 17  # r=4.2 at 128px, x4 supersample
    c = s // 2
    d.ellipse([c - r, c - r, c + r, c + r], fill=DOT)
    # Specular rim: fading white stroke ring just inside the tile edge.
    alpha_grad = Image.new("L", (1, s))
    for y in range(s):
        alpha_grad.putpixel((0, y), round(72 + (10 - 72) * (y / max(1, s - 1))))
    alpha_grad = alpha_grad.resize((s, s))
    ring = Image.new("L", (s, s), 0)
    ImageDraw.Draw(ring).rounded_rectangle([8, 8, s - 8, s - 8], radius=120, outline=255, width=5)
    rim_alpha = ImageChops.multiply(alpha_grad, ring)
    rim = Image.new("RGBA", (s, s), (255, 255, 255, 0))
    rim.putalpha(rim_alpha)
    img.alpha_composite(rim)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for size in (16, 32, 48, 128):
        path = OUT / f"icon{size}.png"
        draw_icon(size).save(path, optimize=True)
        print("wrote", path)


if __name__ == "__main__":
    main()
