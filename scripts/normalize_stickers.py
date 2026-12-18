#!/usr/bin/env python3
"""Normalize user sticker art into extension/assets/stickers/.

Existing alpha is preserved (both current sources are already cut-outs
with transparent backdrops): trim fully transparent borders, keep a small
transparent safety pad, and fit into a 512x512 RGBA canvas. The Doom art
additionally crops the photographic water/reflection strip below the
throne base so the die-cut ends at the subject.

Usage:
  python3 scripts/normalize_stickers.py [--doom PATH] [--verified PATH] [--not-verified PATH]
Defaults read ~/Downloads/Doom.png and ~/Downloads/verified.png. The
not-verified source is optional; when absent its output is skipped and
the extension falls back to the bundled per-verdict stickers at runtime.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "extension" / "assets" / "stickers"
SIZE = 512
PAD = 18


def normalize(src_path: Path, dst_path: Path, *, crop_bottom_frac: float | None = None) -> None:
    im = Image.open(src_path).convert("RGBA")
    bbox = im.getchannel("A").getbbox()
    if bbox:
        im = im.crop(bbox)
    if crop_bottom_frac is not None:
        keep_h = int(im.height * crop_bottom_frac)
        im = im.crop((0, 0, im.width, keep_h))
    padded = Image.new("RGBA", (im.width + PAD * 2, im.height + PAD * 2), (0, 0, 0, 0))
    padded.alpha_composite(im, (PAD, PAD))
    im = padded
    scale = min(SIZE / im.width, SIZE / im.height)
    new_size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
    im = im.resize(new_size, Image.LANCZOS)
    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    canvas.alpha_composite(im, ((SIZE - new_size[0]) // 2, (SIZE - new_size[1]) // 2))
    canvas.save(dst_path, optimize=True)
    print("wrote", dst_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    home = Path.home() / "Downloads"
    parser.add_argument("--doom", default=str(home / "Doom.png"))
    parser.add_argument("--verified", default=str(home / "verified.png"))
    parser.add_argument("--not-verified", default=None)
    parser.add_argument("--not-verified-name", default="not verified.png")
    parser.add_argument("--misleading", default=str(home / "misleading.png"))
    parser.add_argument("--no-cap", default=str(home / "no cap.png"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        (Path(args.doom), OUT / "doom_real.png", 0.76),
        (Path(args.verified), OUT / "verified_custom.png", None),
        (Path(args.misleading), OUT / "misleading_custom.png", None),
        (Path(args.no_cap), OUT / "no_cap_custom.png", None),
    ]
    not_verified = Path(args.not_verified) if args.not_verified else Path.home() / "Downloads" / args.not_verified_name
    if not_verified.is_file():
        jobs.append((not_verified, OUT / "not_verified_custom.png", None))
    else:
        print("missing not-verified source:", not_verified, "(skipped; runtime fallback applies)")
    for src, dst, crop in jobs:
        if src.is_file():
            normalize(src, dst, crop_bottom_frac=crop)
        elif dst.is_file():
            print("missing source:", src, "(keeping existing" , dst, ")")
        else:
            print("missing source:", src, "(skipped)")


if __name__ == "__main__":
    main()
