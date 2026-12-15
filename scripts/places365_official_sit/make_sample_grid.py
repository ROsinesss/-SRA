"""Make a compact PNG grid from generated sample PNGs."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--thumb_size", type=int, default=128)
    parser.add_argument("--pad", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_dir)
    files = sorted(sample_dir.glob("*.png"))[: args.cols * args.rows]
    if not files:
        raise FileNotFoundError(f"No PNG samples found in {sample_dir}")

    width = args.cols * args.thumb_size + (args.cols + 1) * args.pad
    height = args.rows * args.thumb_size + (args.rows + 1) * args.pad
    grid = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(grid)

    for i, path in enumerate(files):
        row = i // args.cols
        col = i % args.cols
        x = args.pad + col * (args.thumb_size + args.pad)
        y = args.pad + row * (args.thumb_size + args.pad)
        with Image.open(path) as image:
            image = image.convert("RGB").resize((args.thumb_size, args.thumb_size), Image.BICUBIC)
            grid.paste(image, (x, y))

    if len(files) < args.cols * args.rows:
        draw.text((args.pad, height - 18), f"{len(files)} samples", fill=(30, 30, 30))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out, "PNG")
    print(f"[grid] wrote {out}")


if __name__ == "__main__":
    main()
