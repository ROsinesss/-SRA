"""Quick sanity checks for a prepared ImageNet reference cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_dir", default="data/imagenet1k_ref_256")
    parser.add_argument("--expect_min", type=int, default=1000000)
    parser.add_argument("--check_images", type=int, default=32)
    args = parser.parse_args()

    root = Path(args.ref_dir)
    files = sorted(root.glob("*.png"))
    print(f"[check] ref_dir={root}")
    print(f"[check] png_count={len(files)}")
    if len(files) < args.expect_min:
        raise SystemExit(f"Expected at least {args.expect_min} png files, found {len(files)}")

    sizes = {}
    modes = {}
    for path in files[: args.check_images]:
        with Image.open(path) as image:
            sizes[str(image.size)] = sizes.get(str(image.size), 0) + 1
            modes[image.mode] = modes.get(image.mode, 0) + 1
    print(f"[check] first_sizes={sizes}")
    print(f"[check] first_modes={modes}")

    meta_path = root / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"[check] metadata num_images={meta.get('num_images')} num_classes={meta.get('num_classes')}")

    print("[check] ok")


if __name__ == "__main__":
    main()
