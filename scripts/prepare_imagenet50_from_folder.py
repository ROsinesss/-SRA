#!/usr/bin/env python3
"""
Prepare an ImageNet-50 ImageFolder subset from a full ImageNet train folder.

The existing IN50 configs expect:
  data/imagenet50_real/        ImageFolder subset with 50 class folders
  data/imagenet_latents_50/    Optional VAE latents produced from that subset

This script creates the first directory. Run scripts/encode_imagenet.py on the
subset afterward if you want latent-space DiT/SiT experiments.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create ImageNet-50 subset")
    parser.add_argument("--imagenet_dir", required=True,
                        help="Full ImageNet train folder in ImageFolder format")
    parser.add_argument("--output_dir", default="data/imagenet50_real",
                        help="Output ImageFolder subset directory")
    parser.add_argument("--num_classes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["symlink", "copy"], default="symlink",
                        help="symlink saves space; copy is safer on filesystems without symlink support")
    parser.add_argument("--force", action="store_true",
                        help="Remove an existing output directory before creating the subset")
    return parser.parse_args()


def class_dirs(root: Path) -> list[Path]:
    dirs = [p for p in root.iterdir() if p.is_dir()]
    dirs.sort(key=lambda p: p.name)
    if not dirs:
        raise RuntimeError(f"No class directories found under {root}")
    return dirs


def main() -> None:
    args = parse_args()
    src_root = Path(args.imagenet_dir).expanduser().resolve()
    out_root = Path(args.output_dir).expanduser()

    if not src_root.is_dir():
        raise FileNotFoundError(f"ImageNet directory not found: {src_root}")

    classes = class_dirs(src_root)
    if args.num_classes > len(classes):
        raise ValueError(f"Requested {args.num_classes} classes, but only found {len(classes)}")

    rng = random.Random(args.seed)
    original_indices = list(range(len(classes)))
    rng.shuffle(original_indices)
    selected_indices = sorted(original_indices[:args.num_classes])
    selected = [classes[i] for i in selected_indices]

    if out_root.exists():
        if not args.force:
            raise FileExistsError(f"{out_root} already exists; pass --force to recreate it")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    mapping = {
        "seed": args.seed,
        "num_classes": args.num_classes,
        "source_root": str(src_root),
        "mode": args.mode,
        "selected_original_indices": selected_indices,
        "selected_class_names": [p.name for p in selected],
        "original_to_new": {str(idx): new for new, idx in enumerate(selected_indices)},
    }

    for src in selected:
        dst = out_root / src.name
        if args.mode == "symlink":
            dst.symlink_to(src, target_is_directory=True)
        else:
            shutil.copytree(src, dst)

    with (out_root / "class_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    print(f"[done] ImageNet-50 subset: {out_root}")
    print(f"[done] classes: {len(selected)}")
    print(f"[done] mapping: {out_root / 'class_mapping.json'}")


if __name__ == "__main__":
    main()
