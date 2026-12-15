#!/usr/bin/env python3
"""
Prepare an ImageNet-50 ImageFolder subset from parquet shards.

Expected parquet columns follow the common Hugging Face dataset shape:
  image: bytes or {"bytes": ..., "path": ...}
  label: integer class id

Output:
  data/imagenet50_real/class_000_orig_123/*.jpg
  data/imagenet50_real/class_mapping.json

The output is an ordinary ImageFolder directory, so the existing training and
VAE-encoding code can reuse it without learning about parquet.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create ImageNet-50 subset from parquet shards")
    parser.add_argument("--parquet_dir", required=True,
                        help="Directory containing parquet shards")
    parser.add_argument("--output_dir", default="data/imagenet50_real",
                        help="Output ImageFolder subset directory")
    parser.add_argument("--num_classes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image_column", default="image")
    parser.add_argument("--label_column", default="label")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--max_per_class", type=int, default=0,
                        help="0 means keep all images for each selected class")
    parser.add_argument("--force", action="store_true",
                        help="Remove an existing output directory before creating the subset")
    return parser.parse_args()


def import_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError(
            "Reading parquet requires pyarrow. Install/copy a Linux wheel for pyarrow "
            "into the offline mcr2diff environment, or convert the parquet shards to "
            "ImageFolder before uploading."
        ) from exc
    if pa.__version__ == "19.0.0":
        raise RuntimeError(
            "pyarrow==19.0.0 has a known parquet reader bug that raises "
            "'Repetition level histogram size mismatch'. Use pyarrow==19.0.1 "
            "or pyarrow==18.1.0 in the offline mcr2diff environment."
        )
    return pq


def parquet_files(root: Path) -> list[Path]:
    files = sorted(root.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found under {root}")
    return files


def safe_name(value) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:80] or "unknown"


def image_bytes(value, parquet_dir: Path) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw is not None:
            return bytes(raw)
        rel_path = value.get("path")
        if rel_path:
            path = Path(rel_path)
            if not path.is_absolute():
                path = parquet_dir / path
            return path.read_bytes()
    raise TypeError(f"Unsupported image value type: {type(value)!r}")


def collect_labels(pq, files: list[Path], label_column: str, batch_size: int) -> list:
    labels = set()
    for file in files:
        pf = pq.ParquetFile(file)
        for batch in pf.iter_batches(batch_size=batch_size, columns=[label_column]):
            labels.update(batch.column(label_column).to_pylist())
    labels = sorted(labels)
    if not labels:
        raise RuntimeError("No labels found in parquet shards")
    return labels


def choose_labels(labels: list, num_classes: int, seed: int) -> list:
    import random

    if num_classes > len(labels):
        raise ValueError(f"Requested {num_classes} classes, but only found {len(labels)}")
    shuffled = list(labels)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:num_classes])


def main() -> None:
    args = parse_args()
    pq = import_pyarrow()

    parquet_root = Path(args.parquet_dir).expanduser().resolve()
    out_root = Path(args.output_dir).expanduser()
    files = parquet_files(parquet_root)

    if out_root.exists():
        if not args.force:
            raise FileExistsError(f"{out_root} already exists; pass --force to recreate it")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[scan] parquet_dir={parquet_root}")
    print(f"[scan] shards={len(files)}")
    labels = collect_labels(pq, files, args.label_column, args.batch_size)
    selected = choose_labels(labels, args.num_classes, args.seed)
    label_to_new = {label: idx for idx, label in enumerate(selected)}
    selected_set = set(selected)

    class_dirs = {}
    for label, new_idx in label_to_new.items():
        d = out_root / f"class_{new_idx:03d}_orig_{safe_name(label)}"
        d.mkdir(parents=True, exist_ok=True)
        class_dirs[label] = d

    counts = {label: 0 for label in selected}
    total_seen = 0
    total_written = 0

    print(f"[write] selected classes={selected}")
    for shard_idx, file in enumerate(files):
        pf = pq.ParquetFile(file)
        columns = [args.image_column, args.label_column]
        for batch in pf.iter_batches(batch_size=args.batch_size, columns=columns):
            images = batch.column(args.image_column).to_pylist()
            labels_batch = batch.column(args.label_column).to_pylist()
            for img_value, label in zip(images, labels_batch):
                total_seen += 1
                if label not in selected_set:
                    continue
                if args.max_per_class > 0 and counts[label] >= args.max_per_class:
                    continue

                raw = image_bytes(img_value, parquet_root)
                with Image.open(io.BytesIO(raw)) as img:
                    img = img.convert("RGB")
                    out_path = class_dirs[label] / f"{counts[label]:08d}.jpg"
                    img.save(out_path, "JPEG", quality=95)

                counts[label] += 1
                total_written += 1
        print(f"[write] shard {shard_idx + 1}/{len(files)} done, written={total_written}")

    mapping = {
        "seed": args.seed,
        "num_classes": args.num_classes,
        "source_root": str(parquet_root),
        "source_format": "parquet",
        "image_column": args.image_column,
        "label_column": args.label_column,
        "selected_original_labels": selected,
        "original_to_new": {str(k): v for k, v in label_to_new.items()},
        "counts": {str(k): v for k, v in counts.items()},
        "total_seen": total_seen,
        "total_written": total_written,
    }
    with (out_root / "class_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    if min(counts.values()) == 0:
        empty = [str(k) for k, v in counts.items() if v == 0]
        raise RuntimeError(f"Some selected classes had zero images: {empty}")

    print(f"[done] ImageNet-50 ImageFolder: {out_root}")
    print(f"[done] images written: {total_written}")
    print(f"[done] mapping: {out_root / 'class_mapping.json'}")


if __name__ == "__main__":
    main()
