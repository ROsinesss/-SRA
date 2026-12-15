"""Check Places365 parquet shards before VAE latent encoding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet_dir", default="data/places365/PLACES365")
    parser.add_argument("--split", default="train")
    parser.add_argument("--image_column", default="image")
    parser.add_argument("--label_column", default="label")
    parser.add_argument("--expected_shards", type=int, default=39)
    parser.add_argument("--expected_classes", type=int, default=365)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.parquet_dir).expanduser()
    files = sorted(root.glob(f"{args.split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {args.split}-*.parquet files found under {root}")
    if args.expected_shards and len(files) != args.expected_shards:
        print(f"[warn] expected {args.expected_shards} shards, found {len(files)}")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError("pyarrow is required to inspect Places365 parquet shards.") from exc
    if pa.__version__ == "19.0.0":
        raise RuntimeError("pyarrow==19.0.0 is known to be fragile in this project; use a different version.")

    total_rows = 0
    schemas = []
    for file in files:
        pf = pq.ParquetFile(file)
        total_rows += pf.metadata.num_rows
        schemas.append(str(pf.schema_arrow))

    first = pq.ParquetFile(files[0])
    names = first.schema_arrow.names
    if args.image_column not in names:
        raise RuntimeError(f"Missing image column {args.image_column!r}. Available columns: {names}")
    if args.label_column not in names:
        raise RuntimeError(f"Missing label column {args.label_column!r}. Available columns: {names}")

    label_min = None
    label_max = None
    label_counts: dict[int, int] = {}
    sample_image_type = None
    sample_image_keys = None
    sample_image_path = None
    sample_image_bytes = None

    for file in files:
        pf = pq.ParquetFile(file)
        for batch in pf.iter_batches(batch_size=4096, columns=[args.image_column, args.label_column]):
            images = batch.column(args.image_column).to_pylist()
            labels = batch.column(args.label_column).to_pylist()
            if images and sample_image_type is None:
                sample = images[0]
                sample_image_type = type(sample).__name__
                if isinstance(sample, dict):
                    sample_image_keys = sorted(sample.keys())
                    sample_image_path = sample.get("path")
                    raw = sample.get("bytes")
                    sample_image_bytes = None if raw is None else len(raw)
                elif isinstance(sample, (bytes, bytearray)):
                    sample_image_bytes = len(sample)
            for raw_label in labels:
                label = int(raw_label)
                label_min = label if label_min is None else min(label_min, label)
                label_max = label if label_max is None else max(label_max, label)
                label_counts[label] = label_counts.get(label, 0) + 1

    if label_min is None or label_max is None:
        raise RuntimeError("No labels found in parquet shards.")
    if label_min < 0 or label_max >= args.expected_classes:
        raise RuntimeError(
            f"Labels outside expected 0..{args.expected_classes - 1}: range=[{label_min}, {label_max}]"
        )

    result = {
        "parquet_dir": str(root),
        "split": args.split,
        "num_files": len(files),
        "total_rows": total_rows,
        "columns": names,
        "image_column": args.image_column,
        "label_column": args.label_column,
        "label_min": label_min,
        "label_max": label_max,
        "num_classes_present": len(label_counts),
        "expected_classes": args.expected_classes,
        "sample_image_type": sample_image_type,
        "sample_image_keys": sample_image_keys,
        "sample_image_path": sample_image_path,
        "sample_image_bytes": sample_image_bytes,
        "first_file": str(files[0]),
        "last_file": str(files[-1]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
