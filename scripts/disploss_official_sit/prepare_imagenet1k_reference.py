"""Prepare an ImageNet-1K 256x256 reference image cache for FID.

This reads ImageNet parquet shards offline, applies the common ImageNet eval
preprocess (resize short side to 256, center crop 256), and writes a flat PNG
folder suitable for torch-fidelity or for building ADM-style reference inputs.

The script is intentionally streaming and does not load the full dataset into
memory.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--output_dir", default="data/imagenet1k_ref_256")
    parser.add_argument("--image_column", default="image")
    parser.add_argument("--label_column", default="label")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--max_images", type=int, default=0,
                        help="0 means process all images.")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def import_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError("pyarrow is required to read ImageNet parquet shards.") from exc
    if pa.__version__ == "19.0.0":
        raise RuntimeError("pyarrow==19.0.0 is known to fail on these parquet shards.")
    return pq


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


def resize_short_center_crop(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    scale = size / min(width, height)
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    image = image.resize((new_width, new_height), Image.BICUBIC)
    left = (new_width - size) // 2
    top = (new_height - size) // 2
    return image.crop((left, top, left + size, top + size))


def parquet_files(root: Path) -> list[Path]:
    files = sorted(root.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root}")
    return files


def main() -> None:
    args = parse_args()
    pq = import_pyarrow()

    parquet_root = Path(args.parquet_dir).expanduser().resolve()
    out_root = Path(args.output_dir).expanduser()
    files = parquet_files(parquet_root)

    if out_root.exists():
        if not args.force:
            existing = len(list(out_root.glob("*.png")))
            if existing > 0:
                print(f"[skip] {out_root} exists with {existing} png files; pass --force to recreate")
                return
        else:
            import shutil
            shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[ref] parquet_dir={parquet_root}")
    print(f"[ref] output_dir={out_root}")
    print(f"[ref] shards={len(files)}")
    print(f"[ref] size={args.size}, max_images={args.max_images or 'all'}")

    written = 0
    counts: dict[str, int] = {}
    for shard_idx, file in enumerate(files):
        pf = pq.ParquetFile(file)
        columns = [args.image_column, args.label_column]
        for batch in pf.iter_batches(batch_size=args.batch_size, columns=columns):
            images = batch.column(args.image_column).to_pylist()
            labels = batch.column(args.label_column).to_pylist()
            for img_value, label in tqdm(
                zip(images, labels),
                total=len(images),
                desc=f"shard {shard_idx + 1}/{len(files)}",
                leave=False,
            ):
                raw = image_bytes(img_value, parquet_root)
                with Image.open(io.BytesIO(raw)) as image:
                    image = resize_short_center_crop(image, args.size)
                    out_path = out_root / f"{written:08d}.png"
                    image.save(out_path, "PNG")
                counts[str(label)] = counts.get(str(label), 0) + 1
                written += 1
                if args.max_images and written >= args.max_images:
                    break
            if args.max_images and written >= args.max_images:
                break
        print(f"[ref] shard {shard_idx + 1}/{len(files)} done, written={written}")
        if args.max_images and written >= args.max_images:
            break

    meta = {
        "source": str(parquet_root),
        "output_dir": str(out_root),
        "image_column": args.image_column,
        "label_column": args.label_column,
        "size": args.size,
        "num_images": written,
        "num_classes": len(counts),
        "counts": counts,
    }
    (out_root / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] wrote {written} images")
    print(f"[done] metadata={out_root / 'metadata.json'}")


if __name__ == "__main__":
    main()
