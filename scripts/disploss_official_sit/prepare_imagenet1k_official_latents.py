"""Prepare ImageNet-1K VAE latent cache with official SiT preprocessing.

Official SiT/DispLoss training reads ImageFolder images, applies ADM center
crop to 256, random horizontal flip, normalizes to [-1, 1], and encodes through
the SD VAE online. This script creates an offline cache for the same pipeline:
it streams ImageNet parquet shards, applies the ADM crop, optionally stores both
no-flip and hflip latents, and writes ``latents.npy`` plus ``labels.npy``.

Using ``--include_hflip`` is the closest fixed-cache substitute for official
random horizontal flip. It doubles the number of latent rows.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from vae_utils import load_autoencoder_kl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--output_dir", default="data/imagenet1k_train_latents_official_hflip")
    parser.add_argument(
        "--split",
        default="train",
        help="Parquet split filename prefix to use, e.g. train. Use all to read every parquet file.",
    )
    parser.add_argument("--vae", default="/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema")
    parser.add_argument("--image_column", default="image")
    parser.add_argument("--label_column", default="label")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--parquet_batch_size", type=int, default=512)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images.")
    parser.add_argument("--include_hflip", action="store_true")
    parser.add_argument("--vae_scale", type=float, default=0.18215)
    parser.add_argument("--vae_dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--vae_sample_mode", choices=["sample", "mode"], default="sample")
    parser.add_argument("--seed", type=int, default=0)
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


def parquet_files(root: Path, split: str) -> list[Path]:
    if split == "all":
        files = sorted(root.glob("*.parquet"))
    else:
        files = sorted(root.glob(f"{split}-*.parquet"))
        if not files:
            files = sorted(root.glob(f"*{split}*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root} for split={split}")
    return files


def count_rows(pq, files: list[Path], max_images: int) -> int:
    total = 0
    for file in files:
        total += pq.ParquetFile(file).metadata.num_rows
        if max_images and total >= max_images:
            return max_images
    return total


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


def center_crop_arr(pil_image: Image.Image, image_size: int) -> Image.Image:
    pil_image = pil_image.convert("RGB")
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size),
            resample=Image.BOX,
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size),
        resample=Image.BICUBIC,
    )
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return tensor.mul(2.0).sub(1.0)


def vae_dtype(dtype: str) -> torch.dtype:
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16
    return torch.float32


@torch.no_grad()
def encode_batch(
    vae,
    images: list[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    scale: float,
    sample_mode: str,
) -> np.ndarray:
    x = torch.stack(images, dim=0).to(device=device, dtype=dtype)
    posterior = vae.encode(x).latent_dist
    if sample_mode == "sample":
        z = posterior.sample()
    else:
        z = posterior.mode()
    z = (z * scale).detach().cpu().to(torch.float16).numpy()
    return z


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pq = import_pyarrow()
    parquet_root = Path(args.parquet_dir).expanduser().resolve()
    out_root = Path(args.output_dir).expanduser()
    files = parquet_files(parquet_root, args.split)
    num_images = count_rows(pq, files, args.max_images)
    variants = 2 if args.include_hflip else 1
    num_latents = num_images * variants

    if out_root.exists() and (out_root / "latents.npy").exists():
        if not args.force:
            print(f"[skip] latent cache already exists: {out_root}")
            return
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = vae_dtype(args.vae_dtype) if device.type == "cuda" else torch.float32
    vae, resolved_vae = load_autoencoder_kl(args.vae, device=device)
    if device.type == "cuda":
        vae = vae.to(dtype=dtype)
    vae.eval()

    latents = np.lib.format.open_memmap(
        out_root / "latents.npy",
        mode="w+",
        dtype=np.float16,
        shape=(num_latents, 4, args.latent_size, args.latent_size),
    )
    labels = np.lib.format.open_memmap(
        out_root / "labels.npy",
        mode="w+",
        dtype=np.int64,
        shape=(num_latents,),
    )

    print(f"[data] parquet_dir={parquet_root}")
    print(f"[data] split={args.split}")
    print(f"[data] output_dir={out_root}")
    print(f"[data] images={num_images}, variants={variants}, latents={num_latents}")
    print(f"[vae] {resolved_vae}, dtype={args.vae_dtype}, sample_mode={args.vae_sample_mode}")

    image_buffer: list[torch.Tensor] = []
    label_buffer: list[int] = []
    written = 0
    seen_images = 0

    def flush() -> None:
        nonlocal written, image_buffer, label_buffer
        if not image_buffer:
            return
        encoded = encode_batch(
            vae=vae,
            images=image_buffer,
            device=device,
            dtype=dtype,
            scale=args.vae_scale,
            sample_mode=args.vae_sample_mode,
        )
        n = encoded.shape[0]
        latents[written: written + n] = encoded
        labels[written: written + n] = np.asarray(label_buffer, dtype=np.int64)
        written += n
        image_buffer = []
        label_buffer = []

    for shard_idx, file in enumerate(files):
        pf = pq.ParquetFile(file)
        columns = [args.image_column, args.label_column]
        for batch_idx, batch in enumerate(
            pf.iter_batches(batch_size=args.parquet_batch_size, columns=columns),
            start=1,
        ):
            images = batch.column(args.image_column).to_pylist()
            batch_labels = batch.column(args.label_column).to_pylist()
            for img_value, label in tqdm(
                zip(images, batch_labels),
                total=len(images),
                desc=f"shard {shard_idx + 1}/{len(files)} batch {batch_idx}",
                leave=False,
            ):
                if args.max_images and seen_images >= args.max_images:
                    break
                raw = image_bytes(img_value, parquet_root)
                with Image.open(io.BytesIO(raw)) as image:
                    cropped = center_crop_arr(image, args.image_size)
                    image_buffer.append(image_to_tensor(cropped))
                    label_buffer.append(int(label))
                    if args.include_hflip:
                        image_buffer.append(image_to_tensor(cropped.transpose(Image.FLIP_LEFT_RIGHT)))
                        label_buffer.append(int(label))
                seen_images += 1
                if len(image_buffer) >= args.batch_size:
                    flush()
            if args.max_images and seen_images >= args.max_images:
                break
        print(f"[data] shard {shard_idx + 1}/{len(files)} done, images={seen_images}, latents={written}")
        if args.max_images and seen_images >= args.max_images:
            break

    flush()
    del latents
    del labels

    metadata = {
        "source": str(parquet_root),
        "split": args.split,
        "output_dir": str(out_root),
        "vae": str(resolved_vae),
        "image_size": args.image_size,
        "latent_size": args.latent_size,
        "vae_scale": args.vae_scale,
        "vae_dtype": args.vae_dtype,
        "vae_sample_mode": args.vae_sample_mode,
        "seed": args.seed,
        "num_images": seen_images,
        "include_hflip": args.include_hflip,
        "variants": variants,
        "num_latents": written,
        "official_preprocess": "ADM center crop 256, Normalize([-1,1]); hflip cached when include_hflip",
    }
    (out_root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out_root / "DONE").write_text("ok\n")
    print(f"[done] wrote {written} latents")
    print(f"[done] metadata={out_root / 'metadata.json'}")


if __name__ == "__main__":
    main()
