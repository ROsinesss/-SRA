"""Encode Places365 small images into fixed SD-VAE latent .npy caches.

This intentionally mirrors the official-style ImageNet latent preparation used
in scripts/disploss_official_sit: ADM center crop to 256, normalize to [-1, 1],
frozen sd-vae-ft-ema encoder, scale by 0.18215, and optional cached hflip.
"""

from __future__ import annotations

import argparse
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
    parser.add_argument("--places_root", default="data/places365")
    parser.add_argument("--output_dir", default="data/places365_train_latents_official_hflip")
    parser.add_argument("--split", choices=["train-standard", "val"], default="train-standard")
    parser.add_argument("--vae", default="/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images.")
    parser.add_argument("--include_hflip", action="store_true")
    parser.add_argument("--vae_scale", type=float, default=0.18215)
    parser.add_argument("--vae_dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--vae_sample_mode", choices=["sample", "mode"], default="sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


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


def torch_dtype(dtype: str) -> torch.dtype:
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16
    return torch.float32


def split_file(root: Path, split: str) -> Path:
    name = "places365_train_standard.txt" if split == "train-standard" else "places365_val.txt"
    path = root / name
    if not path.exists():
        raise FileNotFoundError(f"Missing Places365 file list: {path}. Run download_places365_small.py first.")
    return path


def images_dir(root: Path, split: str) -> Path:
    return root / ("data_256_standard" if split == "train-standard" else "val_256")


def resolve_image_path(root: Path, image_root: Path, rel: str) -> Path:
    rel = rel.strip()
    stripped = rel.lstrip("/\\")
    candidates = [
        image_root / stripped,
        root / stripped,
        image_root / Path(stripped).name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not resolve image path {rel!r}; tried {[str(x) for x in candidates]}")


def load_file_list(root: Path, split: str, max_images: int) -> list[tuple[Path, int]]:
    file_list = split_file(root, split)
    image_root = images_dir(root, split)
    if not image_root.exists():
        raise FileNotFoundError(f"Missing image directory: {image_root}. Run download_places365_small.py first.")

    items: list[tuple[Path, int]] = []
    with file_list.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 2:
                raise ValueError(f"Expected '<path> <label>' in {file_list}, got: {line!r}")
            path = resolve_image_path(root, image_root, parts[0])
            label = int(parts[1])
            items.append((path, label))
            if max_images and len(items) >= max_images:
                break
    if not items:
        raise RuntimeError(f"No Places365 images found from {file_list}")
    return items


def load_categories(root: Path) -> dict[str, int]:
    path = root / "categories_places365.txt"
    if not path.exists():
        return {}
    mapping: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                mapping[parts[0]] = int(parts[1])
    return mapping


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
    z = posterior.sample() if sample_mode == "sample" else posterior.mode()
    return (z * scale).detach().cpu().to(torch.float16).numpy()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    places_root = Path(args.places_root).expanduser()
    out_root = Path(args.output_dir).expanduser()
    items = load_file_list(places_root, args.split, args.max_images)
    labels_raw = [label for _, label in items]
    label_min = min(labels_raw)
    label_max = max(labels_raw)
    if label_min < 0 or label_max >= 365:
        raise RuntimeError(f"Places365 labels must be in 0..364, got [{label_min}, {label_max}]")

    variants = 2 if args.include_hflip else 1
    num_latents = len(items) * variants
    if out_root.exists() and (out_root / "latents.npy").exists():
        if not args.force:
            print(f"[skip] latent cache already exists: {out_root}")
            return
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch_dtype(args.vae_dtype) if device.type == "cuda" else torch.float32
    vae, resolved_vae = load_autoencoder_kl(args.vae, device=device)
    if device.type == "cuda":
        vae = vae.to(dtype=dtype)
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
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

    print(f"[data] places_root={places_root}")
    print(f"[data] split={args.split}")
    print(f"[data] output_dir={out_root}")
    print(f"[data] images={len(items)}, variants={variants}, latents={num_latents}")
    print(f"[data] label range=[{label_min}, {label_max}]")
    print(f"[vae] {resolved_vae}, dtype={args.vae_dtype}, sample_mode={args.vae_sample_mode}")

    image_buffer: list[torch.Tensor] = []
    label_buffer: list[int] = []
    written = 0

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

    for image_path, label in tqdm(items, desc=f"encode {args.split}", total=len(items)):
        with Image.open(image_path) as image:
            cropped = center_crop_arr(image, args.image_size)
            image_buffer.append(image_to_tensor(cropped))
            label_buffer.append(label)
            if args.include_hflip:
                image_buffer.append(image_to_tensor(cropped.transpose(Image.FLIP_LEFT_RIGHT)))
                label_buffer.append(label)
        if len(image_buffer) >= args.batch_size:
            flush()

    flush()
    del latents
    del labels

    metadata = {
        "source": str(places_root),
        "split": args.split,
        "output_dir": str(out_root),
        "vae": str(resolved_vae),
        "image_size": args.image_size,
        "latent_size": args.latent_size,
        "vae_scale": args.vae_scale,
        "vae_dtype": args.vae_dtype,
        "vae_sample_mode": args.vae_sample_mode,
        "seed": args.seed,
        "num_images": len(items),
        "include_hflip": args.include_hflip,
        "variants": variants,
        "num_latents": written,
        "num_classes": 365,
        "label_min": label_min,
        "label_max": label_max,
        "categories": load_categories(places_root),
        "official_preprocess": "ADM center crop 256, Normalize([-1,1]); hflip cached when include_hflip",
    }
    (out_root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out_root / "DONE").write_text("ok\n")
    print(f"[done] wrote {written} latents")
    print(f"[done] metadata={out_root / 'metadata.json'}")


if __name__ == "__main__":
    main()
