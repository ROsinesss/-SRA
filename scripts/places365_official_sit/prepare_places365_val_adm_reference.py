"""Build ADM-style Places365 validation reference statistics.

The ImageNet ADM reference must not be used for Places365 fine-tuning results.
This script streams ``val_256.tar`` through the same TensorFlow Inception graph
used by ADM/guided-diffusion evaluation and writes an npz containing
``mu/sigma`` and ``mu_s/sigma_s`` statistics.
"""

from __future__ import annotations

import argparse
import math
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow.compat.v1 as tf

from scripts.disploss_official_sit.eval_adm_fid_official import Evaluator


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_tar", default="data/places365/val_256.tar")
    parser.add_argument("--out_npz", default="data/adm/places365_val256_adm_reference.npz")
    parser.add_argument("--inception_graph", default="data/adm/classify_image_graph_def.pb")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all validation images.")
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


def list_image_members(val_tar: Path, max_images: int) -> list[str]:
    with tarfile.open(val_tar, "r:*") as tar:
        names = [
            member.name
            for member in tar.getmembers()
            if member.isfile() and Path(member.name).suffix.lower() in IMAGE_EXTS
        ]
    names = sorted(names)
    if max_images:
        names = names[:max_images]
    if not names:
        raise RuntimeError(f"No image files found in {val_tar}")
    return names


class TarImageBatches:
    def __init__(self, val_tar: Path, names: list[str], batch_size: int, image_size: int):
        self.val_tar = val_tar
        self.names = names
        self.batch_size = batch_size
        self.image_size = image_size

    def __len__(self) -> int:
        return math.ceil(len(self.names) / self.batch_size)

    def __iter__(self):
        with tarfile.open(self.val_tar, "r:*") as tar:
            batch = []
            for name in self.names:
                member = tar.getmember(name)
                f = tar.extractfile(member)
                if f is None:
                    raise RuntimeError(f"Could not extract {name} from {self.val_tar}")
                with f:
                    with Image.open(f) as image:
                        image = center_crop_arr(image, self.image_size)
                        batch.append(np.asarray(image, dtype=np.uint8))
                if len(batch) == self.batch_size:
                    yield np.stack(batch, axis=0)
                    batch = []
            if batch:
                yield np.stack(batch, axis=0)


def main() -> None:
    args = parse_args()
    val_tar = Path(args.val_tar)
    out_npz = Path(args.out_npz)
    inception_graph = Path(args.inception_graph)
    if not val_tar.exists():
        raise FileNotFoundError(f"Missing Places365 validation tar: {val_tar}")
    if not inception_graph.exists():
        raise FileNotFoundError(f"Missing ADM Inception graph: {inception_graph}")

    names = list_image_members(val_tar, args.max_images)
    print(f"[ref] val_tar={val_tar}")
    print(f"[ref] images={len(names)}")
    print(f"[ref] image_size={args.image_size}")
    print(f"[ref] batch_size={args.batch_size}")
    print(f"[ref] out_npz={out_npz}")

    tf.disable_eager_execution()
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    evaluator = Evaluator(
        tf.Session(config=config),
        inception_graph=inception_graph,
        batch_size=args.batch_size,
    )
    evaluator.warmup()
    pool, spatial = evaluator.compute_activations(
        TarImageBatches(val_tar, names, args.batch_size, args.image_size)
    )
    pool_stats = evaluator.compute_statistics(pool)
    spatial_stats = evaluator.compute_statistics(spatial)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        mu=pool_stats.mu,
        sigma=pool_stats.sigma,
        mu_s=spatial_stats.mu,
        sigma_s=spatial_stats.sigma,
        num_samples=np.asarray([len(names)], dtype=np.int64),
        source=np.asarray([str(val_tar)]),
        image_size=np.asarray([args.image_size], dtype=np.int64),
    )
    print(f"[done] wrote {out_npz}")
    print(f"[done] pool={pool.shape}, spatial={spatial.shape}")


if __name__ == "__main__":
    main()
