"""Inspect an ADM/guided-diffusion reference or sample batch.

Official ImageNet-256 FID comparisons should use OpenAI's
VIRTUAL_imagenet256_labeled.npz reference batch. This helper is deliberately
small: it verifies that the uploaded file is readable offline and prints the
keys/shapes needed before running ADM's TensorFlow evaluator.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True, help="Path to an ADM .npz batch.")
    parser.add_argument(
        "--expect_reference",
        action="store_true",
        help="Require precomputed FID statistics keys used by reference batches.",
    )
    parser.add_argument(
        "--expect_samples",
        action="store_true",
        help="Require arr_0 images as produced by the sampler.",
    )
    args = parser.parse_args()

    path = Path(args.npz).expanduser()
    if not path.exists():
        raise SystemExit(f"Missing npz: {path}")

    with np.load(path, allow_pickle=False) as data:
        keys = sorted(data.files)
        print(f"[npz] path={path}")
        print(f"[npz] keys={keys}")
        for key in keys:
            arr = data[key]
            print(f"[npz] {key}: shape={arr.shape} dtype={arr.dtype}")

        if args.expect_reference:
            missing = [key for key in ("mu", "sigma") if key not in data.files]
            if missing:
                raise SystemExit(
                    "Reference batch is missing precomputed stats keys: "
                    + ", ".join(missing)
                )
            print("[check] reference stats keys found")

        if args.expect_samples:
            if "arr_0" not in data.files:
                raise SystemExit("Sample batch is missing arr_0")
            arr = data["arr_0"]
            if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
                raise SystemExit(
                    "Expected arr_0 with shape (N, H, W, 3) and dtype uint8; "
                    f"got shape={arr.shape}, dtype={arr.dtype}"
                )
            print("[check] sample image batch layout ok")

    print("[check] ok")


if __name__ == "__main__":
    main()
