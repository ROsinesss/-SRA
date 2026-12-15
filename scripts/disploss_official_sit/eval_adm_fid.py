"""Compute ADM/guided-diffusion style FID from sample/reference npz files.

This uses OpenAI's TensorFlow Inception graph plus the precomputed reference
statistics stored in VIRTUAL_imagenet256_labeled.npz. It intentionally skips
precision/recall so the reference images do not need to be reprocessed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from scipy import linalg
from tqdm import tqdm


def import_tf():
    try:
        import tensorflow.compat.v1 as tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is required for ADM FID. Install/use an env with "
            "tensorflow available, matching OpenAI guided-diffusion evaluator. "
            "On the offline BNU server, upload Linux wheels and run: "
            "pip install --no-index --find-links "
            "/path/to/home/wheels -r requirements-adm-fid.txt"
        ) from exc
    tf.disable_eager_execution()
    return tf


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=1, keepdims=True)


def update_pool_shapes(tf, pool3):
    # Match OpenAI guided-diffusion's evaluator.py shape patch. The frozen
    # Inception graph was exported with batch=1 in some reshape nodes.
    for op in pool3.graph.get_operations():
        for output in op.outputs:
            shape = output.get_shape()
            if shape._dims is None:  # pylint: disable=protected-access
                continue
            new_shape = []
            for idx, dim in enumerate(shape):
                new_shape.append(None if idx == 0 and dim == 1 else dim)
            output.__dict__["_shape_val"] = tf.TensorShape(new_shape)
    return pool3


def create_feature_graph(tf, images, inception_graph: Path):
    if not inception_graph.exists():
        raise FileNotFoundError(f"Missing inception graph: {inception_graph}")
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(inception_graph.read_bytes())
    pool3, spatial = tf.import_graph_def(
        graph_def,
        name="",
        input_map={"ExpandDims:0": images},
        return_elements=["pool_3:0", "mixed_6/conv:0"],
    )
    pool3 = update_pool_shapes(tf, pool3)
    spatial = spatial[..., :7]
    return pool3, spatial


def create_softmax_graph(tf, pool_features, inception_graph: Path):
    if not inception_graph.exists():
        raise FileNotFoundError(f"Missing inception graph: {inception_graph}")
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(inception_graph.read_bytes())
    (matmul,) = tf.import_graph_def(
        graph_def,
        name="softmax_only",
        return_elements=["softmax/logits/MatMul"],
    )
    weights = matmul.inputs[1]
    logits = tf.matmul(pool_features, weights)
    return logits


def npy_member_info(path: Path, key: str = "arr_0") -> tuple[str, tuple[int, ...], np.dtype]:
    member = f"{key}.npy"
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        if member not in names:
            raise KeyError(f"{path} is missing member {member}; members={sorted(names)}")
        with zf.open(member) as fp:
            version = np.lib.format.read_magic(fp)
            shape, fortran_order, dtype = np.lib.format._read_array_header(fp, version)
            if fortran_order:
                raise ValueError(f"{member} uses Fortran order; expected C order")
            return member, tuple(shape), np.dtype(dtype)


def iter_npz_images(path: Path, batch_size: int, key: str = "arr_0"):
    member, shape, dtype = npy_member_info(path, key=key)
    if dtype != np.uint8:
        raise ValueError(f"Expected uint8 images, got {dtype}")
    row_shape = shape[1:]
    row_values = int(np.prod(row_shape))
    with zipfile.ZipFile(path) as zf:
        with zf.open(member) as fp:
            version = np.lib.format.read_magic(fp)
            _, _, _ = np.lib.format._read_array_header(fp, version)
            total = shape[0]
            for start in range(0, total, batch_size):
                current = min(batch_size, total - start)
                raw = fp.read(current * row_values * dtype.itemsize)
                if len(raw) != current * row_values * dtype.itemsize:
                    raise EOFError(f"Unexpected EOF while reading {member} from {path}")
                yield np.frombuffer(raw, dtype=dtype).reshape((current, *row_shape))


def activations_from_npz(
    sample_npz: Path,
    inception_graph: Path,
    batch_size: int,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tf = import_tf()

    _, shape, _ = npy_member_info(sample_npz)
    if len(shape) != 4 or shape[-1] != 3:
        raise ValueError(f"Expected arr_0 shape (N, H, W, 3), got {shape}")
    if shape[1] != image_size or shape[2] != image_size:
        raise ValueError(f"Expected {image_size}x{image_size}, got {shape[1:3]}")

    images = tf.placeholder(tf.float32, [None, image_size, image_size, 3])
    pool_t, spatial_t = create_feature_graph(tf, images, inception_graph)
    softmax_input = tf.placeholder(tf.float32, [None, 2048])
    logits_t = create_softmax_graph(tf, softmax_input, inception_graph)

    logits_all = []
    pool_all = []
    spatial_all = []
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    with tf.Session(config=config) as sess:
        for batch in tqdm(iter_npz_images(sample_npz, batch_size), total=math.ceil(shape[0] / batch_size), desc="adm features"):
            pool, spatial = sess.run(
                [pool_t, spatial_t],
                feed_dict={images: batch.astype(np.float32)},
            )
            pool = pool.reshape([pool.shape[0], -1])
            spatial = spatial.reshape([spatial.shape[0], -1])
            logits = sess.run(logits_t, feed_dict={softmax_input: pool})
            logits_all.append(logits)
            pool_all.append(pool)
            spatial_all.append(spatial)

    return (
        np.concatenate(logits_all, axis=0),
        np.concatenate(pool_all, axis=0),
        np.concatenate(spatial_all, axis=0),
    )


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    mu1 = np.asarray(mu1, dtype=np.float64)
    mu2 = np.asarray(mu2, dtype=np.float64)
    sigma1 = np.asarray(sigma1, dtype=np.float64)
    sigma2 = np.asarray(sigma2, dtype=np.float64)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def inception_score(logits: np.ndarray, splits: int = 10) -> tuple[float, float]:
    preds = softmax(logits.astype(np.float64))
    scores = []
    for part in np.array_split(preds, splits):
        py = np.mean(part, axis=0, keepdims=True)
        scores.append(np.exp(np.mean(np.sum(part * (np.log(part + 1e-16) - np.log(py + 1e-16)), axis=1))))
    return float(np.mean(scores)), float(np.std(scores))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_npz", required=True)
    parser.add_argument("--ref_npz", default="data/adm/VIRTUAL_imagenet256_labeled.npz")
    parser.add_argument("--inception_graph", default="data/adm/classify_image_graph_def.pb")
    parser.add_argument("--out_json", default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=256)
    args = parser.parse_args()

    sample_npz = Path(args.sample_npz)
    ref_npz = Path(args.ref_npz)
    inception_graph = Path(args.inception_graph)
    if args.out_json is None:
        out_json = sample_npz.with_suffix(".adm_metrics.json")
    else:
        out_json = Path(args.out_json)

    logits, pool, spatial = activations_from_npz(
        sample_npz=sample_npz,
        inception_graph=inception_graph,
        batch_size=args.batch_size,
        image_size=args.image_size,
    )
    mu = np.mean(pool, axis=0)
    sigma = np.cov(pool, rowvar=False)
    mu_s = np.mean(spatial, axis=0)
    sigma_s = np.cov(spatial, rowvar=False)

    with np.load(ref_npz, allow_pickle=False) as ref:
        fid = frechet_distance(mu, sigma, ref["mu"], ref["sigma"])
        sfid = None
        if "mu_s" in ref.files and "sigma_s" in ref.files:
            if mu_s.shape == ref["mu_s"].shape and sigma_s.shape == ref["sigma_s"].shape:
                sfid = frechet_distance(mu_s, sigma_s, ref["mu_s"], ref["sigma_s"])
            else:
                print(
                    "[warn] skip sFID because spatial feature shape does not "
                    f"match reference: sample mu_s={mu_s.shape}, "
                    f"sigma_s={sigma_s.shape}; ref mu_s={ref['mu_s'].shape}, "
                    f"sigma_s={ref['sigma_s'].shape}"
                )

    is_mean, is_std = inception_score(logits)
    result = {
        "sample_npz": str(sample_npz),
        "ref_npz": str(ref_npz),
        "inception_graph": str(inception_graph),
        "num_samples": int(pool.shape[0]),
        "fid": fid,
        "sfid": sfid,
        "inception_score_mean": is_mean,
        "inception_score_std": is_std,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
