"""ADM/guided-diffusion FID/IS evaluator without precision/recall.

This is a local, offline-friendly adaptation of OpenAI guided-diffusion's
``evaluations/evaluator.py``. It keeps the official TensorFlow Inception graph
handling, feature shapes, reference-stat loading, FID, sFID, and Inception
Score logic, but skips precision/recall to avoid the extra cost for quick
checkpoint checks.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import warnings
import zipfile
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import tensorflow.compat.v1 as tf
from scipy import linalg
from tqdm.auto import tqdm


FID_POOL_NAME = "pool_3:0"
FID_SPATIAL_NAME = "mixed_6/conv:0"


class InvalidFIDException(Exception):
    pass


class FIDStatistics:
    def __init__(self, mu: np.ndarray, sigma: np.ndarray):
        self.mu = mu
        self.sigma = sigma

    def frechet_distance(self, other: "FIDStatistics", eps: float = 1e-6) -> float:
        mu1, sigma1 = self.mu, self.sigma
        mu2, sigma2 = other.mu, other.sigma
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)
        if mu1.shape != mu2.shape:
            raise ValueError(f"Mean vectors have different lengths: {mu1.shape}, {mu2.shape}")
        if sigma1.shape != sigma2.shape:
            raise ValueError(f"Covariances have different dimensions: {sigma1.shape}, {sigma2.shape}")

        diff = mu1 - mu2
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            warnings.warn("FID covariance product was singular; adding eps to diagonals")
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                raise ValueError(f"Imaginary component {np.max(np.abs(covmean.imag))}")
            covmean = covmean.real
        score = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))
        if score < -1e-3:
            raise InvalidFIDException(f"FID became negative ({score}); feature extraction is likely invalid.")
        return max(score, 0.0)


class Evaluator:
    def __init__(self, session, inception_graph: Path, batch_size: int = 64, softmax_batch_size: int = 512):
        self.sess = session
        self.inception_graph = inception_graph
        self.batch_size = batch_size
        self.softmax_batch_size = softmax_batch_size
        with self.sess.graph.as_default():
            self.image_input = tf.placeholder(tf.float32, shape=[None, None, None, 3])
            self.softmax_input = tf.placeholder(tf.float32, shape=[None, 2048])
            self.pool_features, self.spatial_features = _create_feature_graph(
                self.image_input, self.inception_graph
            )
            self.softmax = _create_softmax_graph(self.softmax_input, self.inception_graph)

    def warmup(self) -> None:
        self.compute_activations(np.zeros([1, 8, 64, 64, 3], dtype=np.float32))

    def read_activations(self, npz_path: str) -> Tuple[np.ndarray, np.ndarray]:
        with open_npz_array(npz_path, "arr_0") as reader:
            return self.compute_activations(reader.read_batches(self.batch_size))

    def compute_activations(self, batches: Iterable[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        preds = []
        spatial_preds = []
        for batch in tqdm(batches, desc="adm features"):
            batch = batch.astype(np.float32)
            pred, spatial_pred = self.sess.run(
                [self.pool_features, self.spatial_features],
                {self.image_input: batch},
            )
            preds.append(pred.reshape([pred.shape[0], -1]))
            spatial_preds.append(spatial_pred.reshape([spatial_pred.shape[0], -1]))
        return np.concatenate(preds, axis=0), np.concatenate(spatial_preds, axis=0)

    def read_statistics(
        self, npz_path: str, activations: Tuple[np.ndarray, np.ndarray]
    ) -> Tuple[FIDStatistics, FIDStatistics]:
        obj = np.load(npz_path)
        if "mu" in list(obj.keys()):
            return FIDStatistics(obj["mu"], obj["sigma"]), FIDStatistics(obj["mu_s"], obj["sigma_s"])
        return tuple(self.compute_statistics(x) for x in activations)

    def compute_statistics(self, activations: np.ndarray) -> FIDStatistics:
        return FIDStatistics(np.mean(activations, axis=0), np.cov(activations, rowvar=False))

    def compute_inception_score(self, activations: np.ndarray, split_size: int = 5000) -> float:
        softmax_out = []
        for i in range(0, len(activations), self.softmax_batch_size):
            acts = activations[i: i + self.softmax_batch_size]
            softmax_out.append(self.sess.run(self.softmax, feed_dict={self.softmax_input: acts}))
        preds = np.concatenate(softmax_out, axis=0)
        scores = []
        for i in range(0, len(preds), split_size):
            part = preds[i: i + split_size]
            kl = part * (np.log(part) - np.log(np.expand_dims(np.mean(part, 0), 0)))
            kl = np.mean(np.sum(kl, 1))
            scores.append(np.exp(kl))
        return float(np.mean(scores))


class NpzArrayReader(ABC):
    @abstractmethod
    def read_batch(self, batch_size: int) -> Optional[np.ndarray]:
        pass

    @abstractmethod
    def remaining(self) -> int:
        pass

    def read_batches(self, batch_size: int):
        def gen_fn():
            while True:
                batch = self.read_batch(batch_size)
                if batch is None:
                    break
                yield batch

        rem = self.remaining()
        num_batches = rem // batch_size + int(rem % batch_size != 0)
        return BatchIterator(gen_fn, num_batches)


class BatchIterator:
    def __init__(self, gen_fn, length):
        self.gen_fn = gen_fn
        self.length = length

    def __len__(self):
        return self.length

    def __iter__(self):
        return self.gen_fn()


class StreamingNpzArrayReader(NpzArrayReader):
    def __init__(self, arr_f, shape, dtype):
        self.arr_f = arr_f
        self.shape = shape
        self.dtype = dtype
        self.idx = 0

    def read_batch(self, batch_size: int) -> Optional[np.ndarray]:
        if self.idx >= self.shape[0]:
            return None
        bs = min(batch_size, self.shape[0] - self.idx)
        self.idx += bs
        read_count = bs * np.prod(self.shape[1:])
        read_size = int(read_count * self.dtype.itemsize)
        data = _read_bytes(self.arr_f, read_size, "array data")
        return np.frombuffer(data, dtype=self.dtype).reshape([bs, *self.shape[1:]])

    def remaining(self) -> int:
        return max(0, self.shape[0] - self.idx)


class MemoryNpzArrayReader(NpzArrayReader):
    def __init__(self, arr):
        self.arr = arr
        self.idx = 0

    @classmethod
    def load(cls, path: str, arr_name: str):
        with open(path, "rb") as f:
            arr = np.load(f)[arr_name]
        return cls(arr)

    def read_batch(self, batch_size: int) -> Optional[np.ndarray]:
        if self.idx >= self.arr.shape[0]:
            return None
        res = self.arr[self.idx: self.idx + batch_size]
        self.idx += batch_size
        return res

    def remaining(self) -> int:
        return max(0, self.arr.shape[0] - self.idx)


@contextmanager
def open_npz_array(path: str, arr_name: str):
    with _open_npy_file(path, arr_name) as arr_f:
        version = np.lib.format.read_magic(arr_f)
        if version == (1, 0):
            header = np.lib.format.read_array_header_1_0(arr_f)
        elif version == (2, 0):
            header = np.lib.format.read_array_header_2_0(arr_f)
        else:
            yield MemoryNpzArrayReader.load(path, arr_name)
            return
        shape, fortran, dtype = header
        if fortran or dtype.hasobject:
            yield MemoryNpzArrayReader.load(path, arr_name)
        else:
            yield StreamingNpzArrayReader(arr_f, shape, dtype)


def _read_bytes(fp, size, error_template="ran out of data") -> bytes:
    data = bytes()
    while True:
        try:
            chunk = fp.read(size - len(data))
            data += chunk
            if len(chunk) == 0 or len(data) == size:
                break
        except io.BlockingIOError:
            pass
    if len(data) != size:
        raise ValueError(f"EOF: reading {error_template}, expected {size} bytes got {len(data)}")
    return data


@contextmanager
def _open_npy_file(path: str, arr_name: str):
    with open(path, "rb") as f:
        with zipfile.ZipFile(f, "r") as zip_f:
            if f"{arr_name}.npy" not in zip_f.namelist():
                raise ValueError(f"missing {arr_name} in npz file")
            with zip_f.open(f"{arr_name}.npy", "r") as arr_f:
                yield arr_f


def _create_feature_graph(input_batch, inception_graph: Path):
    prefix = f"{random.randrange(2**32)}_{random.randrange(2**32)}"
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(inception_graph.read_bytes())
    pool3, spatial = tf.import_graph_def(
        graph_def,
        input_map={"ExpandDims:0": input_batch},
        return_elements=[FID_POOL_NAME, FID_SPATIAL_NAME],
        name=prefix,
    )
    _update_shapes(pool3)
    spatial = spatial[..., :7]
    return pool3, spatial


def _create_softmax_graph(input_batch, inception_graph: Path):
    prefix = f"{random.randrange(2**32)}_{random.randrange(2**32)}"
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(inception_graph.read_bytes())
    (matmul,) = tf.import_graph_def(
        graph_def,
        return_elements=["softmax/logits/MatMul"],
        name=prefix,
    )
    w = matmul.inputs[1]
    logits = tf.matmul(input_batch, w)
    return tf.nn.softmax(logits)


def _update_shapes(pool3):
    for op in pool3.graph.get_operations():
        for output in op.outputs:
            shape = output.get_shape()
            if shape._dims is not None:  # pylint: disable=protected-access
                new_shape = []
                for j, dim in enumerate(shape):
                    new_shape.append(None if dim == 1 and j == 0 else dim)
                output.__dict__["_shape_val"] = tf.TensorShape(new_shape)
    return pool3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_npz", required=True)
    parser.add_argument("--ref_npz", default="data/adm/VIRTUAL_imagenet256_labeled.npz")
    parser.add_argument("--inception_graph", default="data/adm/classify_image_graph_def.pb")
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--min_fid_samples",
        type=int,
        default=2048,
        help="Skip FID/sFID below this N because 2048-d covariance is unstable.",
    )
    parser.add_argument(
        "--allow_low_n_fid",
        action="store_true",
        help="Force FID/sFID even when N < min_fid_samples; not recommended.",
    )
    args = parser.parse_args()

    tf.disable_eager_execution()
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    evaluator = Evaluator(
        tf.Session(config=config),
        inception_graph=Path(args.inception_graph),
        batch_size=args.batch_size,
    )
    evaluator.warmup()
    sample_acts = evaluator.read_activations(args.sample_npz)
    num_samples = int(sample_acts[0].shape[0])
    fid = None
    sfid = None
    fid_note = None
    if num_samples < args.min_fid_samples and not args.allow_low_n_fid:
        fid_note = (
            f"Skipped FID/sFID because N={num_samples} is below "
            f"min_fid_samples={args.min_fid_samples}. This avoids unstable "
            "2048-d covariance sqrtm for smoke runs. Generate 50K samples for "
            "paper-comparable FID."
        )
        print(f"[warn] {fid_note}")
    else:
        sample_stats, sample_stats_spatial = evaluator.read_statistics(args.sample_npz, sample_acts)
        ref_stats, ref_stats_spatial = evaluator.read_statistics(args.ref_npz, sample_acts)
        try:
            fid = sample_stats.frechet_distance(ref_stats)
            sfid = sample_stats_spatial.frechet_distance(ref_stats_spatial)
        except Exception as exc:
            fid_note = (
                "FID/sFID failed during Frechet distance computation. "
                "For low-N smoke runs this is usually covariance instability; "
                f"original error: {exc}"
            )
            print(f"[warn] {fid_note}")
    inception_score = evaluator.compute_inception_score(sample_acts[0])

    result = {
        "sample_npz": args.sample_npz,
        "ref_npz": args.ref_npz,
        "inception_graph": args.inception_graph,
        "num_samples": num_samples,
        "fid": fid,
        "sfid": sfid,
        "fid_note": fid_note,
        "inception_score": inception_score,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
