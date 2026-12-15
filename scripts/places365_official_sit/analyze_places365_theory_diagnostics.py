#!/usr/bin/env python3
"""Run matched representation and velocity diagnostics on Places365 SiT runs.

The script measures three links in the paper's proposed mechanism chain:

1. total versus class-conditional coding rate on unconditional block features;
2. raw/radial versus normalized/angular feature dispersion; and
3. held-out conditional and unconditional flow-matching velocity error.

Ground-truth labels are never passed to the feature-extraction forward. They
are used only for the post-hoc class partition and for the separate velocity
audit, where true-class conditioning matches the training objective.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.places365_official_sit.analyze_places365_core_geometry import (
    MODEL_REGISTRY,
    amp_context,
    build_model,
    load_checkpoint_partial,
    make_probe_split,
    parse_checkpoint_arg,
    parse_csv_floats,
    select_balanced_indices,
)


SUMMARY_METRICS = (
    "raw_erank",
    "normalized_erank",
    "total_scatter",
    "between_scatter",
    "within_scatter",
    "between_over_within",
    "coding_rate_total",
    "coding_rate_conditional",
    "coding_rate_reduction",
    "coding_rate_reduction_fraction",
    "token_mean_norm_mean",
    "flatten_norm_mean",
    "flatten_pairwise_sqdist_per_dim",
    "flatten_uniformity_sample",
    "normalized_pairwise_cosine",
    "conditional_velocity_mse",
    "conditional_velocity_nmse",
    "conditional_velocity_cosine",
    "null_velocity_mse",
    "null_velocity_nmse",
    "null_velocity_cosine",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", default="data/places365_train_latents_official_hflip")
    parser.add_argument(
        "--out_dir", default="results/places365_block2_theory_diagnostics_complete"
    )
    parser.add_argument("--model_name", choices=sorted(MODEL_REGISTRY), default="SiT-B/2")
    parser.add_argument("--num_classes", type=int, default=365)
    parser.add_argument("--input_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--class_dropout_prob", type=float, default=0.1)
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--timesteps", default="0.25,0.5,0.75,0.999")
    parser.add_argument("--samples_per_class", type=int, default=32)
    parser.add_argument("--max_classes", type=int, default=None)
    parser.add_argument("--train_frac", type=float, default=0.75)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_seed", type=int, default=1234)
    parser.add_argument("--pair_seed", type=int, default=2027)
    parser.add_argument("--pair_sample_count", type=int, default=128)
    parser.add_argument("--coding_eps", type=float, default=0.5)
    parser.add_argument("--amp_dtype", choices=["none", "bf16", "fp16"], default="bf16")
    parser.add_argument("--ckpt_key", choices=["auto", "ema", "model"], default="auto")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=parse_checkpoint_arg,
        required=True,
        help="Checkpoint as LABEL=/path/to/checkpoint.pt.",
    )
    args = parser.parse_args()

    if not 0.0 < args.train_frac < 1.0:
        parser.error("--train_frac must be in (0, 1)")
    if args.samples_per_class < 4:
        parser.error("--samples_per_class must be at least 4")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.pair_sample_count < 2:
        parser.error("--pair_sample_count must be at least 2")
    if args.coding_eps <= 0:
        parser.error("--coding_eps must be positive")
    timesteps = parse_csv_floats(args.timesteps)
    if not timesteps or any(t < 0.0 or t > 1.0 for t in timesteps):
        parser.error("--timesteps must contain values in [0, 1]")
    return args


def model_identity(label: str) -> tuple[str, str]:
    prefixes = {
        "baseline_": "baseline",
        "disperse_": "disperse_lambda_0.25",
        "mcrr001_": "mcrr_lambda_0.01",
        "mcrr003_": "mcrr_lambda_0.03",
    }
    for prefix, method in prefixes.items():
        if label.startswith(prefix) and len(label) > len(prefix):
            return method, label[len(prefix) :]
    raise ValueError(
        f"Checkpoint label '{label}' must start with baseline_, disperse_, "
        "mcrr001_, or mcrr003_."
    )


def config_signature(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def effective_rank_from_eigenvalues(eigenvalues: torch.Tensor) -> float:
    singular_values = eigenvalues.clamp_min(0).sqrt()
    probabilities = singular_values / singular_values.sum().clamp_min(1e-12)
    probabilities = probabilities[probabilities > 1e-12]
    return float(torch.exp(-(probabilities * probabilities.log()).sum()).item())


def _logdet_rows(rows: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute log det(I + alpha Z^T Z) in the smaller matrix dimension."""
    n, d = rows.shape
    if n <= d:
        gram = rows @ rows.T
    else:
        gram = rows.T @ rows
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    return torch.log1p(float(alpha) * eigenvalues).sum()


def coding_rate_decomposition(
    features: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    num_classes: int,
) -> dict[str, float]:
    """Compute total, class-conditional, and reduced coding rates."""
    z = F.normalize(features.float(), p=2, dim=1)
    n, d = z.shape
    total_alpha = d / (n * eps**2)
    total = 0.5 * _logdet_rows(z, total_alpha)

    conditional = torch.zeros((), device=z.device, dtype=z.dtype)
    classes_seen = 0
    for class_id in range(num_classes):
        z_class = z[labels == class_id]
        n_class = z_class.shape[0]
        if n_class == 0:
            continue
        class_alpha = d / (n_class * eps**2)
        class_rate = 0.5 * _logdet_rows(z_class, class_alpha)
        conditional = conditional + (n_class / n) * class_rate
        classes_seen += 1

    reduction = total - conditional
    return {
        "coding_rate_total": float(total.item()),
        "coding_rate_total_per_sample": float((total / n).item()),
        "coding_rate_conditional": float(conditional.item()),
        "coding_rate_conditional_per_sample": float((conditional / n).item()),
        "coding_rate_reduction": float(reduction.item()),
        "coding_rate_reduction_fraction": float(
            (reduction / total.abs().clamp_min(1e-12)).item()
        ),
        "coding_rate_eps": float(eps),
        "coding_rate_classes_seen": int(classes_seen),
    }


def compute_feature_metrics(
    features_cpu: torch.Tensor,
    labels_np: np.ndarray,
    eps: float,
    num_classes: int,
    device: torch.device,
) -> dict[str, float]:
    features = features_cpu.to(device=device, dtype=torch.float32)
    labels = torch.from_numpy(labels_np).to(device=device, dtype=torch.long)
    n, d = features.shape

    mean = features.mean(dim=0, keepdim=True)
    centered = features - mean
    raw_eigenvalues = torch.linalg.eigvalsh(centered.T @ centered).clamp_min(0)
    raw_erank = effective_rank_from_eigenvalues(raw_eigenvalues)
    total_scatter = (centered * centered).sum() / n

    class_sums = torch.zeros((num_classes, d), device=device, dtype=features.dtype)
    class_sums.index_add_(0, labels, features)
    class_counts = torch.bincount(labels, minlength=num_classes).float()
    safe_counts = class_counts.clamp_min(1)
    class_means = class_sums / safe_counts[:, None]
    within = ((features - class_means[labels]) ** 2).sum() / n
    between = (
        class_counts[:, None] * (class_means - mean) ** 2
    ).sum() / n

    norms = features.norm(dim=1)
    z = F.normalize(features, p=2, dim=1)
    z_centered = z - z.mean(dim=0, keepdim=True)
    normalized_eigenvalues = torch.linalg.eigvalsh(z_centered.T @ z_centered).clamp_min(0)
    normalized_erank = effective_rank_from_eigenvalues(normalized_eigenvalues)
    normalized_total_scatter = (z_centered * z_centered).sum() / n
    z_sum = z.sum(dim=0)
    self_dot_sum = (z * z).sum()
    mean_pair_cosine = (z_sum.square().sum() - self_dot_sum) / max(n * (n - 1), 1)

    metrics = {
        "num_samples": int(n),
        "feature_dim": int(d),
        "raw_erank": raw_erank,
        "normalized_erank": normalized_erank,
        "total_scatter": float(total_scatter.item()),
        "between_scatter": float(between.item()),
        "within_scatter": float(within.item()),
        "between_over_within": float((between / within.clamp_min(1e-12)).item()),
        "scatter_decomposition_relative_error": float(
            abs((total_scatter - between - within).item())
            / max(abs(total_scatter.item()), 1e-12)
        ),
        "token_mean_norm_mean": float(norms.mean().item()),
        "token_mean_norm_std": float(norms.std(unbiased=False).item()),
        "normalized_total_scatter": float(normalized_total_scatter.item()),
        "normalized_pairwise_cosine": float(mean_pair_cosine.item()),
        "normalized_pairwise_sqdist": float((2.0 - 2.0 * mean_pair_cosine).item()),
    }
    metrics.update(coding_rate_decomposition(features, labels, eps, num_classes))
    return metrics


def finalize_flat_moments(
    n: int,
    flat_dim: int,
    flat_sum: torch.Tensor,
    squared_norm_sum: float,
    norm_sum: float,
) -> dict[str, float]:
    if n < 2:
        raise ValueError("At least two samples are required for pairwise moments")
    sum_vector_sq = float(flat_sum.double().square().sum().item())
    total_scatter = squared_norm_sum / n - sum_vector_sq / (n * n)
    pairwise_sqdist = 2.0 * (
        n * squared_norm_sum - sum_vector_sq
    ) / (n * (n - 1))
    mean_norm = norm_sum / n
    norm_variance = max(squared_norm_sum / n - mean_norm**2, 0.0)
    return {
        "flatten_dim": int(flat_dim),
        "flatten_norm_mean": float(mean_norm),
        "flatten_norm_std": float(math.sqrt(norm_variance)),
        "flatten_total_scatter": float(total_scatter),
        "flatten_total_scatter_per_dim": float(total_scatter / flat_dim),
        "flatten_pairwise_sqdist": float(pairwise_sqdist),
        "flatten_pairwise_sqdist_per_dim": float(pairwise_sqdist / flat_dim),
    }


def sampled_flat_uniformity(tokens: torch.Tensor, device: torch.device) -> dict[str, float]:
    """Compute the exact D&D minibatch statistic on a deterministic subset."""
    flat = tokens.to(device=device, dtype=torch.float32).flatten(start_dim=1)
    m, d = flat.shape
    distances = F.pdist(flat).square() / d
    exp_sum = torch.exp(-distances).sum()
    mean_exp_with_diagonal = (2.0 * exp_sum + m) / (m * m)
    return {
        "flatten_uniformity_sample": float(torch.log(mean_exp_with_diagonal).item()),
        "flatten_uniformity_sample_size": int(m),
        "flatten_sample_pairwise_sqdist_per_dim_mean": float(distances.mean().item()),
        "flatten_sample_pairwise_sqdist_per_dim_std": float(
            distances.std(unbiased=False).item()
        ),
    }


@torch.inference_mode()
def extract_unconditional_features_and_radial_stats(
    model: torch.nn.Module,
    x1_cpu: torch.Tensor,
    x0_cpu: torch.Tensor,
    t_value: float,
    pair_indices: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Early-exit at the requested block using only the CFG null label."""
    if not 0 <= args.layer < model.depth:
        raise ValueError(f"layer={args.layer} is outside [0, {model.depth - 1}]")

    feature_chunks = []
    pair_chunks = []
    flat_sum = None
    squared_norm_sum = 0.0
    norm_sum = 0.0
    flat_dim = None

    for start in range(0, x1_cpu.shape[0], args.batch_size):
        end = min(start + args.batch_size, x1_cpu.shape[0])
        x1 = x1_cpu[start:end].to(device=device, non_blocking=True)
        x0 = x0_cpu[start:end].to(device=device, non_blocking=True)
        xt = (1.0 - t_value) * x0 + t_value * x1
        t = torch.full((end - start,), t_value, device=device, dtype=torch.float32)
        y_null = torch.full((end - start,), args.num_classes, device=device, dtype=torch.long)

        with amp_context(device, args.amp_dtype):
            h = model.x_embedder(xt) + model.pos_embed
            condition = model.t_embedder(t) + model.y_embedder(y_null, train=False)
            for block_index, block in enumerate(model.blocks):
                h = block(h, condition)
                if block_index == args.layer:
                    break

        h = h.float()
        pooled = h.mean(dim=1)
        feature_chunks.append(pooled.cpu())
        flat_dim = int(h.shape[1] * h.shape[2])
        batch_flat_sum = h.sum(dim=0).cpu().double()
        flat_sum = batch_flat_sum if flat_sum is None else flat_sum + batch_flat_sum
        flat_norms = h.flatten(start_dim=1).norm(dim=1)
        squared_norm_sum += float(h.square().sum().item())
        norm_sum += float(flat_norms.sum().item())

        selected = pair_indices[(pair_indices >= start) & (pair_indices < end)] - start
        if selected.size:
            pair_chunks.append(h[selected.tolist()].to(dtype=torch.float16).cpu())

    if flat_sum is None or flat_dim is None:
        raise RuntimeError("No features were extracted")
    pair_tokens = torch.cat(pair_chunks, dim=0)
    if pair_tokens.shape[0] != len(pair_indices):
        raise RuntimeError(
            f"Expected {len(pair_indices)} pair samples, got {pair_tokens.shape[0]}"
        )
    radial = finalize_flat_moments(
        n=x1_cpu.shape[0],
        flat_dim=flat_dim,
        flat_sum=flat_sum,
        squared_norm_sum=squared_norm_sum,
        norm_sum=norm_sum,
    )
    radial.update(sampled_flat_uniformity(pair_tokens, device))
    return torch.cat(feature_chunks, dim=0), radial


class VelocityAccumulator:
    def __init__(self) -> None:
        self.num_samples = 0
        self.num_elements = 0
        self.squared_error_sum = 0.0
        self.target_squared_sum = 0.0
        self.pred_squared_sum = 0.0
        self.dot_sum = 0.0
        self.sample_cosine_sum = 0.0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.float()
        target = target.float()
        error = prediction - target
        self.num_samples += prediction.shape[0]
        self.num_elements += prediction.numel()
        self.squared_error_sum += float(error.square().sum().item())
        self.target_squared_sum += float(target.square().sum().item())
        self.pred_squared_sum += float(prediction.square().sum().item())
        self.dot_sum += float((prediction * target).sum().item())
        pred_flat = prediction.flatten(start_dim=1)
        target_flat = target.flatten(start_dim=1)
        cosine = F.cosine_similarity(pred_flat, target_flat, dim=1, eps=1e-12)
        self.sample_cosine_sum += float(cosine.sum().item())

    def finalize(self) -> dict[str, float]:
        if self.num_samples == 0 or self.num_elements == 0:
            raise RuntimeError("Velocity accumulator is empty")
        return {
            "num_samples": int(self.num_samples),
            "mse": self.squared_error_sum / self.num_elements,
            "normalized_mse": self.squared_error_sum / max(self.target_squared_sum, 1e-12),
            "global_cosine": self.dot_sum
            / max(math.sqrt(self.pred_squared_sum * self.target_squared_sum), 1e-12),
            "sample_cosine_mean": self.sample_cosine_sum / self.num_samples,
            "target_mean_squared": self.target_squared_sum / self.num_elements,
            "prediction_mean_squared": self.pred_squared_sum / self.num_elements,
        }


def velocity_channels(prediction: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if prediction.shape[1] == reference.shape[1]:
        return prediction
    if prediction.shape[1] == reference.shape[1] * 2:
        return prediction[:, : reference.shape[1]]
    raise RuntimeError(
        f"Prediction channels {prediction.shape[1]} do not match latent channels "
        f"{reference.shape[1]} or twice that value"
    )


@torch.inference_mode()
def evaluate_velocity(
    model: torch.nn.Module,
    x1_cpu: torch.Tensor,
    x0_cpu: torch.Tensor,
    labels_np: np.ndarray,
    test_indices: np.ndarray,
    t_value: float,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    conditional = VelocityAccumulator()
    unconditional = VelocityAccumulator()

    for start in range(0, len(test_indices), args.batch_size):
        selected = test_indices[start : start + args.batch_size]
        x1 = x1_cpu[selected].to(device=device, non_blocking=True)
        x0 = x0_cpu[selected].to(device=device, non_blocking=True)
        labels = torch.from_numpy(labels_np[selected]).to(device=device, dtype=torch.long)
        xt = (1.0 - t_value) * x0 + t_value * x1
        target = x1 - x0
        t = torch.full((len(selected),), t_value, device=device, dtype=torch.float32)

        with amp_context(device, args.amp_dtype):
            pred_cond, _ = model(xt, t, labels, return_features=False)
            null_labels = torch.full_like(labels, args.num_classes)
            pred_null, _ = model(xt, t, null_labels, return_features=False)
        pred_cond = velocity_channels(pred_cond.float(), xt)
        pred_null = velocity_channels(pred_null.float(), xt)
        conditional.update(pred_cond, target)
        unconditional.update(pred_null, target)

    return {
        "conditional": conditional.finalize(),
        "unconditional": unconditional.finalize(),
    }


def make_matched_noise(
    x1_cpu: torch.Tensor,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Match the prior audit's per-batch CUDA RNG sequence."""
    generator = torch.Generator(device=device).manual_seed(seed)
    chunks = []
    for start in range(0, x1_cpu.shape[0], batch_size):
        end = min(start + batch_size, x1_cpu.shape[0])
        shape = x1_cpu[start:end].shape
        chunks.append(
            torch.randn(shape, generator=generator, device=device, dtype=x1_cpu.dtype).cpu()
        )
    return torch.cat(chunks, dim=0)


def _summary_rows(results: dict) -> list[dict]:
    rows = []
    for label, model in results.get("models", {}).items():
        for timestep, metrics in model.get("timesteps", {}).items():
            geometry = metrics["geometry"]
            radial = metrics["radial_angular"]
            velocity = metrics["velocity"]
            row = {
                "model": label,
                "method": model["method"],
                "replicate": model["replicate"],
                "t": float(timestep),
                "raw_erank": geometry["raw_erank"],
                "normalized_erank": geometry["normalized_erank"],
                "total_scatter": geometry["total_scatter"],
                "between_scatter": geometry["between_scatter"],
                "within_scatter": geometry["within_scatter"],
                "between_over_within": geometry["between_over_within"],
                "coding_rate_total": geometry["coding_rate_total"],
                "coding_rate_conditional": geometry["coding_rate_conditional"],
                "coding_rate_reduction": geometry["coding_rate_reduction"],
                "coding_rate_reduction_fraction": geometry[
                    "coding_rate_reduction_fraction"
                ],
                "token_mean_norm_mean": geometry["token_mean_norm_mean"],
                "flatten_norm_mean": radial["flatten_norm_mean"],
                "flatten_pairwise_sqdist_per_dim": radial[
                    "flatten_pairwise_sqdist_per_dim"
                ],
                "flatten_uniformity_sample": radial["flatten_uniformity_sample"],
                "normalized_pairwise_cosine": geometry["normalized_pairwise_cosine"],
                "conditional_velocity_mse": velocity["conditional"]["mse"],
                "conditional_velocity_nmse": velocity["conditional"]["normalized_mse"],
                "conditional_velocity_cosine": velocity["conditional"][
                    "sample_cosine_mean"
                ],
                "null_velocity_mse": velocity["unconditional"]["mse"],
                "null_velocity_nmse": velocity["unconditional"]["normalized_mse"],
                "null_velocity_cosine": velocity["unconditional"]["sample_cosine_mean"],
                "runtime_seconds": metrics["runtime_seconds"],
            }
            rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_tabular_outputs(results: dict, out_dir: Path) -> None:
    rows = _summary_rows(results)
    _write_csv(out_dir / "summary.csv", rows)

    aggregate_rows = []
    methods = sorted({row["method"] for row in rows})
    timesteps = sorted({row["t"] for row in rows})
    for method in methods:
        for timestep in timesteps:
            selected = [
                row for row in rows if row["method"] == method and row["t"] == timestep
            ]
            if not selected:
                continue
            aggregate = {"method": method, "t": timestep, "n_replicates": len(selected)}
            for metric in SUMMARY_METRICS:
                values = np.asarray([row[metric] for row in selected], dtype=np.float64)
                aggregate[f"{metric}_mean"] = float(values.mean())
                aggregate[f"{metric}_std"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else float("nan")
                )
            aggregate_rows.append(aggregate)
    _write_csv(out_dir / "aggregate.csv", aggregate_rows)

    by_key = {(row["replicate"], row["method"], row["t"]): row for row in rows}
    paired_rows = []
    for row in rows:
        if row["method"] == "baseline":
            continue
        baseline = by_key.get((row["replicate"], "baseline", row["t"]))
        if baseline is None:
            continue
        delta = {
            "replicate": row["replicate"],
            "method": row["method"],
            "reference": "baseline",
            "t": row["t"],
        }
        for metric in SUMMARY_METRICS:
            delta[f"delta_{metric}"] = row[metric] - baseline[metric]
        paired_rows.append(delta)
    _write_csv(out_dir / "paired_deltas.csv", paired_rows)


def main() -> None:
    args = parse_args()
    start_time = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timesteps = parse_csv_floats(args.timesteps)
    checkpoints = [(label, str(Path(path))) for label, path in args.checkpoint]

    labels_seen = set()
    checkpoint_records = []
    for label, path in checkpoints:
        if label in labels_seen:
            raise ValueError(f"Duplicate checkpoint label: {label}")
        labels_seen.add(label)
        method, replicate = model_identity(label)
        checkpoint_records.append(
            {"label": label, "method": method, "replicate": replicate, "path": path}
        )

    latent_dir = Path(args.latent_dir)
    latents = np.load(latent_dir / "latents.npy", mmap_mode="r")
    labels_all = np.asarray(np.load(latent_dir / "labels.npy", mmap_mode="r"))
    selected = select_balanced_indices(
        labels_all,
        args.num_classes,
        args.samples_per_class,
        args.seed,
        args.max_classes,
    )
    x1_cpu = torch.from_numpy(np.asarray(latents[selected], dtype=np.float32))
    labels_np = np.asarray(labels_all[selected], dtype=np.int64)
    train_idx_np, test_idx_np = make_probe_split(labels_np, args.train_frac, args.seed)
    pair_count = min(args.pair_sample_count, len(selected))
    pair_indices = np.sort(
        np.random.default_rng(args.pair_seed).choice(len(selected), pair_count, replace=False)
    )
    pair_index_hash = hashlib.sha256(pair_indices.astype(np.int64).tobytes()).hexdigest()

    signature_config = {
        "schema_version": 1,
        "latent_dir": str(latent_dir),
        "model_name": args.model_name,
        "num_classes": args.num_classes,
        "layer": args.layer,
        "timesteps": timesteps,
        "samples_per_class": args.samples_per_class,
        "max_classes": args.max_classes,
        "train_frac": args.train_frac,
        "batch_size": args.batch_size,
        "selection_seed": args.seed,
        "noise_seed": args.noise_seed,
        "noise_seed_rule": "base_plus_timestep_index",
        "pair_seed": args.pair_seed,
        "pair_sample_count": pair_count,
        "pair_index_sha256": pair_index_hash,
        "coding_eps": args.coding_eps,
        "amp_dtype": args.amp_dtype,
        "feature_conditioning": "unconditional_null",
        "velocity_conditioning": ["ground_truth_class", "unconditional_null"],
        "ground_truth_labels_passed_to_feature_forward": False,
        "checkpoints": checkpoint_records,
        "num_selected": int(len(selected)),
        "num_probe_train": int(len(train_idx_np)),
        "num_probe_test": int(len(test_idx_np)),
        "feature_pooling": "token_mean",
        "feature_forward": "early_exit_after_requested_block",
        "velocity_forward": "full_model_ema_checkpoint",
        "null_scatter_ratio_expectation": float(
            (len(np.unique(labels_np)) - 1)
            / (len(labels_np) - len(np.unique(labels_np)))
        ),
    }
    signature = config_signature(signature_config)
    partial_path = out_dir / "results.partial.json"
    if args.resume and partial_path.exists():
        results = json.loads(partial_path.read_text())
        if results.get("config_signature") != signature:
            raise RuntimeError(
                f"Existing partial output has a different configuration: {partial_path}"
            )
        results["models"] = OrderedDict(results.get("models", {}))
        print(f"[resume] loaded {len(results['models'])} model records", flush=True)
    else:
        results = {
            "config": signature_config,
            "config_signature": signature,
            "models": OrderedDict(),
        }

    print(
        f"[data] selected={len(selected)} test={len(test_idx_np)} "
        f"classes={len(np.unique(labels_np))} pair_samples={pair_count}",
        flush=True,
    )
    print(
        f"[audit] layer={args.layer} timesteps={timesteps} device={device} "
        f"amp={args.amp_dtype} coding_eps={args.coding_eps}",
        flush=True,
    )

    print("[noise] building matched CPU cache", flush=True)
    noise_cache = OrderedDict()
    for t_index, t_value in enumerate(timesteps):
        noise_cache[str(t_value)] = make_matched_noise(
            x1_cpu,
            args.batch_size,
            args.noise_seed + t_index,
            device,
        )
        print(
            f"[noise] t={t_value:g} seed={args.noise_seed + t_index} "
            f"shape={tuple(noise_cache[str(t_value)].shape)}",
            flush=True,
        )

    for record in checkpoint_records:
        label = record["label"]
        existing = results["models"].get(label)
        complete_times = set(existing.get("timesteps", {})) if existing else set()
        required_times = {str(t) for t in timesteps}
        if required_times.issubset(complete_times):
            print(f"[skip] completed model={label}", flush=True)
            continue

        checkpoint_path = Path(record["path"])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
        model_start = time.time()
        print(f"\n[model] {label} checkpoint={checkpoint_path}", flush=True)
        model = build_model(args, device)
        load_info = load_checkpoint_partial(model, str(checkpoint_path), device, args)
        if not load_info.get("copied_uncond_embedding"):
            raise RuntimeError(
                f"Checkpoint {checkpoint_path} did not provide a compatible null embedding"
            )
        model.eval()

        model_result = existing or {
            "method": record["method"],
            "replicate": record["replicate"],
            "checkpoint": str(checkpoint_path),
            "load_info": load_info,
            "timesteps": OrderedDict(),
        }
        model_result["load_info"] = load_info
        model_result["timesteps"] = OrderedDict(model_result.get("timesteps", {}))

        for t_value in timesteps:
            key = str(t_value)
            if key in model_result["timesteps"]:
                print(f"[skip] completed model={label} t={t_value:g}", flush=True)
                continue
            row_start = time.time()
            x0_cpu = noise_cache[key]
            features, radial = extract_unconditional_features_and_radial_stats(
                model,
                x1_cpu,
                x0_cpu,
                t_value,
                pair_indices,
                args,
                device,
            )
            geometry = compute_feature_metrics(
                features,
                labels_np,
                args.coding_eps,
                args.num_classes,
                device,
            )
            velocity = evaluate_velocity(
                model,
                x1_cpu,
                x0_cpu,
                labels_np,
                test_idx_np,
                t_value,
                args,
                device,
            )
            row = {
                "geometry": geometry,
                "radial_angular": radial,
                "velocity": velocity,
                "runtime_seconds": time.time() - row_start,
            }
            model_result["timesteps"][key] = row
            model_result["runtime_seconds"] = time.time() - model_start
            results["models"][label] = model_result
            partial_path.write_text(json.dumps(results, indent=2))
            write_tabular_outputs(results, out_dir)
            print(
                f"[result] model={label} t={t_value:g} "
                f"erank={geometry['raw_erank']:.2f} "
                f"R={geometry['coding_rate_total']:.3f} "
                f"deltaR={geometry['coding_rate_reduction']:.3f} "
                f"flat_d2/d={radial['flatten_pairwise_sqdist_per_dim']:.5f} "
                f"cond_nmse={velocity['conditional']['normalized_mse']:.5f} "
                f"seconds={row['runtime_seconds']:.1f}",
                flush=True,
            )
            del features

        model_result["runtime_seconds"] = time.time() - model_start
        results["models"][label] = model_result
        partial_path.write_text(json.dumps(results, indent=2))
        write_tabular_outputs(results, out_dir)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[timing] completed_models={len(results['models'])}/{len(checkpoint_records)} "
            f"elapsed_hours={(time.time() - start_time) / 3600:.2f}",
            flush=True,
        )

    results["runtime"] = {
        "this_invocation_seconds": time.time() - start_time,
        "completed_models": len(results["models"]),
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    write_tabular_outputs(results, out_dir)
    (out_dir / "DONE.txt").write_text(
        f"completed_at_unix={time.time()}\nmodels={len(results['models'])}\n"
    )
    print(f"[done] results={results_path}")
    print(f"[done] summary={out_dir / 'summary.csv'}")
    print(f"[done] aggregate={out_dir / 'aggregate.csv'}")
    print(f"[done] paired_deltas={out_dir / 'paired_deltas.csv'}")


if __name__ == "__main__":
    main()
