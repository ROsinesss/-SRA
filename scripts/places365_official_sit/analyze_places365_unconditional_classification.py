#!/usr/bin/env python3
"""Audit class separability of unconditional Places365 SiT block features.

Ground-truth Places365 labels are used only to select balanced samples, create
the held-out probe split, and score the probes. Every SiT forward pass receives
the classifier-free-guidance null label, so the probe cannot read the supplied
class condition. The script computes effective rank, scatter decomposition,
nearest-centroid accuracy, and deterministic ridge linear-probe accuracy.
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


METRIC_NAMES = (
    "erank",
    "between_scatter",
    "within_scatter",
    "between_over_within",
    "ncc_top1",
    "ridge_top1",
    "ridge_top5",
    "ridge_macro_top1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", default="data/places365_train_latents_official_hflip")
    parser.add_argument(
        "--out_dir",
        default="results/places365_block2_unconditional_classification_9ckpt",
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
    parser.add_argument("--amp_dtype", choices=["none", "bf16", "fp16"], default="bf16")
    parser.add_argument("--ckpt_key", choices=["auto", "ema", "model"], default="auto")
    parser.add_argument("--ridge_alphas", default="0.001,0.01,0.1")
    parser.add_argument("--primary_ridge_alpha", type=float, default=0.01)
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
    alphas = parse_csv_floats(args.ridge_alphas)
    if not alphas or any(alpha <= 0 for alpha in alphas):
        parser.error("--ridge_alphas must contain positive values")
    if not any(math.isclose(args.primary_ridge_alpha, alpha) for alpha in alphas):
        parser.error("--primary_ridge_alpha must be listed in --ridge_alphas")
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


@torch.inference_mode()
def extract_unconditional_features(
    model: torch.nn.Module,
    x1_cpu: torch.Tensor,
    t_value: float,
    t_index: int,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    """Return token-mean features while never passing ground-truth labels."""
    if not 0 <= args.layer < model.depth:
        raise ValueError(f"layer={args.layer} is outside [0, {model.depth - 1}]")

    generator = torch.Generator(device=device).manual_seed(args.noise_seed + t_index)
    features = []
    for start in range(0, x1_cpu.shape[0], args.batch_size):
        end = min(start + args.batch_size, x1_cpu.shape[0])
        x1 = x1_cpu[start:end].to(device=device, non_blocking=True)
        x0 = torch.randn(x1.shape, generator=generator, device=device, dtype=x1.dtype)
        xt = (1.0 - t_value) * x0 + t_value * x1
        t = torch.full((end - start,), t_value, device=device, dtype=torch.float32)
        y_null = torch.full(
            (end - start,), args.num_classes, device=device, dtype=torch.long
        )

        with amp_context(device, args.amp_dtype):
            h = model.x_embedder(xt) + model.pos_embed
            condition = model.t_embedder(t) + model.y_embedder(y_null, train=False)
            for block_index, block in enumerate(model.blocks):
                h = block(h, condition)
                if block_index == args.layer:
                    break
        features.append(h.float().mean(dim=1).cpu())

    return torch.cat(features, dim=0)


def _classification_accuracy(
    scores: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
) -> dict[str, float]:
    pred = scores.argmax(dim=1)
    correct = pred.eq(y_test)
    top1 = correct.float().mean()
    k = min(5, scores.shape[1])
    top5 = scores.topk(k, dim=1).indices.eq(y_test[:, None]).any(dim=1).float().mean()
    counts = torch.bincount(y_test, minlength=num_classes).clamp_min(1)
    correct_by_class = torch.bincount(y_test[correct], minlength=num_classes)
    macro = (correct_by_class.float() / counts.float()).mean()
    return {
        "top1": float(top1.item()),
        "top5": float(top5.item()),
        "macro_top1": float(macro.item()),
    }


def _ridge_probes(
    features: torch.Tensor,
    labels: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    alphas: list[float],
    num_classes: int,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    x_train = features[train_idx]
    x_test = features[test_idx]
    y_train = labels[train_idx]
    y_test = labels[test_idx]

    mean = x_train.mean(dim=0, keepdim=True)
    scale = x_train.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale

    gram = x_train.T @ x_train
    target = torch.nn.functional.one_hot(y_train, num_classes=num_classes).float()
    rhs = x_train.T @ target
    eigvals, eigvecs = torch.linalg.eigh(gram)
    eigvals = eigvals.clamp_min(0)
    projected_rhs = eigvecs.T @ rhs

    ridge_results = OrderedDict()
    n_train = x_train.shape[0]
    for alpha in alphas:
        absolute_alpha = float(alpha) * n_train
        weights = eigvecs @ (projected_rhs / (eigvals + absolute_alpha)[:, None])
        scores = x_test @ weights
        row = _classification_accuracy(scores, y_test, num_classes)
        row["relative_alpha"] = float(alpha)
        row["absolute_alpha"] = absolute_alpha
        ridge_results[f"{alpha:g}"] = row

    class_sums = torch.zeros(
        (num_classes, x_train.shape[1]), device=x_train.device, dtype=x_train.dtype
    )
    class_sums.index_add_(0, y_train, x_train)
    class_counts = torch.bincount(y_train, minlength=num_classes).clamp_min(1).float()
    centroids = class_sums / class_counts[:, None]
    x2 = (x_test * x_test).sum(dim=1, keepdim=True)
    c2 = (centroids * centroids).sum(dim=1)[None, :]
    distances = x2 + c2 - 2.0 * (x_test @ centroids.T)
    ncc_scores = -distances
    ncc = _classification_accuracy(ncc_scores, y_test, num_classes)
    return ridge_results, ncc


@torch.inference_mode()
def compute_metrics(
    features_cpu: torch.Tensor,
    labels_np: np.ndarray,
    train_idx_np: np.ndarray,
    test_idx_np: np.ndarray,
    alphas: list[float],
    primary_alpha: float,
    num_classes: int,
    device: torch.device,
) -> dict:
    features = features_cpu.to(device=device, dtype=torch.float32)
    labels = torch.from_numpy(labels_np).to(device=device, dtype=torch.long)
    train_idx = torch.from_numpy(train_idx_np).to(device=device, dtype=torch.long)
    test_idx = torch.from_numpy(test_idx_np).to(device=device, dtype=torch.long)

    mean = features.mean(dim=0, keepdim=True)
    centered = features - mean
    covariance_gram = centered.T @ centered
    eigenvalues = torch.linalg.eigvalsh(covariance_gram).clamp_min(0)
    singular_values = eigenvalues.sqrt()
    probabilities = singular_values / singular_values.sum().clamp_min(1e-12)
    probabilities = probabilities[probabilities > 1e-12]
    erank = torch.exp(-(probabilities * probabilities.log()).sum())

    class_sums = torch.zeros(
        (num_classes, features.shape[1]), device=device, dtype=features.dtype
    )
    class_sums.index_add_(0, labels, features)
    class_counts = torch.bincount(labels, minlength=num_classes).clamp_min(1).float()
    class_means = class_sums / class_counts[:, None]
    within = ((features - class_means[labels]) ** 2).sum() / features.shape[0]
    between = (class_counts[:, None] * (class_means - mean) ** 2).sum() / features.shape[0]
    total = (centered * centered).sum() / features.shape[0]

    ridge, ncc = _ridge_probes(
        features, labels, train_idx, test_idx, alphas, num_classes
    )
    primary_key = next(key for key in ridge if math.isclose(float(key), primary_alpha))
    primary = ridge[primary_key]
    return {
        "num_samples": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
        "erank": float(erank.item()),
        "total_scatter": float(total.item()),
        "within_scatter": float(within.item()),
        "between_scatter": float(between.item()),
        "scatter_decomposition_relative_error": float(
            abs((total - within - between).item()) / max(abs(total.item()), 1e-12)
        ),
        "between_over_within": float((between / within.clamp_min(1e-12)).item()),
        "ncc": ncc,
        "ridge": ridge,
        "primary_ridge_alpha": float(primary_alpha),
        "ridge_top1": primary["top1"],
        "ridge_top5": primary["top5"],
        "ridge_macro_top1": primary["macro_top1"],
        "ncc_top1": ncc["top1"],
    }


def _summary_rows(results: dict) -> list[dict]:
    rows = []
    for label, model in results["models"].items():
        for timestep, metrics in model["timesteps"].items():
            rows.append(
                {
                    "model": label,
                    "method": model["method"],
                    "replicate": model["replicate"],
                    "t": float(timestep),
                    "conditioning": "unconditional_null",
                    "num_samples": metrics["num_samples"],
                    "erank": metrics["erank"],
                    "total_scatter": metrics["total_scatter"],
                    "within_scatter": metrics["within_scatter"],
                    "between_scatter": metrics["between_scatter"],
                    "between_over_within": metrics["between_over_within"],
                    "ncc_top1": metrics["ncc_top1"],
                    "ridge_top1": metrics["ridge_top1"],
                    "ridge_top5": metrics["ridge_top5"],
                    "ridge_macro_top1": metrics["ridge_macro_top1"],
                    "runtime_seconds": metrics["runtime_seconds"],
                }
            )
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
            for metric in METRIC_NAMES:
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
        for metric in METRIC_NAMES:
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
    alphas = parse_csv_floats(args.ridge_alphas)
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

    signature_config = {
        "schema_version": 1,
        "latent_dir": str(Path(args.latent_dir)),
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
        "amp_dtype": args.amp_dtype,
        "ridge_alphas": alphas,
        "primary_ridge_alpha": args.primary_ridge_alpha,
        "conditioning": "unconditional_null",
        "ground_truth_labels_passed_to_model": False,
        "checkpoints": checkpoint_records,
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
        print(f"[resume] loaded {len(results['models'])} completed models from {partial_path}")
    else:
        results = {
            "config": signature_config,
            "config_signature": signature,
            "models": OrderedDict(),
        }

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
    results["config"].update(
        {
            "num_selected": int(len(selected)),
            "num_probe_train": int(len(train_idx_np)),
            "num_probe_test": int(len(test_idx_np)),
            "top1_chance": 1.0 / len(np.unique(labels_np)),
            "top5_chance": min(5, len(np.unique(labels_np))) / len(np.unique(labels_np)),
            "feature_pooling": "token_mean",
            "feature_forward": "early_exit_after_requested_block",
        }
    )
    print(
        f"[data] selected={len(selected)} classes={len(np.unique(labels_np))} "
        f"train={len(train_idx_np)} test={len(test_idx_np)}",
        flush=True,
    )
    print(
        f"[audit] layer={args.layer} timesteps={timesteps} conditioning=null({args.num_classes}) "
        f"device={device} amp={args.amp_dtype}",
        flush=True,
    )

    completed_at_start = len(results["models"])
    for model_index, record in enumerate(checkpoint_records):
        label = record["label"]
        if label in results["models"]:
            print(f"[skip] completed model={label}")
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
                f"Checkpoint {checkpoint_path} did not provide a compatible null-label embedding."
            )
        model.eval()

        model_result = {
            "method": record["method"],
            "replicate": record["replicate"],
            "checkpoint": str(checkpoint_path),
            "load_info": load_info,
            "timesteps": OrderedDict(),
        }
        for t_index, t_value in enumerate(timesteps):
            row_start = time.time()
            features = extract_unconditional_features(
                model, x1_cpu, t_value, t_index, args, device
            )
            metrics = compute_metrics(
                features,
                labels_np,
                train_idx_np,
                test_idx_np,
                alphas,
                args.primary_ridge_alpha,
                args.num_classes,
                device,
            )
            metrics["runtime_seconds"] = time.time() - row_start
            model_result["timesteps"][str(t_value)] = metrics
            print(
                f"[result] model={label} t={t_value:g} erank={metrics['erank']:.2f} "
                f"ridge_top1={metrics['ridge_top1']:.4f} "
                f"ridge_top5={metrics['ridge_top5']:.4f} "
                f"B/W={metrics['between_over_within']:.5f} "
                f"seconds={metrics['runtime_seconds']:.1f}",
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

        completed_now = len(results["models"]) - completed_at_start
        elapsed_now = time.time() - start_time
        remaining = len(checkpoint_records) - len(results["models"])
        eta_seconds = remaining * elapsed_now / max(completed_now, 1)
        print(
            f"[timing] completed={len(results['models'])}/{len(checkpoint_records)} "
            f"elapsed_hours={elapsed_now / 3600:.2f} eta_hours={eta_seconds / 3600:.2f}",
            flush=True,
        )

    results["runtime"] = {
        "this_invocation_seconds": time.time() - start_time,
        "completed_models": len(results["models"]),
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    write_tabular_outputs(results, out_dir)
    print(f"[done] results={results_path}")
    print(f"[done] summary={out_dir / 'summary.csv'}")
    print(f"[done] aggregate={out_dir / 'aggregate.csv'}")
    print(f"[done] paired_deltas={out_dir / 'paired_deltas.csv'}")


if __name__ == "__main__":
    main()
