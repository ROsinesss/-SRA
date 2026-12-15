#!/usr/bin/env python3
"""Run a balanced-label permutation audit for Places365 coding-rate reduction.

The SiT forward always receives the classifier-free-guidance null label.
Ground-truth Places365 labels are used only after feature extraction. Each
permutation randomly repartitions the same feature rows into equally sized
groups, preserving the exact 32-samples-per-class design by construction.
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
    parse_checkpoint_arg,
    parse_csv_floats,
    select_balanced_indices,
)
from scripts.places365_official_sit.analyze_places365_theory_diagnostics import (
    config_signature,
    effective_rank_from_eigenvalues,
    make_matched_noise,
    model_identity,
)


SUMMARY_METRICS = (
    "normalized_erank",
    "coding_rate_total",
    "true_conditional_rate",
    "true_rate_reduction",
    "true_rate_reduction_fraction",
    "permuted_conditional_rate_mean",
    "permuted_conditional_rate_std",
    "permuted_rate_reduction_mean",
    "permuted_rate_reduction_std",
    "permuted_rate_reduction_fraction_mean",
    "excess_rate_reduction",
    "excess_rate_reduction_fraction_of_total",
    "excess_standardized_by_permutation_sd",
    "empirical_upper_tail_p",
)

AGGREGATE_METRICS = tuple(
    metric
    for metric in SUMMARY_METRICS
    if metric not in {"excess_standardized_by_permutation_sd", "empirical_upper_tail_p"}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", default="data/places365_train_latents_official_hflip")
    parser.add_argument(
        "--out_dir",
        default="results/places365_block2_coding_rate_permutation_p0_complete",
    )
    parser.add_argument("--model_name", choices=sorted(MODEL_REGISTRY), default="SiT-B/2")
    parser.add_argument("--num_classes", type=int, default=365)
    parser.add_argument("--input_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--class_dropout_prob", type=float, default=0.1)
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--timesteps", default="0,0.25,0.5,0.75,0.999")
    parser.add_argument("--samples_per_class", type=int, default=32)
    parser.add_argument("--max_classes", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_seed", type=int, default=1234)
    parser.add_argument("--zero_noise_seed", type=int, default=4321)
    parser.add_argument("--permutation_seed", type=int, default=2028)
    parser.add_argument("--num_permutations", type=int, default=20)
    parser.add_argument("--permutation_batch_size", type=int, default=4)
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

    timesteps = parse_csv_floats(args.timesteps)
    if not timesteps or any(t < 0.0 or t > 1.0 for t in timesteps):
        parser.error("--timesteps must contain values in [0, 1]")
    if len({_time_key(t) for t in timesteps}) != len(timesteps):
        parser.error("--timesteps must not contain duplicates")
    if args.samples_per_class < 2:
        parser.error("--samples_per_class must be at least 2")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.num_permutations < 2:
        parser.error("--num_permutations must be at least 2")
    if args.permutation_batch_size < 1:
        parser.error("--permutation_batch_size must be positive")
    if args.coding_eps <= 0:
        parser.error("--coding_eps must be positive")
    return args


def _time_key(value: float) -> str:
    return format(float(value), ".12g")


def noise_seed_map(
    timesteps: list[float], positive_base_seed: int, zero_seed: int
) -> OrderedDict[str, int]:
    """Keep positive-time seeds matched when a separate t=0 control is added."""
    mapping: OrderedDict[str, int] = OrderedDict()
    positive_index = 0
    for timestep in timesteps:
        key = _time_key(timestep)
        if math.isclose(timestep, 0.0, abs_tol=1e-12):
            mapping[key] = int(zero_seed)
        else:
            mapping[key] = int(positive_base_seed + positive_index)
            positive_index += 1
    return mapping


def balanced_true_groups(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    class_ids, counts = np.unique(labels, return_counts=True)
    if len(class_ids) < 2:
        raise ValueError("At least two classes are required")
    if not np.all(counts == counts[0]):
        raise ValueError(f"Class counts must be balanced, got {counts.tolist()}")
    order = np.argsort(labels, kind="stable")
    groups = order.reshape(len(class_ids), int(counts[0])).astype(np.int64)
    return class_ids.astype(np.int64), groups


def make_balanced_permutation_groups(
    num_samples: int,
    num_classes: int,
    samples_per_class: int,
    num_permutations: int,
    seed: int,
) -> np.ndarray:
    if num_samples != num_classes * samples_per_class:
        raise ValueError(
            f"Expected {num_classes}*{samples_per_class}={num_classes * samples_per_class} "
            f"samples, got {num_samples}"
        )
    rng = np.random.default_rng(seed)
    groups = np.empty(
        (num_permutations, num_classes, samples_per_class), dtype=np.int64
    )
    for index in range(num_permutations):
        groups[index] = rng.permutation(num_samples).reshape(
            num_classes, samples_per_class
        )
    return groups


def _total_coding_rate(normalized_features: torch.Tensor, eps: float) -> float:
    n, d = normalized_features.shape
    alpha = d / (n * eps**2)
    if n <= d:
        gram = normalized_features @ normalized_features.T
    else:
        gram = normalized_features.T @ normalized_features
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    return float((0.5 * torch.log1p(alpha * eigenvalues).sum()).item())


def balanced_conditional_rates(
    normalized_features: torch.Tensor,
    grouped_indices: np.ndarray,
    eps: float,
    permutation_batch_size: int,
) -> np.ndarray:
    """Compute class-conditional rates for one or more balanced partitions."""
    groups = np.asarray(grouped_indices, dtype=np.int64)
    if groups.ndim == 2:
        groups = groups[None, ...]
    if groups.ndim != 3:
        raise ValueError("grouped_indices must have shape [P, C, S] or [C, S]")

    num_partitions, _, samples_per_class = groups.shape
    _, feature_dim = normalized_features.shape
    alpha = feature_dim / (samples_per_class * eps**2)
    rates: list[torch.Tensor] = []
    for start in range(0, num_partitions, permutation_batch_size):
        indices = torch.from_numpy(groups[start : start + permutation_batch_size]).to(
            device=normalized_features.device, dtype=torch.long
        )
        grouped = normalized_features[indices]
        grams = grouped @ grouped.transpose(-1, -2)
        eigenvalues = torch.linalg.eigvalsh(grams).clamp_min(0)
        class_rates = 0.5 * torch.log1p(alpha * eigenvalues).sum(dim=-1)
        rates.append(class_rates.mean(dim=-1).cpu())
        del grouped, grams, eigenvalues
    return torch.cat(rates).numpy().astype(np.float64, copy=False)


def coding_rate_permutation_audit(
    features_cpu: torch.Tensor,
    true_groups: np.ndarray,
    permutation_groups: np.ndarray,
    eps: float,
    permutation_batch_size: int,
    device: torch.device,
) -> dict:
    features = features_cpu.to(device=device, dtype=torch.float32)
    normalized = F.normalize(features, p=2, dim=1)
    total_rate = _total_coding_rate(normalized, eps)
    true_conditional = float(
        balanced_conditional_rates(
            normalized, true_groups, eps, permutation_batch_size
        )[0]
    )
    permuted_conditional = balanced_conditional_rates(
        normalized, permutation_groups, eps, permutation_batch_size
    )

    true_reduction = total_rate - true_conditional
    permuted_reduction = total_rate - permuted_conditional
    permuted_mean = float(permuted_reduction.mean())
    permuted_std = float(permuted_reduction.std(ddof=1)) if len(permuted_reduction) > 1 else 0.0
    excess = float(true_reduction - permuted_mean)
    empirical_p = float(
        (1 + np.count_nonzero(permuted_reduction >= true_reduction))
        / (len(permuted_reduction) + 1)
    )

    centered = normalized - normalized.mean(dim=0, keepdim=True)
    centered_eigenvalues = torch.linalg.eigvalsh(centered.T @ centered).clamp_min(0)
    normalized_erank = effective_rank_from_eigenvalues(centered_eigenvalues)

    total_scale = max(abs(total_rate), 1e-12)
    return {
        "num_samples": int(normalized.shape[0]),
        "feature_dim": int(normalized.shape[1]),
        "normalized_erank": float(normalized_erank),
        "coding_eps": float(eps),
        "coding_rate_total": float(total_rate),
        "true_conditional_rate": float(true_conditional),
        "true_rate_reduction": float(true_reduction),
        "true_rate_reduction_fraction": float(true_reduction / total_scale),
        "permuted_conditional_rates": permuted_conditional.tolist(),
        "permuted_rate_reductions": permuted_reduction.tolist(),
        "permuted_conditional_rate_mean": float(permuted_conditional.mean()),
        "permuted_conditional_rate_std": float(
            permuted_conditional.std(ddof=1) if len(permuted_conditional) > 1 else 0.0
        ),
        "permuted_rate_reduction_mean": permuted_mean,
        "permuted_rate_reduction_std": permuted_std,
        "permuted_rate_reduction_fraction_mean": float(permuted_mean / total_scale),
        "excess_rate_reduction": excess,
        "excess_rate_reduction_fraction_of_total": float(excess / total_scale),
        "excess_standardized_by_permutation_sd": float(
            excess / permuted_std if permuted_std > 0 else float("nan")
        ),
        "empirical_upper_tail_p": empirical_p,
        "empirical_p_resolution": float(1.0 / (len(permuted_reduction) + 1)),
        "num_permutations": int(len(permuted_reduction)),
    }


@torch.inference_mode()
def extract_unconditional_features(
    model: torch.nn.Module,
    x1_cpu: torch.Tensor,
    x0_cpu: torch.Tensor,
    t_value: float,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    if not 0 <= args.layer < model.depth:
        raise ValueError(f"layer={args.layer} is outside [0, {model.depth - 1}]")

    chunks = []
    for start in range(0, x1_cpu.shape[0], args.batch_size):
        end = min(start + args.batch_size, x1_cpu.shape[0])
        x1 = x1_cpu[start:end].to(device=device, non_blocking=True)
        x0 = x0_cpu[start:end].to(device=device, non_blocking=True)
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
        chunks.append(h.float().mean(dim=1).cpu())
    return torch.cat(chunks, dim=0)


def _summary_rows(results: dict) -> list[dict]:
    rows = []
    for label, model in results.get("models", {}).items():
        for timestep, record in model.get("timesteps", {}).items():
            metrics = record["metrics"]
            row = {
                "model": label,
                "method": model["method"],
                "replicate": model["replicate"],
                "t": float(timestep),
                "noise_seed": int(record["noise_seed"]),
            }
            row.update({metric: metrics[metric] for metric in SUMMARY_METRICS})
            row["num_permutations"] = metrics["num_permutations"]
            row["runtime_seconds"] = record["runtime_seconds"]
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
            for metric in AGGREGATE_METRICS:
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
        for metric in AGGREGATE_METRICS:
            delta[f"delta_{metric}"] = row[metric] - baseline[metric]
        paired_rows.append(delta)
    _write_csv(out_dir / "paired_deltas.csv", paired_rows)

    draw_rows = []
    for label, model in results.get("models", {}).items():
        for timestep, record in model.get("timesteps", {}).items():
            metrics = record["metrics"]
            for draw_index, (conditional, reduction) in enumerate(
                zip(
                    metrics["permuted_conditional_rates"],
                    metrics["permuted_rate_reductions"],
                )
            ):
                draw_rows.append(
                    {
                        "model": label,
                        "method": model["method"],
                        "replicate": model["replicate"],
                        "t": float(timestep),
                        "permutation_index": draw_index,
                        "permuted_conditional_rate": conditional,
                        "permuted_rate_reduction": reduction,
                    }
                )
    _write_csv(out_dir / "permutation_draws.csv", draw_rows)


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
    timestep_noise_seeds = noise_seed_map(
        timesteps, args.noise_seed, args.zero_noise_seed
    )
    checkpoints = [(label, str(Path(path))) for label, path in args.checkpoint]

    seen_labels = set()
    checkpoint_records = []
    for label, path in checkpoints:
        if label in seen_labels:
            raise ValueError(f"Duplicate checkpoint label: {label}")
        seen_labels.add(label)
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
    class_ids, true_groups = balanced_true_groups(labels_np)
    permutation_groups = make_balanced_permutation_groups(
        len(selected),
        len(class_ids),
        true_groups.shape[1],
        args.num_permutations,
        args.permutation_seed,
    )
    true_group_hash = hashlib.sha256(true_groups.tobytes()).hexdigest()
    permutation_hash = hashlib.sha256(permutation_groups.tobytes()).hexdigest()

    signature_config = {
        "schema_version": 1,
        "analysis": "balanced_label_permutation_coding_rate",
        "latent_dir": str(latent_dir),
        "model_name": args.model_name,
        "num_classes_requested": args.num_classes,
        "num_classes_selected": int(len(class_ids)),
        "class_ids": class_ids.tolist(),
        "layer": args.layer,
        "timesteps": timesteps,
        "samples_per_class": int(true_groups.shape[1]),
        "max_classes": args.max_classes,
        "batch_size": args.batch_size,
        "selection_seed": args.seed,
        "positive_time_noise_seed_base": args.noise_seed,
        "zero_time_noise_seed": args.zero_noise_seed,
        "noise_seed_map": timestep_noise_seeds,
        "permutation_seed": args.permutation_seed,
        "num_permutations": args.num_permutations,
        "permutation_batch_size": args.permutation_batch_size,
        "true_group_index_sha256": true_group_hash,
        "permutation_group_index_sha256": permutation_hash,
        "coding_eps": args.coding_eps,
        "amp_dtype": args.amp_dtype,
        "feature_conditioning": "unconditional_null",
        "ground_truth_labels_passed_to_feature_forward": False,
        "permutation_preserves_class_counts": True,
        "feature_pooling": "token_mean",
        "feature_forward": "early_exit_after_requested_block",
        "checkpoints": checkpoint_records,
        "num_selected": int(len(selected)),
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
        f"[data] selected={len(selected)} classes={len(class_ids)} "
        f"samples_per_class={true_groups.shape[1]}",
        flush=True,
    )
    print(
        f"[audit] layer={args.layer} timesteps={timesteps} "
        f"permutations={args.num_permutations} device={device} amp={args.amp_dtype}",
        flush=True,
    )
    print(
        f"[matched] true_group_sha256={true_group_hash} "
        f"permutation_group_sha256={permutation_hash}",
        flush=True,
    )

    print("[noise] building matched CPU cache", flush=True)
    noise_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
    for timestep in timesteps:
        key = _time_key(timestep)
        noise_cache[key] = make_matched_noise(
            x1_cpu, args.batch_size, timestep_noise_seeds[key], device
        )
        print(
            f"[noise] t={timestep:g} seed={timestep_noise_seeds[key]} "
            f"shape={tuple(noise_cache[key].shape)}",
            flush=True,
        )

    for record in checkpoint_records:
        label = record["label"]
        existing = results["models"].get(label)
        complete_times = set(existing.get("timesteps", {})) if existing else set()
        required_times = {_time_key(t) for t in timesteps}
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

        for timestep in timesteps:
            key = _time_key(timestep)
            if key in model_result["timesteps"]:
                print(f"[skip] completed model={label} t={timestep:g}", flush=True)
                continue
            row_start = time.time()
            features = extract_unconditional_features(
                model,
                x1_cpu,
                noise_cache[key],
                timestep,
                args,
                device,
            )
            metrics = coding_rate_permutation_audit(
                features,
                true_groups,
                permutation_groups,
                args.coding_eps,
                args.permutation_batch_size,
                device,
            )
            record_result = {
                "noise_seed": timestep_noise_seeds[key],
                "metrics": metrics,
                "runtime_seconds": time.time() - row_start,
            }
            model_result["timesteps"][key] = record_result
            model_result["runtime_seconds"] = time.time() - model_start
            results["models"][label] = model_result
            partial_path.write_text(json.dumps(results, indent=2))
            write_tabular_outputs(results, out_dir)
            print(
                f"[result] model={label} t={timestep:g} "
                f"R={metrics['coding_rate_total']:.3f} "
                f"true_deltaR={metrics['true_rate_reduction']:.3f} "
                f"perm_deltaR={metrics['permuted_rate_reduction_mean']:.3f} "
                f"excess={metrics['excess_rate_reduction']:.3f} "
                f"p={metrics['empirical_upper_tail_p']:.4f} "
                f"seconds={record_result['runtime_seconds']:.1f}",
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
    print(f"[done] permutation_draws={out_dir / 'permutation_draws.csv'}")


if __name__ == "__main__":
    main()
