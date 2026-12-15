#!/usr/bin/env python3
"""Post-hoc loss-ratio audit for fixed-lambda Places365 MCRR checkpoints.

This is not a reconstruction of the original training log. It evaluates the
saved training model and saved MCRR EMA-Gram state on identical deterministic
micro-batches for each checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from losses.mcr2 import MCR2DiffusionLoss
from scripts.places365_official_sit.train_places365_finetune_cached_latents import (
    MODEL_REGISTRY,
    velocity_channels,
)


def parse_checkpoint(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("checkpoint must be LABEL=/path/to/checkpoint.pt")
    label, path = text.split("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("checkpoint label and path must be non-empty")
    return label.strip(), path.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--expected_step", type=int, default=70440)
    parser.add_argument("--expected_seed", type=int, default=0)
    parser.add_argument("--num_batches", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--audit_seed", type=int, default=42)
    parser.add_argument("--num_classes", type=int, default=365)
    parser.add_argument("--input_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--class_dropout_prob", type=float, default=0.1)
    parser.add_argument("--mcrr_eps", type=float, default=0.5)
    parser.add_argument("--mcrr_ema_beta", type=float, default=0.99)
    parser.add_argument(
        "--require_recorded_seed",
        action="store_true",
        help="Fail when a historical checkpoint does not record args.seed.",
    )
    return parser.parse_args()


def saved_arg(saved: object, name: str, default=None):
    if isinstance(saved, dict):
        return saved.get(name, default)
    return getattr(saved, name, default)


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return mean, std


def state_to_cpu(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def checkpoint_metadata(
    label: str,
    path: str,
    checkpoint: dict,
    args: argparse.Namespace,
) -> dict:
    saved = checkpoint.get("args")
    saved_seed = saved_arg(saved, "seed")
    metadata = {
        "label": label,
        "path": path,
        "step": int(checkpoint.get("step", -1)),
        "epoch": int(checkpoint.get("epoch", -1)),
        "model": saved_arg(saved, "model", "SiT-B/2"),
        "seed": int(saved_seed) if saved_seed is not None else None,
        "expected_seed": args.expected_seed,
        "seed_status": (
            "recorded_in_checkpoint"
            if saved_seed is not None
            else "missing_assumed_from_run_provenance"
        ),
        "max_steps": int(saved_arg(saved, "max_steps", -1)),
        "loss_type": saved_arg(saved, "loss_type"),
        "lambda": float(saved_arg(saved, "loss_weight", float("nan"))),
        "feature_layer": int(saved_arg(saved, "feature_layer", -1)),
        "pool_mode": saved_arg(saved, "pool_mode", "avg") or "avg",
        "budget_mode": saved_arg(saved, "mcrr_budget_mode", "fixed"),
        "budget_ratio": float(saved_arg(saved, "mcrr_budget_ratio", 0.5)),
        "lambda_max": float(saved_arg(saved, "mcrr_lambda_max", 0.0)),
    }
    errors = []
    if metadata["step"] != args.expected_step:
        errors.append(f"step={metadata['step']} expected={args.expected_step}")
    if metadata["max_steps"] != args.expected_step:
        errors.append(f"max_steps={metadata['max_steps']} expected={args.expected_step}")
    if metadata["seed"] is None and args.require_recorded_seed:
        errors.append("seed is not recorded in checkpoint metadata")
    elif metadata["seed"] is not None and metadata["seed"] != args.expected_seed:
        errors.append(f"seed={metadata['seed']} expected={args.expected_seed}")
    if metadata["loss_type"] != "mcrr":
        errors.append(f"loss_type={metadata['loss_type']!r} expected='mcrr'")
    if metadata["feature_layer"] != 2:
        errors.append(f"feature_layer={metadata['feature_layer']} expected=2")
    if metadata["pool_mode"] != "avg":
        errors.append(f"pool_mode={metadata['pool_mode']!r} expected='avg'")
    if metadata["budget_mode"] != "fixed":
        errors.append(f"budget_mode={metadata['budget_mode']!r} expected='fixed'")
    if not math.isfinite(metadata["lambda"]) or metadata["lambda"] <= 0:
        errors.append(f"invalid lambda={metadata['lambda']}")
    if errors:
        raise RuntimeError(f"checkpoint metadata mismatch for {label}: " + "; ".join(errors))
    if metadata["seed"] is None:
        print(
            f"[warning] label={label} checkpoint does not record args.seed; "
            f"expected_seed={args.expected_seed} is retained only as run provenance",
            flush=True,
        )
    return metadata


def audit_one(
    label: str,
    path: str,
    args: argparse.Namespace,
    latents: np.ndarray,
    labels: np.ndarray,
    selected: np.ndarray,
    device: torch.device,
) -> dict:
    print(f"[audit] loading label={label} path={path}", flush=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"checkpoint is not a dict: {path}")
    metadata = checkpoint_metadata(label, path, checkpoint, args)

    model_name = metadata["model"]
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f"unsupported model={model_name!r}")
    model = MODEL_REGISTRY[model_name](
        input_size=args.input_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        class_dropout_prob=args.class_dropout_prob,
        learn_sigma=True,
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.train()

    lambda_max = metadata["lambda_max"] if metadata["lambda_max"] > 0 else None
    criterion = MCR2DiffusionLoss(
        lambda_=metadata["lambda"],
        eps=args.mcrr_eps,
        normalize=True,
        pool_mode=metadata["pool_mode"],
        feature_dim=model.hidden_size,
        ema_beta=args.mcrr_ema_beta,
        budget_mode=metadata["budget_mode"],
        budget_ratio=metadata["budget_ratio"],
        lambda_max=lambda_max,
    ).to(device)
    criterion_state = checkpoint.get("criterion")
    if not isinstance(criterion_state, dict) or "mcr2.gram_ema" not in criterion_state:
        raise RuntimeError(f"checkpoint lacks saved MCRR EMA-Gram state: {path}")
    load_result = criterion.load_state_dict(criterion_state, strict=False)
    base_criterion_state = state_to_cpu(criterion.state_dict())

    observed: dict[str, list[float]] = {
        "loss_total": [],
        "loss_diff": [],
        "loss_disp": [],
        "coding_rate": [],
        "lambda_eff": [],
        "reg_to_diff": [],
        "regularizer_abs": [],
    }
    with torch.no_grad():
        for batch_index in range(args.num_batches):
            start = batch_index * args.batch_size
            index = selected[start : start + args.batch_size]
            x1 = torch.from_numpy(np.asarray(latents[index], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.asarray(labels[index], dtype=np.int64)).to(device)

            generator = torch.Generator(device=device).manual_seed(args.audit_seed + 1000 + batch_index)
            x0 = torch.randn(x1.shape, generator=generator, device=device, dtype=x1.dtype)
            t = torch.rand((x1.shape[0],), generator=generator, device=device)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
            target = x1 - x0

            torch.manual_seed(args.audit_seed + 100000 + batch_index)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.audit_seed + 100000 + batch_index)
            pred, features = model(
                xt,
                t,
                y,
                return_features=True,
                feature_layer_idx=metadata["feature_layer"],
            )
            pred = velocity_channels(pred, xt)
            if features is None:
                raise RuntimeError(f"model returned no layer-{metadata['feature_layer']} features")

            # Every batch is evaluated against the same saved final EMA-Gram.
            criterion.load_state_dict(base_criterion_state, strict=False)
            _, info = criterion(pred.float(), target.float(), features.float())
            regularizer_abs = abs(float(info["lambda_eff"]) * float(info["loss_disp"]))
            for key in ("loss_total", "loss_diff", "loss_disp", "coding_rate", "lambda_eff", "reg_to_diff"):
                observed[key].append(float(info[key]))
            observed["regularizer_abs"].append(regularizer_abs)
            print(
                f"[audit] label={label} batch={batch_index + 1}/{args.num_batches} "
                f"diff={info['loss_diff']:.6f} rate={info['coding_rate']:.6f} "
                f"reg_ratio={info['reg_to_diff']:.4f}",
                flush=True,
            )

    summary = {}
    for key, values in observed.items():
        mean, std = mean_std(values)
        summary[f"{key}_mean"] = mean
        summary[f"{key}_sample_sd"] = std
    summary["ratio_of_mean_regularizer_to_mean_diff"] = (
        summary["regularizer_abs_mean"] / max(abs(summary["loss_diff_mean"]), 1e-12)
    )
    summary["num_batches"] = args.num_batches
    summary["batch_size"] = args.batch_size

    result = {
        "metadata": metadata,
        "criterion_load_missing_keys": list(load_result.missing_keys),
        "criterion_load_unexpected_keys": list(load_result.unexpected_keys),
        "summary": summary,
    }
    print(
        f"[audit] done label={label} lambda={metadata['lambda']} "
        f"mean_reg_ratio={summary['reg_to_diff_mean']:.4f} "
        f"ratio_of_means={summary['ratio_of_mean_regularizer_to_mean_diff']:.4f}",
        flush=True,
    )

    del criterion, model, checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    if args.num_batches <= 0 or args.batch_size <= 0:
        raise ValueError("num_batches and batch_size must be positive")

    latent_dir = Path(args.latent_dir)
    latents = np.load(latent_dir / "latents.npy", mmap_mode="r")
    labels = np.load(latent_dir / "labels.npy", mmap_mode="r")
    valid = np.nonzero((labels >= 0) & (labels < args.num_classes))[0]
    needed = args.num_batches * args.batch_size
    if needed > len(valid):
        raise ValueError(f"requested {needed} audit samples but only {len(valid)} are valid")
    rng = np.random.default_rng(args.audit_seed)
    selected = rng.choice(valid, size=needed, replace=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    output = {
        "audit_type": "posthoc_fixed_batch_checkpoint_loss_ratio",
        "training_log_reconstruction": False,
        "note": (
            "Ratios use the saved training model and saved criterion EMA-Gram on identical "
            "deterministic batches. They are not original training-log trajectory values. "
            "A missing checkpoint seed is reported explicitly and the expected seed is treated "
            "only as historical run provenance."
        ),
        "config": {
            "latent_dir": str(latent_dir),
            "expected_step": args.expected_step,
            "expected_seed": args.expected_seed,
            "num_batches": args.num_batches,
            "batch_size": args.batch_size,
            "audit_seed": args.audit_seed,
            "num_samples": needed,
            "device": str(device),
            "mcrr_eps": args.mcrr_eps,
            "mcrr_ema_beta": args.mcrr_ema_beta,
        },
        "results": {},
    }
    for label, path in args.checkpoint:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        output["results"][label] = audit_one(
            label, path, args, latents, labels, selected, device
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
