#!/usr/bin/env python3
"""Core Places365 representation analysis for official-style SiT-B/2 runs.

The analysis compares the ImageNet DispLoss initialization against Places365
fine-tuned branches. It uses cached Places365 latents directly and measures:

- erank(t) and singular spectra
- cross-timestep top-V subspace overlap
- CKA and top-V overlap to the initialization
- lightweight class probes on SVD bands using nearest centroids

All model features are token-mean pooled from requested transformer layers.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models import DiT_B_2, DiT_XL_2


MODEL_REGISTRY = {
    "SiT-B/2": DiT_B_2,
    "DiT-B/2": DiT_B_2,
    "SiT-XL/2": DiT_XL_2,
    "DiT-XL/2": DiT_XL_2,
}

DEFAULT_CHECKPOINTS = [
    (
        "init_disploss_imagenet",
        "pretrained/disploss_checkpoints/sit_b2_disploss.pt",
    ),
    (
        "places_baseline",
        "results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt",
    ),
    (
        "places_disperse_lam025",
        "results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip/checkpoint_final.pt",
    ),
    (
        "places_mcrr_lam001",
        "results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoint_final.pt",
    ),
    (
        "places_mcrr_lam003_overreg",
        "results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoint_final.pt",
    ),
]


def parse_csv_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_checkpoint_arg(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("checkpoint must be LABEL=/path/to/checkpoint.pt")
    label, path = text.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise argparse.ArgumentTypeError("checkpoint label and path must be non-empty")
    return label, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", default="data/places365_train_latents_official_hflip")
    parser.add_argument("--out_dir", default="results/places365_core_geometry_analysis")
    parser.add_argument("--model_name", choices=sorted(MODEL_REGISTRY), default="SiT-B/2")
    parser.add_argument("--num_classes", type=int, default=365)
    parser.add_argument("--input_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--class_dropout_prob", type=float, default=0.1)
    parser.add_argument("--layers", default="2,5,11")
    parser.add_argument("--timesteps", default="0,0.05,0.1,0.25,0.5,0.75,0.999")
    parser.add_argument("--samples_per_class", type=int, default=16)
    parser.add_argument("--max_classes", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--subspace_k", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_seed", type=int, default=1234)
    parser.add_argument("--amp_dtype", choices=["none", "bf16", "fp16"], default="bf16")
    parser.add_argument("--ckpt_key", choices=["auto", "ema", "model"], default="auto")
    parser.add_argument("--skip_missing", action="store_true", default=True)
    parser.add_argument("--no_skip_missing", action="store_false", dest="skip_missing")
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=parse_checkpoint_arg,
        default=None,
        help="Add checkpoint as LABEL=/path/to/ckpt.pt. Defaults to the main Places365 branches.",
    )
    return parser.parse_args()


def strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state):
        return state
    return {k.removeprefix("module."): v for k, v in state.items()}


def select_state_dict(ckpt: object, ckpt_key: str) -> dict[str, torch.Tensor]:
    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint must be a dict.")

    if ckpt_key != "auto":
        value = ckpt.get(ckpt_key)
        if not isinstance(value, dict):
            raise KeyError(f"Checkpoint does not contain key={ckpt_key}")
        print(f"[ckpt] using key={ckpt_key}")
        return strip_module_prefix(value)

    for key in ("ema", "ema_model", "model_ema", "state_dict_ema", "model", "state_dict"):
        value = ckpt.get(key)
        if isinstance(value, dict):
            print(f"[ckpt] using key={key}")
            return strip_module_prefix(value)
    if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
        print("[ckpt] using raw tensor state dict")
        return strip_module_prefix(ckpt)
    raise ValueError("Could not find a model state dict in checkpoint.")


def build_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    model_fn = MODEL_REGISTRY[args.model_name]
    model = model_fn(
        input_size=args.input_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        class_dropout_prob=args.class_dropout_prob,
        learn_sigma=True,
    )
    return model.to(device)


def load_checkpoint_partial(
    model: torch.nn.Module,
    path: str,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    src = select_state_dict(ckpt, args.ckpt_key)
    dst = model.state_dict()
    load_state = {}
    skipped = []
    for key, tensor in src.items():
        if key not in dst:
            skipped.append((key, tuple(tensor.shape), None))
            continue
        if dst[key].shape != tensor.shape:
            skipped.append((key, tuple(tensor.shape), tuple(dst[key].shape)))
            continue
        load_state[key] = tensor
    result = model.load_state_dict(load_state, strict=False)

    y_key = "y_embedder.embedding_table.weight"
    copied_uncond = False
    if y_key in src and y_key in dst:
        src_y = src[y_key]
        dst_y = dst[y_key]
        if src_y.ndim == 2 and dst_y.ndim == 2 and src_y.shape[0] > args.num_classes:
            if dst_y.shape[0] == args.num_classes + 1:
                with torch.no_grad():
                    model.y_embedder.embedding_table.weight[args.num_classes].copy_(src_y[-1].to(device))
                copied_uncond = True

    print(f"[ckpt] loaded={len(load_state)} skipped={len(skipped)} path={path}")
    for key, src_shape, dst_shape in skipped[:12]:
        print(f"[ckpt] skipped {key} src={src_shape} dst={dst_shape}")
    print(f"[ckpt] missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}")
    print(f"[ckpt] copied_uncond_embedding={copied_uncond}")
    return {
        "path": path,
        "loaded_tensors": len(load_state),
        "skipped_tensors": [
            {"key": k, "src_shape": s, "dst_shape": d} for k, s, d in skipped
        ],
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "copied_uncond_embedding": copied_uncond,
        "step": ckpt.get("step") if isinstance(ckpt, dict) else None,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
    }


def amp_context(device: torch.device, amp_dtype: str):
    if device.type != "cuda" or amp_dtype == "none":
        return torch.autocast(device_type="cuda", enabled=False)
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def select_balanced_indices(
    labels: np.ndarray,
    num_classes: int,
    samples_per_class: int,
    seed: int,
    max_classes: int | None,
) -> np.ndarray:
    class_ids = np.arange(num_classes, dtype=np.int64)
    if max_classes is not None:
        class_ids = class_ids[: int(max_classes)]
    wanted = {int(c): [] for c in class_ids}

    valid = np.nonzero((labels >= 0) & (labels < num_classes))[0]
    rng = np.random.default_rng(seed)
    shuffled = valid.copy()
    rng.shuffle(shuffled)
    remaining = len(wanted)
    for idx in shuffled:
        c = int(labels[idx])
        bucket = wanted.get(c)
        if bucket is None or len(bucket) >= samples_per_class:
            continue
        bucket.append(int(idx))
        if len(bucket) == samples_per_class:
            remaining -= 1
            if remaining == 0:
                break

    too_small = {c: len(v) for c, v in wanted.items() if len(v) < samples_per_class}
    if too_small:
        preview = dict(list(too_small.items())[:10])
        raise RuntimeError(f"Not enough samples per class. First short classes: {preview}")

    selected = np.array([idx for c in class_ids for idx in wanted[int(c)]], dtype=np.int64)
    rng.shuffle(selected)
    return selected


def make_probe_split(y: np.ndarray, train_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train = []
    test = []
    for c in np.unique(y):
        idx = np.nonzero(y == c)[0]
        rng.shuffle(idx)
        n_train = max(1, int(math.floor(len(idx) * train_frac)))
        if n_train >= len(idx):
            n_train = len(idx) - 1
        train.extend(idx[:n_train].tolist())
        test.extend(idx[n_train:].tolist())
    return np.array(train, dtype=np.int64), np.array(test, dtype=np.int64)


def nearest_centroid_acc(X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> float:
    classes = np.unique(y[train_idx])
    centroids = []
    for c in classes:
        centroids.append(X[train_idx[y[train_idx] == c]].mean(axis=0))
    C = np.stack(centroids, axis=0).astype(np.float32)
    X_test = X[test_idx].astype(np.float32)
    x2 = np.sum(X_test * X_test, axis=1, keepdims=True)
    c2 = np.sum(C * C, axis=1, keepdims=True).T
    dist = x2 + c2 - 2.0 * X_test @ C.T
    pred = classes[np.argmin(dist, axis=1)]
    return float(np.mean(pred == y[test_idx]))


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    x1: torch.Tensor,
    y: torch.Tensor,
    t_value: float,
    t_index: int,
    layer: int,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(args.noise_seed + t_index)
    x0 = torch.randn(x1.shape, generator=generator, device=device, dtype=x1.dtype)
    xt = (1.0 - t_value) * x0 + t_value * x1
    feats = []
    for start in range(0, x1.shape[0], args.batch_size):
        end = min(start + args.batch_size, x1.shape[0])
        xb = xt[start:end]
        yb = y[start:end]
        tb = torch.full((end - start,), float(t_value), device=device, dtype=torch.float32)
        with amp_context(device, args.amp_dtype):
            _, feat = model(xb, tb, yb, return_features=True, feature_layer_idx=layer)
        if feat is None:
            raise RuntimeError(f"No features returned for layer={layer}")
        feats.append(feat.float().mean(dim=1).cpu())
    return torch.cat(feats, dim=0)


def effective_rank(singular_values: torch.Tensor) -> float:
    p = singular_values / singular_values.sum().clamp_min(1e-12)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def linear_cka(X: torch.Tensor, Y: torch.Tensor, device: torch.device) -> float:
    X = X.to(device=device, dtype=torch.float32)
    Y = Y.to(device=device, dtype=torch.float32)
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    xy = X.T @ Y
    xx = X.T @ X
    yy = Y.T @ Y
    denom = torch.linalg.norm(xx) * torch.linalg.norm(yy)
    if float(denom.item()) <= 0:
        return float("nan")
    return float((torch.linalg.norm(xy) ** 2 / denom).item())


def overlap_score(V1: torch.Tensor, V2: torch.Tensor) -> float:
    k = min(V1.shape[0], V2.shape[0])
    M = V1[:k].to(torch.float32) @ V2[:k].to(torch.float32).T
    return float(((M * M).sum() / k).item())


def principal_angle_summary(V1: torch.Tensor, V2: torch.Tensor) -> dict:
    k = min(V1.shape[0], V2.shape[0])
    M = V1[:k].to(torch.float32) @ V2[:k].to(torch.float32).T
    s = torch.linalg.svdvals(M).clamp(0, 1)
    deg = torch.rad2deg(torch.arccos(s)).cpu().numpy()
    return {
        "angle_mean_deg": float(np.mean(deg)),
        "angle_median_deg": float(np.median(deg)),
        "angle_max_deg": float(np.max(deg)),
    }


def compute_feature_metrics(
    F_cpu: torch.Tensor,
    y_np: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    subspace_k: int,
    device: torch.device,
) -> tuple[dict, torch.Tensor]:
    F = F_cpu.to(device=device, dtype=torch.float32)
    Fc = F - F.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(Fc, full_matrices=False)
    coords = (Fc @ Vh.T).cpu().numpy()
    S_cpu = S.detach().cpu()
    V_top = Vh[:subspace_k].detach().cpu()

    energy = S_cpu.square()
    energy_total = float(energy.sum().item())
    def energy_ratio(k: int) -> float:
        k = min(k, len(energy))
        return float(energy[:k].sum().item() / max(energy_total, 1e-12))

    D = coords.shape[1]
    bands = {
        "V1_10": (0, min(10, D)),
        "V11_30": (10, min(30, D)),
        "V31_100": (30, min(100, D)),
        "V101_200": (100, min(200, D)),
        "Vtail30": (max(0, D - 30), D),
    }
    probes = {}
    for name, (lo, hi) in bands.items():
        if hi <= lo:
            probes[name] = float("nan")
            continue
        probes[name] = nearest_centroid_acc(coords[:, lo:hi], y_np, train_idx, test_idx)

    sigma = S_cpu.numpy()
    metrics = {
        "num_samples": int(F_cpu.shape[0]),
        "dim": int(F_cpu.shape[1]),
        "erank": effective_rank(S_cpu),
        "energy_top10": energy_ratio(10),
        "energy_top30": energy_ratio(30),
        "energy_top100": energy_ratio(100),
        "sigma_top20": sigma[:20].astype(float).tolist(),
        "sigma_norm_top20": (sigma[:20] / max(float(sigma[0]), 1e-12)).astype(float).tolist(),
        "sigma1_over_sigma10": float(sigma[0] / max(sigma[min(9, len(sigma) - 1)], 1e-12)),
        "sigma1_over_sigma30": float(sigma[0] / max(sigma[min(29, len(sigma) - 1)], 1e-12)),
        "probe_ncc": probes,
    }
    return metrics, V_top


def make_cross_t_overlap(v_by_t: dict[str, torch.Tensor], timesteps: list[float]) -> list[list[float]]:
    matrix = []
    for t1 in timesteps:
        row = []
        for t2 in timesteps:
            row.append(overlap_score(v_by_t[str(t1)], v_by_t[str(t2)]))
        matrix.append(row)
    return matrix


def write_summary_csv(results: dict, out_path: Path) -> None:
    rows = []
    for label, info in results["models"].items():
        for layer, layer_info in info["layers"].items():
            for t_key, row in layer_info["timesteps"].items():
                probes = row.get("probe_ncc", {})
                rows.append({
                    "model": label,
                    "layer": layer,
                    "t": t_key,
                    "erank": row.get("erank"),
                    "energy_top30": row.get("energy_top30"),
                    "sigma1_over_sigma30": row.get("sigma1_over_sigma30"),
                    "cka_to_init": row.get("cka_to_init"),
                    "topV_overlap_to_init": row.get("topV_overlap_to_init"),
                    "angle_median_deg_to_init": row.get("angle_median_deg_to_init"),
                    "probe_V1_10": probes.get("V1_10"),
                    "probe_V11_30": probes.get("V11_30"),
                    "probe_V31_100": probes.get("V31_100"),
                    "probe_V101_200": probes.get("V101_200"),
                    "probe_Vtail30": probes.get("Vtail30"),
                })
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def plot_results(results: dict, out_dir: Path) -> None:
    labels = list(results["models"].keys())
    layers = [str(x) for x in results["config"]["layers"]]
    timesteps = [str(x) for x in results["config"]["timesteps"]]
    t_float = [float(x) for x in timesteps]

    for layer in layers:
        fig, ax = plt.subplots(figsize=(8, 5))
        for label in labels:
            layer_info = results["models"][label]["layers"].get(layer)
            if not layer_info:
                continue
            y = [layer_info["timesteps"][t]["erank"] for t in timesteps]
            ax.plot(t_float, y, marker="o", label=label)
        ax.set_title(f"Places365 erank(t), layer {layer}")
        ax.set_xlabel("official SiT time t (0=noise, 1=data)")
        ax.set_ylabel("effective rank")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_erank_layer{layer}.png", dpi=140)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        for label in labels:
            layer_info = results["models"][label]["layers"].get(layer)
            if not layer_info:
                continue
            y = [layer_info["timesteps"][t].get("cka_to_init", np.nan) for t in timesteps]
            ax.plot(t_float, y, marker="o", label=label)
        ax.set_title(f"CKA to initialization, layer {layer}")
        ax.set_xlabel("official SiT time t")
        ax.set_ylabel("linear CKA")
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_cka_to_init_layer{layer}.png", dpi=140)
        plt.close(fig)

        n = len(labels)
        fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), squeeze=False)
        for col, label in enumerate(labels):
            ax = axes[0, col]
            layer_info = results["models"][label]["layers"].get(layer)
            if not layer_info or "cross_t_overlap" not in layer_info:
                ax.set_visible(False)
                continue
            mat = np.array(layer_info["cross_t_overlap"])
            im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
            ax.set_title(label, fontsize=9)
            ax.set_xticks(range(len(timesteps)))
            ax.set_yticks(range(len(timesteps)))
            ax.set_xticklabels(timesteps, rotation=45, fontsize=7)
            ax.set_yticklabels(timesteps, fontsize=7)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="top-V overlap")
        fig.suptitle(f"Cross-timestep subspace overlap, layer {layer}")
        fig.savefig(out_dir / f"fig_cross_t_overlap_layer{layer}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layers = parse_csv_ints(args.layers)
    timesteps = parse_csv_floats(args.timesteps)
    checkpoints = args.checkpoint or DEFAULT_CHECKPOINTS
    checkpoints = [(label, str(Path(path))) for label, path in checkpoints]

    latent_dir = Path(args.latent_dir)
    latents = np.load(latent_dir / "latents.npy", mmap_mode="r")
    labels_mmap = np.load(latent_dir / "labels.npy", mmap_mode="r")
    labels_all = np.asarray(labels_mmap)
    selected = select_balanced_indices(
        labels=labels_all,
        num_classes=args.num_classes,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        max_classes=args.max_classes,
    )
    x1_np = np.asarray(latents[selected], dtype=np.float32)
    y_np = np.asarray(labels_all[selected], dtype=np.int64)
    train_idx, test_idx = make_probe_split(y_np, train_frac=0.75, seed=args.seed)

    x1 = torch.from_numpy(x1_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    print(f"[data] latent_dir={latent_dir}")
    print(f"[data] selected={len(selected)} classes={len(np.unique(y_np))} samples_per_class={args.samples_per_class}")
    print(f"[data] probe train={len(train_idx)} test={len(test_idx)} chance={1.0 / max(1, len(np.unique(y_np))):.4f}")
    print(f"[analysis] layers={layers} timesteps={timesteps} device={device} amp={args.amp_dtype}")

    results = {
        "config": {
            "latent_dir": str(latent_dir),
            "out_dir": str(out_dir),
            "model_name": args.model_name,
            "num_classes": args.num_classes,
            "layers": layers,
            "timesteps": timesteps,
            "samples_per_class": args.samples_per_class,
            "max_classes": args.max_classes,
            "num_selected": int(len(selected)),
            "probe_train": int(len(train_idx)),
            "probe_test": int(len(test_idx)),
            "subspace_k": args.subspace_k,
            "seed": args.seed,
            "noise_seed": args.noise_seed,
            "checkpoints": [{"label": label, "path": path} for label, path in checkpoints],
        },
        "models": OrderedDict(),
    }

    init_label = checkpoints[0][0]
    init_features: dict[tuple[str, str], torch.Tensor] = {}
    init_v: dict[tuple[str, str], torch.Tensor] = {}

    for model_idx, (label, ckpt_path) in enumerate(checkpoints):
        if not Path(ckpt_path).exists():
            msg = f"[skip] missing checkpoint for {label}: {ckpt_path}"
            if args.skip_missing:
                print(msg)
                continue
            raise FileNotFoundError(msg)

        print("\n" + "=" * 80)
        print(f"[model] {label}  ckpt={ckpt_path}")
        torch.manual_seed(args.seed)
        model = build_model(args, device)
        load_info = load_checkpoint_partial(model, ckpt_path, device, args)
        model.eval()

        model_result = {
            "checkpoint": ckpt_path,
            "load_info": load_info,
            "layers": OrderedDict(),
        }

        for layer in layers:
            print(f"\n[layer] model={label} layer={layer}")
            layer_result = {"timesteps": OrderedDict()}
            v_by_t: dict[str, torch.Tensor] = {}

            for t_index, t_value in enumerate(timesteps):
                t_key = str(t_value)
                print(f"  [extract] t={t_key}", flush=True)
                F = extract_features(model, x1, y, t_value, t_index, layer, args, device)
                metrics, V_top = compute_feature_metrics(
                    F, y_np, train_idx, test_idx, args.subspace_k, device
                )
                v_by_t[t_key] = V_top

                key = (str(layer), t_key)
                if label == init_label:
                    metrics["cka_to_init"] = 1.0
                    metrics["topV_overlap_to_init"] = 1.0
                    metrics["angle_mean_deg_to_init"] = 0.0
                    metrics["angle_median_deg_to_init"] = 0.0
                    metrics["angle_max_deg_to_init"] = 0.0
                    init_features[key] = F
                    init_v[key] = V_top
                else:
                    if key in init_features:
                        metrics["cka_to_init"] = linear_cka(F, init_features[key], device)
                        metrics["topV_overlap_to_init"] = overlap_score(V_top, init_v[key])
                        angle = principal_angle_summary(V_top, init_v[key])
                        metrics["angle_mean_deg_to_init"] = angle["angle_mean_deg"]
                        metrics["angle_median_deg_to_init"] = angle["angle_median_deg"]
                        metrics["angle_max_deg_to_init"] = angle["angle_max_deg"]
                    else:
                        metrics["cka_to_init"] = float("nan")
                        metrics["topV_overlap_to_init"] = float("nan")
                        metrics["angle_mean_deg_to_init"] = float("nan")
                        metrics["angle_median_deg_to_init"] = float("nan")
                        metrics["angle_max_deg_to_init"] = float("nan")

                layer_result["timesteps"][t_key] = metrics
                print(
                    f"    erank={metrics['erank']:.2f} "
                    f"E30={metrics['energy_top30']:.3f} "
                    f"CKA0={metrics['cka_to_init']:.3f} "
                    f"Vov0={metrics['topV_overlap_to_init']:.3f} "
                    f"NCC[V1:10]={metrics['probe_ncc']['V1_10']:.3f}",
                    flush=True,
                )

            layer_result["cross_t_overlap"] = make_cross_t_overlap(v_by_t, timesteps)
            offdiag = np.array(layer_result["cross_t_overlap"])
            offdiag = offdiag[np.triu_indices_from(offdiag, k=1)]
            layer_result["cross_t_overlap_offdiag_mean"] = float(offdiag.mean())
            layer_result["cross_t_overlap_offdiag_min"] = float(offdiag.min())
            layer_result["cross_t_overlap_offdiag_max"] = float(offdiag.max())
            print(
                f"  [cross-t] offdiag mean={offdiag.mean():.3f} "
                f"min={offdiag.min():.3f} max={offdiag.max():.3f}",
                flush=True,
            )
            model_result["layers"][str(layer)] = layer_result

        results["models"][label] = model_result
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        tmp_json = out_dir / "results.partial.json"
        tmp_json.write_text(json.dumps(results, indent=2))
        print(f"[saved] partial results after model {model_idx + 1}: {tmp_json}")

    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    write_summary_csv(results, out_dir / "summary.csv")
    if not args.no_plots:
        plot_results(results, out_dir)

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n[done] wrote {results_path}")
    print(f"[done] summary CSV: {out_dir / 'summary.csv'}")
    print(f"[done] elapsed_min={elapsed:.1f}")


if __name__ == "__main__":
    main()
