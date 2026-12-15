#!/usr/bin/env python3
"""
Step 0: Zero-cost diagnostics on existing checkpoints.
Compare feature statistics between CIFAR-10 and IN50 pixel models.

Computes: feature norms, SVD spectrum, effective rank (erank),
          standalone R(Z), and Gram eigenvalue distribution.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
from models.dit import DiT_S_2
from data.dataset import build_dataset
import yaml


# ============================================================================
# Diagnostic configs: each entry specifies a checkpoint to analyze
# ============================================================================
DIAG_CONFIGS = OrderedDict({
    "CIFAR10_baseline_300ep": {
        "ckpt": "outputs/cifar10_baseline_300_seed42/checkpoint_epoch0299.pt",
        "config": "configs/cifar10_baseline_300.yaml",
        "feature_layer": 5,
        "num_classes": 10,
    },
    "CIFAR10_mcr2_300ep": {
        "ckpt": "outputs/cifar10_mcr2_ema_layer5_lam0003_300/checkpoint_epoch0299.pt",
        "config": "configs/cifar10_mcr2_ema_layer5_lam0003_300.yaml",
        "feature_layer": 5,
        "num_classes": 10,
    },
    "IN50pix_baseline_200ep": {
        "ckpt": "experiments/in50_pixel/outputs/baseline/checkpoint_epoch0199.pt",
        "config": "experiments/in50_pixel/configs/baseline.yaml",
        "feature_layer": 5,
        "num_classes": 50,
    },
    "IN50pix_mcr2_200ep": {
        "ckpt": "experiments/in50_pixel/outputs/mcr2_lam0003/checkpoint_epoch0199.pt",
        "config": "experiments/in50_pixel/configs/mcr2_lam0003.yaml",
        "feature_layer": 5,
        "num_classes": 50,
    },
})


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_model(ckpt_path, num_classes, device):
    """Load EMA model from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiT_S_2(
        input_size=32,
        in_channels=3,
        num_classes=num_classes,
        class_dropout_prob=0.1,  # Match training config for embedding table size
        learn_sigma=False,
    )
    # Prefer EMA model if available
    if "ema_model" in ckpt:
        model.load_state_dict(ckpt["ema_model"])
        print(f"  Loaded EMA model from epoch {ckpt.get('epoch', '?')}")
    else:
        model.load_state_dict(ckpt["model"])
        print(f"  Loaded model from epoch {ckpt.get('epoch', '?')}")
    model = model.to(device).eval()
    return model


def build_dataloader(config_path, batch_size=256):
    """Build dataset from config file."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    dataset = build_dataset(cfg)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=False,
        drop_last=True,
    )
    return loader


@torch.no_grad()
def extract_features(model, dataloader, feature_layer, device, max_samples=2048):
    """
    Extract intermediate features from the model using random timesteps.
    Returns pooled features (N_samples, D).
    """
    all_features = []
    all_norms_before_pool = []
    n_collected = 0

    for batch in dataloader:
        if n_collected >= max_samples:
            break

        x, y = batch
        x = x.to(device)
        y = y.to(device)
        bs = x.shape[0]

        # Random timesteps (uniform over diffusion schedule)
        t = torch.randint(0, 1000, (bs,), device=device)

        # Add noise (standard diffusion forward process)
        noise = torch.randn_like(x)
        # Simple linear schedule: alpha_bar ~ 1 - t/1000
        alpha_bar = 1.0 - t.float() / 1000.0
        alpha_bar = alpha_bar.view(-1, 1, 1, 1)
        x_t = torch.sqrt(alpha_bar) * x + torch.sqrt(1 - alpha_bar) * noise

        # Forward pass with feature extraction
        _, features = model(x_t, t, y, return_features=True, feature_layer_idx=feature_layer)
        # features: (B, N_patches, D)

        # Record per-token norms before pooling
        token_norms = features.norm(dim=-1)  # (B, N)
        all_norms_before_pool.append(token_norms.cpu())

        # Average pool over patches -> (B, D)
        features_pooled = features.mean(dim=1)
        all_features.append(features_pooled.cpu())
        n_collected += bs

    features = torch.cat(all_features, dim=0)[:max_samples]
    token_norms = torch.cat(all_norms_before_pool, dim=0)[:max_samples]
    return features, token_norms


def compute_coding_rate(Z, eps=0.5):
    """Compute R(Z) = 0.5/m * log det(I + d/(m*eps^2) * Z^T Z)"""
    m, d = Z.shape
    Z_norm = F.normalize(Z, p=2, dim=1)
    gram = Z_norm.t() @ Z_norm  # (d, d)
    alpha = d / (m * eps ** 2)
    I = torch.eye(d, device=Z.device, dtype=Z.dtype)
    M = I + alpha * gram + 1e-6 * I
    _, logdet = torch.linalg.slogdet(M.double())
    R = 0.5 * logdet.item() / m
    return R


def compute_erank(Z):
    """Compute effective rank from SVD of Z."""
    # Z: (m, d), do SVD
    _, S, _ = torch.linalg.svd(Z.double(), full_matrices=False)
    S = S.clamp(min=1e-10)
    # Normalize to probability distribution
    p = S / S.sum()
    # Shannon entropy -> effective rank
    entropy = -(p * torch.log(p)).sum()
    erank = torch.exp(entropy).item()
    return erank, S.cpu().numpy()


def compute_gram_erank(Z):
    """Compute erank from Gram matrix eigenvalues (Z^T Z)."""
    Z_norm = F.normalize(Z, p=2, dim=1)
    gram = Z_norm.t() @ Z_norm  # (d, d)
    eigs = torch.linalg.eigvalsh(gram.double())
    eigs = eigs.clamp(min=1e-10)
    p = eigs / eigs.sum()
    entropy = -(p * torch.log(p)).sum()
    erank = torch.exp(entropy).item()
    return erank, eigs.cpu().numpy()


def run_diagnostics(name, cfg, device):
    """Run full diagnostics for one checkpoint."""
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    ckpt_path = cfg["ckpt"]
    if not os.path.exists(ckpt_path):
        print(f"  [SKIP] Checkpoint not found: {ckpt_path}")
        return None

    # Load model
    model = load_model(ckpt_path, cfg["num_classes"], device)

    # Load data
    loader = build_dataloader(cfg["config"], batch_size=256)

    # Extract features
    print(f"  Extracting features (layer={cfg['feature_layer']}, max_samples=2048)...")
    features, token_norms = extract_features(
        model, loader, cfg["feature_layer"], device, max_samples=2048
    )
    print(f"  Features shape: {features.shape}")

    # ---- Diagnostics ----
    results = {}
    m, d = features.shape

    # 1. Feature norms (before L2 normalization)
    feat_norms = features.norm(dim=1)  # (m,)
    results["feat_norm_mean"] = feat_norms.mean().item()
    results["feat_norm_std"] = feat_norms.std().item()
    results["feat_norm_min"] = feat_norms.min().item()
    results["feat_norm_max"] = feat_norms.max().item()

    # Token-level norms (before pooling)
    results["token_norm_mean"] = token_norms.mean().item()
    results["token_norm_std"] = token_norms.std().item()

    # 2. R(Z) coding rate
    R_z = compute_coding_rate(features.float(), eps=0.5)
    results["R_z"] = R_z

    # 3. Effective rank from SVD of features
    erank_svd, singular_values = compute_erank(features.float())
    results["erank_svd"] = erank_svd
    results["svd_top10"] = singular_values[:10].tolist()
    results["svd_ratio_1_10"] = singular_values[0] / singular_values[9] if len(singular_values) > 9 else float('inf')
    results["svd_ratio_1_50"] = singular_values[0] / singular_values[49] if len(singular_values) > 49 else float('inf')

    # 4. Effective rank from Gram matrix
    gram_erank, gram_eigs = compute_gram_erank(features.float())
    results["gram_erank"] = gram_erank
    results["gram_eigs_top5"] = gram_eigs[-5:][::-1].tolist()  # eigenvalues sorted ascending, reverse
    results["gram_eigs_ratio"] = (gram_eigs[-1] / gram_eigs[-10]).item() if len(gram_eigs) > 9 else float('inf')

    # 5. Feature energy distribution (how much energy in top-k singular values)
    total_energy = (singular_values ** 2).sum()
    for k in [10, 50, 100, 200]:
        if k <= len(singular_values):
            energy_k = (singular_values[:k] ** 2).sum()
            results[f"energy_top{k}_pct"] = 100.0 * energy_k / total_energy

    # 6. Approximate diffusion loss for ratio estimation
    # We can't compute exact L_diff without running the full loss,
    # but from training logs we know approximate end-of-training values:
    # CIFAR-10: L_diff ≈ 0.019, IN50: L_diff ≈ 0.033
    results["d"] = d
    results["m"] = m

    return results


def print_comparison(all_results):
    """Print a formatted comparison table."""
    names = list(all_results.keys())
    results = list(all_results.values())

    print(f"\n{'='*80}")
    print("  DIAGNOSTIC COMPARISON TABLE")
    print(f"{'='*80}")

    # Header
    col_width = 22
    header = f"{'Metric':<30}"
    for name in names:
        short = name.replace("_", " ")
        header += f"{short:>{col_width}}"
    print(header)
    print("-" * (30 + col_width * len(names)))

    # Rows
    metrics = [
        ("Feature Norm (mean)", "feat_norm_mean", ".4f"),
        ("Feature Norm (std)", "feat_norm_std", ".4f"),
        ("Token Norm (mean)", "token_norm_mean", ".4f"),
        ("R(Z) coding rate", "R_z", ".6f"),
        ("Erank (SVD)", "erank_svd", ".2f"),
        ("Erank (Gram)", "gram_erank", ".2f"),
        ("SVD σ₁/σ₁₀", "svd_ratio_1_10", ".2f"),
        ("SVD σ₁/σ₅₀", "svd_ratio_1_50", ".2f"),
        ("Energy top-10 (%)", "energy_top10_pct", ".1f"),
        ("Energy top-50 (%)", "energy_top50_pct", ".1f"),
        ("Energy top-100 (%)", "energy_top100_pct", ".1f"),
        ("Energy top-200 (%)", "energy_top200_pct", ".1f"),
    ]

    for label, key, fmt in metrics:
        row = f"{label:<30}"
        for r in results:
            if r and key in r:
                val = r[key]
                row += f"{val:>{col_width}{fmt}}"
            else:
                row += f"{'N/A':>{col_width}}"
        print(row)

    # SVD top-10 singular values
    print(f"\n{'='*80}")
    print("  TOP-10 SINGULAR VALUES")
    print(f"{'='*80}")
    for i in range(10):
        row = f"  σ_{i+1:<25}"
        for r in results:
            if r and "svd_top10" in r and i < len(r["svd_top10"]):
                row += f"{r['svd_top10'][i]:>{col_width}.4f}"
            else:
                row += f"{'N/A':>{col_width}}"
        print(row)

    # Key ratios for MCR² effectiveness
    print(f"\n{'='*80}")
    print("  MCR² EFFECTIVENESS INDICATORS")
    print(f"{'='*80}")

    # Approximate L_diff from training logs
    approx_ldiff = {
        "CIFAR10_baseline_300ep": 0.019,
        "CIFAR10_mcr2_300ep": 0.019,
        "IN50pix_baseline_200ep": 0.033,
        "IN50pix_mcr2_200ep": 0.033,
    }

    for i, name in enumerate(names):
        r = results[i]
        if r is None:
            continue
        Rz = r["R_z"]
        ldiff = approx_ldiff.get(name, None)
        if ldiff:
            lam = 0.003
            ratio = lam * abs(Rz) / ldiff * 100
            print(f"  {name}:")
            print(f"    R(Z) = {Rz:.6f}")
            print(f"    L_diff ≈ {ldiff:.4f}")
            print(f"    λ·|R(Z)|/L_diff = {lam}×{abs(Rz):.6f}/{ldiff:.4f} = {ratio:.2f}%")
            print(f"    Erank(SVD) = {r['erank_svd']:.2f} / {r['d']} = {r['erank_svd']/r['d']*100:.1f}% of max")
            print()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    all_results = OrderedDict()
    for name, cfg in DIAG_CONFIGS.items():
        result = run_diagnostics(name, cfg, device)
        all_results[name] = result

    print_comparison(all_results)


if __name__ == "__main__":
    main()
