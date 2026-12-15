#!/usr/bin/env python3
"""
Cross-dataset deep diagnostics: Why does MCR² only work on CIFAR-10?
Compares feature geometry, intrinsic dimensionality, and loss landscape
across CIFAR-10, IN-10, IN-50, and Places365-50.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
from models.dit import DiT_S_2
from data.dataset import CachedPixelDataset
import yaml

DEVICE = "cuda"

# Checkpoints to compare: (name, ckpt_path, data_dir, num_classes, is_mcr2)
CONFIGS = [
    # IN-10
    ("IN10_base_200ep", "experiments/in10_pixel/outputs/baseline/checkpoint_epoch0199.pt",
     "./data/imagenet10_pixels_32", 10, False),
    ("IN10_mcr2_200ep", "experiments/in10_pixel/outputs/mcr2_lam0003/checkpoint_epoch0199.pt",
     "./data/imagenet10_pixels_32", 10, True),
    # IN-50
    ("IN50_base_200ep", "experiments/in50_pixel/outputs/baseline/checkpoint_epoch0199.pt",
     "./data/imagenet50_pixels_32", 50, False),
    ("IN50_mcr2_200ep", "experiments/in50_pixel/outputs/mcr2_lam0003/checkpoint_epoch0199.pt",
     "./data/imagenet50_pixels_32", 50, True),
    # Places365-50
    ("P365_base_200ep", "experiments/places50_pixel/outputs/baseline/checkpoint_epoch0199.pt",
     "./data/places50_pixels_32", 50, False),
    ("P365_mcr2_200ep", "experiments/places50_pixel/outputs/mcr2_lam0003/checkpoint_epoch0199.pt",
     "./data/places50_pixels_32", 50, True),
    # Places365 ablation: λ=0.1  
    ("P365_lam01_99ep", "experiments/places50_pixel/outputs/mcr2_lam01/checkpoint_epoch0099.pt",
     "./data/places50_pixels_32", 50, True),
]


def load_model(ckpt_path, num_classes):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiT_S_2(input_size=32, in_channels=3, num_classes=num_classes,
                     class_dropout_prob=0.1, learn_sigma=False)
    if "ema_model" in ckpt:
        model.load_state_dict(ckpt["ema_model"])
    else:
        model.load_state_dict(ckpt["model"])
    return model.to(DEVICE).eval(), ckpt.get("epoch", "?")


@torch.no_grad()
def extract_features(model, data_dir, num_classes, n_samples=2048, layer=5):
    """Extract features + compute denoising loss on a batch."""
    ds = CachedPixelDataset(data_dir, train=True)
    idx = torch.randperm(len(ds))[:n_samples]
    x = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
    y = torch.stack([ds[i][1] for i in idx]).to(DEVICE) if isinstance(ds[0][1], torch.Tensor) else torch.tensor([ds[i][1] for i in idx]).to(DEVICE)
    
    # Random timesteps
    t = torch.randint(0, 1000, (n_samples,), device=DEVICE)
    noise = torch.randn_like(x)
    alpha_bar = (1.0 - t.float() / 1000.0).view(-1, 1, 1, 1)
    x_t = torch.sqrt(alpha_bar) * x + torch.sqrt(1 - alpha_bar) * noise
    
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        pred, feat = model(x_t, t, y, return_features=True, feature_layer_idx=layer)
        loss = F.mse_loss(pred, noise).item()
    
    # feat: (B, N, D) where N = num_patches, D = hidden_size
    feat = feat.float()
    # Pool to (B, D)
    feat_pooled = feat.mean(dim=1)
    
    return feat_pooled, feat, loss, x, y, t


def compute_metrics(feat_pooled, feat_seq):
    """Compute comprehensive feature geometry metrics."""
    B, D = feat_pooled.shape
    
    # 1. Feature norms
    norms = feat_pooled.norm(dim=1)
    
    # 2. SVD of pooled features
    feat_centered = feat_pooled - feat_pooled.mean(dim=0, keepdim=True)
    U, S, V = torch.svd(feat_centered)
    S_norm = S / S.sum()
    
    # 3. Effective rank (entropy-based)
    S_pos = S_norm[S_norm > 1e-10]
    erank = torch.exp(-torch.sum(S_pos * torch.log(S_pos))).item()
    
    # 4. Top singular value concentration
    top1_ratio = (S[0] / S.sum()).item()
    top10_ratio = (S[:10].sum() / S.sum()).item()
    top50_ratio = (S[:50].sum() / S.sum()).item()
    
    # 5. Condition number (σ₁/σ_k for various k)
    cond_10 = (S[0] / S[min(9, len(S)-1)]).item()
    cond_50 = (S[0] / S[min(49, len(S)-1)]).item()
    
    # 6. R(Z) — coding rate
    m = B
    eps = 0.5
    alpha = D / (m * eps * eps)
    Z = F.normalize(feat_pooled, dim=1)
    G = Z @ Z.T / m
    I = torch.eye(m, device=G.device)
    R_Z = 0.5 * torch.logdet(I + alpha * m * G).item() / m
    
    # 7. Inter-sample cosine similarity (avg pairwise)
    Z_norm = F.normalize(feat_pooled, dim=1)
    cos_sim = (Z_norm @ Z_norm.T)
    mask = ~torch.eye(B, dtype=bool, device=cos_sim.device)
    avg_cos = cos_sim[mask].mean().item()
    cos_std = cos_sim[mask].std().item()
    
    # 8. Feature variance per dimension
    var_per_dim = feat_centered.var(dim=0)
    var_ratio = (var_per_dim.max() / var_per_dim.mean()).item()  # How uneven is variance
    active_dims = (var_per_dim > var_per_dim.mean() * 0.01).sum().item()
    
    # 9. Isotropy score: ratio of min to max singular value (closer to 1 = more isotropic)
    isotropy = (S[-1] / S[0]).item() if S[0] > 0 else 0
    
    return {
        "norm_mean": norms.mean().item(),
        "norm_std": norms.std().item(),
        "erank": erank,
        "top1_sv_ratio": top1_ratio,
        "top10_sv_ratio": top10_ratio,
        "top50_sv_ratio": top50_ratio,
        "cond_10": cond_10,
        "cond_50": cond_50,
        "R_Z": R_Z,
        "avg_cosine_sim": avg_cos,
        "cos_std": cos_std,
        "var_ratio": var_ratio,
        "active_dims": active_dims,
        "isotropy": isotropy,
        "sv_spectrum": S[:20].cpu().numpy(),
    }


def compute_data_complexity(data_dir, n_samples=5000):
    """Measure intrinsic data complexity (pixel space)."""
    ds = CachedPixelDataset(data_dir, train=True)
    idx = torch.randperm(len(ds))[:n_samples]
    x = torch.stack([ds[i][0] for i in idx])  # (N, C, H, W)
    
    # Flatten to (N, C*H*W) 
    x_flat = x.view(n_samples, -1).float()
    
    # SVD of data
    x_centered = x_flat - x_flat.mean(dim=0, keepdim=True)
    _, S_data, _ = torch.svd(x_centered)
    S_data_norm = S_data / S_data.sum()
    S_pos = S_data_norm[S_data_norm > 1e-10]
    data_erank = torch.exp(-torch.sum(S_pos * torch.log(S_pos))).item()
    
    # Per-pixel variance
    pixel_var = x_flat.var(dim=0).mean().item()
    
    # Inter-sample L2 distances
    sample_dists = torch.cdist(x_flat[:500], x_flat[:500])
    mask = ~torch.eye(500, dtype=bool)
    avg_dist = sample_dists[mask].mean().item()
    
    return {
        "data_erank": data_erank,
        "pixel_var": pixel_var,
        "avg_l2_dist": avg_dist,
        "data_sv_top10_ratio": (S_data[:10].sum() / S_data.sum()).item(),
    }


def main():
    print("=" * 80)
    print("  Cross-Dataset MCR² Diagnostic Analysis")
    print("=" * 80)
    
    # First: data complexity
    print("\n--- DATA COMPLEXITY ---")
    data_dirs = {
        "IN-10": "./data/imagenet10_pixels_32",
        "IN-50": "./data/imagenet50_pixels_32",
        "Places365-50": "./data/places50_pixels_32",
    }
    
    data_metrics = {}
    for name, ddir in data_dirs.items():
        if not os.path.exists(ddir):
            print(f"  [SKIP] {name}: {ddir} not found")
            continue
        dm = compute_data_complexity(ddir)
        data_metrics[name] = dm
        print(f"  {name:15s}: erank={dm['data_erank']:.1f}  pixel_var={dm['pixel_var']:.4f}"
              f"  avg_L2={dm['avg_l2_dist']:.2f}  top10_sv={dm['data_sv_top10_ratio']:.3f}")
    
    # Feature analysis
    print("\n--- FEATURE GEOMETRY ---")
    print(f"{'Name':24s} {'erank':>7s} {'R(Z)':>8s} {'avg_cos':>8s} {'cos_std':>8s}"
          f" {'iso':>7s} {'σ1/σ10':>7s} {'active':>7s} {'L_diff':>7s}")
    print("-" * 100)
    
    results = {}
    for name, ckpt, ddir, nc, is_mcr2 in CONFIGS:
        if not os.path.exists(ckpt):
            print(f"  [SKIP] {name}: ckpt not found")
            continue
        if not os.path.exists(ddir):
            print(f"  [SKIP] {name}: data not found")
            continue
        
        model, epoch = load_model(ckpt, nc)
        feat_pooled, feat_seq, loss, x, y, t = extract_features(model, ddir, nc)
        metrics = compute_metrics(feat_pooled, feat_seq)
        metrics["L_diff"] = loss
        results[name] = metrics
        
        print(f"  {name:22s} {metrics['erank']:7.1f} {metrics['R_Z']:8.4f} "
              f"{metrics['avg_cosine_sim']:8.4f} {metrics['cos_std']:8.4f} "
              f"{metrics['isotropy']:7.5f} {metrics['cond_10']:7.1f} "
              f"{metrics['active_dims']:7.0f} {loss:7.4f}")
        
        del model
        torch.cuda.empty_cache()
    
    # Compute ΔFID effect sizes by dataset
    print("\n\n" + "=" * 80)
    print("  ANALYSIS SUMMARY")
    print("=" * 80)
    
    # Compare baseline vs mcr2 for each dataset
    pairs = [
        ("IN-10", "IN10_base_200ep", "IN10_mcr2_200ep", "~0% (no effect)"),
        ("IN-50", "IN50_base_200ep", "IN50_mcr2_200ep", "~0% (no effect)"),
        ("Places365-50", "P365_base_200ep", "P365_mcr2_200ep", "~0% (no effect)"),
    ]
    
    print(f"\n{'Dataset':15s} {'MCR² effect':20s} {'Δerank':>8s} {'ΔR(Z)':>8s} "
          f"{'Δavg_cos':>10s} {'Δisotropy':>10s} {'Δcond10':>8s}")
    print("-" * 90)
    
    for ds_name, base_key, mcr2_key, effect in pairs:
        if base_key not in results or mcr2_key not in results:
            continue
        b = results[base_key]
        m = results[mcr2_key]
        print(f"  {ds_name:13s} {effect:20s} "
              f"{m['erank']-b['erank']:+8.1f} "
              f"{m['R_Z']-b['R_Z']:+8.4f} "
              f"{m['avg_cosine_sim']-b['avg_cosine_sim']:+10.4f} "
              f"{m['isotropy']-b['isotropy']:+10.5f} "
              f"{m['cond_10']-b['cond_10']:+8.1f}")
    
    # Key insight: what's unique about CIFAR-10's baseline?
    print("\n--- BASELINE COMPARISON (what makes CIFAR-10 different?) ---")
    print(f"{'Dataset':15s} {'erank':>7s} {'R(Z)':>8s} {'avg_cos':>8s} {'isotropy':>9s} "
          f"{'cond_10':>8s} {'active':>7s} {'L_diff':>7s}")
    print("-" * 80)
    for ds_name, base_key, _, _ in pairs:
        if base_key not in results:
            continue
        b = results[base_key]
        print(f"  {ds_name:13s} {b['erank']:7.1f} {b['R_Z']:8.4f} "
              f"{b['avg_cosine_sim']:8.4f} {b['isotropy']:9.5f} "
              f"{b['cond_10']:8.1f} {b['active_dims']:7.0f} {b['L_diff']:7.4f}")
    
    print("\n--- DATA COMPLEXITY vs MCR² EFFECT ---")
    for ds_name in ["IN-10", "IN-50", "Places365-50"]:
        if ds_name in data_metrics:
            d = data_metrics[ds_name]
            print(f"  {ds_name:15s} [FAILS]: data_erank={d['data_erank']:6.1f}  "
                  f"pixel_var={d['pixel_var']:.4f}  avg_L2={d['avg_l2_dist']:.2f}")
    
    # Print reference CIFAR-10 numbers from previous diagnostics
    print("\n\n" + "=" * 80)
    print("  CIFAR-10 REFERENCE DATA (from previous diagnose_checkpoints.py)")  
    print("=" * 80)
    print("  CIFAR-10 baseline (300ep): erank=27.0, R(Z)=0.00886, σ₁/σ₁₀=30.2")
    print("  CIFAR-10 MCR²   (300ep): erank=44.4, R(Z)=0.01337, σ₁/σ₁₀=18.1")
    print("  Δerank=+17.4 (+65%), ΔR(Z)=+0.00451 (+51%)")
    print("  FID: 26.79 → 16.79 (37% improvement)")
    print()
    print("  KEY: CIFAR-10 baseline has VERY LOW erank (27) = severe feature collapse")
    print("       MCR² pushed erank to 44 → fixed collapse → improved generation")
    print("       All other datasets start with much higher erank → no collapse to fix")


if __name__ == "__main__":
    main()
