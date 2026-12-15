#!/usr/bin/env python3
"""
Fair Comparison Analysis: Baseline 500ep (FID=13.63) vs MCR² L7 500ep (FID=13.78)
=================================================================================
两个模型训练了完全相同的 epoch 数，FID 几乎一致，确保分析结果具有说服力。

Phase 1: Per-Timestep Erank (训练动力学, 25 checkpoints × 7 timesteps)
Phase 2: Exp A (Per-Layer), Exp B (Class-Conditional), Exp C (Overlap)
"""
import sys, os, glob, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
from models.dit import DiT_S_2
from data.dataset import CachedPixelDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = "cuda"
N_SAMPLES = 2048
TIMESTEPS = [0, 50, 100, 250, 500, 750, 999]
ALL_LAYERS = list(range(12))
SUBSPACE_K = 30

def get_alphas_cumprod(num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, num_timesteps, device=DEVICE)
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0)

ALPHAS_CUMPROD = get_alphas_cumprod()

# ============================================================
# 公平对比: 两个 CIFAR-10 模型, 都是 500 epoch
# ============================================================
PHASE1_SERIES = [
    ("CIFAR-10 baseline (FID=13.63)",
     "outputs/cifar10_baseline_500/checkpoint_epoch*.pt",
     "./data/cifar10_pixels_32", 10, "#1f77b4", "o"),
    ("CIFAR-10 MCR² L7 (FID=13.78)",
     "outputs/cifar10_mcr2_ema_layer7_lam0003_500/checkpoint_epoch*.pt",
     "./data/cifar10_pixels_32", 10, "#ff7f0e", "s"),
]

PHASE2_MODELS = [
    ("CIFAR-10 baseline", "outputs/cifar10_baseline_500/checkpoint_epoch0499.pt",
     "./data/cifar10_pixels_32", 10),
    ("CIFAR-10 MCR² L7", "outputs/cifar10_mcr2_ema_layer7_lam0003_500/checkpoint_epoch0499.pt",
     "./data/cifar10_pixels_32", 10),
]


def extract_epoch(path):
    base = os.path.basename(path)
    if "epoch" in base:
        return int(base.split("epoch")[1].split(".")[0])
    return -1

def select_checkpoints(ckpt_paths, max_ckpts=8):
    if len(ckpt_paths) <= max_ckpts:
        return ckpt_paths
    indices = np.linspace(0, len(ckpt_paths) - 1, max_ckpts, dtype=int)
    return [ckpt_paths[i] for i in indices]

def load_model(ckpt_path, num_classes):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiT_S_2(input_size=32, in_channels=3, num_classes=num_classes,
                     class_dropout_prob=0.1, learn_sigma=False)
    if "ema_model" in ckpt:
        model.load_state_dict(ckpt["ema_model"])
    else:
        model.load_state_dict(ckpt["model"])
    return model.to(DEVICE).eval()

def compute_erank_gpu(feat):
    feat_c = feat - feat.mean(dim=0, keepdim=True)
    S = torch.linalg.svdvals(feat_c)
    S_norm = S / S.sum()
    S_pos = S_norm[S_norm > 1e-10]
    return torch.exp(-torch.sum(S_pos * torch.log(S_pos))).item()

def compute_k90_gpu(feat):
    feat_c = feat - feat.mean(dim=0, keepdim=True)
    S = torch.linalg.svdvals(feat_c)
    cumvar = torch.cumsum(S ** 2, dim=0)
    total_var = cumvar[-1]
    k90 = (cumvar < 0.9 * total_var).sum().item() + 1
    return min(k90, len(S))

def compute_avg_cos_gpu(feat):
    Z = F.normalize(feat, dim=1)
    cos_sim = Z @ Z.T
    B = Z.shape[0]
    mask = ~torch.eye(B, dtype=torch.bool, device=Z.device)
    return cos_sim[mask].mean().item()

@torch.no_grad()
def make_noisy(x_clean, t_val):
    sqrt_alpha = ALPHAS_CUMPROD[t_val].sqrt()
    sqrt_one_minus_alpha = (1.0 - ALPHAS_CUMPROD[t_val]).sqrt()
    torch.manual_seed(42)
    noise = torch.randn_like(x_clean)
    return sqrt_alpha * x_clean + sqrt_one_minus_alpha * noise

@torch.no_grad()
def extract_features(model, x_t, t_val, y, layer_idx):
    t = torch.full((x_t.shape[0],), t_val, device=DEVICE, dtype=torch.long)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        _, feat = model(x_t, t, y, return_features=True, feature_layer_idx=layer_idx)
    return feat.float().mean(dim=1)

def compute_principal_angles_gpu(feat_t1, feat_t2, k=SUBSPACE_K):
    f1 = feat_t1 - feat_t1.mean(dim=0, keepdim=True)
    f2 = feat_t2 - feat_t2.mean(dim=0, keepdim=True)
    U1 = torch.linalg.svd(f1, full_matrices=False)[2][:k, :]
    U2 = torch.linalg.svd(f2, full_matrices=False)[2][:k, :]
    S = torch.linalg.svdvals(U1 @ U2.T)
    S = torch.clamp(S, -1.0, 1.0)
    angles = torch.acos(S)
    return angles.mean().item(), angles.cpu().numpy()


# ============================================================
# Phase 1: Per-Timestep Erank
# ============================================================
def run_phase1(out_dir):
    print("\n" + "=" * 60)
    print("  Phase 1: Per-Timestep Erank (Fair Comparison)")
    print("=" * 60)

    all_results = {}
    for label, pattern, data_dir, nc, color, marker in PHASE1_SERIES:
        ckpts = sorted(glob.glob(pattern), key=extract_epoch)
        ckpts = [c for c in ckpts if extract_epoch(c) >= 0]
        if not ckpts or not os.path.exists(data_dir):
            print(f"[SKIP] {label}")
            continue
        ckpts = select_checkpoints(ckpts)

        print(f"\n  {label} ({len(ckpts)} checkpoints)")

        ds = CachedPixelDataset(data_dir, train=True)
        torch.manual_seed(42)
        idx = torch.randperm(len(ds))[:N_SAMPLES]
        x_clean = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
        y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)

        series_results = []
        for ckpt_path in ckpts:
            ep = extract_epoch(ckpt_path)
            model = load_model(ckpt_path, nc)

            # 提取每个时间步特征
            feat_dict = {}
            for t_val in TIMESTEPS:
                x_t = make_noisy(x_clean, t_val)
                feat_dict[t_val] = extract_features(model, x_t, t_val, y, 5)  # Layer 5

            # 每个时间步指标
            per_t = {}
            for t_val in TIMESTEPS:
                per_t[t_val] = {
                    "erank": compute_erank_gpu(feat_dict[t_val]),
                    "k90": compute_k90_gpu(feat_dict[t_val]),
                    "avg_cos": compute_avg_cos_gpu(feat_dict[t_val]),
                }

            # 主角度
            angles_matrix = {}
            for t1, t2 in itertools.combinations(TIMESTEPS, 2):
                mean_angle, _ = compute_principal_angles_gpu(feat_dict[t1], feat_dict[t2])
                angles_matrix[f"{t1}-{t2}"] = mean_angle

            # 全局 erank
            all_feat = torch.cat([feat_dict[t] for t in TIMESTEPS], dim=0)
            global_erank = compute_erank_gpu(all_feat)

            result = {
                "epoch": ep,
                "global_erank": global_erank,
                "per_timestep": {str(t): m for t, m in per_t.items()},
                "angles": angles_matrix,
            }
            series_results.append(result)

            eranks_str = " | ".join(f"t={t}:{per_t[t]['erank']:.0f}" for t in TIMESTEPS)
            print(f"    ep{ep:04d}: global={global_erank:.0f}  {eranks_str}")

            del model, feat_dict, all_feat
            torch.cuda.empty_cache()

        all_results[label] = {"checkpoints": series_results, "color": color, "marker": marker}
        del x_clean, y
        torch.cuda.empty_cache()

    # 保存
    with open(os.path.join(out_dir, "phase1_timestep_erank.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[SAVED] phase1_timestep_erank.json")

    # 绘图
    plot_phase1(all_results, out_dir)
    return all_results


def plot_phase1(all_results, out_dir):
    labels = list(all_results.keys())

    # Fig 1: Per-timestep erank (final epoch)
    fig, ax = plt.subplots(figsize=(10, 6))
    for label in labels:
        info = all_results[label]
        last = info["checkpoints"][-1]
        ts = sorted([int(t) for t in last["per_timestep"].keys()])
        eranks = [last["per_timestep"][str(t)]["erank"] for t in ts]
        ax.plot(ts, eranks, marker=info["marker"], color=info["color"],
                linestyle="-" if "baseline" in label.lower() else "--",
                label=label, linewidth=2, markersize=8)
    ax.set_xlabel("Timestep t", fontsize=12)
    ax.set_ylabel("Erank", fontsize=12)
    ax.set_title("Per-Timestep Erank — Fair Comparison (500ep, Layer 5)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_erank_per_timestep.png"), dpi=150)
    plt.close(fig)
    print("[PLOT] fig1_erank_per_timestep.png")

    # Fig 2: k90
    fig, ax = plt.subplots(figsize=(10, 6))
    for label in labels:
        info = all_results[label]
        last = info["checkpoints"][-1]
        ts = sorted([int(t) for t in last["per_timestep"].keys()])
        k90s = [last["per_timestep"][str(t)]["k90"] for t in ts]
        ax.plot(ts, k90s, marker=info["marker"], color=info["color"],
                linestyle="-" if "baseline" in label.lower() else "--",
                label=label, linewidth=2, markersize=8)
    ax.set_xlabel("Timestep t", fontsize=12)
    ax.set_ylabel("k (dims for 90% var)", fontsize=12)
    ax.set_title("Dimensions for 90% Variance — Fair Comparison (500ep, Layer 5)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_k90_per_timestep.png"), dpi=150)
    plt.close(fig)
    print("[PLOT] fig2_k90_per_timestep.png")

    # Fig 3: Principal angles heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, label in zip(axes, labels):
        info = all_results[label]
        last = info["checkpoints"][-1]
        ts = sorted(TIMESTEPS)
        n = len(ts)
        grid = np.zeros((n, n))
        for i, t1 in enumerate(ts):
            for j, t2 in enumerate(ts):
                if i != j:
                    key = f"{min(t1,t2)}-{max(t1,t2)}"
                    grid[i, j] = last["angles"].get(key, 0.0)
        im = ax.imshow(grid, cmap='RdYlBu_r', vmin=0, vmax=1.57, aspect='equal')
        ax.set_xticks(range(n))
        ax.set_xticklabels([str(t) for t in ts], fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels([str(t) for t in ts], fontsize=8)
        ax.set_title(label, fontsize=10)
        for i in range(n):
            for j in range(n):
                if i != j:
                    deg = grid[i, j] * 180 / math.pi
                    ax.text(j, i, f"{deg:.0f}°", ha='center', va='center',
                           fontsize=7, color='black' if deg < 60 else 'white')
    fig.colorbar(im, ax=axes, label='Mean Principal Angle (rad)', shrink=0.7)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_principal_angles.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("[PLOT] fig3_principal_angles.png")

    # Fig 4: Training dynamics
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    cmap = plt.cm.viridis
    for ax, label in zip(axes, labels):
        info = all_results[label]
        for t_idx, t_val in enumerate(TIMESTEPS):
            color = cmap(t_idx / (len(TIMESTEPS) - 1))
            epochs = [c["epoch"] for c in info["checkpoints"]]
            eranks = [c["per_timestep"][str(t_val)]["erank"] for c in info["checkpoints"]]
            ax.plot(epochs, eranks, marker='o', color=color,
                    label=f"t={t_val}", linewidth=1.5, markersize=4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Erank")
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Per-Timestep Erank Across Training", fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_training_dynamics.png"), dpi=150)
    plt.close(fig)
    print("[PLOT] fig4_training_dynamics.png")

    # Fig 5: avg_cos
    fig, ax = plt.subplots(figsize=(10, 6))
    for label in labels:
        info = all_results[label]
        last = info["checkpoints"][-1]
        ts = sorted([int(t) for t in last["per_timestep"].keys()])
        avg_coss = [last["per_timestep"][str(t)]["avg_cos"] for t in ts]
        ax.plot(ts, avg_coss, marker=info["marker"], color=info["color"],
                linestyle="-" if "baseline" in label.lower() else "--",
                label=label, linewidth=2, markersize=8)
    ax.set_xlabel("Timestep t", fontsize=12)
    ax.set_ylabel("avg_cos", fontsize=12)
    ax.set_title("Per-Timestep avg_cos — Fair Comparison (500ep, Layer 5)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_avgcos.png"), dpi=150)
    plt.close(fig)
    print("[PLOT] fig5_avgcos.png")


# ============================================================
# Phase 2 Exp A: Per-Layer erank(t)
# ============================================================
def run_exp_a(out_dir):
    print("\n" + "=" * 60)
    print("  Exp A: Per-Layer Erank(t)")
    print("=" * 60)

    results = {}
    for label, ckpt_path, data_dir, nc in PHASE2_MODELS:
        if not os.path.exists(ckpt_path) or not os.path.exists(data_dir):
            print(f"  [SKIP] {label}")
            continue

        print(f"\n  {label}")
        model = load_model(ckpt_path, nc)
        ds = CachedPixelDataset(data_dir, train=True)
        torch.manual_seed(42)
        idx = torch.randperm(len(ds))[:N_SAMPLES]
        x_clean = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
        y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)

        erank_matrix = {}
        k90_matrix = {}
        for layer in ALL_LAYERS:
            erank_matrix[layer] = {}
            k90_matrix[layer] = {}
            for t_val in TIMESTEPS:
                x_t = make_noisy(x_clean, t_val)
                feat = extract_features(model, x_t, t_val, y, layer)
                erank_matrix[layer][t_val] = compute_erank_gpu(feat)
                k90_matrix[layer][t_val] = compute_k90_gpu(feat)
            eranks_str = " ".join(f"{erank_matrix[layer][t]:.0f}" for t in TIMESTEPS)
            print(f"    L{layer:2d}: {eranks_str}")

        results[label] = {
            "erank": {str(l): {str(t): v for t, v in tv.items()} for l, tv in erank_matrix.items()},
            "k90": {str(l): {str(t): v for t, v in tv.items()} for l, tv in k90_matrix.items()},
        }
        del model, x_clean, y
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "exp_a_per_layer.json"), "w") as f:
        json.dump(results, f, indent=2)

    # 热图
    n_models = len(results)
    if n_models == 0:
        return results
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 6))
    if n_models == 1:
        axes = [axes]
    for ax, (label, info) in zip(axes, results.items()):
        matrix = np.zeros((12, len(TIMESTEPS)))
        for i, layer in enumerate(ALL_LAYERS):
            for j, t_val in enumerate(TIMESTEPS):
                matrix[i, j] = info["erank"][str(layer)][str(t_val)]
        im = ax.imshow(matrix, aspect='auto', cmap='viridis')
        ax.set_xticks(range(len(TIMESTEPS)))
        ax.set_xticklabels([str(t) for t in TIMESTEPS], fontsize=8)
        ax.set_yticks(range(12))
        ax.set_yticklabels([f"L{l}" for l in ALL_LAYERS], fontsize=8)
        ax.set_xlabel("Timestep t")
        ax.set_ylabel("Layer")
        ax.set_title(label, fontsize=10)
        for i in range(12):
            for j in range(len(TIMESTEPS)):
                ax.text(j, i, f"{matrix[i,j]:.0f}", ha='center', va='center',
                       fontsize=6, color='white' if matrix[i,j] < matrix.max()*0.6 else 'black')
        fig.colorbar(im, ax=ax, shrink=0.8, label='erank')
    fig.suptitle("Per-Layer Erank × Timestep — Fair Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_a1_layer_timestep_erank.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("[PLOT] fig_a1_layer_timestep_erank.png")

    # 差值图: MCR² - baseline
    if len(results) == 2:
        labels_list = list(results.keys())
        bl = results[labels_list[0]]
        mcr = results[labels_list[1]]
        fig, ax = plt.subplots(figsize=(8, 6))
        diff = np.zeros((12, len(TIMESTEPS)))
        for i, layer in enumerate(ALL_LAYERS):
            for j, t_val in enumerate(TIMESTEPS):
                diff[i, j] = (mcr["erank"][str(layer)][str(t_val)]
                              - bl["erank"][str(layer)][str(t_val)])
        vmax = max(abs(diff.min()), abs(diff.max()))
        im = ax.imshow(diff, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(TIMESTEPS)))
        ax.set_xticklabels([str(t) for t in TIMESTEPS], fontsize=8)
        ax.set_yticks(range(12))
        ax.set_yticklabels([f"L{l}" for l in ALL_LAYERS], fontsize=8)
        ax.set_xlabel("Timestep t")
        ax.set_ylabel("Layer")
        ax.set_title("Erank Difference (MCR² L7 - Baseline)", fontsize=12)
        for i in range(12):
            for j in range(len(TIMESTEPS)):
                ax.text(j, i, f"{diff[i,j]:+.0f}", ha='center', va='center',
                       fontsize=6, color='black')
        fig.colorbar(im, ax=ax, shrink=0.8, label='Δerank')
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_a2_erank_diff.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print("[PLOT] fig_a2_erank_diff.png")

    return results


# ============================================================
# Phase 2 Exp B: Class-Conditional
# ============================================================
def run_exp_b(out_dir):
    print("\n" + "=" * 60)
    print("  Exp B: Class-Conditional Erank")
    print("=" * 60)

    # 分析两个模型
    analysis_timesteps = [0, 100, 250, 500, 750, 999]
    layer = 5
    all_results = {}

    for label, ckpt_path, data_dir, nc in PHASE2_MODELS:
        if not os.path.exists(ckpt_path):
            continue
        print(f"\n  {label}")
        model = load_model(ckpt_path, nc)
        ds = CachedPixelDataset(data_dir, train=True)
        x_all = torch.stack([ds[i][0] for i in range(len(ds))]).to(DEVICE)
        y_all = torch.tensor([ds[i][1] for i in range(len(ds))]).to(DEVICE)

        results = {}
        for t_val in analysis_timesteps:
            x_t = make_noisy(x_all, t_val)
            feat = extract_features(model, x_t, t_val, y_all, layer)
            global_erank = compute_erank_gpu(feat)

            per_class = {}
            class_feats = {}
            for c in range(nc):
                mask = (y_all == c)
                f_c = feat[mask]
                class_feats[c] = f_c
                per_class[c] = compute_erank_gpu(f_c)

            class_angles = {}
            for c1, c2 in itertools.combinations(range(nc), 2):
                f1 = class_feats[c1] - class_feats[c1].mean(0, keepdim=True)
                f2 = class_feats[c2] - class_feats[c2].mean(0, keepdim=True)
                V1 = torch.linalg.svd(f1, full_matrices=False)[2][:SUBSPACE_K, :]
                V2 = torch.linalg.svd(f2, full_matrices=False)[2][:SUBSPACE_K, :]
                S = torch.linalg.svdvals(V1 @ V2.T)
                S = torch.clamp(S, -1.0, 1.0)
                angles = torch.acos(S)
                class_angles[f"{c1}-{c2}"] = angles.mean().item()

            mean_angle = np.mean(list(class_angles.values()))
            eranks_str = " ".join(f"c{c}:{per_class[c]:.0f}" for c in range(nc))
            print(f"    t={t_val}: global={global_erank:.0f}  angle={mean_angle*180/math.pi:.1f}°  {eranks_str}")

            results[str(t_val)] = {
                "global_erank": global_erank,
                "per_class_erank": {str(k): v for k, v in per_class.items()},
                "mean_class_angle_rad": mean_angle,
                "class_angles": class_angles,
            }

        all_results[label] = results
        del model, x_all, y_all
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "exp_b_class_conditional.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # 绘图: per-class erank (两个模型)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    cmap = plt.cm.tab10
    for ax, (model_label, results) in zip(axes, all_results.items()):
        nc = 10
        for c in range(nc):
            ts_sorted = sorted(results.keys(), key=int)
            eranks = [results[t]["per_class_erank"][str(c)] for t in ts_sorted]
            ax.plot([int(t) for t in ts_sorted], eranks, marker='o', color=cmap(c),
                    label=f"Class {c}", linewidth=1.5, markersize=4)
        global_eranks = [results[t]["global_erank"] for t in ts_sorted]
        ax.plot([int(t) for t in ts_sorted], global_eranks, 'k--', linewidth=2.5,
                label="Global", marker='D', markersize=6)
        ax.set_xlabel("Timestep t", fontsize=12)
        ax.set_ylabel("Erank", fontsize=12)
        ax.set_title(f"Class-Conditional Erank — {model_label}", fontsize=11)
        ax.legend(fontsize=7, ncol=4)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_b1_class_erank.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("[PLOT] fig_b1_class_erank.png")

    # 绘图: class angle comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_label, results in all_results.items():
        ts_sorted = sorted(results.keys(), key=int)
        angles = [results[t]["mean_class_angle_rad"] * 180 / math.pi for t in ts_sorted]
        is_bl = "baseline" in model_label.lower()
        ax.plot([int(t) for t in ts_sorted], angles,
                marker='o' if is_bl else 's',
                linestyle='-' if is_bl else '--',
                label=model_label, linewidth=2, markersize=8)
    ax.set_xlabel("Timestep t", fontsize=12)
    ax.set_ylabel("Mean Class-Pair Angle (°)", fontsize=12)
    ax.set_title("Class Separation Across Timesteps", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_b2_class_angle_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("[PLOT] fig_b2_class_angle_comparison.png")

    return all_results


# ============================================================
# Phase 2 Exp C: Singular Vector Overlap
# ============================================================
def run_exp_c(out_dir):
    print("\n" + "=" * 60)
    print("  Exp C: Singular Vector Overlap")
    print("=" * 60)

    results = {}
    for label, ckpt_path, data_dir, nc in PHASE2_MODELS:
        if not os.path.exists(ckpt_path) or not os.path.exists(data_dir):
            continue

        print(f"\n  {label}")
        model = load_model(ckpt_path, nc)
        ds = CachedPixelDataset(data_dir, train=True)
        torch.manual_seed(42)
        idx = torch.randperm(len(ds))[:N_SAMPLES]
        x_clean = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
        y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)

        top_k = SUBSPACE_K
        V_dict = {}
        S_dict = {}
        for t_val in TIMESTEPS:
            x_t = make_noisy(x_clean, t_val)
            feat = extract_features(model, x_t, t_val, y, 5)
            feat_c = feat - feat.mean(dim=0, keepdim=True)
            U, S, Vh = torch.linalg.svd(feat_c, full_matrices=False)
            V_dict[t_val] = Vh[:top_k, :]
            S_dict[t_val] = S

        overlap = {}
        for t1 in TIMESTEPS:
            for t2 in TIMESTEPS:
                G = V_dict[t1] @ V_dict[t2].T
                ov = (G ** 2).sum().item() / top_k
                overlap[f"{t1}-{t2}"] = ov

        sv_spectrum = {}
        for t_val in TIMESTEPS:
            sv = S_dict[t_val].cpu().numpy()[:50]
            sv_spectrum[str(t_val)] = sv.tolist()

        dim_importance = {}
        for t_val in TIMESTEPS:
            S = S_dict[t_val][:top_k]
            Vh = V_dict[t_val]
            imp = (S[:, None] ** 2 * Vh ** 2).sum(dim=0)
            imp = imp / imp.sum()
            dim_importance[str(t_val)] = imp.cpu().numpy().tolist()

        results[label] = {
            "overlap": overlap,
            "sv_spectrum": sv_spectrum,
            "dim_importance": dim_importance,
        }

        for t1 in TIMESTEPS:
            row = " ".join(f"{overlap[f'{t1}-{t2}']:.2f}" for t2 in TIMESTEPS)
            print(f"    t={t1:4d}: {row}")

        del model, x_clean, y, V_dict, S_dict
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "exp_c_sv_overlap.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Overlap heatmaps
    n_models = len(results)
    if n_models == 0:
        return results
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]
    for ax, (label, info) in zip(axes, results.items()):
        n = len(TIMESTEPS)
        grid = np.zeros((n, n))
        for i, t1 in enumerate(TIMESTEPS):
            for j, t2 in enumerate(TIMESTEPS):
                grid[i, j] = info["overlap"][f"{t1}-{t2}"]
        im = ax.imshow(grid, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='equal')
        ax.set_xticks(range(n))
        ax.set_xticklabels([str(t) for t in TIMESTEPS], fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels([str(t) for t in TIMESTEPS], fontsize=8)
        ax.set_title(label, fontsize=10)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{grid[i,j]:.2f}", ha='center', va='center', fontsize=7,
                       color='white' if grid[i,j] > 0.7 else 'black')
    fig.colorbar(im, ax=axes, label='Subspace Overlap', shrink=0.8)
    fig.suptitle("Top-30 Subspace Overlap — Fair Comparison", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_c1_overlap_heatmap.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("[PLOT] fig_c1_overlap_heatmap.png")

    # SV spectrum
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]
    cmap = plt.cm.viridis
    for ax, (label, info) in zip(axes, results.items()):
        for idx, t_val in enumerate(TIMESTEPS):
            color = cmap(idx / (len(TIMESTEPS) - 1))
            sv = info["sv_spectrum"][str(t_val)]
            ax.semilogy(range(len(sv)), sv, color=color, label=f"t={t_val}", linewidth=1.5)
        ax.set_xlabel("Singular Value Index")
        ax.set_ylabel("Singular Value (log)")
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Singular Value Spectrum", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_c2_sv_spectrum.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("[PLOT] fig_c2_sv_spectrum.png")

    # Dimension importance
    for label, info in results.items():
        fig, ax = plt.subplots(figsize=(14, 5))
        imp_t0 = np.array(info["dim_importance"]["0"])
        top_dims = np.argsort(imp_t0)[::-1][:50]
        matrix = np.zeros((len(TIMESTEPS), 50))
        for i, t_val in enumerate(TIMESTEPS):
            imp = np.array(info["dim_importance"][str(t_val)])
            matrix[i, :] = imp[top_dims]
        im = ax.imshow(matrix, aspect='auto', cmap='hot')
        ax.set_yticks(range(len(TIMESTEPS)))
        ax.set_yticklabels([f"t={t}" for t in TIMESTEPS])
        ax.set_xlabel("Top-50 Dimensions (sorted by t=0 importance)")
        ax.set_title(f"Dimension Importance — {label}", fontsize=11)
        fig.colorbar(im, ax=ax, label='Importance', shrink=0.8)
        plt.tight_layout()
        safe_name = label.replace(" ", "_").replace("²", "2")
        fig.savefig(os.path.join(out_dir, f"fig_c3_dim_importance_{safe_name}.png"),
                   dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"[PLOT] fig_c3_dim_importance_{safe_name}.png")

    return results


# ============================================================
# Main
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-phase1", action="store_true")
    parser.add_argument("--skip-a", action="store_true")
    parser.add_argument("--skip-b", action="store_true")
    parser.add_argument("--skip-c", action="store_true")
    args = parser.parse_args()

    out_dir = "scripts/fair_comparison_results"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("  Fair Comparison Analysis")
    print("  Baseline 500ep (FID=13.63) vs MCR² L7 500ep (FID=13.78)")
    print(f"  Output: {out_dir}")
    print("=" * 60)

    if not args.skip_phase1:
        run_phase1(out_dir)
    else:
        print("[SKIP] Phase 1")

    if not args.skip_a:
        run_exp_a(out_dir)
    else:
        print("[SKIP] Exp A")

    if not args.skip_b:
        run_exp_b(out_dir)
    else:
        print("[SKIP] Exp B")

    if not args.skip_c:
        run_exp_c(out_dir)
    else:
        print("[SKIP] Exp C")

    print("\n" + "=" * 60)
    print("  ALL DONE — Fair Comparison Analysis Complete")
    print(f"  Results: {out_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
