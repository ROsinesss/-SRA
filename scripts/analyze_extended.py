#!/usr/bin/env python3
"""
Extended Analysis: Exp A (High-λ) + Exp C (Gradient Conflict) + Exp B (Subspace Ablation)
==========================================================================================

Exp A: High-λ (λ=0.5 at L2) vs Low-λ (λ=0.003 at L7) MCR² per-timestep erank + per-layer
       看强正则化是否真的"破坏"子空间结构

Exp C: Gradient Conflict Analysis
       对同一 batch 和不同 timestep, 计算:
         g_diff = ∇_θ L_diff
         g_mcr2 = ∇_θ L_mcr2   (with λ=1)
       报告 cosine(g_diff, g_mcr2) 在不同时间步的值
       如果 ≈0 → MCR² 被 optimizer 自然忽略
       如果 <<0 → denoising 和 MCR² 目标冲突
       
Exp B: Subspace Ablation (简化版)
       对于 baseline 模型, 生成样本时 (在特定层) 投影特征到"去掉某时间步子空间"
       的方向, 统计 pixel-level 变化

所有数据 **一次性全部加载到 GPU**，N=4096 样本。
"""
import sys, os, json, math, itertools, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.dit import DiT_S_2
from data.dataset import CachedPixelDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = "cuda"
N_SAMPLES = 4096
TIMESTEPS = [0, 50, 100, 250, 500, 750, 999]
ALL_LAYERS = list(range(12))
SUBSPACE_K = 30


def get_alphas_cumprod(num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, num_timesteps, device=DEVICE)
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0)

ALPHAS_CUMPROD = get_alphas_cumprod()

# Models for Exp A & C (三个 CIFAR-10 模型)
MODELS = [
    # (label, ckpt, num_classes, mcr2_layer, mcr2_lambda)
    ("Baseline",        "outputs/cifar10_baseline_500/checkpoint_epoch0499.pt",       10, None, 0.0),
    ("MCR² L7 λ=0.003", "outputs/cifar10_mcr2_ema_layer7_lam0003_500/checkpoint_epoch0499.pt", 10, 7, 0.003),
    ("MCR² L2 λ=0.5",   "outputs/cifar10_mcr2_500/checkpoint_epoch0299.pt",           10, 2, 0.5),
]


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
    k90 = (cumvar < 0.9 * cumvar[-1]).sum().item() + 1
    return min(k90, len(S))


@torch.no_grad()
def make_noisy(x_clean, t_val, seed=42):
    sqrt_alpha = ALPHAS_CUMPROD[t_val].sqrt()
    sqrt_one_minus = (1.0 - ALPHAS_CUMPROD[t_val]).sqrt()
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    noise = torch.randn(x_clean.shape, generator=g, device=DEVICE, dtype=x_clean.dtype)
    return sqrt_alpha * x_clean + sqrt_one_minus * noise, noise


@torch.no_grad()
def extract_features(model, x_t, t_val, y, layer_idx):
    t = torch.full((x_t.shape[0],), t_val, device=DEVICE, dtype=torch.long)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        _, feat = model(x_t, t, y, return_features=True, feature_layer_idx=layer_idx)
    return feat.float().mean(dim=1)


# =============================================================================
# Exp A: Per-timestep + Per-layer erank for λ=0.5 model
# =============================================================================
def run_exp_a(out_dir, x_clean, y):
    """对三个模型做 per-timestep + per-layer erank, 对比 λ=0.5 的影响"""
    print("\n" + "=" * 70)
    print("  Exp A: High-λ MCR² Per-Timestep & Per-Layer Erank")
    print("=" * 70)

    results = {}
    for label, ckpt, nc, mcr2_layer, mcr2_lam in MODELS:
        if not os.path.exists(ckpt):
            print(f"  [SKIP] {label}: {ckpt}")
            continue

        print(f"\n  {label}  [mcr2_layer={mcr2_layer}, λ={mcr2_lam}]")
        t0 = time.time()
        model = load_model(ckpt, nc)

        # 对每层每时间步计算 erank
        erank_mat = {}
        k90_mat = {}
        avg_cos_mat = {}
        for layer in ALL_LAYERS:
            erank_mat[layer] = {}
            k90_mat[layer] = {}
            avg_cos_mat[layer] = {}
            for t_val in TIMESTEPS:
                x_t, _ = make_noisy(x_clean, t_val)
                feat = extract_features(model, x_t, t_val, y, layer)
                erank_mat[layer][t_val] = compute_erank_gpu(feat)
                k90_mat[layer][t_val] = compute_k90_gpu(feat)
                z = F.normalize(feat, dim=1)
                cs = z @ z.T
                B = z.shape[0]
                mask = ~torch.eye(B, dtype=torch.bool, device=z.device)
                avg_cos_mat[layer][t_val] = cs[mask].mean().item()

            erow = " ".join(f"{erank_mat[layer][t]:.0f}" for t in TIMESTEPS)
            print(f"    L{layer:2d}: {erow}")

        # Global erank (mixed timesteps, Layer 5)
        feats_mix = []
        for t_val in TIMESTEPS:
            x_t, _ = make_noisy(x_clean, t_val)
            feat = extract_features(model, x_t, t_val, y, 5)
            feats_mix.append(feat)
        global_erank_L5 = compute_erank_gpu(torch.cat(feats_mix, dim=0))

        # Overlap matrix at Layer 5 (for comparison with fair comparison run)
        V_dict = {}
        for t_val in TIMESTEPS:
            x_t, _ = make_noisy(x_clean, t_val)
            feat = extract_features(model, x_t, t_val, y, 5)
            feat_c = feat - feat.mean(dim=0, keepdim=True)
            _, _, Vh = torch.linalg.svd(feat_c, full_matrices=False)
            V_dict[t_val] = Vh[:SUBSPACE_K, :]
        overlap = {}
        for t1 in TIMESTEPS:
            for t2 in TIMESTEPS:
                G = V_dict[t1] @ V_dict[t2].T
                overlap[f"{t1}-{t2}"] = (G ** 2).sum().item() / SUBSPACE_K

        results[label] = {
            "mcr2_layer": mcr2_layer,
            "mcr2_lambda": mcr2_lam,
            "erank": {str(l): {str(t): v for t, v in tv.items()} for l, tv in erank_mat.items()},
            "k90": {str(l): {str(t): v for t, v in tv.items()} for l, tv in k90_mat.items()},
            "avg_cos": {str(l): {str(t): v for t, v in tv.items()} for l, tv in avg_cos_mat.items()},
            "global_erank_L5": global_erank_L5,
            "overlap_L5": overlap,
        }
        print(f"    global_erank (L5, mixed): {global_erank_L5:.1f}")
        print(f"    [time] {time.time()-t0:.1f}s")
        del model, feats_mix, V_dict
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "exp_a_highlambda.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  [SAVED] exp_a_highlambda.json")

    # 绘图 1: 三个模型的 per-layer heatmap (L5 row 突出)
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 6))
    if n_models == 1:
        axes = [axes]
    labels_list = list(results.keys())
    vmax = max(np.array([[results[lab]["erank"][str(l)][str(t)]
                           for t in TIMESTEPS] for l in ALL_LAYERS]).max()
               for lab in labels_list)

    for ax, label in zip(axes, labels_list):
        info = results[label]
        matrix = np.zeros((12, len(TIMESTEPS)))
        for i, layer in enumerate(ALL_LAYERS):
            for j, t_val in enumerate(TIMESTEPS):
                matrix[i, j] = info["erank"][str(layer)][str(t_val)]
        im = ax.imshow(matrix, aspect='auto', cmap='viridis', vmin=0, vmax=vmax)
        ax.set_xticks(range(len(TIMESTEPS)))
        ax.set_xticklabels([str(t) for t in TIMESTEPS], fontsize=8)
        ax.set_yticks(range(12))
        ax.set_yticklabels([f"L{l}" for l in ALL_LAYERS], fontsize=8)
        ax.set_xlabel("Timestep t")
        ax.set_ylabel("Layer")
        ax.set_title(label, fontsize=10)
        # 标记正则化层
        if info["mcr2_layer"] is not None:
            ax.axhline(info["mcr2_layer"] + 0.5, color='red', linestyle='--', linewidth=1)
            ax.axhline(info["mcr2_layer"] - 0.5, color='red', linestyle='--', linewidth=1)
        for i in range(12):
            for j in range(len(TIMESTEPS)):
                ax.text(j, i, f"{matrix[i,j]:.0f}", ha='center', va='center',
                       fontsize=6, color='white' if matrix[i,j] < vmax*0.6 else 'black')
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Per-Layer Erank × Timestep — Three Models", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_a1_heatmap_3models.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  [PLOT] fig_a1_heatmap_3models.png")

    # 绘图 2: L5 erank(t) 叠加三个模型
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['#1f77b4', '#ff7f0e', '#d62728']

    # L5 erank
    ax = axes[0]
    for label, color in zip(labels_list, colors):
        info = results[label]
        eranks = [info["erank"]["5"][str(t)] for t in TIMESTEPS]
        ax.plot(TIMESTEPS, eranks, marker='o', color=color, label=label,
                linewidth=2, markersize=7)
    ax.set_xlabel("Timestep t")
    ax.set_ylabel("Erank")
    ax.set_title("Layer 5 Erank(t)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # MCR² 正则化层上的 erank
    ax = axes[1]
    for label, color in zip(labels_list, colors):
        info = results[label]
        layer = info["mcr2_layer"] if info["mcr2_layer"] is not None else 5
        eranks = [info["erank"][str(layer)][str(t)] for t in TIMESTEPS]
        ax.plot(TIMESTEPS, eranks, marker='o', color=color,
                label=f"{label} (L{layer})", linewidth=2, markersize=7)
    ax.set_xlabel("Timestep t")
    ax.set_ylabel("Erank at MCR² layer")
    ax.set_title("Erank at MCR²-regularized Layer")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # L2 erank (λ=0.5 的正则化层)
    ax = axes[2]
    for label, color in zip(labels_list, colors):
        info = results[label]
        eranks = [info["erank"]["2"][str(t)] for t in TIMESTEPS]
        ax.plot(TIMESTEPS, eranks, marker='o', color=color, label=label,
                linewidth=2, markersize=7)
    ax.set_xlabel("Timestep t")
    ax.set_ylabel("Erank")
    ax.set_title("Layer 2 Erank(t)  [λ=0.5 regularized here]")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_a2_erank_curves.png"), dpi=150)
    plt.close(fig)
    print("  [PLOT] fig_a2_erank_curves.png")

    # 绘图 3: 三个模型的 L5 overlap heatmap 并排
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]
    for ax, label in zip(axes, labels_list):
        info = results[label]
        n = len(TIMESTEPS)
        grid = np.zeros((n, n))
        for i, t1 in enumerate(TIMESTEPS):
            for j, t2 in enumerate(TIMESTEPS):
                grid[i, j] = info["overlap_L5"][f"{t1}-{t2}"]
        im = ax.imshow(grid, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='equal')
        ax.set_xticks(range(n))
        ax.set_xticklabels([str(t) for t in TIMESTEPS], fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels([str(t) for t in TIMESTEPS], fontsize=8)
        ax.set_title(label, fontsize=10)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{grid[i,j]:.2f}", ha='center', va='center',
                       fontsize=7, color='white' if grid[i,j] > 0.7 else 'black')
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("L5 Subspace Overlap — Three Models", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_a3_overlap_3models.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  [PLOT] fig_a3_overlap_3models.png")

    return results


# =============================================================================
# Exp C: Gradient Conflict Analysis
# =============================================================================
def compute_mcr2_loss(features, eps=0.5, normalize=True):
    """
    一阶 MCR² loss (不用 EMA): L_mcr2 = -R(Z) = -0.5/m * log det(I + α Z^T Z)
    α = d / (m * eps^2)
    """
    # features: (B, N, D) → (B, D)
    Z = features.mean(dim=1)
    m, d = Z.shape
    if normalize:
        Z = F.normalize(Z, p=2, dim=1)
    G = Z.t() @ Z  # (d, d)
    alpha = d / (m * eps ** 2)
    I = torch.eye(d, device=Z.device, dtype=Z.dtype)
    M = I + alpha * G + 1e-6 * I
    sign, logdet = torch.linalg.slogdet(M)
    R = 0.5 * logdet / m
    return -R  # maximize R ⇒ minimize -R


def flatten_grads(model, only_params=None):
    """
    将所有参数的梯度flatten成一个 1D 向量 (对齐版本: 无梯度的参数用 0 填充).
    这样两次不同 backward 得到的向量长度一致, 可以正确计算 cosine.
    """
    grads = []
    for name, p in model.named_parameters():
        if only_params is not None and name not in only_params:
            continue
        if p.grad is None:
            grads.append(torch.zeros_like(p).flatten())
        else:
            grads.append(p.grad.detach().flatten())
    return torch.cat(grads) if grads else torch.tensor([], device=DEVICE)


def run_exp_c(out_dir, x_clean_subset, y_subset):
    """
    对每个模型、每个时间步, 计算 cosine(g_diff, g_mcr2)
    batch_size=256, 使用一个 batch, 重复 5 次取平均
    """
    print("\n" + "=" * 70)
    print("  Exp C: Gradient Conflict Analysis")
    print("=" * 70)

    # 选 256 个样本一个 batch (足够大但单次 backward 可接受)
    B_batch = 256
    N_repeat = 5
    layers_of_interest = [2, 5, 7]  # L2 (λ=0.5 正则化), L5 (中间), L7 (λ=0.003 正则化)

    # 只用 3 个关键时间步以节省时间
    analysis_timesteps = [0, 250, 500, 750, 999]

    results = {}
    for label, ckpt, nc, mcr2_layer, mcr2_lam in MODELS:
        if not os.path.exists(ckpt):
            continue
        print(f"\n  {label}")
        model = load_model(ckpt, nc)
        model.train()  # 启用梯度 (但仍不更新参数)

        model_results = {}

        for mcr2_layer_test in layers_of_interest:
            print(f"    MCR² probe layer = L{mcr2_layer_test}:")
            per_t = {}
            for t_val in analysis_timesteps:
                cos_list = []
                norm_diff_list = []
                norm_mcr2_list = []
                for rep in range(N_repeat):
                    # 随机选 256 个样本
                    g = torch.Generator(device=DEVICE).manual_seed(rep * 100 + t_val)
                    idx = torch.randperm(x_clean_subset.shape[0], generator=g,
                                         device=DEVICE)[:B_batch]
                    x_batch = x_clean_subset[idx]
                    y_batch = y_subset[idx]

                    # 构造 x_t
                    x_t, noise = make_noisy(x_batch, t_val, seed=rep * 1000 + t_val)
                    t = torch.full((B_batch,), t_val, device=DEVICE, dtype=torch.long)

                    # ---- Gradient 1: denoising loss ----
                    model.zero_grad()
                    pred, feat = model(x_t, t, y_batch, return_features=True,
                                       feature_layer_idx=mcr2_layer_test)
                    loss_diff = F.mse_loss(pred, noise)
                    loss_diff.backward()
                    g_diff = flatten_grads(model)

                    # ---- Gradient 2: MCR² loss ----
                    model.zero_grad()
                    pred2, feat2 = model(x_t, t, y_batch, return_features=True,
                                         feature_layer_idx=mcr2_layer_test)
                    loss_mcr2 = compute_mcr2_loss(feat2, eps=0.5, normalize=True)
                    loss_mcr2.backward()
                    g_mcr2 = flatten_grads(model)

                    # cosine
                    n_diff = g_diff.norm().item() + 1e-12
                    n_mcr2 = g_mcr2.norm().item() + 1e-12
                    cos = (g_diff * g_mcr2).sum().item() / (n_diff * n_mcr2)
                    cos_list.append(cos)
                    norm_diff_list.append(n_diff)
                    norm_mcr2_list.append(n_mcr2)

                per_t[t_val] = {
                    "cos_mean": float(np.mean(cos_list)),
                    "cos_std": float(np.std(cos_list)),
                    "norm_diff": float(np.mean(norm_diff_list)),
                    "norm_mcr2": float(np.mean(norm_mcr2_list)),
                    "per_rep": cos_list,
                }
                print(f"      t={t_val:4d}: cos={per_t[t_val]['cos_mean']:+.4f}"
                      f" ± {per_t[t_val]['cos_std']:.4f}"
                      f"   |g_diff|={per_t[t_val]['norm_diff']:.3f}"
                      f"   |g_mcr2|={per_t[t_val]['norm_mcr2']:.3f}")

            model_results[f"L{mcr2_layer_test}"] = {str(t): v for t, v in per_t.items()}

        results[label] = model_results
        model.eval()
        del model
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "exp_c_gradient_conflict.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  [SAVED] exp_c_gradient_conflict.json")

    # 绘图: cosine vs timestep, 每层一个 subplot
    fig, axes = plt.subplots(1, len(layers_of_interest),
                             figsize=(6 * len(layers_of_interest), 5), sharey=True)
    colors = ['#1f77b4', '#ff7f0e', '#d62728']
    for ax, layer in zip(axes, layers_of_interest):
        for label, color in zip(results.keys(), colors):
            info = results[label][f"L{layer}"]
            ts_sorted = sorted([int(t) for t in info.keys()])
            means = [info[str(t)]["cos_mean"] for t in ts_sorted]
            stds = [info[str(t)]["cos_std"] for t in ts_sorted]
            ax.errorbar(ts_sorted, means, yerr=stds, marker='o', color=color,
                       label=label, linewidth=2, markersize=7, capsize=4)
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel("Timestep t")
        ax.set_title(f"Probe Layer L{layer}", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("cos(∇L_diff, ∇L_mcr2)")
    fig.suptitle("Gradient Conflict Between Denoising & MCR² Objectives", fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_c1_gradient_cosine.png"), dpi=150)
    plt.close(fig)
    print("  [PLOT] fig_c1_gradient_cosine.png")

    # 绘图: gradient norm ratio |g_mcr2| / |g_diff|
    fig, axes = plt.subplots(1, len(layers_of_interest),
                             figsize=(6 * len(layers_of_interest), 5), sharey=True)
    for ax, layer in zip(axes, layers_of_interest):
        for label, color in zip(results.keys(), colors):
            info = results[label][f"L{layer}"]
            ts_sorted = sorted([int(t) for t in info.keys()])
            ratios = [info[str(t)]["norm_mcr2"] / (info[str(t)]["norm_diff"] + 1e-12)
                     for t in ts_sorted]
            ax.semilogy(ts_sorted, ratios, marker='o', color=color,
                       label=label, linewidth=2, markersize=7)
        ax.set_xlabel("Timestep t")
        ax.set_title(f"Probe Layer L{layer}", fontsize=11)
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=8)
    axes[0].set_ylabel("|∇L_mcr2| / |∇L_diff|  (log)")
    fig.suptitle("Gradient Magnitude Ratio", fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_c2_gradient_ratio.png"), dpi=150)
    plt.close(fig)
    print("  [PLOT] fig_c2_gradient_ratio.png")

    return results


# =============================================================================
# Exp B: Subspace Ablation (simplified, no FID)
# =============================================================================
def run_exp_b(out_dir, x_clean, y):
    """
    在 baseline 模型上, 对一个时间步 t_gen 下的特征, 将其投影到"去掉另一时间步
    top-k 子空间"的方向, 看重建损失 (MSE) 如何变化。

    给定两个时间步 t_gen (预测在此步), t_kill (要屏蔽的子空间)
    投影到 t_kill 子空间的正交补, 看 denoising loss 变化

    这是对"子空间是否有功能性"的首次证据 — 如果屏蔽了 t_kill 的子空间
    对 t_kill ≈ t_gen 的预测伤害最大, 说明子空间确实承载功能。
    """
    print("\n" + "=" * 70)
    print("  Exp B: Subspace Ablation (functional test)")
    print("=" * 70)

    ckpt = "outputs/cifar10_baseline_500/checkpoint_epoch0499.pt"
    if not os.path.exists(ckpt):
        print("  [SKIP] baseline not found")
        return {}

    model = load_model(ckpt, 10)
    LAYER = 5

    # 用 1024 样本
    x = x_clean[:1024]
    yy = y[:1024]
    B = x.shape[0]

    print(f"\n  计算每个 t 的 top-k 右奇异向量 V_t ∈ R^{{k × D}} (k={SUBSPACE_K})")
    V_dict = {}
    for t_val in TIMESTEPS:
        x_t, _ = make_noisy(x, t_val)
        feat = extract_features(model, x_t, t_val, yy, LAYER)
        feat_c = feat - feat.mean(0, keepdim=True)
        _, _, Vh = torch.linalg.svd(feat_c, full_matrices=False)
        V_dict[t_val] = Vh[:SUBSPACE_K, :]  # (k, D)

    # 构造 Hook: 修改 Layer 5 输出 before 它被 forward 到更深层
    # 简化: 用一个投影矩阵 P = I - V_kill^T V_kill, 在 hook 中应用

    # 我们需要测量: 对于一个 x_gen (噪声水平 t_gen 下), 当屏蔽 V_t_kill 的子空间
    # 后, 模型的 denoising MSE 变化多少
    # 基线: MSE(未屏蔽), 对比: MSE(屏蔽 V_t_kill)

    # 找到 DiT 的第 LAYER 个 block
    # model.blocks[LAYER] 是 Layer LAYER, 我们要在其输出上加 hook
    target_block = model.blocks[LAYER]

    kill_mask_holder = {"V_kill": None}  # 当前要屏蔽的子空间

    def hook_fn(module, inputs, output):
        # output: (B, N, D)
        V_kill = kill_mask_holder["V_kill"]
        if V_kill is None:
            return output
        # 投影到 V_kill 的正交补
        # feat_reshaped (B*N, D) @ V_kill^T (D, k) @ V_kill (k, D) = 投影分量
        shape = output.shape
        out_flat = output.reshape(-1, shape[-1]).float()
        proj_comp = out_flat @ V_kill.T.float()  # (B*N, k)
        proj_back = proj_comp @ V_kill.float()   # (B*N, D)
        out_ortho = out_flat - proj_back
        return out_ortho.reshape(shape).to(output.dtype)

    handle = target_block.register_forward_hook(hook_fn)

    # 对每个 (t_gen, t_kill) 组合计算 MSE
    mse_matrix = np.zeros((len(TIMESTEPS), len(TIMESTEPS) + 1))  # 最后一列: 无 ablation
    # 先计算无 ablation baseline
    kill_mask_holder["V_kill"] = None
    baseline_mse = {}
    with torch.no_grad():
        for i, t_gen in enumerate(TIMESTEPS):
            x_t, noise = make_noisy(x, t_gen)
            t = torch.full((B,), t_gen, device=DEVICE, dtype=torch.long)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(x_t, t, yy)
            pred = out[0] if isinstance(out, tuple) else out
            mse = F.mse_loss(pred.float(), noise.float()).item()
            baseline_mse[t_gen] = mse
            mse_matrix[i, len(TIMESTEPS)] = mse
        print(f"  Baseline MSE (no ablation): {baseline_mse}")

    # 对每个 (t_gen, t_kill) 组合
    with torch.no_grad():
        for j, t_kill in enumerate(TIMESTEPS):
            kill_mask_holder["V_kill"] = V_dict[t_kill]
            for i, t_gen in enumerate(TIMESTEPS):
                x_t, noise = make_noisy(x, t_gen)
                t = torch.full((B,), t_gen, device=DEVICE, dtype=torch.long)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = model(x_t, t, yy)
                pred = out[0] if isinstance(out, tuple) else out
                mse = F.mse_loss(pred.float(), noise.float()).item()
                mse_matrix[i, j] = mse
            print(f"  Ablated t_kill={t_kill}: MSE(t_gen)="
                  + " ".join(f"{mse_matrix[i, j]:.4f}" for i in range(len(TIMESTEPS))))

    handle.remove()

    # 计算相对变化 (MSE_ablated - MSE_baseline) / MSE_baseline
    rel_increase = np.zeros((len(TIMESTEPS), len(TIMESTEPS)))
    for i, t_gen in enumerate(TIMESTEPS):
        bl = baseline_mse[t_gen]
        for j in range(len(TIMESTEPS)):
            rel_increase[i, j] = (mse_matrix[i, j] - bl) / bl

    results = {
        "mse_matrix": mse_matrix.tolist(),
        "baseline_mse": {str(k): v for k, v in baseline_mse.items()},
        "rel_increase": rel_increase.tolist(),
        "timesteps": TIMESTEPS,
        "layer": LAYER,
    }
    with open(os.path.join(out_dir, "exp_b_subspace_ablation.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  [SAVED] exp_b_subspace_ablation.json")

    # 绘图: heatmap of relative MSE increase
    fig, ax = plt.subplots(figsize=(9, 7))
    vmax = rel_increase.max()
    im = ax.imshow(rel_increase * 100, cmap='Reds', vmin=0, vmax=vmax * 100, aspect='equal')
    ax.set_xticks(range(len(TIMESTEPS)))
    ax.set_xticklabels([f"kill t={t}" for t in TIMESTEPS], fontsize=9, rotation=45)
    ax.set_yticks(range(len(TIMESTEPS)))
    ax.set_yticklabels([f"gen t={t}" for t in TIMESTEPS], fontsize=9)
    ax.set_xlabel("Killed Subspace")
    ax.set_ylabel("Generation Timestep")
    ax.set_title(f"Relative MSE Increase (%) After Killing Subspace — Layer {LAYER}",
                fontsize=11)
    for i in range(len(TIMESTEPS)):
        for j in range(len(TIMESTEPS)):
            val = rel_increase[i, j] * 100
            ax.text(j, i, f"{val:.1f}%", ha='center', va='center', fontsize=8,
                   color='white' if val > vmax * 50 else 'black')
    fig.colorbar(im, ax=ax, label='Relative MSE Increase (%)', shrink=0.8)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_b1_ablation_mse.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  [PLOT] fig_b1_ablation_mse.png")

    # 绘图: 对角 vs off-diagonal 比较
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, t_gen in enumerate(TIMESTEPS):
        ax.plot(TIMESTEPS, rel_increase[i, :] * 100,
                marker='o', linewidth=1.5, markersize=6,
                label=f"gen t={t_gen}")
    ax.set_xlabel("Killed Subspace Timestep")
    ax.set_ylabel("Relative MSE Increase (%)")
    ax.set_title("Ablation Damage Profile", fontsize=12)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_b2_ablation_curves.png"), dpi=150)
    plt.close(fig)
    print("  [PLOT] fig_b2_ablation_curves.png")

    del model, V_dict
    torch.cuda.empty_cache()
    return results


# =============================================================================
# Main
# =============================================================================
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-c", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    args = ap.parse_args()

    out_dir = "scripts/extended_analysis"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("  Extended Analysis (A/C/B)")
    print(f"  N_SAMPLES={N_SAMPLES}  |  output: {out_dir}")
    print("=" * 70)

    # ---- 一次性加载数据到 GPU ----
    print("\n[Loading dataset onto GPU...]")
    t0 = time.time()
    ds = CachedPixelDataset("./data/cifar10_pixels_32", train=True)
    torch.manual_seed(42)
    idx = torch.randperm(len(ds))[:N_SAMPLES]
    x_clean = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
    y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)
    print(f"  x_clean: {tuple(x_clean.shape)} on {x_clean.device}, "
          f"y: {tuple(y.shape)}  [load {time.time()-t0:.1f}s]")
    print(f"  GPU mem used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    if not args.skip_a:
        run_exp_a(out_dir, x_clean, y)
    if not args.skip_c:
        run_exp_c(out_dir, x_clean, y)
    if not args.skip_b:
        run_exp_b(out_dir, x_clean, y)

    print("\n" + "=" * 70)
    print("  ALL DONE")
    print(f"  Results: {out_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
