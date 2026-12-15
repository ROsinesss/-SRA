#!/usr/bin/env python3
"""
Phase 1: Per-Timestep Erank Analysis
=====================================
核心问题: 不同噪声水平(timestep)下，模型使用的特征子空间是否不同？

对 baseline 和 MCR² 模型，在固定时间步 t ∈ {0, 50, 100, 250, 500, 750, 999}
分别提取特征，计算:
  1. erank(t)     — 每个时间步的有效秩
  2. k90(t)       — 捕获 90% 方差所需的最少维度
  3. avg_cos(t)   — 每个时间步内的平均余弦相似度
  4. subspace principal angles — 不同时间步子空间之间的主角度

所有计算在 GPU 上完成 (A800 80GB)。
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
from matplotlib.gridspec import GridSpec

DEVICE = "cuda"
N_SAMPLES = 2048          # 每个时间步的样本数
TIMESTEPS = [0, 50, 100, 250, 500, 750, 999]
FEATURE_LAYER = 5         # 分析的层
SUBSPACE_K = 30           # 主角度分析的子空间维度

# 正确的扩散噪声 schedule (linear, 与训练一致)
def get_alphas_cumprod(num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, num_timesteps, device=DEVICE)
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0)

ALPHAS_CUMPROD = get_alphas_cumprod()

# 模型系列
SERIES = [
    # (label, ckpt_pattern, data_dir, num_classes, color, marker)
    ("CIFAR-10 baseline",
     "outputs/cifar10_baseline_500/checkpoint_epoch*.pt",
     "./data/cifar10_pixels_32", 10, "#1f77b4", "o"),
    ("CIFAR-10 MCR² L5",
     "outputs/cifar10_mcr2_ema_layer5_lam0003_300/checkpoint_epoch*.pt",
     "./data/cifar10_pixels_32", 10, "#ff7f0e", "s"),
    ("IN-50 baseline",
     "experiments/in50_pixel/outputs/baseline/checkpoint_epoch*.pt",
     "./data/imagenet50_pixels_32", 50, "#d62728", "o"),
    ("IN-50 MCR²",
     "experiments/in50_pixel/outputs/mcr2_lam0003/checkpoint_epoch*.pt",
     "./data/imagenet50_pixels_32", 50, "#d62728", "s"),
    ("P365 baseline",
     "experiments/places50_pixel/outputs/baseline/checkpoint_epoch*.pt",
     "./data/places50_pixels_32", 50, "#9467bd", "o"),
    ("P365 MCR²",
     "experiments/places50_pixel/outputs/mcr2_lam0003/checkpoint_epoch*.pt",
     "./data/places50_pixels_32", 50, "#9467bd", "s"),
]

# 选择每个系列的关键 checkpoint (不需要全部分析)
def select_checkpoints(ckpt_paths, max_ckpts=6):
    """选择均匀分布的 checkpoint"""
    if len(ckpt_paths) <= max_ckpts:
        return ckpt_paths
    indices = np.linspace(0, len(ckpt_paths) - 1, max_ckpts, dtype=int)
    return [ckpt_paths[i] for i in indices]


def extract_epoch(path):
    base = os.path.basename(path)
    if "epoch" in base:
        num = base.split("epoch")[1].split(".")[0]
        return int(num)
    elif "final" in base:
        return -1
    return -1


def load_model(ckpt_path, num_classes):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiT_S_2(input_size=32, in_channels=3, num_classes=num_classes,
                     class_dropout_prob=0.1, learn_sigma=False)
    if "ema_model" in ckpt:
        model.load_state_dict(ckpt["ema_model"])
    else:
        model.load_state_dict(ckpt["model"])
    return model.to(DEVICE).eval()


@torch.no_grad()
def extract_features_per_timestep(model, x_clean, y, timesteps):
    """
    对同一批干净数据，在不同时间步下提取特征。
    全部在 GPU 上计算。

    Returns: dict[t -> Tensor(B, D)]
    """
    features = {}
    for t_val in timesteps:
        # 构造 x_t
        t = torch.full((x_clean.shape[0],), t_val, device=DEVICE, dtype=torch.long)
        sqrt_alpha = ALPHAS_CUMPROD[t_val].sqrt()
        sqrt_one_minus_alpha = (1.0 - ALPHAS_CUMPROD[t_val]).sqrt()

        # 每个时间步用相同的随机噪声(可比性) — 但不同时间步间的 SNR 才是重点
        torch.manual_seed(42)
        noise = torch.randn_like(x_clean)
        x_t = sqrt_alpha * x_clean + sqrt_one_minus_alpha * noise

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, feat = model(x_t, t, y, return_features=True,
                           feature_layer_idx=FEATURE_LAYER)

        # (B, num_patches, D) -> (B, D)
        feat = feat.float().mean(dim=1)
        features[t_val] = feat  # 保持在 GPU

    return features


def compute_erank_gpu(feat):
    """在 GPU 上计算 erank"""
    feat_c = feat - feat.mean(dim=0, keepdim=True)
    S = torch.linalg.svdvals(feat_c)
    S_norm = S / S.sum()
    S_pos = S_norm[S_norm > 1e-10]
    return torch.exp(-torch.sum(S_pos * torch.log(S_pos))).item()


def compute_k90_gpu(feat):
    """捕获 90% 方差所需的最少维度"""
    feat_c = feat - feat.mean(dim=0, keepdim=True)
    S = torch.linalg.svdvals(feat_c)
    cumvar = torch.cumsum(S ** 2, dim=0)
    total_var = cumvar[-1]
    k90 = (cumvar < 0.9 * total_var).sum().item() + 1
    return min(k90, len(S))


def compute_avg_cos_gpu(feat):
    """平均余弦相似度"""
    Z = F.normalize(feat, dim=1)
    cos_sim = Z @ Z.T
    B = Z.shape[0]
    # 排除对角线
    mask = ~torch.eye(B, dtype=torch.bool, device=Z.device)
    return cos_sim[mask].mean().item()


def compute_principal_angles_gpu(feat_t1, feat_t2, k=SUBSPACE_K):
    """
    计算两个时间步特征子空间之间的主角度。
    返回平均主角度(弧度)。
    """
    # 中心化
    f1 = feat_t1 - feat_t1.mean(dim=0, keepdim=True)
    f2 = feat_t2 - feat_t2.mean(dim=0, keepdim=True)

    # 取 top-k 左奇异向量 (即主成分方向)
    U1 = torch.linalg.svd(f1, full_matrices=False)[2][:k, :]  # (k, D)
    U2 = torch.linalg.svd(f2, full_matrices=False)[2][:k, :]  # (k, D)

    # 主角度: SVD of U1 @ U2^T
    S = torch.linalg.svdvals(U1 @ U2.T)
    S = torch.clamp(S, -1.0, 1.0)
    angles = torch.acos(S)
    return angles.mean().item(), angles.cpu().numpy()


def analyze_one_checkpoint(model, x_clean, y, timesteps):
    """分析一个 checkpoint 在所有时间步下的特征。"""
    # 提取所有时间步的特征 (GPU)
    feat_dict = extract_features_per_timestep(model, x_clean, y, timesteps)

    # 每个时间步的指标
    per_t_metrics = {}
    for t_val in timesteps:
        feat = feat_dict[t_val]
        per_t_metrics[t_val] = {
            "erank": compute_erank_gpu(feat),
            "k90": compute_k90_gpu(feat),
            "avg_cos": compute_avg_cos_gpu(feat),
        }

    # 时间步对之间的主角度
    angles_matrix = {}
    for t1, t2 in itertools.combinations(timesteps, 2):
        mean_angle, _ = compute_principal_angles_gpu(
            feat_dict[t1], feat_dict[t2], k=SUBSPACE_K)
        angles_matrix[f"{t1}-{t2}"] = mean_angle

    # 全局 erank (混合所有时间步)
    all_feat = torch.cat([feat_dict[t] for t in timesteps], dim=0)
    global_erank = compute_erank_gpu(all_feat)

    # 清理
    del feat_dict, all_feat
    torch.cuda.empty_cache()

    return per_t_metrics, angles_matrix, global_erank


def main():
    out_dir = "scripts/phase1_timestep_erank"
    os.makedirs(out_dir, exist_ok=True)

    all_results = {}
    total_work = 0

    # 预计算工作量
    for label, pattern, data_dir, nc, _, _ in SERIES:
        ckpts = sorted(glob.glob(pattern), key=extract_epoch)
        ckpts = [c for c in ckpts if extract_epoch(c) >= 0]
        if not ckpts or not os.path.exists(data_dir):
            continue
        ckpts = select_checkpoints(ckpts)
        total_work += len(ckpts)

    print(f"Total checkpoints to analyze: {total_work}")
    print(f"Timesteps: {TIMESTEPS}")
    print(f"Samples per timestep: {N_SAMPLES}")
    print(f"Feature layer: {FEATURE_LAYER}")
    print(f"Subspace dim for principal angles: {SUBSPACE_K}")
    print()

    done = 0

    for label, pattern, data_dir, nc, color, marker in SERIES:
        ckpts = sorted(glob.glob(pattern), key=extract_epoch)
        ckpts = [c for c in ckpts if extract_epoch(c) >= 0]
        if not ckpts:
            print(f"[SKIP] {label}: no checkpoints")
            continue
        if not os.path.exists(data_dir):
            print(f"[SKIP] {label}: data not found ({data_dir})")
            continue

        ckpts = select_checkpoints(ckpts)
        print(f"\n{'='*60}")
        print(f"  {label} ({len(ckpts)} checkpoints)")
        print(f"{'='*60}")

        # 预加载数据 (固定种子，一次性加载到 GPU)
        ds = CachedPixelDataset(data_dir, train=True)
        torch.manual_seed(42)
        idx = torch.randperm(len(ds))[:N_SAMPLES]
        x_clean = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
        y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)

        series_results = []

        for ckpt_path in ckpts:
            ep = extract_epoch(ckpt_path)
            model = load_model(ckpt_path, nc)

            per_t, angles, global_erank = analyze_one_checkpoint(
                model, x_clean, y, TIMESTEPS)

            result = {
                "epoch": ep,
                "global_erank": global_erank,
                "per_timestep": {str(t): m for t, m in per_t.items()},
                "angles": angles,
            }
            series_results.append(result)

            # 打印摘要
            done += 1
            eranks_str = " | ".join(
                f"t={t}:{per_t[t]['erank']:.0f}" for t in TIMESTEPS)
            print(f"  ep{ep:04d} [{done}/{total_work}]: "
                  f"global={global_erank:.0f}  {eranks_str}")

            del model
            torch.cuda.empty_cache()

        all_results[label] = {
            "checkpoints": series_results,
            "color": color,
            "marker": marker,
        }

        del x_clean, y
        torch.cuda.empty_cache()

    # 保存 JSON
    json_path = os.path.join(out_dir, "timestep_erank.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[SAVED] {json_path}")

    # ========== 绘图 ==========
    plot_results(all_results, out_dir)

    print(f"\n[DONE] All results saved to {out_dir}/")


def plot_results(all_results, out_dir):
    """生成 4 个核心图表"""

    # === Figure 1: Per-timestep erank (最终 epoch) ===
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Per-Timestep Erank at Final Checkpoint", fontsize=14)

    # 按数据集分组
    groups = {
        "CIFAR-10": [k for k in all_results if "CIFAR" in k],
        "IN-50": [k for k in all_results if "IN-50" in k],
        "P365": [k for k in all_results if "P365" in k],
    }

    for ax_idx, (ds_name, keys) in enumerate(groups.items()):
        ax = axes[ax_idx]
        for label in keys:
            info = all_results[label]
            if not info["checkpoints"]:
                continue
            last = info["checkpoints"][-1]
            ts = sorted([int(t) for t in last["per_timestep"].keys()])
            eranks = [last["per_timestep"][str(t)]["erank"] for t in ts]
            is_baseline = "baseline" in label.lower()
            ax.plot(ts, eranks, marker=info["marker"], color=info["color"],
                    linestyle="-" if is_baseline else "--",
                    label=label, linewidth=2, markersize=6)
        ax.set_xlabel("Timestep t")
        ax.set_ylabel("Erank")
        ax.set_title(ds_name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_erank_per_timestep.png"), dpi=150)
    plt.close(fig)
    print(f"[PLOT] fig1_erank_per_timestep.png")

    # === Figure 2: k90(t) — 捕获 90% 方差的维度数 ===
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Dimensions for 90% Variance at Final Checkpoint", fontsize=14)

    for ax_idx, (ds_name, keys) in enumerate(groups.items()):
        ax = axes[ax_idx]
        for label in keys:
            info = all_results[label]
            if not info["checkpoints"]:
                continue
            last = info["checkpoints"][-1]
            ts = sorted([int(t) for t in last["per_timestep"].keys()])
            k90s = [last["per_timestep"][str(t)]["k90"] for t in ts]
            is_baseline = "baseline" in label.lower()
            ax.plot(ts, k90s, marker=info["marker"], color=info["color"],
                    linestyle="-" if is_baseline else "--",
                    label=label, linewidth=2, markersize=6)
        ax.set_xlabel("Timestep t")
        ax.set_ylabel("k (dims for 90% var)")
        ax.set_title(ds_name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=384, color='gray', linestyle=':', alpha=0.5, label='D=384')

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_k90_per_timestep.png"), dpi=150)
    plt.close(fig)
    print(f"[PLOT] fig2_k90_per_timestep.png")

    # === Figure 3: Principal Angles Heatmap ===
    fig, axes_flat = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Principal Angles Between Timestep Subspaces (Final Checkpoint)", fontsize=14)

    all_labels = list(all_results.keys())
    for plot_idx, label in enumerate(all_labels[:6]):
        ax = axes_flat.flat[plot_idx]
        info = all_results[label]
        if not info["checkpoints"]:
            ax.set_title(f"{label} (no data)")
            continue
        last = info["checkpoints"][-1]
        ts = sorted(TIMESTEPS)
        n = len(ts)
        angle_grid = np.zeros((n, n))
        for i, t1 in enumerate(ts):
            for j, t2 in enumerate(ts):
                if i == j:
                    angle_grid[i, j] = 0.0
                else:
                    key = f"{min(t1,t2)}-{max(t1,t2)}"
                    angle_grid[i, j] = last["angles"].get(key, 0.0)

        im = ax.imshow(angle_grid, cmap='RdYlBu_r', vmin=0, vmax=1.57,
                       aspect='equal')
        ax.set_xticks(range(n))
        ax.set_xticklabels([str(t) for t in ts], fontsize=7)
        ax.set_yticks(range(n))
        ax.set_yticklabels([str(t) for t in ts], fontsize=7)
        ax.set_title(label, fontsize=10)

        # 标注数值
        for i in range(n):
            for j in range(n):
                if i != j:
                    deg = angle_grid[i, j] * 180 / math.pi
                    ax.text(j, i, f"{deg:.0f}°", ha='center', va='center',
                           fontsize=6, color='black' if deg < 60 else 'white')

    fig.colorbar(im, ax=axes_flat, label='Mean Principal Angle (rad)', shrink=0.6)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_principal_angles.png"), dpi=150)
    plt.close(fig)
    print(f"[PLOT] fig3_principal_angles.png")

    # === Figure 4: Erank 随训练的演变 (per-timestep) ===
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Per-Timestep Erank Across Training Epochs", fontsize=14)

    for plot_idx, label in enumerate(all_labels[:6]):
        ax = axes.flat[plot_idx]
        info = all_results[label]
        if not info["checkpoints"]:
            ax.set_title(f"{label} (no data)")
            continue

        cmap = plt.cm.viridis
        for t_idx, t_val in enumerate(TIMESTEPS):
            color = cmap(t_idx / (len(TIMESTEPS) - 1))
            epochs = [c["epoch"] for c in info["checkpoints"]]
            eranks = [c["per_timestep"][str(t_val)]["erank"]
                      for c in info["checkpoints"]]
            ax.plot(epochs, eranks, marker='o', color=color,
                    label=f"t={t_val}", linewidth=1.5, markersize=4)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Erank")
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_erank_training_dynamics.png"), dpi=150)
    plt.close(fig)
    print(f"[PLOT] fig4_erank_training_dynamics.png")

    # === Figure 5: avg_cos per timestep ===
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Per-Timestep avg_cos at Final Checkpoint", fontsize=14)

    for ax_idx, (ds_name, keys) in enumerate(groups.items()):
        ax = axes[ax_idx]
        for label in keys:
            info = all_results[label]
            if not info["checkpoints"]:
                continue
            last = info["checkpoints"][-1]
            ts = sorted([int(t) for t in last["per_timestep"].keys()])
            avg_coss = [last["per_timestep"][str(t)]["avg_cos"] for t in ts]
            is_baseline = "baseline" in label.lower()
            ax.plot(ts, avg_coss, marker=info["marker"], color=info["color"],
                    linestyle="-" if is_baseline else "--",
                    label=label, linewidth=2, markersize=6)
        ax.set_xlabel("Timestep t")
        ax.set_ylabel("avg_cos")
        ax.set_title(ds_name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_avgcos_per_timestep.png"), dpi=150)
    plt.close(fig)
    print(f"[PLOT] fig5_avgcos_per_timestep.png")


if __name__ == "__main__":
    main()
