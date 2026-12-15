#!/usr/bin/env python3
"""
Universality v2: cross-model representation alignment + epoch trajectory.

(A) CROSS-MODEL CKA
    对 DiT/SiT/UNet 在同一 t 与同一组 4096 输入上抽取的特征 Z (B,D),
    用 linear CKA 对比 — 因为 D 跨架构不同, 不能直接比 V 子空间, CKA 是标准工具.
    输出: cka_matrix(t) ∈ R^{3x3}, 见图 fig_cross_model_cka.png

(B) EPOCH TRAJECTORY (SiT, UNet)
    复刻 Supp-H: 用各 50ep ckpt × 7 timesteps × 1 mid-layer, 测 erank.
    输出: fig_epoch_trajectory.png + JSON.

输出目录: scripts/universality_v2_results/
"""
import sys, os, json, time, argparse, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.dit import DiT_S_2
from models.unet import UNet_CIFAR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = "cuda"
TIMESTEPS = [0, 50, 100, 250, 500, 750, 999]
N_SAMPLES = 4096
MID_LAYER = {"DiT": 5, "SiT": 5, "UNet": 7}
OUT_DIR = "scripts/universality_v2_results"
os.makedirs(OUT_DIR, exist_ok=True)

CKPTS = {
    "DiT-S/2 (500ep)": ("DiT",  "outputs/cifar10_baseline_500/checkpoint_epoch0499.pt"),
    "SiT-S/2 (300ep)": ("SiT",  "outputs/cifar10_sit_300/checkpoint_epoch0299.pt"),
    "UNet (300ep)":    ("UNet", "outputs/cifar10_unet_300/checkpoint_epoch0299.pt"),
}


def get_alphas_cumprod(n=1000, b0=1e-4, b1=2e-2):
    return torch.cumprod(1.0 - torch.linspace(b0, b1, n, device=DEVICE), 0)
ALPHAS_CUMPROD = get_alphas_cumprod()


def load_cifar10(n):
    from data.dataset import CachedPixelDataset
    ds = CachedPixelDataset("./data/cifar10_pixels_32", train=True)
    torch.manual_seed(42)
    idx = torch.randperm(len(ds))[:n]
    x = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
    y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)
    return x, y


def build_model(arch):
    if arch in ("DiT", "SiT"):
        return DiT_S_2(input_size=32, in_channels=3, num_classes=10,
                       class_dropout_prob=0.1, learn_sigma=False)
    return UNet_CIFAR(in_channels=3, num_classes=10)


def load_model(arch, ckpt_path):
    model = build_model(arch)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema_model", ckpt.get("model"))
    model.load_state_dict(sd)
    return model.to(DEVICE).eval()


@torch.no_grad()
def make_noisy(x, t, seed=42):
    sa = ALPHAS_CUMPROD[t].sqrt()
    so = (1 - ALPHAS_CUMPROD[t]).sqrt()
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    n = torch.randn(x.shape, generator=g, device=DEVICE, dtype=x.dtype)
    return sa * x + so * n


@torch.no_grad()
def extract_features(model, x_t, t_val, y, layer, batch=512):
    outs = []
    for i in range(0, x_t.shape[0], batch):
        xb, yb = x_t[i:i+batch], y[i:i+batch]
        t = torch.full((xb.shape[0],), t_val, device=DEVICE, dtype=torch.long)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, feat = model(xb, t, yb, return_features=True, feature_layer_idx=layer)
        outs.append(feat.float().mean(dim=1))
    return torch.cat(outs, dim=0)


def linear_cka(X, Y):
    """
    X: (B, D1), Y: (B, D2).  Linear CKA = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F).
    Uses centered features.
    """
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    num = torch.linalg.norm(Y.T @ X, 'fro') ** 2
    den = torch.linalg.norm(X.T @ X, 'fro') * torch.linalg.norm(Y.T @ Y, 'fro')
    return float((num / (den + 1e-12)).item())


def compute_erank(feat):
    fc = feat - feat.mean(0, keepdim=True)
    S = torch.linalg.svdvals(fc)
    Sn = S / S.sum()
    Sp = Sn[Sn > 1e-10]
    return float(torch.exp(-(Sp * torch.log(Sp)).sum()).item())


# ---------------- (A) CROSS-MODEL CKA ----------------
def run_cross_model_cka(x, y):
    print("\n[A] Cross-model linear CKA")
    labels = list(CKPTS.keys())
    feats = {}  # (label, t) -> Z (B, D_label)
    for lab, (arch, ckpt) in CKPTS.items():
        if not os.path.exists(ckpt):
            print(f"  [SKIP] {lab}"); continue
        print(f"  [extract] {lab} (arch={arch}, layer={MID_LAYER[arch]})")
        m = load_model(arch, ckpt)
        for t in TIMESTEPS:
            x_t = make_noisy(x, t)
            feats[(lab, t)] = extract_features(m, x_t, t, y, MID_LAYER[arch])
        del m; torch.cuda.empty_cache()

    cka_per_t = {}
    for t in TIMESTEPS:
        m = np.zeros((len(labels), len(labels)))
        for i, li in enumerate(labels):
            for j, lj in enumerate(labels):
                if (li, t) in feats and (lj, t) in feats:
                    m[i, j] = linear_cka(feats[(li, t)], feats[(lj, t)])
        cka_per_t[str(t)] = m.tolist()
        print(f"  t={t:>3d}  CKA matrix:")
        for row in m:
            print("    " + " ".join(f"{v:.3f}" for v in row))

    json.dump({"labels": labels, "cka_per_t": cka_per_t},
              open(os.path.join(OUT_DIR, "cross_model_cka.json"), "w"), indent=2)

    # Plot 1: heatmap per t
    fig, axes = plt.subplots(1, len(TIMESTEPS), figsize=(2.6 * len(TIMESTEPS), 3.0))
    for ax, t in zip(axes, TIMESTEPS):
        m = np.array(cka_per_t[str(t)])
        im = ax.imshow(m, vmin=0, vmax=1, cmap='viridis')
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels([l.split()[0] for l in labels], fontsize=7, rotation=30, ha='right')
        ax.set_yticklabels([l.split()[0] for l in labels], fontsize=7)
        ax.set_title(f"t={t}", fontsize=9)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{m[i,j]:.2f}", ha='center', va='center',
                        color='white' if m[i,j] < 0.5 else 'black', fontsize=7)
    fig.suptitle("Cross-model linear CKA (mid-layer features, same 4096 inputs)", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_cross_model_cka.png"), dpi=140)
    plt.close(fig)

    # Plot 2: pairwise CKA(t) curves
    pairs = [(0, 1), (0, 2), (1, 2)]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, j in pairs:
        ys = [cka_per_t[str(t)][i][j] for t in TIMESTEPS]
        ax.plot(TIMESTEPS, ys, marker='o',
                label=f"{labels[i].split()[0]} ↔ {labels[j].split()[0]}", linewidth=2)
    ax.set_xlabel("timestep t"); ax.set_ylabel("Linear CKA")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_title("Cross-architecture representation alignment vs t")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_cross_model_cka_curves.png"), dpi=140)
    plt.close(fig)
    print(f"  [saved] {OUT_DIR}/fig_cross_model_cka{{,_curves}}.png")
    return cka_per_t


# ---------------- (B) EPOCH TRAJECTORY (SiT, UNet) ----------------
def find_epoch_ckpts(out_dir):
    """Returns sorted [(epoch:int, path)] using checkpoint_epochXXXX.pt."""
    files = glob.glob(os.path.join(out_dir, "checkpoint_epoch*.pt"))
    eps = []
    for f in files:
        try:
            n = int(os.path.basename(f).split("epoch")[1].split(".")[0])
            eps.append((n, f))
        except Exception:
            pass
    eps.sort()
    return eps


def run_epoch_trajectory(x, y):
    print("\n[B] Epoch trajectory (SiT, UNet)")
    runs = [
        ("SiT-S/2",  "SiT",  "outputs/cifar10_sit_300"),
        ("UNet",     "UNet", "outputs/cifar10_unet_300"),
    ]
    results = {}
    for lab, arch, d in runs:
        ckpts = find_epoch_ckpts(d)
        if not ckpts:
            print(f"  [SKIP] {lab}: no ckpts"); continue
        print(f"  [{lab}] {len(ckpts)} ckpts: {[ep for ep,_ in ckpts]}")
        layer = MID_LAYER[arch]
        per_ep = {}
        for ep, path in ckpts:
            m = load_model(arch, path)
            row = {}
            for t in TIMESTEPS:
                x_t = make_noisy(x, t)
                feat = extract_features(m, x_t, t, y, layer)
                row[str(t)] = compute_erank(feat)
            per_ep[ep] = row
            es = [row[str(t)] for t in TIMESTEPS]
            print(f"    ep{ep:>3d}  L{layer} erank: " + " ".join(f"{e:5.1f}" for e in es))
            del m; torch.cuda.empty_cache()
        results[lab] = {"arch": arch, "layer": layer, "per_epoch": per_ep}

    json.dump(results, open(os.path.join(OUT_DIR, "epoch_trajectory.json"), "w"), indent=2)

    # Plot
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), sharey=False)
    if n == 1: axes = [axes]
    for ax, (lab, r) in zip(axes, results.items()):
        eps = sorted(r["per_epoch"].keys())
        cmap = plt.cm.viridis(np.linspace(0, 0.9, len(eps)))
        for c, ep in zip(cmap, eps):
            row = r["per_epoch"][ep]
            ys = [row[str(t)] for t in TIMESTEPS]
            ax.plot(TIMESTEPS, ys, marker='o', color=c, label=f"ep{ep}",
                    linewidth=2, markersize=5)
        ax.set_xlabel("timestep t"); ax.set_ylabel(f"erank @ L{r['layer']}")
        ax.set_title(f"{lab} (arch={r['arch']})", fontsize=10)
        ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Epoch trajectory: when does the U-shape emerge?", fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_epoch_trajectory.png"), dpi=140)
    plt.close(fig)
    print(f"  [saved] {OUT_DIR}/fig_epoch_trajectory.png")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_cka", action="store_true")
    ap.add_argument("--skip_traj", action="store_true")
    args = ap.parse_args()

    x, y = load_cifar10(N_SAMPLES)
    print(f"[data] x={tuple(x.shape)}  y={tuple(y.shape)}")

    if not args.skip_cka:
        run_cross_model_cka(x, y)
    if not args.skip_traj:
        run_epoch_trajectory(x, y)
    print("\n[done] outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
