#!/usr/bin/env python3
"""
Cross-architecture MCR² sanity check (v2):
  baseline vs MCR² L2 λ=0.5 on DiT, SiT, UNet — does F5 (basis-reorganization) hold universally?

Probes per arch:
  - L2 features (the layer being regularized, also where DiT F5 was found)
  - erank, V[1:10] / V[1:30] / V[100:200] linear probe acc
  - NCC top-30 / NCC tail-30
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.dit import DiT_S_2
from models.unet import UNet_CIFAR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestCentroid

DEVICE = "cuda"
TIMESTEPS = [0, 50, 100, 250, 500, 750, 999]
N_SAMPLES = 4096
LAYER = 2  # 三模型都在 L2 提取

# (label, arch, baseline_ckpt, mcr2_ckpt)
PAIRS = [
    ("DiT",  "DiT",
     "outputs/cifar10_baseline_500/checkpoint_epoch0299.pt",
     "outputs/cifar10_mcr2_500/checkpoint_epoch0299.pt"),
    ("SiT",  "SiT",
     "outputs/cifar10_sit_300/checkpoint_epoch0299.pt",
     "outputs/cifar10_sit_mcr2_L2_lam05_300/checkpoint_epoch0299.pt"),
    ("UNet", "UNet",
     "outputs/cifar10_unet_300/checkpoint_epoch0299.pt",
     "outputs/cifar10_unet_mcr2_L2_lam05_300/checkpoint_epoch0299.pt"),
]

OUT_DIR = "scripts/cross_arch_mcr2_sanity_results"
os.makedirs(OUT_DIR, exist_ok=True)


def get_alphas_cumprod(num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, num_timesteps, device=DEVICE)
    return torch.cumprod(1.0 - betas, dim=0)
ALPHAS_CUMPROD = get_alphas_cumprod()


def load_cifar10(n):
    from data.dataset import CachedPixelDataset
    ds = CachedPixelDataset("./data/cifar10_pixels_32", train=True)
    torch.manual_seed(42)
    idx = torch.randperm(len(ds))[:n]
    x = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
    y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)
    return x, y


def build_and_load(arch, ckpt):
    if arch in ("DiT", "SiT"):
        m = DiT_S_2(input_size=32, in_channels=3, num_classes=10,
                    class_dropout_prob=0.1, learn_sigma=False)
    else:
        m = UNet_CIFAR(in_channels=3, num_classes=10)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("ema_model", sd.get("model"))
    m.load_state_dict(sd)
    return m.to(DEVICE).eval()


@torch.no_grad()
def make_noisy(x, t, seed=42):
    sa = ALPHAS_CUMPROD[t].sqrt()
    so = (1.0 - ALPHAS_CUMPROD[t]).sqrt()
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    n = torch.randn(x.shape, generator=g, device=DEVICE, dtype=x.dtype)
    return sa * x + so * n


@torch.no_grad()
def extract(model, x_t, y, t_val, batch=512):
    outs = []
    for i in range(0, x_t.shape[0], batch):
        xb = x_t[i:i+batch]; yb = y[i:i+batch]
        t = torch.full((xb.shape[0],), t_val, device=DEVICE, dtype=torch.long)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, feat = model(xb, t, yb, return_features=True, feature_layer_idx=LAYER)
        outs.append(feat.float().mean(dim=1))  # (B, D) token-mean
    return torch.cat(outs, dim=0)


def erank(F):
    F = F - F.mean(0, keepdim=True)
    S = torch.linalg.svdvals(F)
    p = S / S.sum(); p = p[p > 1e-10]
    return torch.exp(-(p * torch.log(p)).sum()).item()


def svd_coords(F):
    Fc = F - F.mean(0, keepdim=True)
    U, S, Vh = torch.linalg.svd(Fc, full_matrices=False)
    return (Fc @ Vh.t()).cpu().numpy(), S.cpu().numpy()


def lp(coords, y, lo, hi):
    X = coords[:, lo:hi]
    sc = StandardScaler().fit(X)
    return float(LogisticRegression(max_iter=2000, n_jobs=4, C=1.0).fit(sc.transform(X), y).score(sc.transform(X), y))


def ncc(coords, y, lo, hi):
    X = coords[:, lo:hi]
    return float(np.mean(NearestCentroid().fit(X, y).predict(X) == y))


def measure(model, x, y, y_np):
    out = {}
    for t in TIMESTEPS:
        x_t = make_noisy(x, t, seed=42)
        F = extract(model, x_t, y, t)
        coords, S = svd_coords(F)
        D = coords.shape[1]
        row = dict(
            erank=erank(F),
            S_top10=S[:10].tolist(),
            probe_V1_10=lp(coords, y_np, 0, 10),
            probe_V1_30=lp(coords, y_np, 0, 30),
            probe_V100_200=lp(coords, y_np, 100, min(200, D)),
            ncc_top30=ncc(coords, y_np, 0, 30),
            ncc_tail30=ncc(coords, y_np, max(0, D-30), D),
            D=D,
        )
        print(f"    t={t:>4d}  D={D:3d}  er={row['erank']:6.2f}  "
              f"P[1:10]={row['probe_V1_10']:.3f}  P[100:200]={row['probe_V100_200']:.3f}  "
              f"NCC_top30={row['ncc_top30']:.3f}  NCC_tail30={row['ncc_tail30']:.3f}")
        out[str(t)] = row
    return out


def main():
    print(f"[data] CIFAR-10 N={N_SAMPLES}")
    x, y = load_cifar10(N_SAMPLES)
    y_np = y.cpu().numpy()

    results = {}
    for label, arch, b_ckpt, m_ckpt in PAIRS:
        results[label] = {}
        for tag, ckpt in [("baseline", b_ckpt), ("mcr2", m_ckpt)]:
            if not os.path.exists(ckpt):
                print(f"  [SKIP] {label}/{tag}: {ckpt}")
                continue
            print(f"\n[{label}/{tag}]  L{LAYER}  ckpt={ckpt}")
            model = build_and_load(arch, ckpt)
            results[label][tag] = measure(model, x, y, y_np)
            del model; torch.cuda.empty_cache()

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---------- Verdict tables ----------
    print("\n" + "=" * 78)
    print("VERDICT (per-arch Δ = mcr2 − baseline; F5 expects: erank ↑, NCC_top30 ↓, NCC_tail30 ↑, P[1:10] ↓)")
    print("=" * 78)
    for label in results:
        if "baseline" not in results[label] or "mcr2" not in results[label]:
            continue
        print(f"\n[{label}]  ckpt-arch L{LAYER}")
        print(f"{'t':>5} | {'er(b/m)':>14} | {'NCC_top30(b/m)':>16} | {'NCC_tail30(b/m)':>17} | {'P[1:10](b/m)':>14}")
        print("-" * 78)
        b = results[label]["baseline"]; m = results[label]["mcr2"]
        for t in TIMESTEPS:
            r1, r2 = b[str(t)], m[str(t)]
            print(f"{t:>5} | {r1['erank']:6.1f}/{r2['erank']:6.1f} | "
                  f"{r1['ncc_top30']:.3f}/{r2['ncc_top30']:.3f}    | "
                  f"{r1['ncc_tail30']:.3f}/{r2['ncc_tail30']:.3f}     | "
                  f"{r1['probe_V1_10']:.3f}/{r2['probe_V1_10']:.3f}")

    # ---------- Figures: 3 archs × 4 metrics ----------
    metrics = [
        ("erank", "erank @ L2"),
        ("probe_V1_10", "Linear probe acc on V[1:10]"),
        ("ncc_top30", "NCC acc on V[1:30]"),
        ("ncc_tail30", "NCC acc on V_tail[-30:]"),
    ]
    fig, axes = plt.subplots(len(metrics), len(results), figsize=(4 * len(results), 3 * len(metrics)))
    if len(results) == 1:
        axes = axes[:, None]
    for col, label in enumerate(results):
        for row, (key, title) in enumerate(metrics):
            ax = axes[row, col]
            for tag, color in [("baseline", "tab:blue"), ("mcr2", "tab:red")]:
                if tag not in results[label]: continue
                ys = [results[label][tag][str(t)][key] for t in TIMESTEPS]
                ax.plot(TIMESTEPS, ys, marker='o', color=color, label=tag, linewidth=2)
            ax.set_title(f"{label}: {title}")
            ax.set_xlabel("t"); ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            if "acc" in title or "probe" in title or "NCC" in title:
                ax.set_ylim(0, 1.05)
    plt.tight_layout()
    fp = os.path.join(OUT_DIR, "fig_cross_arch_mcr2.png")
    fig.savefig(fp, dpi=120, bbox_inches='tight')
    print(f"\n[saved] {fp}")
    print(f"[saved] {OUT_DIR}/results.json")


if __name__ == "__main__":
    main()
