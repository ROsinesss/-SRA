#!/usr/bin/env python3
"""
Overnight Phase-0 experiments E0.1 / E0.2 / E0.3 (unified pipeline).

E0.1  in-subspace superposition probe:
        for each of 6 models, build 7x7 cross-timestep subspace overlap matrix
        at the regularized layer L=2.  overlap(t1,t2) = ||V_t1 V_t2^T||_F^2 / K.

E0.2  capacity-vs-quality / sample-size noise floor:
        for each model at t in {50, 500, 999}, compute erank for
        N in {256, 512, 1024, 2048, 4096} via bootstrapped subsampling
        (10 reps, mean+/-std).  If erank plateaus -> real signal; if monotone
        -> noise-floor artifact (Concern 11).

E0.3  MCR^2 basis migration diagnostic (base vs mcr2):
        per arch and per timestep:
          - top-K principal angles between baseline-V_topK and mcr2-V_topK
            (K=30); report mean/median angle in degrees.
          - sigma-gap profile  sigma_k / sigma_{k+1}, k=1..40, for both base
            and mcr2.  Tests Subagent C's "MCR^2 basis-reorg is 60% SVD
            ill-conditioning" hypothesis: if there's no clear gap near k=K_cut,
            the principal-angle signal is contaminated.

All measurements share a single feature extraction per (model, timestep).
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.dit import DiT_S_2
from models.unet import UNet_CIFAR

# ---------------------------------------------------------------------------
DEVICE      = "cuda"
N_SAMPLES   = 4096
LAYER       = 2                                     # MCR^2-regularized layer in all 3 archs
TIMESTEPS   = [0, 50, 100, 250, 500, 750, 999]
SUBSPACE_K  = 30                                    # top-K right singular vectors
N_GRID      = [256, 512, 1024, 2048, 4096]          # E0.2 sample sweep
N_BOOT      = 10                                    # bootstrap reps for E0.2
T_E2        = [50, 500, 999]                        # E0.2 timesteps
SEED        = 42
OUT_DIR     = "scripts/overnight_e0_results"
os.makedirs(OUT_DIR, exist_ok=True)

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

# ---------------------------------------------------------------------------
def alphas_cumprod(num_timesteps=1000, beta_start=1e-4, beta_end=2e-2):
    betas = torch.linspace(beta_start, beta_end, num_timesteps, device=DEVICE)
    return torch.cumprod(1.0 - betas, dim=0)
ALPHAS = alphas_cumprod()


def load_data(n):
    from data.dataset import CachedPixelDataset
    ds = CachedPixelDataset("./data/cifar10_pixels_32", train=True)
    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(len(ds), generator=g)[:n]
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
def make_noisy(x, t, seed):
    sa = ALPHAS[t].sqrt()
    so = (1.0 - ALPHAS[t]).sqrt()
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    n = torch.randn(x.shape, generator=g, device=DEVICE, dtype=x.dtype)
    return sa * x + so * n


@torch.no_grad()
def extract(model, x_t, y, t_val, batch=512):
    outs = []
    for i in range(0, x_t.shape[0], batch):
        xb = x_t[i:i+batch]; yb = y[i:i+batch]
        t = torch.full((xb.shape[0],), t_val, device=DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, feat = model(xb, t, yb, return_features=True, feature_layer_idx=LAYER)
        outs.append(feat.float().mean(dim=1))      # (B, D) token-mean
    return torch.cat(outs, dim=0)                   # (N, D)


# ---------------------------------------------------------------------------
def erank(F):
    F = F - F.mean(0, keepdim=True)
    S = torch.linalg.svdvals(F)
    p = S / S.sum(); p = p[p > 1e-10]
    return float(torch.exp(-(p * torch.log(p)).sum()))


def top_V(F, k):
    Fc = F - F.mean(0, keepdim=True)
    U, S, Vh = torch.linalg.svd(Fc, full_matrices=False)
    return Vh[:k, :], S


def principal_angles(V1, V2):
    """V1, V2: (k, D).  Returns angles (deg) sorted ascending, length=k."""
    M = V1 @ V2.t()
    s = torch.linalg.svdvals(M).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(s)).cpu().numpy()


def overlap_score(V1, V2):
    """||V1 V2^T||_F^2 / k  in [0,1]."""
    M = V1 @ V2.t()
    k = M.shape[0]
    return float((M * M).sum() / k)


# ===========================================================================
# Main pipeline:  one feature pass per (model, timestep), then derive E0.1/2/3
# ===========================================================================
def main():
    t0 = time.time()
    print(f"[data] CIFAR-10 N={N_SAMPLES}  L={LAYER}  K={SUBSPACE_K}")
    x, y = load_data(N_SAMPLES)

    # Cache: feats[label][tag][t] = (N, D) tensor on CPU (free GPU)
    feats = {}
    for label, arch, b_ckpt, m_ckpt in PAIRS:
        feats[label] = {}
        for tag, ckpt in [("baseline", b_ckpt), ("mcr2", m_ckpt)]:
            if not os.path.exists(ckpt):
                print(f"  [SKIP] {label}/{tag} ckpt missing: {ckpt}")
                continue
            print(f"\n[extract] {label}/{tag}  ckpt={ckpt}")
            m = build_and_load(arch, ckpt)
            feats[label][tag] = {}
            for t in TIMESTEPS:
                x_t = make_noisy(x, t, seed=SEED)
                F = extract(m, x_t, y, t).cpu()
                feats[label][tag][t] = F
                print(f"    t={t:>4d}  F.shape={tuple(F.shape)}  er={erank(F.to(DEVICE)):.2f}",
                      flush=True)
            del m; torch.cuda.empty_cache()

    print(f"\n[extract done] {(time.time()-t0)/60:.1f} min  GPU freed")

    # =======================================================================
    # E0.1  in-subspace superposition: 7x7 overlap matrix per model
    # =======================================================================
    print("\n" + "=" * 70 + "\n  E0.1  cross-timestep subspace overlap\n" + "=" * 70)
    e01 = {}
    for label in feats:
        e01[label] = {}
        for tag in feats[label]:
            V_t = {}
            for t in TIMESTEPS:
                V, _ = top_V(feats[label][tag][t].to(DEVICE), SUBSPACE_K)
                V_t[t] = V
            mat = np.zeros((len(TIMESTEPS), len(TIMESTEPS)))
            for i, t1 in enumerate(TIMESTEPS):
                for j, t2 in enumerate(TIMESTEPS):
                    mat[i, j] = overlap_score(V_t[t1], V_t[t2])
            e01[label][tag] = mat.tolist()
            offdiag = mat[np.triu_indices_from(mat, k=1)]
            print(f"  [{label}/{tag}]  off-diag overlap  mean={offdiag.mean():.3f}  "
                  f"min={offdiag.min():.3f}  max={offdiag.max():.3f}")

    # Plot 6 heatmaps (3 archs x base/mcr2)
    fig, axes = plt.subplots(2, len(PAIRS), figsize=(4 * len(PAIRS), 7))
    for col, (label, *_) in enumerate(PAIRS):
        for row, tag in enumerate(["baseline", "mcr2"]):
            ax = axes[row, col]
            if tag not in e01.get(label, {}):
                ax.set_visible(False); continue
            im = ax.imshow(e01[label][tag], vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(TIMESTEPS))); ax.set_xticklabels(TIMESTEPS, rotation=45)
            ax.set_yticks(range(len(TIMESTEPS))); ax.set_yticklabels(TIMESTEPS)
            ax.set_title(f"{label}/{tag}  (K={SUBSPACE_K})")
            for i in range(len(TIMESTEPS)):
                for j in range(len(TIMESTEPS)):
                    ax.text(j, i, f"{e01[label][tag][i][j]:.2f}",
                            ha="center", va="center",
                            color="white" if e01[label][tag][i][j] < 0.5 else "black",
                            fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.8, label="overlap(V_t1, V_t2)")
    fig.suptitle("E0.1  Cross-timestep subspace overlap @ L=2 (CIFAR-10, N=4096)")
    fig.savefig(os.path.join(OUT_DIR, "fig_e01_overlap_heatmaps.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)

    # =======================================================================
    # E0.2  sample-size noise floor of erank
    # =======================================================================
    print("\n" + "=" * 70 + "\n  E0.2  erank vs N (bootstrap)\n" + "=" * 70)
    e02 = {}
    rng = np.random.default_rng(SEED)
    for label in feats:
        e02[label] = {}
        for tag in feats[label]:
            e02[label][tag] = {}
            for t in T_E2:
                F_full = feats[label][tag][t].to(DEVICE)
                row = {}
                for n in N_GRID:
                    if n > F_full.shape[0]:
                        continue
                    vals = []
                    for _ in range(N_BOOT):
                        idx = rng.choice(F_full.shape[0], size=n, replace=False)
                        vals.append(erank(F_full[torch.from_numpy(idx).to(DEVICE)]))
                    row[n] = (float(np.mean(vals)), float(np.std(vals)))
                e02[label][tag][t] = row
                pretty = "  ".join(f"N={n}:{v[0]:.1f}+-{v[1]:.1f}" for n, v in row.items())
                print(f"  [{label}/{tag}]  t={t:>4d}  {pretty}")

    # Plot: per-arch, base vs mcr2 erank-vs-N at 3 timesteps
    fig, axes = plt.subplots(len(PAIRS), len(T_E2), figsize=(4 * len(T_E2), 3 * len(PAIRS)))
    for r, (label, *_) in enumerate(PAIRS):
        for c, t in enumerate(T_E2):
            ax = axes[r, c]
            for tag, color in [("baseline", "tab:blue"), ("mcr2", "tab:red")]:
                if tag not in e02.get(label, {}): continue
                d = e02[label][tag][t]
                ns = sorted(d.keys())
                ms = [d[n][0] for n in ns]; ss = [d[n][1] for n in ns]
                ax.errorbar(ns, ms, yerr=ss, marker="o", color=color, label=tag, lw=2)
            ax.set_xscale("log"); ax.set_xlabel("N samples"); ax.set_ylabel("erank")
            ax.set_title(f"{label}  t={t}"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("E0.2  erank vs N (bootstrap, 10 reps) — noise-floor diagnostic")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_e02_erank_vs_N.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)

    # =======================================================================
    # E0.3  base-vs-mcr2 principal angles + sigma-gap
    # =======================================================================
    print("\n" + "=" * 70 + "\n  E0.3  base-vs-mcr2 principal angles + sigma-gap\n" + "=" * 70)
    e03 = {}
    sg_K = 40
    for label in feats:
        if "baseline" not in feats[label] or "mcr2" not in feats[label]:
            continue
        e03[label] = {}
        for t in TIMESTEPS:
            Fb = feats[label]["baseline"][t].to(DEVICE)
            Fm = feats[label]["mcr2"][t].to(DEVICE)
            Vb, Sb = top_V(Fb, max(SUBSPACE_K, sg_K))
            Vm, Sm = top_V(Fm, max(SUBSPACE_K, sg_K))
            angles = principal_angles(Vb[:SUBSPACE_K], Vm[:SUBSPACE_K])
            ratio_b = (Sb[:sg_K-1] / Sb[1:sg_K]).cpu().numpy()
            ratio_m = (Sm[:sg_K-1] / Sm[1:sg_K]).cpu().numpy()
            e03[label][str(t)] = dict(
                angles_deg=angles.tolist(),
                angle_mean=float(angles.mean()),
                angle_median=float(np.median(angles)),
                angle_min=float(angles.min()),
                angle_max=float(angles.max()),
                sigma_ratio_baseline=ratio_b.tolist(),
                sigma_ratio_mcr2=ratio_m.tolist(),
                sigma_top10_baseline=Sb[:10].cpu().numpy().tolist(),
                sigma_top10_mcr2=Sm[:10].cpu().numpy().tolist(),
            )
            print(f"  [{label}]  t={t:>4d}  "
                  f"angle  mean={angles.mean():5.1f}°  median={np.median(angles):5.1f}°  "
                  f"min={angles.min():4.1f}°  max={angles.max():4.1f}°  "
                  f"sigma-gap@K={SUBSPACE_K}  base={ratio_b[SUBSPACE_K-1]:.3f}  mcr2={ratio_m[SUBSPACE_K-1]:.3f}")

    # Plot: principal-angle distribution (per arch, all timesteps overlaid) + sigma-gap
    fig, axes = plt.subplots(2, len(e03), figsize=(4 * max(1, len(e03)), 7))
    if len(e03) == 1:
        axes = axes[:, None]
    cmap = plt.cm.viridis(np.linspace(0, 1, len(TIMESTEPS)))
    for col, label in enumerate(e03):
        ax = axes[0, col]
        for ti, t in enumerate(TIMESTEPS):
            ax.plot(range(1, SUBSPACE_K + 1), e03[label][str(t)]["angles_deg"],
                    color=cmap[ti], label=f"t={t}", lw=1.5)
        ax.set_title(f"{label}  base↔mcr² principal angles (K={SUBSPACE_K})")
        ax.set_xlabel("angle index"); ax.set_ylabel("angle (deg)")
        ax.set_ylim(0, 92); ax.grid(True, alpha=0.3); ax.legend(fontsize=7, ncol=2)

        ax2 = axes[1, col]
        for ti, t in enumerate(TIMESTEPS):
            ax2.semilogy(range(1, sg_K), e03[label][str(t)]["sigma_ratio_baseline"],
                         color=cmap[ti], lw=1, ls="--", alpha=0.6)
            ax2.semilogy(range(1, sg_K), e03[label][str(t)]["sigma_ratio_mcr2"],
                         color=cmap[ti], lw=1.5)
        ax2.axvline(SUBSPACE_K, color="k", ls=":", alpha=0.6, label=f"K_cut={SUBSPACE_K}")
        ax2.set_title(f"{label}  sigma_k/sigma_{{k+1}}  (dashed=base, solid=mcr2)")
        ax2.set_xlabel("k"); ax2.set_ylabel("ratio (log)")
        ax2.grid(True, alpha=0.3); ax2.legend(fontsize=7)
    fig.suptitle("E0.3  MCR² basis migration diagnostic")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_e03_basis_migration.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)

    # =======================================================================
    # Save JSON + summary
    # =======================================================================
    out = {
        "config": dict(N_SAMPLES=N_SAMPLES, LAYER=LAYER, TIMESTEPS=TIMESTEPS,
                       SUBSPACE_K=SUBSPACE_K, N_GRID=N_GRID, N_BOOT=N_BOOT,
                       T_E2=T_E2, SEED=SEED),
        "E0.1_overlap": e01,
        "E0.2_erank_vs_N": {l: {tg: {str(t): {str(n): v for n, v in r.items()}
                                     for t, r in tt.items()}
                                for tg, tt in lab.items()}
                            for l, lab in e02.items()},
        "E0.3_basis_migration": e03,
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    # E0.1 distillation
    print("\nE0.1  off-diagonal overlap (lower = more superposition):")
    for label in e01:
        for tag in e01[label]:
            mat = np.array(e01[label][tag])
            od = mat[np.triu_indices_from(mat, k=1)]
            print(f"  {label:>5s}/{tag:<8s}  mean={od.mean():.3f}  min={od.min():.3f}")
    # E0.2 plateau check
    print("\nE0.2  erank @ t=500 across N (plateau ⇒ real signal):")
    for label in e02:
        for tag in e02[label]:
            d = e02[label][tag].get(500, {})
            if not d: continue
            ns = sorted(d.keys())
            print(f"  {label:>5s}/{tag:<8s}  " +
                  "  ".join(f"N={n}:{d[n][0]:5.1f}" for n in ns))
    # E0.3 angle headline
    print("\nE0.3  median base↔mcr² principal angle (deg):")
    for label in e03:
        line = "  " + label + "  "
        line += "  ".join(f"t={t}:{e03[label][str(t)]['angle_median']:5.1f}°"
                          for t in TIMESTEPS)
        print(line)

    print(f"\n[saved] {OUT_DIR}/results.json")
    print(f"[saved] {OUT_DIR}/fig_e01_overlap_heatmaps.png")
    print(f"[saved] {OUT_DIR}/fig_e02_erank_vs_N.png")
    print(f"[saved] {OUT_DIR}/fig_e03_basis_migration.png")
    print(f"\n[total] {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
