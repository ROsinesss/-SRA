#!/usr/bin/env python3
"""
Phase-0 layer-ablation E0.1 / E0.2 / E0.3 (DiT/SiT × {L5, L7, L11}).

Replicates the protocol of `overnight_e0_experiments.py` but at
LAYER = supervision layer for each MCR² ckpt (and the SAME layer
for its baseline counterpart).  This lets us compare the L=2 numbers
in `overnight_e0_results/SUMMARY.md` against L=5/7/11 to see whether
the MCR² basis-destruction effect changes with supervision depth.

Output directory: scripts/phase0_layer_e0_results/
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.dit import DiT_S_2

# ---------------------------------------------------------------------------
DEVICE      = "cuda"
N_SAMPLES   = 4096
TIMESTEPS   = [0, 50, 100, 250, 500, 750, 999]
SUBSPACE_K  = 30
N_GRID      = [256, 512, 1024, 2048, 4096]
N_BOOT      = 10
T_E2        = [50, 500, 999]
SEED        = 42
OUT_DIR     = "scripts/phase0_layer_e0_results"
os.makedirs(OUT_DIR, exist_ok=True)

DIT_BASELINE = "outputs/cifar10_baseline_500/checkpoint_epoch0299.pt"
SIT_BASELINE = "outputs/cifar10_sit_300/checkpoint_epoch0299.pt"

# (label, arch, baseline_ckpt, mcr2_ckpt, layer)
PAIRS = [
    ("DiT-L5",  "DiT", DIT_BASELINE,
     "outputs/cifar10_mcr2_500/checkpoint_epoch0299.pt", 5),
    ("DiT-L7",  "DiT", DIT_BASELINE,
     "outputs/cifar10_mcr2_ema_layer7_lam0003_300/checkpoint_final.pt", 7),
    ("DiT-L11", "DiT", DIT_BASELINE,
     "outputs/lambda300ep_20260422_134642/dit_cifar10_mcr2_L11_lam0003_e300/checkpoint_final.pt", 11),
    ("SiT-L5",  "SiT", SIT_BASELINE,
     "outputs/cifar10_sit_mcr2_lam0003_300/checkpoint_final.pt", 5),
    ("SiT-L7",  "SiT", SIT_BASELINE,
     "outputs/cifar10_sit_mcr2_L7_lam0003_300/checkpoint_final.pt", 7),
    ("SiT-L11", "SiT", SIT_BASELINE,
     "outputs/cifar10_sit_mcr2_L11_lam0003_300/checkpoint_final.pt", 11),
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
    m = DiT_S_2(input_size=32, in_channels=3, num_classes=10,
                class_dropout_prob=0.1, learn_sigma=False)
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
def extract(model, x_t, y, t_val, layer, batch=512):
    outs = []
    for i in range(0, x_t.shape[0], batch):
        xb = x_t[i:i+batch]; yb = y[i:i+batch]
        t = torch.full((xb.shape[0],), t_val, device=DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, feat = model(xb, t, yb, return_features=True, feature_layer_idx=layer)
        outs.append(feat.float().mean(dim=1))
    return torch.cat(outs, dim=0)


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
    M = V1 @ V2.t()
    s = torch.linalg.svdvals(M).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(s)).cpu().numpy()


def overlap_score(V1, V2):
    M = V1 @ V2.t()
    k = M.shape[0]
    return float((M * M).sum() / k)


# ===========================================================================
def main():
    t0 = time.time()
    print(f"[data] CIFAR-10 N={N_SAMPLES}  K={SUBSPACE_K}", flush=True)
    x, y = load_data(N_SAMPLES)

    # Per-baseline cache so we don't re-extract the same baseline at the
    # same (layer, t) twice.  Key: (ckpt_path, layer, t) -> Tensor on CPU.
    base_cache = {}
    feats = {}  # feats[label][tag][t]

    for label, arch, b_ckpt, m_ckpt, layer in PAIRS:
        feats[label] = {"layer": layer}
        for tag, ckpt in [("baseline", b_ckpt), ("mcr2", m_ckpt)]:
            if not os.path.exists(ckpt):
                print(f"  [SKIP] {label}/{tag} ckpt missing: {ckpt}", flush=True)
                continue
            print(f"\n[extract] {label}/{tag}  L={layer}  ckpt={ckpt}", flush=True)
            cache_hit = all(((ckpt, layer, t) in base_cache) for t in TIMESTEPS) \
                        if tag == "baseline" else False
            if cache_hit:
                feats[label][tag] = {t: base_cache[(ckpt, layer, t)] for t in TIMESTEPS}
                print(f"    [cache hit] reused baseline features at L={layer}", flush=True)
                continue
            m = build_and_load(arch, ckpt)
            feats[label][tag] = {}
            for t in TIMESTEPS:
                x_t = make_noisy(x, t, seed=SEED)
                F = extract(m, x_t, y, t, layer).cpu()
                feats[label][tag][t] = F
                if tag == "baseline":
                    base_cache[(ckpt, layer, t)] = F
                print(f"    t={t:>4d}  F.shape={tuple(F.shape)}  "
                      f"er={erank(F.to(DEVICE)):.2f}", flush=True)
            del m; torch.cuda.empty_cache()

    print(f"\n[extract done] {(time.time()-t0)/60:.1f} min  GPU freed", flush=True)

    # =======================================================================
    # E0.1  cross-timestep subspace overlap
    # =======================================================================
    print("\n" + "=" * 70 + "\n  E0.1  cross-timestep subspace overlap\n" + "=" * 70,
          flush=True)
    e01 = {}
    for label in feats:
        e01[label] = {"layer": feats[label]["layer"]}
        for tag in [t for t in feats[label] if t != "layer"]:
            V_t = {t: top_V(feats[label][tag][t].to(DEVICE), SUBSPACE_K)[0]
                   for t in TIMESTEPS}
            mat = np.zeros((len(TIMESTEPS), len(TIMESTEPS)))
            for i, t1 in enumerate(TIMESTEPS):
                for j, t2 in enumerate(TIMESTEPS):
                    mat[i, j] = overlap_score(V_t[t1], V_t[t2])
            e01[label][tag] = mat.tolist()
            offdiag = mat[np.triu_indices_from(mat, k=1)]
            print(f"  [{label}/{tag}]  off-diag overlap  mean={offdiag.mean():.3f}  "
                  f"min={offdiag.min():.3f}  max={offdiag.max():.3f}", flush=True)

    # 6×2 heatmap grid
    fig, axes = plt.subplots(2, len(PAIRS), figsize=(3.6 * len(PAIRS), 7))
    for col, (label, *_) in enumerate(PAIRS):
        for row, tag in enumerate(["baseline", "mcr2"]):
            ax = axes[row, col]
            if tag not in e01.get(label, {}):
                ax.set_visible(False); continue
            im = ax.imshow(e01[label][tag], vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(TIMESTEPS))); ax.set_xticklabels(TIMESTEPS, rotation=45)
            ax.set_yticks(range(len(TIMESTEPS))); ax.set_yticklabels(TIMESTEPS)
            ax.set_title(f"{label}/{tag}  L={e01[label]['layer']}")
            for i in range(len(TIMESTEPS)):
                for j in range(len(TIMESTEPS)):
                    ax.text(j, i, f"{e01[label][tag][i][j]:.2f}",
                            ha="center", va="center",
                            color="white" if e01[label][tag][i][j] < 0.5 else "black",
                            fontsize=6)
    fig.colorbar(im, ax=axes, shrink=0.8, label="overlap(V_t1, V_t2)")
    fig.suptitle(f"E0.1  Cross-timestep subspace overlap (CIFAR-10, N={N_SAMPLES}, K={SUBSPACE_K})")
    fig.savefig(os.path.join(OUT_DIR, "fig_e01_overlap_heatmaps.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)

    # =======================================================================
    # E0.2  erank vs N
    # =======================================================================
    print("\n" + "=" * 70 + "\n  E0.2  erank vs N (bootstrap)\n" + "=" * 70, flush=True)
    e02 = {}
    rng = np.random.default_rng(SEED)
    for label in feats:
        e02[label] = {"layer": feats[label]["layer"]}
        for tag in [t for t in feats[label] if t != "layer"]:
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
                print(f"  [{label}/{tag}]  t={t:>4d}  {pretty}", flush=True)

    # Plot grid: rows=PAIRS, cols=T_E2
    fig, axes = plt.subplots(len(PAIRS), len(T_E2),
                             figsize=(4 * len(T_E2), 2.7 * len(PAIRS)))
    for r, (label, *_) in enumerate(PAIRS):
        for c, t in enumerate(T_E2):
            ax = axes[r, c]
            for tag, color in [("baseline", "tab:blue"), ("mcr2", "tab:red")]:
                if tag not in [k for k in e02.get(label, {}) if k != "layer"]: continue
                d = e02[label][tag][t]
                ns = sorted(d.keys())
                ms = [d[n][0] for n in ns]; ss = [d[n][1] for n in ns]
                ax.errorbar(ns, ms, yerr=ss, marker="o", color=color, label=tag, lw=1.8)
            ax.set_xscale("log"); ax.set_xlabel("N"); ax.set_ylabel("erank")
            ax.set_title(f"{label}  L={e02[label]['layer']}  t={t}")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("E0.2  erank vs N (bootstrap, 10 reps)")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_e02_erank_vs_N.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)

    # =======================================================================
    # E0.3  base-vs-mcr2 principal angles + sigma-gap
    # =======================================================================
    print("\n" + "=" * 70 + "\n  E0.3  base-vs-mcr2 principal angles + sigma-gap\n"
          + "=" * 70, flush=True)
    e03 = {}
    sg_K = 40
    for label in feats:
        if "baseline" not in feats[label] or "mcr2" not in feats[label]:
            continue
        e03[label] = {"layer": feats[label]["layer"]}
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
                  f"σ-gap@K={SUBSPACE_K}  base={ratio_b[SUBSPACE_K-1]:.3f}  "
                  f"mcr2={ratio_m[SUBSPACE_K-1]:.3f}", flush=True)

    fig, axes = plt.subplots(2, len(e03), figsize=(3.5 * max(1, len(e03)), 7))
    if len(e03) == 1:
        axes = axes[:, None]
    cmap = plt.cm.viridis(np.linspace(0, 1, len(TIMESTEPS)))
    for col, label in enumerate(e03):
        ax = axes[0, col]
        for ti, t in enumerate(TIMESTEPS):
            ax.plot(range(1, SUBSPACE_K + 1), e03[label][str(t)]["angles_deg"],
                    color=cmap[ti], label=f"t={t}", lw=1.4)
        ax.set_title(f"{label} (L={e03[label]['layer']})  base↔mcr² angles")
        ax.set_xlabel("idx"); ax.set_ylabel("deg")
        ax.set_ylim(0, 92); ax.grid(True, alpha=0.3); ax.legend(fontsize=6, ncol=2)

        ax2 = axes[1, col]
        for ti, t in enumerate(TIMESTEPS):
            ax2.semilogy(range(1, sg_K), e03[label][str(t)]["sigma_ratio_baseline"],
                         color=cmap[ti], lw=1, ls="--", alpha=0.6)
            ax2.semilogy(range(1, sg_K), e03[label][str(t)]["sigma_ratio_mcr2"],
                         color=cmap[ti], lw=1.4)
        ax2.axvline(SUBSPACE_K, color="k", ls=":", alpha=0.6)
        ax2.set_title(f"{label}  σ_k/σ_{{k+1}} (--base, —mcr²)")
        ax2.set_xlabel("k"); ax2.set_ylabel("ratio (log)")
        ax2.grid(True, alpha=0.3)
    fig.suptitle("E0.3  MCR² basis migration diagnostic (per layer)")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_e03_basis_migration.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)

    out = {
        "config": dict(N_SAMPLES=N_SAMPLES, TIMESTEPS=TIMESTEPS,
                       SUBSPACE_K=SUBSPACE_K, N_GRID=N_GRID, N_BOOT=N_BOOT,
                       T_E2=T_E2, SEED=SEED,
                       PAIRS=[(p[0], p[1], p[4]) for p in PAIRS]),
        "E0.1_overlap": e01,
        "E0.2_erank_vs_N": {l: {tg: ({str(t): {str(n): v for n, v in r.items()}
                                      for t, r in tt.items()}
                                     if tg != "layer" else tt)
                                for tg, tt in lab.items()}
                            for l, lab in e02.items()},
        "E0.3_basis_migration": e03,
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70, flush=True)
    print("\nE0.1  off-diagonal overlap  (lower ⇒ more superposition):")
    for label in e01:
        for tag in [k for k in e01[label] if k != "layer"]:
            mat = np.array(e01[label][tag])
            od = mat[np.triu_indices_from(mat, k=1)]
            print(f"  {label:>8s}/{tag:<8s}  L={e01[label]['layer']:>2d}  "
                  f"mean={od.mean():.3f}  min={od.min():.3f}")
    print("\nE0.2  erank @ t=500 across N:")
    for label in e02:
        for tag in [k for k in e02[label] if k != "layer"]:
            d = e02[label][tag].get(500, {})
            if not d: continue
            ns = sorted(d.keys())
            print(f"  {label:>8s}/{tag:<8s}  L={e02[label]['layer']:>2d}  " +
                  "  ".join(f"N={n}:{d[n][0]:5.1f}" for n in ns))
    print("\nE0.3  median base↔mcr² principal angle (deg):")
    for label in e03:
        line = f"  {label:>8s}  L={e03[label]['layer']:>2d}  "
        line += "  ".join(f"t={t}:{e03[label][str(t)]['angle_median']:5.1f}°"
                          for t in TIMESTEPS)
        print(line)

    print(f"\n[saved] {OUT_DIR}/results.json")
    print(f"[total] {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
