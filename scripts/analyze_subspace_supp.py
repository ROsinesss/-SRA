#!/usr/bin/env python3
"""
Subspace Validation — Supplementary (A/B/C)
===========================================

A. k-sensitivity for keep/kill ablation (k ∈ {30, 100, 150})
   - 验证 "compressive" 的量化边界: 保留 top-k 能恢复多少?

B. Full 12-layer cross-layer overlap heatmap
   - 更完整的 H2 — 所有 layer 一起可视化

C. Stratified semantic probe: V_t^{1:10} / V_t^{11:30} / V_t^{31:100} / orth
   - 类信息在 V_t 内部的分布
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
from models.dit import DiT_S_2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = "cuda"
TIMESTEPS = [0, 50, 100, 250, 500, 750, 999]
ALL_LAYERS = list(range(12))
K_KEEP_VALUES = [30, 100, 150]
C_BUCKETS = [(1, 10), (11, 30), (31, 100), (101, None)]  # None = orthogonal complement

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_ROOT_IN50 = os.path.join(PROJECT_ROOT, "experiments", "in50_v3")
LATENT_DIR = os.path.join(PROJECT_ROOT, "data", "imagenet_latents_50")

DATASETS = {
    "cifar10": {
        "n_samples": 4096,
        "in_channels": 3,
        "num_classes": 10,
        "models": [
            ("Baseline",        "outputs/cifar10_baseline_500/checkpoint_epoch0499.pt",       None, 0.0),
            ("MCR² L7 λ=0.003", "outputs/cifar10_mcr2_ema_layer7_lam0003_500/checkpoint_epoch0499.pt", 7, 0.003),
            ("MCR² L2 λ=0.5",   "outputs/cifar10_mcr2_500/checkpoint_epoch0299.pt",           2, 0.5),
        ],
        "out_dir": "scripts/subspace_validation_cifar10",
    },
    "in50": {
        "n_samples": 8192,
        "in_channels": 4,
        "num_classes": 50,
        "models": [
            ("Baseline",    f"{EXP_ROOT_IN50}/outputs/baseline/checkpoint_epoch0999.pt",     None, 0.0),
            ("MCR² λ=0.01", f"{EXP_ROOT_IN50}/outputs/mcr2_lam001/checkpoint_epoch0999.pt",  7,    0.01),
            ("MCR² λ=0.1",  f"{EXP_ROOT_IN50}/outputs/mcr2_lam01/checkpoint_epoch0999.pt",   7,    0.1),
        ],
        "out_dir": "scripts/subspace_validation_in50",
    },
}


def get_alphas_cumprod(num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, num_timesteps, device=DEVICE)
    return torch.cumprod(1.0 - betas, dim=0)

ALPHAS_CUMPROD = get_alphas_cumprod()


def load_cifar10(n_samples):
    from data.dataset import CachedPixelDataset
    ds = CachedPixelDataset("./data/cifar10_pixels_32", train=True)
    torch.manual_seed(42)
    idx = torch.randperm(len(ds))[:n_samples]
    x = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
    y = torch.tensor([ds[i][1] for i in idx]).to(DEVICE)
    return x, y


def load_in50(n_samples):
    raw = np.load(os.path.join(LATENT_DIR, "latents.npy"))
    lbl = np.load(os.path.join(LATENT_DIR, "labels.npy"))
    g = np.random.default_rng(42)
    idx = g.choice(raw.shape[0], size=n_samples, replace=False)
    x = torch.from_numpy(raw[idx]).float().to(DEVICE)
    y = torch.from_numpy(lbl[idx]).long().to(DEVICE)
    return x, y


def load_model(ckpt_path, in_channels, num_classes):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiT_S_2(input_size=32, in_channels=in_channels, num_classes=num_classes,
                    class_dropout_prob=0.1, learn_sigma=False)
    sd = ckpt.get("ema_model", ckpt.get("model"))
    model.load_state_dict(sd)
    return model.to(DEVICE).eval()


@torch.no_grad()
def make_noisy(x_clean, t_val, seed=42):
    sqrt_alpha = ALPHAS_CUMPROD[t_val].sqrt()
    sqrt_one_minus = (1.0 - ALPHAS_CUMPROD[t_val]).sqrt()
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    noise = torch.randn(x_clean.shape, generator=g, device=DEVICE, dtype=x_clean.dtype)
    return sqrt_alpha * x_clean + sqrt_one_minus * noise, noise


@torch.no_grad()
def extract_features(model, x_t, t_val, y, layer_idx, batch=2048):
    outs = []
    for i in range(0, x_t.shape[0], batch):
        xb = x_t[i:i+batch]; yb = y[i:i+batch]
        t = torch.full((xb.shape[0],), t_val, device=DEVICE, dtype=torch.long)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, feat = model(xb, t, yb, return_features=True, feature_layer_idx=layer_idx)
        outs.append(feat.float().mean(dim=1))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def build_cache(models, x_clean, y, in_channels, num_classes):
    """Cache Z_c & Vh for all (model, layer, t)."""
    cache = {}
    print(f"\n[Cache] {len(models)} models × {len(ALL_LAYERS)} layers × {len(TIMESTEPS)} t")
    for label, ckpt, _, _ in models:
        if not os.path.exists(ckpt):
            print(f"  [SKIP] {label}"); continue
        t0 = time.time()
        model = load_model(ckpt, in_channels, num_classes)
        for t_val in TIMESTEPS:
            x_t, _ = make_noisy(x_clean, t_val)
            for layer in ALL_LAYERS:
                feat = extract_features(model, x_t, t_val, y, layer)
                feat_c = feat - feat.mean(dim=0, keepdim=True)
                _, _, Vh = torch.linalg.svd(feat_c, full_matrices=False)
                cache[(label, layer, t_val)] = {"Z_c": feat_c, "Vh": Vh}
        del model; torch.cuda.empty_cache()
        print(f"  [{label}] {time.time()-t0:.1f}s")
    return cache


# ------------------- A: k-sensitivity keep/kill ablation -------------------
def run_supp_a(cache, models, x_clean, y, in_channels, num_classes, out_dir):
    print("\n" + "=" * 70)
    print("  Supp-A: k-sensitivity keep/kill ablation (Baseline)")
    print("=" * 70)

    base = [m for m in models if m[3] == 0.0]
    if not base:
        print("  [SKIP] no baseline"); return {}
    label, ckpt, _, _ = base[0]
    if not os.path.exists(ckpt):
        print("  [SKIP] baseline not found"); return {}
    model = load_model(ckpt, in_channels, num_classes)
    LAYER = 5

    N = min(4096, x_clean.shape[0])
    x = x_clean[:N]; yy = y[:N]; B = x.shape[0]

    target_block = model.blocks[LAYER]
    state = {"V": None, "mode": None}

    def hook_fn(module, inputs, output):
        V = state["V"]
        if V is None:
            return output
        shape = output.shape
        flat = output.reshape(-1, shape[-1]).float()
        proj = flat @ V.T.float()
        back = proj @ V.float()
        new_out = (flat - back) if state["mode"] == "kill" else back
        return new_out.reshape(shape).to(output.dtype)

    handle = target_block.register_forward_hook(hook_fn)

    def run_batch(t_gen):
        mses = []
        bs = 1024
        for i in range(0, B, bs):
            xb = x[i:i+bs]; yb = yy[i:i+bs]
            x_t, noise = make_noisy(xb, t_gen, seed=t_gen)
            t = torch.full((xb.shape[0],), t_gen, device=DEVICE, dtype=torch.long)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(x_t, t, yb)
            pred = out[0] if isinstance(out, tuple) else out
            mses.append(F.mse_loss(pred.float(), noise.float(), reduction='sum').item())
        return sum(mses) / (B * x.shape[1] * x.shape[2] * x.shape[3])

    # Baseline
    state["V"] = None
    baseline_mse = {}
    with torch.no_grad():
        for t_gen in TIMESTEPS:
            baseline_mse[t_gen] = run_batch(t_gen)
    print(f"  Baseline MSE: " + " ".join(f"{t}:{v:.4f}" for t, v in baseline_mse.items()))

    results_all = {"baseline_mse": {str(k): v for k, v in baseline_mse.items()},
                   "k_values": K_KEEP_VALUES, "layer": LAYER}

    for k in K_KEEP_VALUES:
        V_dict = {t: cache[(label, LAYER, t)]["Vh"][:k] for t in TIMESTEPS}

        kill_M = np.zeros((len(TIMESTEPS), len(TIMESTEPS)))
        keep_M = np.zeros((len(TIMESTEPS), len(TIMESTEPS)))
        with torch.no_grad():
            state["mode"] = "kill"
            for j, t_kill in enumerate(TIMESTEPS):
                state["V"] = V_dict[t_kill]
                for i, t_gen in enumerate(TIMESTEPS):
                    kill_M[i, j] = run_batch(t_gen)
            print(f"  k={k} kill: diagonal losses = " +
                  " ".join(f"{kill_M[i,i]:.3f}" for i in range(len(TIMESTEPS))))

            state["mode"] = "keep"
            for j, t_keep in enumerate(TIMESTEPS):
                state["V"] = V_dict[t_keep]
                for i, t_gen in enumerate(TIMESTEPS):
                    keep_M[i, j] = run_batch(t_gen)
            print(f"  k={k} keep: diagonal losses = " +
                  " ".join(f"{keep_M[i,i]:.3f}" for i in range(len(TIMESTEPS))))

        results_all[f"k_{k}"] = {
            "kill_matrix": kill_M.tolist(),
            "keep_matrix": keep_M.tolist(),
        }

    handle.remove()
    del model; torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "supp_a_k_sensitivity.json"), "w") as f:
        json.dump(results_all, f, indent=2)

    # Plot 1: diagonal MSE vs k for kill/keep modes, colored by t
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cmap = plt.get_cmap('viridis', len(TIMESTEPS))
    for ax, mode, title in zip(axes, ["kill", "keep"],
                                ["kill V_t (project AWAY)", "keep V_t (project ONTO)"]):
        for ti, t_val in enumerate(TIMESTEPS):
            ys = []
            for k in K_KEEP_VALUES:
                M = np.array(results_all[f"k_{k}"][f"{mode}_matrix"])
                ys.append(M[ti, ti] / baseline_mse[t_val])
            ax.plot(K_KEEP_VALUES, ys, marker='o', color=cmap(ti),
                    label=f"t={t_val}", linewidth=2, markersize=7)
        ax.axhline(1.0, color='gray', linestyle='--', alpha=0.6, label='baseline')
        ax.set_xscale('log')
        ax.set_xlabel("k (rank)"); ax.set_ylabel("MSE / baseline MSE")
        ax.set_yscale('log')
        ax.set_title(title, fontsize=11); ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    fig.suptitle(f"Supp-A: k-Sensitivity of Keep/Kill Ablation — L{LAYER}", fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_supp_a_ksens.png"), dpi=150)
    plt.close(fig)
    print("  [PLOT] fig_supp_a_ksens.png")
    return results_all


# ------------------- B: Full 12-layer cross-layer overlap -------------------
def run_supp_b(cache, models, out_dir):
    print("\n" + "=" * 70)
    print("  Supp-B: Full 12-layer cross-layer overlap")
    print("=" * 70)
    k = 30
    results = {}
    for label, *_ in models:
        if (label, 5, 0) not in cache: continue
        print(f"  {label}")
        per_t = {}
        for t_val in TIMESTEPS:
            Vs = [cache[(label, layer, t_val)]["Vh"][:k] for layer in ALL_LAYERS]
            n = len(ALL_LAYERS)
            M = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    G = Vs[i] @ Vs[j].T
                    M[i, j] = (G ** 2).sum().item() / k
            per_t[str(t_val)] = M.tolist()
        results[label] = per_t
    with open(os.path.join(out_dir, "supp_b_full_layers.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plot: for each model, row of 7 t heatmaps
    for lab in results:
        fig, axes = plt.subplots(1, len(TIMESTEPS), figsize=(3.4 * len(TIMESTEPS), 3.5))
        for ax, t_val in zip(axes, TIMESTEPS):
            M = np.array(results[lab][str(t_val)])
            im = ax.imshow(M, cmap='RdYlBu_r', vmin=0, vmax=1)
            ax.set_xticks(range(0, 12, 2)); ax.set_xticklabels([f"L{l}" for l in range(0, 12, 2)], fontsize=6)
            ax.set_yticks(range(0, 12, 2)); ax.set_yticklabels([f"L{l}" for l in range(0, 12, 2)], fontsize=6)
            ax.set_title(f"t={t_val}", fontsize=9)
        fig.suptitle(f"Supp-B: Cross-Layer Overlap (12 layers, k={k}) — {lab}", fontsize=11)
        plt.tight_layout()
        safe = lab.replace("²", "2").replace("λ", "lam").replace("=", "").replace(" ", "_")
        fig.savefig(os.path.join(out_dir, f"fig_supp_b_{safe}.png"), dpi=150)
        plt.close(fig)

    # Summary: mean off-diag vs t, one line per model
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#1f77b4', '#ff7f0e', '#d62728']
    for color, lab in zip(colors, results.keys()):
        means = []
        for t_val in TIMESTEPS:
            M = np.array(results[lab][str(t_val)])
            off = M[np.triu_indices_from(M, k=1)]
            means.append(off.mean())
        ax.plot(TIMESTEPS, means, marker='o', color=color, label=lab, linewidth=2, markersize=7)
    ax.set_xlabel("t"); ax.set_ylabel("Mean cross-layer overlap (12 layers)")
    ax.set_title(f"Supp-B: Full-Network Subspace Consistency (k={k})")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_supp_b_summary.png"), dpi=150)
    plt.close(fig)
    print("  [PLOT] fig_supp_b_summary.png + per-model heatmaps")
    return results


# ------------------- C: Stratified linear probe on V_t buckets -------------------
def run_supp_c(cache, models, y, out_dir):
    print("\n" + "=" * 70)
    print("  Supp-C: Stratified linear probe (V_t buckets)")
    print("=" * 70)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    import warnings
    warnings.filterwarnings("ignore")

    y_np = y.cpu().numpy()
    LAYER = 5
    results = {}

    for label, *_ in models:
        if (label, LAYER, 0) not in cache: continue
        print(f"\n  {label}  L{LAYER}")
        per_t = {}
        for t_val in TIMESTEPS:
            e = cache[(label, LAYER, t_val)]
            Z = e["Z_c"]; V = e["Vh"]  # V: (k_full, D)
            k_full = V.shape[0]
            coeffs = Z @ V.T  # (B, k_full) -- coords in SVD basis

            bucket_res = {}
            for (lo, hi) in C_BUCKETS:
                if hi is None:
                    # orthogonal complement (= beyond k_full is zero for linear SVD, so use remainder)
                    lo_idx = min(lo - 1, k_full - 1)
                    # use all dims from lo_idx to end
                    sel = coeffs[:, lo_idx:]
                    tag = f"{lo}:end"
                else:
                    lo_idx = lo - 1
                    hi_idx = min(hi, k_full)
                    if lo_idx >= hi_idx:
                        bucket_res[f"{lo}:{hi}"] = {"acc": float('nan'), "std": float('nan'), "d": 0}
                        continue
                    sel = coeffs[:, lo_idx:hi_idx]
                    tag = f"{lo}:{hi}"

                Xn = sel.float().cpu().numpy()
                Xs = StandardScaler().fit_transform(Xn)
                clf = LogisticRegression(max_iter=200, n_jobs=-1)
                scores = cross_val_score(clf, Xs, y_np, cv=3, n_jobs=-1)
                bucket_res[tag] = {
                    "acc": float(scores.mean()),
                    "std": float(scores.std()),
                    "d": int(Xn.shape[1]),
                }

            per_t[str(t_val)] = bucket_res
            row = "  ".join(f"{tag}(d={r['d']}):{r['acc']:.3f}" for tag, r in bucket_res.items())
            print(f"    t={t_val:4d}: {row}")
        results[label] = per_t

    with open(os.path.join(out_dir, "supp_c_stratified_probe.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plot: one subplot per model; x=t, multiple lines for buckets
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5), sharey=True)
    if n_models == 1: axes = [axes]
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']
    bucket_labels = [f"{lo}:{hi}" if hi else f"{lo}:end" for lo, hi in C_BUCKETS]
    for ax, lab in zip(axes, results):
        for color, blab in zip(colors, bucket_labels):
            ys = [results[lab][str(t)].get(blab, {}).get("acc", float('nan'))
                  for t in TIMESTEPS]
            ax.plot(TIMESTEPS, ys, marker='o', color=color,
                    label=f"V[{blab}]", linewidth=2, markersize=7)
        ax.set_xlabel("t"); ax.set_ylabel("CV accuracy (L5)")
        ax.set_title(lab); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Supp-C: Stratified Linear Probe on SVD Buckets", fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_supp_c_stratified.png"), dpi=150)
    plt.close(fig)
    print("  [PLOT] fig_supp_c_stratified.png")
    return results


# ------------------- Main -------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifar10", "in50"], required=True)
    ap.add_argument("--skip", default="", help="comma: a,b,c")
    args = ap.parse_args()
    skip = set(s.strip() for s in args.skip.split(",") if s.strip())

    cfg = DATASETS[args.dataset]
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print(f"  Supplementary Validation — {args.dataset}")
    print("=" * 70)

    if args.dataset == "cifar10":
        x, y = load_cifar10(cfg["n_samples"])
    else:
        x, y = load_in50(cfg["n_samples"])
    print(f"  x: {tuple(x.shape)}  y: {tuple(y.shape)}")
    print(f"  GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    t_cache = time.time()
    cache = build_cache(cfg["models"], x, y, cfg["in_channels"], cfg["num_classes"])
    print(f"  [Cache] done in {time.time()-t_cache:.1f}s; "
          f"GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    if "b" not in skip: run_supp_b(cache, cfg["models"], out_dir)
    if "c" not in skip: run_supp_c(cache, cfg["models"], y, out_dir)
    if "a" not in skip:
        run_supp_a(cache, cfg["models"], x, y,
                   cfg["in_channels"], cfg["num_classes"], out_dir)

    print("\n" + "=" * 70)
    print(f"  ALL DONE — {out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
