#!/usr/bin/env python3
"""
Gradient conflict analysis: measure cosine similarity between ∇L_diff and ∇(-R(Z))
to test the "gradient competition" hypothesis.

If IN50's gradients are more opposed (cosine < 0), it confirms that L_diff
actively fights R(Z) on complex tasks.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import numpy as np
from collections import OrderedDict
from models.dit import DiT_S_2
from losses.mcr2 import MCR2Loss
from data.dataset import build_dataset
import yaml


DIAG_CONFIGS = OrderedDict({
    "CIFAR10_mcr2_300ep": {
        "ckpt": "outputs/cifar10_mcr2_ema_layer5_lam0003_300/checkpoint_epoch0299.pt",
        "config": "configs/cifar10_mcr2_ema_layer5_lam0003_300.yaml",
        "feature_layer": 5,
        "num_classes": 10,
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


def load_model_trainable(ckpt_path, num_classes, device):
    """Load the training (non-EMA) model with gradients enabled."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiT_S_2(
        input_size=32,
        in_channels=3,
        num_classes=num_classes,
        class_dropout_prob=0.1,
        learn_sigma=False,
    )
    # Use the TRAINING model (not EMA) since we need gradients
    model.load_state_dict(ckpt["model"])
    print(f"  Loaded training model from epoch {ckpt.get('epoch', '?')}")
    model = model.to(device).train()
    return model


def build_dataloader(config_path, batch_size=128):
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


def get_flat_grad(model):
    """Flatten all parameter gradients into a single vector."""
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.detach().flatten())
        else:
            grads.append(torch.zeros(p.numel(), device=p.device))
    return torch.cat(grads)


def analyze_gradients(name, cfg, device):
    """
    For each batch:
    1. Compute L_diff, backward -> get ∇L_diff
    2. Compute -R(Z), backward -> get ∇(-R(Z))
    3. Compute cosine similarity, magnitude ratio, etc.
    """
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    ckpt_path = cfg["ckpt"]
    if not os.path.exists(ckpt_path):
        print(f"  [SKIP] Checkpoint not found: {ckpt_path}")
        return None

    model = load_model_trainable(ckpt_path, cfg["num_classes"], device)
    loader = build_dataloader(cfg["config"], batch_size=128)
    feature_layer = cfg["feature_layer"]

    # MCR² loss module (fresh, no EMA history — we just need gradients)
    mcr2 = MCR2Loss(eps=0.5, feature_dim=384, ema_beta=0.99, normalize=True).to(device)

    results = {
        "cosine_sim": [],
        "grad_norm_diff": [],
        "grad_norm_rz": [],
        "magnitude_ratio": [],
        "loss_diff_val": [],
        "rz_val": [],
        "conflict_ratio": [],  # fraction of parameters where gradients point in opposite directions
    }

    num_batches = 10  # Analyze 10 batches for statistics
    batch_count = 0

    for batch in loader:
        if batch_count >= num_batches:
            break

        x, y = batch
        x = x.to(device)
        y = y.to(device)
        bs = x.shape[0]

        # Random timesteps and noise
        t = torch.randint(0, 1000, (bs,), device=device)
        noise = torch.randn_like(x)
        alpha_bar = 1.0 - t.float() / 1000.0
        alpha_bar = alpha_bar.view(-1, 1, 1, 1)
        x_t = torch.sqrt(alpha_bar) * x + torch.sqrt(1 - alpha_bar) * noise
        target = noise

        # ---- Pass 1: compute ∇L_diff ----
        model.zero_grad()
        pred, features = model(x_t, t, y, return_features=True, feature_layer_idx=feature_layer)
        loss_diff = F.mse_loss(pred, target)
        loss_diff.backward()
        grad_diff = get_flat_grad(model)

        # ---- Pass 2: compute ∇(-R(Z)) ----
        model.zero_grad()
        pred2, features2 = model(x_t, t, y, return_features=True, feature_layer_idx=feature_layer)
        Z = features2.mean(dim=1)  # avg pool: (B, D)
        coding_rate = mcr2(Z)
        loss_disp = -coding_rate
        loss_disp.backward()
        grad_rz = get_flat_grad(model)

        # ---- Compute metrics ----
        # Cosine similarity
        cos_sim = F.cosine_similarity(grad_diff.unsqueeze(0), grad_rz.unsqueeze(0)).item()

        # Gradient norms
        norm_diff = grad_diff.norm().item()
        norm_rz = grad_rz.norm().item()
        mag_ratio = norm_rz / (norm_diff + 1e-10)

        # Per-parameter conflict: fraction where signs differ
        sign_diff = (grad_diff * grad_rz) < 0
        conflict_frac = sign_diff.float().mean().item()

        results["cosine_sim"].append(cos_sim)
        results["grad_norm_diff"].append(norm_diff)
        results["grad_norm_rz"].append(norm_rz)
        results["magnitude_ratio"].append(mag_ratio)
        results["loss_diff_val"].append(loss_diff.item())
        results["rz_val"].append(coding_rate.item())
        results["conflict_ratio"].append(conflict_frac)

        batch_count += 1
        print(f"  Batch {batch_count}: cos={cos_sim:.4f}, ‖∇L_diff‖={norm_diff:.4f}, "
              f"‖∇R(Z)‖={norm_rz:.6f}, ratio={mag_ratio:.6f}, conflict={conflict_frac:.3f}")

    # ---- Summary ----
    print(f"\n  --- Summary ({name}) ---")
    for key in results:
        vals = results[key]
        mean = np.mean(vals)
        std = np.std(vals)
        print(f"  {key:>20s}: {mean:.6f} ± {std:.6f}")

    return {k: (np.mean(v), np.std(v)) for k, v in results.items()}


def print_comparison(all_results):
    print(f"\n{'='*80}")
    print("  GRADIENT CONFLICT COMPARISON")
    print(f"{'='*80}")

    names = list(all_results.keys())
    metrics = [
        ("cosine(∇L_diff, ∇(-R))", "cosine_sim"),
        ("‖∇L_diff‖", "grad_norm_diff"),
        ("‖∇(-R(Z))‖", "grad_norm_rz"),
        ("‖∇(-R)‖ / ‖∇L_diff‖", "magnitude_ratio"),
        ("Conflict ratio", "conflict_ratio"),
        ("L_diff value", "loss_diff_val"),
        ("R(Z) value", "rz_val"),
    ]

    col_w = 30
    header = f"{'Metric':<35}"
    for n in names:
        header += f"{n:>{col_w}}"
    print(header)
    print("-" * (35 + col_w * len(names)))

    for label, key in metrics:
        row = f"{label:<35}"
        for n in names:
            r = all_results[n]
            if r and key in r:
                mean, std = r[key]
                row += f"{mean:>{col_w-10}.6f} ± {std:.4f}"
            else:
                row += f"{'N/A':>{col_w}}"
        print(row)

    # Interpretation
    print(f"\n{'='*80}")
    print("  INTERPRETATION")
    print(f"{'='*80}")
    if len(all_results) == 2:
        r1 = list(all_results.values())[0]
        r2 = list(all_results.values())[1]
        n1 = list(all_results.keys())[0]
        n2 = list(all_results.keys())[1]
        if r1 and r2:
            cos1 = r1["cosine_sim"][0]
            cos2 = r2["cosine_sim"][0]
            mag1 = r1["magnitude_ratio"][0]
            mag2 = r2["magnitude_ratio"][0]
            conf1 = r1["conflict_ratio"][0]
            conf2 = r2["conflict_ratio"][0]

            print(f"  Cosine similarity: {n1}={cos1:.4f}, {n2}={cos2:.4f}")
            if cos2 < cos1:
                print(f"  → {n2} has MORE gradient conflict (more negative cosine)")
            else:
                print(f"  → {n1} has MORE gradient conflict")

            print(f"\n  Magnitude ratio (‖∇R‖/‖∇L_diff‖): {n1}={mag1:.6f}, {n2}={mag2:.6f}")
            if mag2 < mag1:
                print(f"  → {n2} has WEAKER R(Z) gradient relative to L_diff ({mag2/mag1:.2f}x)")
            else:
                print(f"  → {n2} has STRONGER R(Z) gradient relative to L_diff")

            print(f"\n  Parameter conflict ratio: {n1}={conf1:.3f}, {n2}={conf2:.3f}")
            print(f"  → {conf1*100:.1f}% vs {conf2*100:.1f}% of parameters have opposing gradients")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    all_results = OrderedDict()
    for name, cfg in DIAG_CONFIGS.items():
        result = analyze_gradients(name, cfg, device)
        all_results[name] = result

    print_comparison(all_results)


if __name__ == "__main__":
    main()
