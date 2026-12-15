"""Official-style SiT training on fixed cached VAE latents."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import DiT, DiT_S_2, DiT_B_2, DiT_L_2, DiT_XL_2
from losses import InfoNCEDiffusionLoss
from utils import save_checkpoint

try:
    from torch.amp import autocast as _autocast

    def amp_autocast(enabled: bool, dtype: torch.dtype):
        return _autocast("cuda", dtype=dtype, enabled=enabled)
except ImportError:
    from torch.cuda.amp import autocast as _autocast

    def amp_autocast(enabled: bool, dtype: torch.dtype):
        if not enabled:
            return nullcontext()
        return _autocast(dtype=dtype, enabled=True)


MODEL_REGISTRY = {
    "DiT-S/2": DiT_S_2,
    "DiT-B/2": DiT_B_2,
    "DiT-L/2": DiT_L_2,
    "DiT-XL/2": DiT_XL_2,
    "SiT-S/2": DiT_S_2,
    "SiT-B/2": DiT_B_2,
    "SiT-L/2": DiT_L_2,
    "SiT-XL/2": DiT_XL_2,
}


class CachedLatentDataset(Dataset):
    def __init__(self, data_dir: str):
        root = Path(data_dir)
        latent_path = root / "latents.npy"
        labels_path = root / "labels.npy"
        if not latent_path.exists() or not labels_path.exists():
            raise FileNotFoundError(f"Missing latents.npy/labels.npy under {root}")
        self.latents = torch.from_numpy(np.load(latent_path)).float()
        self.labels = torch.from_numpy(np.load(labels_path)).long()
        if len(self.latents) != len(self.labels):
            raise ValueError("latents and labels have different lengths")
        print(f"[data] cached latents={tuple(self.latents.shape)}, labels={len(self.labels)}")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.latents[idx], self.labels[idx]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config: dict, device: torch.device):
    model_cfg = config["model"]
    name = model_cfg["name"]
    if name in MODEL_REGISTRY:
        model = MODEL_REGISTRY[name](
            input_size=model_cfg["input_size"],
            in_channels=model_cfg["in_channels"],
            num_classes=model_cfg["num_classes"],
            class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
            learn_sigma=model_cfg.get("learn_sigma", False),
        )
    else:
        model = DiT(
            input_size=model_cfg["input_size"],
            patch_size=model_cfg.get("patch_size", 2),
            in_channels=model_cfg["in_channels"],
            hidden_size=model_cfg["hidden_size"],
            depth=model_cfg["depth"],
            num_heads=model_cfg["num_heads"],
            mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
            num_classes=model_cfg["num_classes"],
            class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
            learn_sigma=model_cfg.get("learn_sigma", False),
        )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {name}, params={n_params:.2f}M")
    return model


def make_ema(model: torch.nn.Module):
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, model, decay: float):
    for p_ema, p in zip(ema.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def build_criterion(config: dict, hidden_size: int, device: torch.device):
    if config.get("loss_type", "baseline") != "infonce":
        return None
    cfg = config["infonce"]
    return InfoNCEDiffusionLoss(
        lambda_=float(cfg.get("lambda_", 0.25)),
        feature_dim=hidden_size,
        pool_mode=cfg.get("pool_mode", "flatten"),
    ).to(device)


def load_resume(path: str, model, ema, optimizer, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if ema is not None and ckpt.get("ema_model") is not None:
        ema.load_state_dict(ckpt["ema_model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    epoch = int(ckpt.get("epoch", -1)) + 1
    step = int(ckpt.get("step", 0))
    print(f"[resume] {path}, start_epoch={epoch}, step={step}")
    return epoch, step


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config["training"]
    set_seed(int(train_cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = CachedLatentDataset(config["data"]["data_dir"])
    dataloader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(config["data"].get("num_workers", 4)),
        pin_memory=True,
        drop_last=True,
    )

    model = build_model(config, device)
    ema = make_ema(model) if train_cfg.get("use_ema", True) else None
    criterion = build_criterion(config, int(config["model"]["hidden_size"]), device)
    feature_layer = None
    if criterion is not None:
        feature_layer = int(config["infonce"].get("feature_layer", 2))
        print(f"[disploss] lambda={criterion.lambda_}, layer={feature_layer}, pool={criterion.pool_mode}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        betas=tuple(train_cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scheduler = None

    start_epoch = 0
    global_step = 0
    if args.resume:
        start_epoch, global_step = load_resume(args.resume, model, ema, optimizer, device)

    use_amp = bool(train_cfg.get("use_amp", True))
    amp_dtype = torch.bfloat16 if train_cfg.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    ema_decay = float(train_cfg.get("ema_decay", 0.9999))
    save_every = int(config.get("logging", {}).get("save_every", 50))
    log_every = int(config.get("logging", {}).get("log_every", 100))
    epochs = int(train_cfg["epochs"])

    meta_path = Path(args.output_dir) / "run_config.json"
    meta_path.write_text(json.dumps(config, indent=2))

    for epoch in range(start_epoch, epochs):
        model.train()
        pbar = tqdm(dataloader, desc=f"epoch {epoch}")
        running = {}
        t0 = time.time()
        for latents, labels in pbar:
            x0 = latents.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            noise = torch.randn_like(x0)
            t = torch.rand(x0.shape[0], device=device)
            t_view = t.view(-1, 1, 1, 1)
            x_t = (1.0 - t_view) * x0 + t_view * noise
            target = noise - x0

            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(enabled=use_amp, dtype=amp_dtype):
                pred, features = model(
                    x_t,
                    t,
                    labels,
                    return_features=(criterion is not None),
                    feature_layer_idx=feature_layer,
                )
                if criterion is None:
                    loss_diff = F.mse_loss(pred, target)
                    loss = loss_diff
                    info = {"loss_diff": float(loss_diff.detach()), "loss_total": float(loss.detach())}
                else:
                    loss, info = criterion(pred, target, features)

            loss.backward()
            if max_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                info["grad_norm"] = float(grad_norm.detach())
            optimizer.step()
            if ema is not None:
                update_ema(ema, model, ema_decay)
            global_step += 1

            for k, v in info.items():
                running[k] = 0.98 * running.get(k, v) + 0.02 * v
            if global_step % log_every == 0:
                pbar.set_postfix({k: f"{v:.4f}" for k, v in running.items() if isinstance(v, float)})

        print(f"[epoch] {epoch} done in {(time.time() - t0) / 60:.1f} min, step={global_step}")
        if (epoch + 1) % save_every == 0:
            save_checkpoint(model, ema, optimizer, scheduler, epoch, global_step, args.output_dir, criterion=criterion)

    save_checkpoint(
        model,
        ema,
        optimizer,
        scheduler,
        epochs - 1,
        global_step,
        args.output_dir,
        filename="checkpoint_final.pt",
        criterion=criterion,
    )


if __name__ == "__main__":
    main()
