"""Train an ImageNet-1K SiT-B/2 baseline from cached VAE latents.

This is the single-GPU cached-latent counterpart of the official SiT/DispLoss
baseline: Linear transport, velocity prediction, AdamW lr=1e-4, weight_decay=0,
EMA=0.9999, class dropout=0.1, and effective global batch size 256.

The cache may contain both no-flip and hflip latents. For official 80-epoch
ImageNet-1K train alignment, train by optimizer step count, not cache epoch
count: floor(1,281,167 / 256) * 80 = 400,320 steps.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from models import DiT_B_2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", default="data/imagenet1k_train_latents_official_hflip")
    parser.add_argument("--out_dir", default="results/imagenet1k_sitB2_baseline_official80_cached_hflip")
    parser.add_argument("--max_steps", type=int, default=400320)
    parser.add_argument("--micro_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--ckpt_every", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--input_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--class_dropout_prob", type=float, default=0.1)
    parser.add_argument("--amp_dtype", choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def amp_context(device: torch.device, amp_dtype: str):
    if device.type != "cuda" or amp_dtype == "none":
        return torch.autocast(device_type="cuda", enabled=False)
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1.0 - decay)


def requires_grad(model: torch.nn.Module, flag: bool) -> None:
    for param in model.parameters():
        param.requires_grad = flag


def forward_velocity(model: torch.nn.Module, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = model(x, t, y, return_features=False)
    if isinstance(out, tuple):
        out = out[0]
    if out.shape[1] == x.shape[1] * 2:
        out = out[:, : x.shape[1]]
    if out.shape != x.shape:
        raise RuntimeError(f"Expected model output shape {tuple(x.shape)}, got {tuple(out.shape)}")
    return out


class ShuffledMemmapSampler:
    def __init__(self, n: int, device: torch.device, seed: int):
        self.n = int(n)
        self.device = device
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.perm = torch.randperm(self.n, generator=self.generator)
        self.pos = 0
        self.epoch = 0

    def next_indices(self, batch_size: int) -> np.ndarray:
        if self.pos + batch_size > self.n:
            tail = self.perm[self.pos:]
            self.perm = torch.randperm(self.n, generator=self.generator)
            self.pos = 0
            self.epoch += 1
            need = batch_size - len(tail)
            head = self.perm[:need]
            self.pos = need
            idx = torch.cat([tail, head], dim=0)
        else:
            idx = self.perm[self.pos: self.pos + batch_size]
            self.pos += batch_size
        return idx.numpy()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    ema: torch.nn.Module,
    opt: torch.optim.Optimizer,
    args: argparse.Namespace,
    step: int,
) -> None:
    ckpt_args = SimpleNamespace(
        model="SiT-B/2",
        image_size=256,
        num_classes=args.num_classes,
        global_batch_size=args.micro_batch_size * args.grad_accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        max_steps=args.max_steps,
        latent_dir=args.latent_dir,
        path_type="Linear",
        prediction="velocity",
        loss_weight=None,
        train_eps=None,
        sample_eps=None,
        disp=False,
    )
    checkpoint = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "args": ckpt_args,
        "step": step,
        "epoch": -1,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latent_dir = Path(args.latent_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    latents = np.load(latent_dir / "latents.npy", mmap_mode="r")
    labels = np.load(latent_dir / "labels.npy", mmap_mode="r")
    if latents.shape[0] != labels.shape[0]:
        raise RuntimeError(f"latents/labels length mismatch: {latents.shape[0]} vs {labels.shape[0]}")
    if latents.shape[1:] != (args.in_channels, args.input_size, args.input_size):
        raise RuntimeError(f"unexpected latent shape: {latents.shape}")

    cache_meta_path = latent_dir / "metadata.json"
    cache_meta = {}
    if cache_meta_path.exists():
        cache_meta = json.loads(cache_meta_path.read_text())
        if cache_meta.get("split", "train") != "train":
            raise RuntimeError(
                f"Refusing official baseline training from non-train cache split={cache_meta.get('split')}. "
                "Regenerate with --split train."
            )

    label_min = int(labels.min())
    label_max = int(labels.max())
    raw_labels = np.asarray(labels)
    one_based_valid = (raw_labels >= 1) & (raw_labels <= args.num_classes)
    zero_based_valid = (raw_labels >= 0) & (raw_labels < args.num_classes)
    if int(one_based_valid.sum()) > int(zero_based_valid.sum()):
        label_shift = 1
        valid_mask = one_based_valid
        label_format = "mostly_one_based_1_to_num_classes"
    else:
        label_shift = 0
        valid_mask = zero_based_valid
        label_format = "mostly_zero_based_0_to_num_classes_minus_1"
    valid_indices = np.nonzero(valid_mask)[0].astype(np.int64)
    invalid_count = int(len(labels) - len(valid_indices))
    if len(valid_indices) == 0:
        raise RuntimeError(
            f"No valid labels found in range [{label_min}, {label_max}] "
            f"for num_classes={args.num_classes}."
        )

    effective_batch = args.micro_batch_size * args.grad_accum_steps
    meta = {
        "args": vars(args),
        "latent_shape": tuple(int(x) for x in latents.shape),
        "label_shape": tuple(int(x) for x in labels.shape),
        "cache_metadata": cache_meta,
        "label_min": label_min,
        "label_max": label_max,
        "label_shift_applied_at_train_time": label_shift,
        "label_format": label_format,
        "valid_label_rows": int(len(valid_indices)),
        "invalid_label_rows_skipped": invalid_count,
        "effective_batch_size": effective_batch,
        "official_imagenet_train_images": 1281167,
        "official_steps_per_epoch_drop_last": 1281167 // 256,
        "official_80epoch_steps": (1281167 // 256) * 80,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2))

    model = DiT_B_2(
        input_size=args.input_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        class_dropout_prob=args.class_dropout_prob,
        learn_sigma=True,
    ).to(device)
    ema = DiT_B_2(
        input_size=args.input_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        class_dropout_prob=args.class_dropout_prob,
        learn_sigma=True,
    ).to(device)
    ema.load_state_dict(model.state_dict())
    requires_grad(ema, False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt.get("step", 0))

    sampler = ShuffledMemmapSampler(len(valid_indices), device=device, seed=args.seed)
    model.train()
    ema.eval()

    print(f"[data] latent_dir={latent_dir}")
    print(f"[data] latents={latents.shape} dtype={latents.dtype}")
    print(
        f"[data] labels={labels.shape} dtype={labels.dtype} "
        f"range=[{label_min}, {label_max}] format={label_format} shift={label_shift} "
        f"valid={len(valid_indices)} invalid_skipped={invalid_count}"
    )
    print(f"[train] out_dir={out_dir}")
    print(f"[train] max_steps={args.max_steps}, start_step={start_step}")
    print(f"[train] micro_batch={args.micro_batch_size}, accum={args.grad_accum_steps}, effective={effective_batch}")
    print(f"[train] lr={args.lr}, weight_decay={args.weight_decay}, ema={args.ema_decay}, amp={args.amp_dtype}")

    running_loss = 0.0
    running_micro = 0
    t0 = time.time()
    for step in range(start_step, args.max_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum_steps):
            sampled = sampler.next_indices(args.micro_batch_size)
            idx = valid_indices[sampled]
            x1 = torch.from_numpy(np.asarray(latents[idx], dtype=np.float32)).to(device)
            y_np = np.asarray(labels[idx], dtype=np.int64) - label_shift
            y_min = int(y_np.min())
            y_max = int(y_np.max())
            if y_min < 0 or y_max >= args.num_classes:
                raise RuntimeError(
                    f"Batch labels out of range after shift={label_shift}: "
                    f"[{y_min}, {y_max}], expected 0..{args.num_classes - 1}"
                )
            y = torch.from_numpy(y_np).to(device)
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=device)
            t_broadcast = t.view(-1, 1, 1, 1)
            xt = (1.0 - t_broadcast) * x0 + t_broadcast * x1
            target = x1 - x0
            with amp_context(device, args.amp_dtype):
                pred = forward_velocity(model, xt, t, y)
                loss = F.mse_loss(pred.float(), target.float())
                loss = loss / args.grad_accum_steps
            loss.backward()
            step_loss += float(loss.detach().cpu()) * args.grad_accum_steps
            running_loss += float(loss.detach().cpu()) * args.grad_accum_steps
            running_micro += 1
        opt.step()
        update_ema(ema, model, args.ema_decay)

        train_step = step + 1
        if train_step % args.log_every == 0:
            elapsed = time.time() - t0
            avg_loss = running_loss / max(1, running_micro)
            print(
                f"[train] step={train_step:07d}/{args.max_steps:07d} "
                f"loss={avg_loss:.6f} last={step_loss:.6f} "
                f"cache_epoch={sampler.epoch} steps_per_sec={args.log_every / max(elapsed, 1e-6):.3f}",
                flush=True,
            )
            running_loss = 0.0
            running_micro = 0
            t0 = time.time()

        if args.ckpt_every > 0 and train_step % args.ckpt_every == 0:
            path = ckpt_dir / f"{train_step:07d}.pt"
            save_checkpoint(path, model, ema, opt, args, train_step)
            print(f"[ckpt] saved {path}", flush=True)

    final_path = out_dir / "checkpoint_final.pt"
    save_checkpoint(final_path, model, ema, opt, args, args.max_steps)
    print(f"[done] saved {final_path}")


if __name__ == "__main__":
    main()
