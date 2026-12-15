"""Fine-tune official-style SiT on Places365 cached VAE latents.

This is the Places365 counterpart of the official-style cached-latent
ImageNet trainer. It keeps the frozen-VAE latent-space setup and fine-tunes a
SiT model from an ImageNet-1K checkpoint while replacing the class embedding
table with a 365-class Places365 table.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from losses import InfoNCEDiffusionLoss, MCR2DiffusionLoss
from models import DiT_B_2, DiT_XL_2


MODEL_REGISTRY = {
    "DiT-B/2": DiT_B_2,
    "DiT-XL/2": DiT_XL_2,
    "SiT-B/2": DiT_B_2,
    "SiT-XL/2": DiT_XL_2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", default="data/places365_train_latents_official_hflip")
    parser.add_argument("--out_dir", default="results/places365_sitB2_ft_from_disploss_10ep_cached_hflip")
    parser.add_argument("--init_ckpt", default="pretrained/disploss_checkpoints/sit_b2_disploss.pt")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max_steps", type=int, default=70440)
    parser.add_argument("--micro_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--ckpt_every", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=365)
    parser.add_argument("--model_name", choices=sorted(MODEL_REGISTRY), default="SiT-B/2")
    parser.add_argument("--input_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--class_dropout_prob", type=float, default=0.1)
    parser.add_argument("--amp_dtype", choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument("--loss_type", choices=["baseline", "disperse", "mcrr"], default="baseline")
    parser.add_argument("--reg_lambda", type=float, default=0.25)
    parser.add_argument("--feature_layer", type=int, default=2)
    parser.add_argument("--pool_mode", choices=["flatten", "avg"], default=None)
    parser.add_argument("--mcrr_eps", type=float, default=0.5)
    parser.add_argument("--mcrr_ema_beta", type=float, default=0.99)
    parser.add_argument("--mcrr_normalize", action="store_true", default=True)
    parser.add_argument("--no_mcrr_normalize", action="store_false", dest="mcrr_normalize")
    parser.add_argument("--mcrr_budget_mode", choices=["fixed", "loss_ratio"], default="fixed")
    parser.add_argument("--mcrr_budget_ratio", type=float, default=0.5)
    parser.add_argument("--mcrr_lambda_max", type=float, default=0.0)
    parser.add_argument("--mcrr_budget_eps", type=float, default=1e-8)
    parser.add_argument(
        "--copy_uncond_embedding",
        action="store_true",
        default=True,
        help="Copy the ImageNet checkpoint unconditional embedding row into the new Places row.",
    )
    parser.add_argument(
        "--no_copy_uncond_embedding",
        action="store_false",
        dest="copy_uncond_embedding",
    )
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


def strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state):
        return state
    return {k.removeprefix("module."): v for k, v in state.items()}


def select_state_dict(ckpt: object) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("ema_model", "ema", "model_ema", "state_dict_ema", "model", "state_dict"):
            value = ckpt.get(key)
            if isinstance(value, dict):
                print(f"[init] using checkpoint key={key}")
                return strip_module_prefix(value)
        if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
            print("[init] using raw tensor state dict")
            return strip_module_prefix(ckpt)
    raise ValueError("Could not find a model state dict in checkpoint.")


def load_init_checkpoint(model: torch.nn.Module, path: str, device: torch.device, num_classes: int, copy_uncond: bool):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    src_state = select_state_dict(ckpt)
    dst_state = model.state_dict()
    load_state = {}
    skipped = []
    for key, tensor in src_state.items():
        if key not in dst_state:
            skipped.append((key, tuple(tensor.shape), None))
            continue
        if dst_state[key].shape != tensor.shape:
            skipped.append((key, tuple(tensor.shape), tuple(dst_state[key].shape)))
            continue
        load_state[key] = tensor
    result = model.load_state_dict(load_state, strict=False)

    y_key = "y_embedder.embedding_table.weight"
    copied_uncond = False
    if copy_uncond and y_key in src_state and y_key in dst_state:
        src_y = src_state[y_key]
        dst_y = dst_state[y_key]
        if src_y.ndim == 2 and dst_y.ndim == 2 and src_y.shape[0] > num_classes and dst_y.shape[0] == num_classes + 1:
            with torch.no_grad():
                model.y_embedder.embedding_table.weight[num_classes].copy_(src_y[-1].to(device))
            copied_uncond = True

    print(f"[init] loaded matched tensors={len(load_state)} from {path}")
    print(f"[init] skipped tensors={len(skipped)}")
    for item in skipped[:20]:
        print(f"[init] skipped {item[0]} src={item[1]} dst={item[2]}")
    print(f"[init] missing after partial load={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}")
    print(f"[init] copied_uncond_embedding={copied_uncond}")
    return {
        "path": path,
        "loaded_tensors": len(load_state),
        "skipped_tensors": [
            {"key": key, "src_shape": src_shape, "dst_shape": dst_shape}
            for key, src_shape, dst_shape in skipped
        ],
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "copied_uncond_embedding": copied_uncond,
        "checkpoint_step": ckpt.get("step", None) if isinstance(ckpt, dict) else None,
        "checkpoint_epoch": ckpt.get("epoch", None) if isinstance(ckpt, dict) else None,
    }


def forward_velocity(model: torch.nn.Module, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = model(x, t, y, return_features=False)
    if isinstance(out, tuple):
        out = out[0]
    out = velocity_channels(out, x)
    if out.shape != x.shape:
        raise RuntimeError(f"Expected model output shape {tuple(x.shape)}, got {tuple(out.shape)}")
    return out


def velocity_channels(pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] == x.shape[1]:
        return pred
    if pred.shape[1] == x.shape[1] * 2:
        return pred[:, : x.shape[1]]
    raise RuntimeError(
        f"Model output channels ({pred.shape[1]}) do not match latent channels "
        f"({x.shape[1]}) or learn_sigma double channels."
    )


def build_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    model_fn = MODEL_REGISTRY[args.model_name]
    return model_fn(
        input_size=args.input_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        class_dropout_prob=args.class_dropout_prob,
        learn_sigma=True,
    ).to(device)


def build_regularizer(args: argparse.Namespace, device: torch.device, feature_dim: int):
    if args.loss_type == "baseline":
        return None, {}

    if args.loss_type == "disperse":
        pool_mode = args.pool_mode or "flatten"
        criterion = InfoNCEDiffusionLoss(
            lambda_=args.reg_lambda,
            feature_dim=feature_dim,
            pool_mode=pool_mode,
        ).to(device)
        info = {
            "loss_type": args.loss_type,
            "reg_lambda": args.reg_lambda,
            "feature_layer": args.feature_layer,
            "pool_mode": pool_mode,
        }
        return criterion, info

    pool_mode = args.pool_mode or "avg"
    if pool_mode == "flatten":
        raise ValueError(
            "MCRR with flatten would require an infeasibly large Gram matrix for latent SiT; use pool_mode=avg."
        )
    criterion = MCR2DiffusionLoss(
        lambda_=args.reg_lambda,
        eps=args.mcrr_eps,
        normalize=args.mcrr_normalize,
        pool_mode=pool_mode,
        feature_dim=feature_dim,
        ema_beta=args.mcrr_ema_beta,
        budget_mode=args.mcrr_budget_mode,
        budget_ratio=args.mcrr_budget_ratio,
        lambda_max=args.mcrr_lambda_max if args.mcrr_lambda_max > 0 else None,
        budget_eps=args.mcrr_budget_eps,
    ).to(device)
    info = {
        "loss_type": args.loss_type,
        "reg_lambda": args.reg_lambda,
        "feature_layer": args.feature_layer,
        "pool_mode": pool_mode,
        "mcrr_eps": args.mcrr_eps,
        "mcrr_normalize": args.mcrr_normalize,
        "mcrr_ema_beta": args.mcrr_ema_beta,
        "mcrr_budget_mode": args.mcrr_budget_mode,
        "mcrr_budget_ratio": args.mcrr_budget_ratio,
        "mcrr_lambda_max": args.mcrr_lambda_max,
        "mcrr_budget_eps": args.mcrr_budget_eps,
    }
    return criterion, info


class ShuffledMemmapSampler:
    def __init__(self, n: int, seed: int):
        self.n = int(n)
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

    def state_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "generator_state": self.generator.get_state(),
            "perm": self.perm,
            "pos": self.pos,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        saved_n = int(state["n"])
        if saved_n != self.n:
            raise ValueError(f"Sampler length changed across resume: saved={saved_n}, current={self.n}")
        self.generator.set_state(state["generator_state"])
        self.perm = state["perm"].to(device="cpu", dtype=torch.int64)
        self.pos = int(state["pos"])
        self.epoch = int(state["epoch"])


def capture_rng_state() -> dict[str, object]:
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    ema: torch.nn.Module,
    opt: torch.optim.Optimizer,
    args: argparse.Namespace,
    step: int,
    criterion: torch.nn.Module | None = None,
    sampler: ShuffledMemmapSampler | None = None,
) -> None:
    ckpt_args = SimpleNamespace(
        model=args.model_name,
        image_size=256,
        num_classes=args.num_classes,
        global_batch_size=args.micro_batch_size * args.grad_accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        max_steps=args.max_steps,
        seed=args.seed,
        latent_dir=args.latent_dir,
        init_ckpt=args.init_ckpt,
        path_type="Linear",
        prediction="velocity",
        loss_type=args.loss_type,
        loss_weight=args.reg_lambda,
        feature_layer=args.feature_layer,
        pool_mode=args.pool_mode,
        mcrr_budget_mode=args.mcrr_budget_mode,
        mcrr_budget_ratio=args.mcrr_budget_ratio,
        mcrr_lambda_max=args.mcrr_lambda_max,
        train_eps=None,
        sample_eps=None,
        disp=args.loss_type != "baseline",
        dataset="Places365",
    )
    checkpoint = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "args": ckpt_args,
        "step": step,
        "epoch": -1,
        "rng_state": capture_rng_state(),
    }
    if criterion is not None:
        checkpoint["criterion"] = criterion.state_dict()
    if sampler is not None:
        checkpoint["sampler_state"] = sampler.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
            raise RuntimeError(f"Refusing Places365 training from non-train cache split={cache_meta.get('split')}.")
        meta_classes = cache_meta.get("num_classes")
        if meta_classes is not None and int(meta_classes) != args.num_classes:
            raise RuntimeError(f"Cache num_classes={meta_classes}, expected {args.num_classes}")

    label_min = int(labels.min())
    label_max = int(labels.max())
    raw_labels = np.asarray(labels)
    valid_mask = (raw_labels >= 0) & (raw_labels < args.num_classes)
    valid_indices = np.nonzero(valid_mask)[0].astype(np.int64)
    invalid_count = int(len(labels) - len(valid_indices))
    if len(valid_indices) == 0:
        raise RuntimeError(f"No valid labels found in range [{label_min}, {label_max}] for num_classes={args.num_classes}.")
    if invalid_count:
        print(f"[warn] invalid labels skipped: {invalid_count}")

    model = build_model(args, device)
    ema = build_model(args, device)
    init_info = {}
    start_step = 0
    resume_payload: dict[str, object] | None = None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion, regularizer_info = build_regularizer(args, device, feature_dim=model.hidden_size)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        resume_payload = ckpt
        saved_args = ckpt.get("args")
        saved_seed = getattr(saved_args, "seed", None)
        if saved_seed is not None and int(saved_seed) != args.seed:
            raise ValueError(f"Resume seed mismatch: checkpoint={saved_seed}, requested={args.seed}")
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        if criterion is not None and ckpt.get("criterion") is not None:
            criterion.load_state_dict(ckpt["criterion"], strict=False)
        start_step = int(ckpt.get("step", 0))
        init_info = {"resume": args.resume, "start_step": start_step}
        print(f"[resume] {args.resume}, start_step={start_step}")
    elif args.init_ckpt:
        init_info = load_init_checkpoint(
            model=model,
            path=args.init_ckpt,
            device=device,
            num_classes=args.num_classes,
            copy_uncond=args.copy_uncond_embedding,
        )
        ema.load_state_dict(copy.deepcopy(model.state_dict()))
    else:
        ema.load_state_dict(model.state_dict())
        init_info = {"init": "random"}

    requires_grad(ema, False)

    effective_batch = args.micro_batch_size * args.grad_accum_steps
    cache_variants = int(cache_meta.get("variants", 1) or 1)
    places365_train_images = int(cache_meta.get("num_images", len(valid_indices) // max(1, cache_variants)))
    steps_per_epoch = places365_train_images // effective_batch
    meta = {
        "args": vars(args),
        "latent_shape": tuple(int(x) for x in latents.shape),
        "label_shape": tuple(int(x) for x in labels.shape),
        "cache_metadata": cache_meta,
        "label_min": label_min,
        "label_max": label_max,
        "valid_label_rows": int(len(valid_indices)),
        "invalid_label_rows_skipped": invalid_count,
        "effective_batch_size": effective_batch,
        "model_name": args.model_name,
        "model_hidden_size": int(model.hidden_size),
        "model_depth": int(model.depth),
        "places365_train_images": places365_train_images,
        "steps_per_epoch_drop_last": steps_per_epoch,
        "max_steps_as_epochs": args.max_steps / max(1, steps_per_epoch),
        "init_info": init_info,
        "regularizer": regularizer_info,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2))

    sampler = ShuffledMemmapSampler(len(valid_indices), seed=args.seed)
    if resume_payload is not None:
        sampler_state = resume_payload.get("sampler_state")
        rng_state = resume_payload.get("rng_state")
        if sampler_state is None or rng_state is None:
            print(
                "[warn] resume checkpoint predates RNG/sampler capture; continuation is not trajectory-exact",
                flush=True,
            )
        else:
            sampler.load_state_dict(sampler_state)
            restore_rng_state(rng_state)
            print("[resume] restored RNG and shuffled-sampler state", flush=True)
    model.train()
    ema.eval()

    print(f"[data] latent_dir={latent_dir}")
    print(f"[data] latents={latents.shape} dtype={latents.dtype}")
    print(
        f"[data] labels={labels.shape} dtype={labels.dtype} range=[{label_min}, {label_max}] "
        f"valid={len(valid_indices)} invalid_skipped={invalid_count}"
    )
    print(f"[train] out_dir={out_dir}")
    print(f"[train] seed={args.seed}")
    print(f"[train] max_steps={args.max_steps}, start_step={start_step}, approx_epochs={meta['max_steps_as_epochs']:.2f}")
    print(f"[train] micro_batch={args.micro_batch_size}, accum={args.grad_accum_steps}, effective={effective_batch}")
    print(f"[train] lr={args.lr}, weight_decay={args.weight_decay}, ema={args.ema_decay}, amp={args.amp_dtype}")
    print(f"[train] model={args.model_name}, hidden={model.hidden_size}, depth={model.depth}")
    print(f"[train] loss_type={args.loss_type}, regularizer={regularizer_info}")

    running_loss = 0.0
    running_micro = 0
    running_info: dict[str, float] = {}
    t0 = time.time()
    for step in range(start_step, args.max_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum_steps):
            sampled = sampler.next_indices(args.micro_batch_size)
            idx = valid_indices[sampled]
            x1 = torch.from_numpy(np.asarray(latents[idx], dtype=np.float32)).to(device)
            y_np = np.asarray(labels[idx], dtype=np.int64)
            y_min = int(y_np.min())
            y_max = int(y_np.max())
            if y_min < 0 or y_max >= args.num_classes:
                raise RuntimeError(f"Batch labels out of range: [{y_min}, {y_max}], expected 0..{args.num_classes - 1}")
            y = torch.from_numpy(y_np).to(device)
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=device)
            t_broadcast = t.view(-1, 1, 1, 1)
            xt = (1.0 - t_broadcast) * x0 + t_broadcast * x1
            target = x1 - x0
            with amp_context(device, args.amp_dtype):
                if criterion is None:
                    pred = forward_velocity(model, xt, t, y)
                    loss_raw = F.mse_loss(pred.float(), target.float())
                    info = {
                        "loss_total": float(loss_raw.detach().cpu()),
                        "loss_diff": float(loss_raw.detach().cpu()),
                    }
                else:
                    pred, features = model(
                        xt,
                        t,
                        y,
                        return_features=True,
                        feature_layer_idx=args.feature_layer,
                    )
                    pred = velocity_channels(pred, xt)
                    if features is None:
                        raise RuntimeError(f"No features returned for feature_layer={args.feature_layer}")
                    loss_raw, info = criterion(pred.float(), target.float(), features.float())
                loss = loss_raw / args.grad_accum_steps
            loss.backward()
            step_loss += float(loss.detach().cpu()) * args.grad_accum_steps
            running_loss += float(loss.detach().cpu()) * args.grad_accum_steps
            running_micro += 1
            for key, value in info.items():
                if isinstance(value, (float, int)):
                    running_info[key] = running_info.get(key, 0.0) + float(value)
        opt.step()
        update_ema(ema, model, args.ema_decay)

        train_step = step + 1
        if train_step % args.log_every == 0:
            elapsed = time.time() - t0
            avg_loss = running_loss / max(1, running_micro)
            avg_info = {key: value / max(1, running_micro) for key, value in running_info.items()}
            extra = ""
            if args.loss_type != "baseline":
                extra = (
                    f" diff={avg_info.get('loss_diff', 0.0):.6f}"
                    f" disp={avg_info.get('loss_disp', 0.0):.6f}"
                    f" rate={avg_info.get('coding_rate', 0.0):.6f}"
                    f" lam_eff={avg_info.get('lambda_eff', args.reg_lambda):.6f}"
                    f" reg_ratio={avg_info.get('reg_to_diff', 0.0):.3f}"
                )
            print(
                f"[train] step={train_step:07d}/{args.max_steps:07d} "
                f"loss={avg_loss:.6f} last={step_loss:.6f} "
                f"cache_epoch={sampler.epoch} steps_per_sec={args.log_every / max(elapsed, 1e-6):.3f}"
                f"{extra}",
                flush=True,
            )
            running_loss = 0.0
            running_micro = 0
            running_info = {}
            t0 = time.time()

        if args.ckpt_every > 0 and train_step % args.ckpt_every == 0:
            path = ckpt_dir / f"{train_step:07d}.pt"
            save_checkpoint(path, model, ema, opt, args, train_step, criterion=criterion, sampler=sampler)
            print(f"[ckpt] saved {path}", flush=True)

    final_path = out_dir / "checkpoint_final.pt"
    save_checkpoint(final_path, model, ema, opt, args, args.max_steps, criterion=criterion, sampler=sampler)
    print(f"[done] saved {final_path}")


if __name__ == "__main__":
    main()
