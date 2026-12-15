"""Generate SiT/ADM-style samples and NPZ archives.

This script is the evaluation bridge for DispLoss reproduction experiments:

- load a local MCR2Diff checkpoint or a raw external state dict
- sample latent SiT outputs with Euler/Heun, optionally torchdiffeq dopri5
- decode through the SD VAE to 256x256 RGB PNGs
- write an ADM-compatible npz containing arr_0 with shape (N, H, W, 3)
- optionally compute torch-fidelity FID/IS against an image folder

The NPZ output mirrors the convention used by official DiT/SiT sampling scripts
and can be passed to the ADM TensorFlow evaluation suite.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from models import DiT, DiT_S_2, DiT_B_2, DiT_L_2, DiT_XL_2
from utils import load_config, set_seed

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

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_model(config: dict, device: torch.device) -> torch.nn.Module:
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
    return model.to(device)


def strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state):
        return state
    return {k.removeprefix("module."): v for k, v in state.items()}


def select_state_dict(ckpt) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("ema_model", "ema", "model_ema", "state_dict_ema", "model", "state_dict"):
            value = ckpt.get(key)
            if isinstance(value, dict):
                print(f"[ckpt] using key: {key}")
                return strip_module_prefix(value)
        if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
            print("[ckpt] using raw tensor state dict")
            return strip_module_prefix(ckpt)
    raise ValueError("Could not find a model state dict in checkpoint.")


def load_weights(model: torch.nn.Module, ckpt_path: str, device: torch.device, strict: bool) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = select_state_dict(ckpt)
    result = model.load_state_dict(state, strict=strict)
    if not strict:
        print(f"[ckpt] missing keys: {len(result.missing_keys)}")
        print(f"[ckpt] unexpected keys: {len(result.unexpected_keys)}")
        if result.missing_keys[:10]:
            print("[ckpt] first missing:", result.missing_keys[:10])
        if result.unexpected_keys[:10]:
            print("[ckpt] first unexpected:", result.unexpected_keys[:10])
    if isinstance(ckpt, dict):
        print(f"[ckpt] epoch={ckpt.get('epoch', 'n/a')}, step={ckpt.get('step', 'n/a')}")
    model.eval()
    return ckpt if isinstance(ckpt, dict) else {}


def save_image_tensor_uint8(x_uint8: torch.Tensor, path: str) -> None:
    arr = x_uint8.cpu().numpy().transpose(1, 2, 0)
    Image.fromarray(arr).save(path, "PNG")


def tensor_to_uint8_images(x: torch.Tensor) -> torch.Tensor:
    # Match the common DiT/SiT convention: [-1, 1] -> uint8 RGB.
    x = torch.clamp(127.5 * x + 128.0, 0, 255)
    return x.to(torch.uint8)


def make_labels(
    start: int,
    batch_size: int,
    num_classes: int,
    device: torch.device,
    mode: str,
    label_list: list[int] | None = None,
) -> torch.Tensor:
    if label_list:
        label_tensor = torch.tensor(label_list, device=device, dtype=torch.long)
        if mode == "cycle":
            idx = torch.arange(start, start + batch_size, device=device) % len(label_tensor)
            return label_tensor[idx]
        if mode == "random":
            idx = torch.randint(0, len(label_tensor), (batch_size,), device=device)
            return label_tensor[idx]
        raise ValueError(f"Unknown label mode: {mode}")
    if mode == "cycle":
        return torch.arange(start, start + batch_size, device=device) % num_classes
    if mode == "random":
        return torch.randint(0, num_classes, (batch_size,), device=device)
    raise ValueError(f"Unknown label mode: {mode}")


def load_label_list(path: str | None) -> list[int] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    for key in ("selected_original_labels", "selected_original_indices", "labels"):
        values = data.get(key)
        if values is not None:
            labels = [int(v) for v in values]
            if not labels:
                raise ValueError(f"No labels found under key {key} in {path}")
            print(f"[labels] loaded {len(labels)} labels from {path} key={key}")
            return labels
    raise KeyError(
        f"Could not find selected_original_labels, selected_original_indices, or labels in {path}"
    )


@torch.no_grad()
def model_velocity(
    model: torch.nn.Module,
    x: torch.Tensor,
    t_float: float | torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    cfg_scale: float,
    time_scale: float,
    time_max: float | None,
    cfg_channels: int | None,
) -> torch.Tensor:
    def velocity_channels(pred: torch.Tensor) -> torch.Tensor:
        if pred.shape[1] == x.shape[1]:
            return pred
        if pred.shape[1] == x.shape[1] * 2:
            return pred[:, : x.shape[1]]
        raise RuntimeError(
            f"Model output channels ({pred.shape[1]}) do not match latent "
            f"channels ({x.shape[1]}) or learn_sigma double channels."
        )

    if torch.is_tensor(t_float):
        t_model = t_float.to(device=x.device, dtype=torch.float32).expand(x.shape[0])
    else:
        t_model = torch.full((x.shape[0],), float(t_float), device=x.device, dtype=torch.float32)
    t_model = t_model * time_scale
    if time_max is not None:
        t_model = t_model.clamp(0, time_max)

    if cfg_scale == 1.0:
        pred, _ = model(x, t_model, labels, return_features=False)
        return velocity_channels(pred)

    y_uncond = torch.full_like(labels, num_classes)
    x_combined = torch.cat([x, x], dim=0)
    t_combined = torch.cat([t_model, t_model], dim=0)
    y_combined = torch.cat([labels, y_uncond], dim=0)
    pred, _ = model(x_combined, t_combined, y_combined, return_features=False)
    pred_cond, pred_uncond = pred.chunk(2, dim=0)
    pred_cond = velocity_channels(pred_cond)
    pred_uncond = velocity_channels(pred_uncond)
    if cfg_channels is not None and 0 < cfg_channels < pred_cond.shape[1]:
        guided = pred_cond.clone()
        guided[:, :cfg_channels] = (
            pred_uncond[:, :cfg_channels]
            + cfg_scale * (pred_cond[:, :cfg_channels] - pred_uncond[:, :cfg_channels])
        )
        return guided
    return pred_uncond + cfg_scale * (pred_cond - pred_uncond)


@torch.no_grad()
def sample_ode(
    model: torch.nn.Module,
    shape: tuple[int, int, int, int],
    labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    method: str,
    num_steps: int,
    cfg_scale: float,
    time_scale: float,
    time_max: float | None,
    forward_time: bool,
    cfg_channels: int | None,
) -> torch.Tensor:
    x = torch.randn(shape, device=device)

    def f(t_value, x_value):
        return model_velocity(
            model=model,
            x=x_value,
            t_float=t_value,
            labels=labels,
            num_classes=num_classes,
            cfg_scale=cfg_scale,
            time_scale=time_scale,
            time_max=time_max,
            cfg_channels=cfg_channels,
        )

    if method == "dopri5":
        try:
            from torchdiffeq import odeint
        except ImportError as exc:
            raise ImportError("torchdiffeq is required for --sampler dopri5") from exc
        t = torch.tensor([0.0, 1.0], device=device) if forward_time else torch.tensor([1.0, 0.0], device=device)
        return odeint(lambda tt, xx: f(tt, xx), x, t, method="dopri5")[-1]

    dt = 1.0 / num_steps
    if forward_time:
        for t_value in torch.linspace(0.0, 1.0 - dt, num_steps, device=device):
            t_float = float(t_value.item())
            v1 = f(t_float, x)
            if method == "euler":
                x = x + dt * v1
            elif method == "heun":
                x_pred = x + dt * v1
                t_next = min(t_float + dt, 1.0)
                if t_next < 1.0:
                    v2 = f(t_next, x_pred)
                    x = x + 0.5 * dt * (v1 + v2)
                else:
                    x = x + dt * v1
            else:
                raise ValueError(f"Unknown ODE sampler: {method}")
        return x

    for t_value in torch.linspace(1.0, dt, num_steps, device=device):
        t_float = float(t_value.item())
        v1 = f(t_float, x)
        if method == "euler":
            x = x - dt * v1
        elif method == "heun":
            x_pred = x - dt * v1
            t_next = max(t_float - dt, 0.0)
            if t_next > 0:
                v2 = f(t_next, x_pred)
                x = x - 0.5 * dt * (v1 + v2)
            else:
                x = x - dt * v1
        else:
            raise ValueError(f"Unknown ODE sampler: {method}")
    return x


def pack_pngs_to_npz(sample_dir: Path, npz_path: Path, num_samples: int, image_size: int) -> None:
    files = sorted(p for p in sample_dir.glob("*.png"))[:num_samples]
    if len(files) < num_samples:
        raise RuntimeError(f"Need {num_samples} pngs, found {len(files)} in {sample_dir}")

    tmp_npy = npz_path.with_suffix(".tmp.npy")
    if tmp_npy.exists():
        tmp_npy.unlink()
    arr = np.lib.format.open_memmap(
        tmp_npy,
        mode="w+",
        dtype=np.uint8,
        shape=(num_samples, image_size, image_size, 3),
    )
    for i, path in enumerate(tqdm(files, desc="pack npz")):
        arr[i] = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    del arr

    os.makedirs(npz_path.parent, exist_ok=True)
    arr_mmap = np.load(tmp_npy, mmap_mode="r")
    np.savez(npz_path, arr_0=arr_mmap)
    del arr_mmap
    tmp_npy.unlink(missing_ok=True)
    print(f"[npz] wrote {npz_path}")


def compute_torch_fidelity(fake_dir: Path, ref_dir: str, cuda: bool) -> dict:
    import torch_fidelity

    metrics = torch_fidelity.calculate_metrics(
        input1=str(fake_dir),
        input2=ref_dir,
        cuda=cuda,
        fid=True,
        isc=True,
        verbose=False,
    )
    return {
        "fid": float(metrics.get("frechet_inception_distance", float("inf"))),
        "is_mean": float(metrics.get("inception_score_mean", 0.0)),
        "is_std": float(metrics.get("inception_score_std", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out_root", default="results/eval_adm_npz")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--num_samples", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--vae_batch_size", type=int, default=8)
    parser.add_argument("--vae_dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler", choices=["heun", "euler", "dopri5"], default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--cfg_scale", type=float, default=None)
    parser.add_argument("--label_mode", choices=["random", "cycle"], default="random")
    parser.add_argument("--label_list_json", default=None,
                        help="Optional JSON containing selected_original_labels for subset sampling.")
    parser.add_argument("--time_scale", type=float, default=1000.0)
    parser.add_argument("--time_max", type=float, default=999.0)
    parser.add_argument("--official_time", action="store_true",
                        help="Use time_scale=1 and no clamp for official SiT checkpoints.")
    parser.add_argument("--forward_time", action="store_true",
                        help="Integrate ODE from t=0 noise to t=1 data, matching official SiT transport sampling.")
    parser.add_argument("--cfg_channels", type=int, default=None,
                        help="Apply classifier-free guidance only to the first N output channels.")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip_fid", action="store_true")
    parser.add_argument("--ref_dir", default=None)
    parser.add_argument("--adm_eval_hint", action="store_true")
    args = parser.parse_args()

    if args.official_time:
        args.time_scale = 1.0
        args.time_max = None

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config(args.config)
    model_cfg = config["model"]
    sampling_cfg = config.get("sampling", {})
    vae_cfg = config.get("vae", {})

    sampler = args.sampler or sampling_cfg.get("sampler", "heun")
    num_steps = args.num_steps or int(sampling_cfg.get("num_steps", 250))
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else float(sampling_cfg.get("cfg_scale", 1.5))
    label_list = load_label_list(args.label_list_json)

    out_root = Path(args.out_root)
    sample_dir = out_root / f"samples_{args.tag}"
    npz_path = out_root / f"samples_{args.tag}.npz"
    summary_path = out_root / f"summary_{args.tag}.json"
    results_path = out_root / "results.json"

    if args.force and sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    model = build_model(config, device)
    ckpt = load_weights(model, args.ckpt, device, strict=args.strict)

    from vae_utils import load_autoencoder_kl
    vae_path = vae_cfg.get("pretrained", "/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema")
    vae_scale = float(vae_cfg.get("scale_factor", 0.18215))
    vae, resolved_vae_path = load_autoencoder_kl(vae_path, device=device)
    if device.type == "cuda":
        if args.vae_dtype == "fp16":
            vae = vae.to(dtype=torch.float16)
        elif args.vae_dtype == "bf16":
            vae = vae.to(dtype=torch.bfloat16)
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
    vae.eval()
    print(f"[vae] {resolved_vae_path}, scale={vae_scale}, dtype={args.vae_dtype}")

    image_size = 256
    existing = len(list(sample_dir.glob("*.png")))
    print("[sample]")
    print(f"  tag={args.tag}")
    print(f"  ckpt={args.ckpt}")
    print(f"  sampler={sampler}, steps={num_steps}, cfg={cfg_scale}")
    print(f"  label_mode={args.label_mode}, time_scale={args.time_scale}, time_max={args.time_max}")
    print(f"  existing={existing}, target={args.num_samples}")

    t0 = time.time()
    generated = existing
    pbar = tqdm(total=args.num_samples, initial=generated, desc="sample")
    while generated < args.num_samples:
        current_batch = min(args.batch_size, args.num_samples - generated)
        shape = (
            current_batch,
            int(model_cfg["in_channels"]),
            int(model_cfg["input_size"]),
            int(model_cfg["input_size"]),
        )
        labels = make_labels(
            start=generated,
            batch_size=current_batch,
            num_classes=int(model_cfg["num_classes"]),
            device=device,
            mode=args.label_mode,
            label_list=label_list,
        )

        with amp_autocast(enabled=device.type == "cuda", dtype=torch.bfloat16):
            latents = sample_ode(
                model=model,
                shape=shape,
                labels=labels,
                num_classes=int(model_cfg["num_classes"]),
                device=device,
                method=sampler,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                time_scale=args.time_scale,
                time_max=args.time_max,
                forward_time=args.forward_time,
                cfg_channels=args.cfg_channels,
            )

        images_u8_chunks = []
        with torch.inference_mode():
            for start in range(0, len(latents), args.vae_batch_size):
                chunk = latents[start:start + args.vae_batch_size] / vae_scale
                if device.type == "cuda":
                    if args.vae_dtype == "fp16":
                        chunk = chunk.to(dtype=torch.float16)
                    elif args.vae_dtype == "bf16":
                        chunk = chunk.to(dtype=torch.bfloat16)
                    else:
                        chunk = chunk.float()
                else:
                    chunk = chunk.float()
                decoded = vae.decode(chunk).sample
                images_u8_chunks.append(tensor_to_uint8_images(decoded).cpu())
                del chunk, decoded
        images_u8 = torch.cat(images_u8_chunks, dim=0)

        for offset in range(current_batch):
            save_image_tensor_uint8(images_u8[offset], str(sample_dir / f"{generated + offset:06d}.png"))
        del latents, images_u8, images_u8_chunks
        if device.type == "cuda":
            torch.cuda.empty_cache()
        generated += current_batch
        pbar.update(current_batch)
    pbar.close()
    print(f"[sample] done in {(time.time() - t0) / 60:.1f} min")

    if not npz_path.exists() or args.force:
        pack_pngs_to_npz(sample_dir, npz_path, args.num_samples, image_size=image_size)
    else:
        print(f"[npz] exists, skip: {npz_path}")

    metrics = {}
    if args.ref_dir and not args.skip_fid:
        print("[fid] torch-fidelity image-folder metric")
        metrics = compute_torch_fidelity(sample_dir, args.ref_dir, cuda=(device.type == "cuda"))
        print(f"[fid] FID={metrics['fid']:.4f}, IS={metrics['is_mean']:.3f}+/-{metrics['is_std']:.3f}")

    summary = {
        **metrics,
        "tag": args.tag,
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "sampler": sampler,
        "num_steps": num_steps,
        "cfg_scale": cfg_scale,
        "label_mode": args.label_mode,
        "label_list_json": args.label_list_json,
        "label_list": label_list,
        "time_scale": args.time_scale,
        "time_max": args.time_max,
        "ckpt": args.ckpt,
        "epoch": ckpt.get("epoch", -1) if isinstance(ckpt, dict) else -1,
        "step": ckpt.get("step", -1) if isinstance(ckpt, dict) else -1,
        "sample_dir": str(sample_dir),
        "npz": str(npz_path),
        "summary": str(summary_path),
        "ref_dir": args.ref_dir,
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    all_results = {}
    if results_path.exists():
        all_results = json.loads(results_path.read_text())
    all_results[args.tag] = summary
    results_path.write_text(json.dumps(all_results, indent=2))
    print(f"[done] wrote {summary_path}")
    print(f"[done] wrote {results_path}")

    if args.adm_eval_hint:
        print("\nADM suite handoff:")
        print(f"  generated npz: {npz_path}")
        print("  Use this npz as the generated sample input for ADM TensorFlow evaluation.")


if __name__ == "__main__":
    main()
