"""快速补齐样本并计算FID"""
import os
import torch
import numpy as np
from PIL import Image
from models import DiT_S_2
from utils import load_config, DiffusionSampler

config = load_config("configs/cifar10.yaml")
device = torch.device("cuda")
model_cfg = config["model"]

model = DiT_S_2(
    input_size=model_cfg["input_size"],
    in_channels=model_cfg["in_channels"],
    num_classes=model_cfg["num_classes"],
    class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
    learn_sigma=model_cfg.get("learn_sigma", False),
).to(device)

ckpt = torch.load("outputs/cifar10_ema_gram/checkpoint_final.pt", 
                   map_location=device, weights_only=False)
model.load_state_dict(ckpt["ema_model"])
model.eval()
print(f"[✓] EMA model loaded (epoch {ckpt['epoch']})")

diff_cfg = config.get("diffusion", {})
sampler = DiffusionSampler(
    num_timesteps=diff_cfg.get("num_timesteps", 1000),
    beta_start=diff_cfg.get("beta_start", 0.0001),
    beta_end=diff_cfg.get("beta_end", 0.02),
    beta_schedule=diff_cfg.get("beta_schedule", "linear"),
    prediction_type=config["training"].get("prediction_type", "epsilon"),
)

fid_dir = "eval_results/fid_samples_ema_gram"
existing = len([f for f in os.listdir(fid_dir) if f.endswith('.png')])
target = 2048
print(f"已有 {existing}, 目标 {target}")

num_classes = model_cfg["num_classes"]
generated = existing
while generated < target:
    bs = min(128, target - generated)
    shape = (bs, model_cfg["in_channels"], model_cfg["input_size"], model_cfg["input_size"])
    samples = sampler.ddpm_sample(model, shape, num_classes, device, cfg_scale=1.0)
    samples = (samples.clamp(-1, 1) + 1) / 2 * 255
    samples = samples.byte().cpu().permute(0, 2, 3, 1).numpy()
    for i, img in enumerate(samples):
        Image.fromarray(img).save(os.path.join(fid_dir, f"{generated+i:06d}.png"))
    generated += bs
    print(f"[采样] {generated}/{target}")

print(f"\n[FID] 开始计算 ({generated} samples vs cifar10-train)...")
import torch_fidelity
metrics = torch_fidelity.calculate_metrics(
    input1=fid_dir,
    input2="cifar10-train",
    cuda=True,
    fid=True,
    isc=True,
    verbose=True,
)

fid_val = metrics.get("frechet_inception_distance", float("inf"))
is_mean = metrics.get("inception_score_mean", 0)
is_std = metrics.get("inception_score_std", 0)

print(f"\n{'='*60}")
print(f"  EMA Gram MCR2-Diffusion (DiT-S/2, CIFAR-10)")
print(f"  Epoch: {ckpt['epoch']}, Samples: {generated}")
print(f"  FID:  {fid_val:.2f}")
print(f"  IS:   {is_mean:.2f} +- {is_std:.2f}")
print(f"{'='*60}")
