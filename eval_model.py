"""
通用采样 + FID 评估脚本
支持 MCR² 和 InfoNCE 两种模型的评估
使用 DDIM 采样 (50步, 比 DDPM 1000步快20倍)

用法:
  python eval_model.py --ckpt outputs/cifar10_mcr2_500/checkpoint_epoch0299.pt --tag mcr2_ep299
  python eval_model.py --ckpt outputs/cifar10_infonce/checkpoint_final.pt --tag infonce_ep299
"""
import os
import argparse
import torch
import numpy as np
from PIL import Image
from torchvision.utils import make_grid
from torchvision import datasets, transforms
from tqdm import tqdm
from scipy import linalg

from models import DiT_S_2
from utils import load_config, DiffusionSampler


def load_model(ckpt_path, config, device):
    """加载 EMA 模型"""
    model_cfg = config["model"]
    model = DiT_S_2(
        input_size=model_cfg["input_size"],
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
        learn_sigma=model_cfg.get("learn_sigma", False),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "ema_model" in ckpt:
        model.load_state_dict(ckpt["ema_model"])
        print(f"[✓] EMA 模型加载成功 (epoch {ckpt['epoch']})")
    else:
        model.load_state_dict(ckpt["model"])
        print(f"[✓] 模型加载成功 (epoch {ckpt['epoch']})")
    model.eval()
    return model, ckpt["epoch"]


def generate_grid(model, sampler, config, device, tag, cfg_scales=[1.0, 2.0]):
    """生成样本网格图"""
    model_cfg = config["model"]
    num_classes = model_cfg["num_classes"]
    samples_per_class = 4
    total = num_classes * samples_per_class

    class_labels = torch.tensor(
        [c for c in range(num_classes) for _ in range(samples_per_class)],
        device=device,
    )
    shape = (total, model_cfg["in_channels"], model_cfg["input_size"], model_cfg["input_size"])

    os.makedirs("eval_results", exist_ok=True)

    for cfg in cfg_scales:
        print(f"\n  生成样本网格 CFG={cfg}...")
        torch.manual_seed(42)
        samples = sampler.ddim_sample(
            model, shape, num_classes, device,
            num_steps=50, cfg_scale=cfg, class_labels=class_labels,
        )
        samples_vis = (samples.clamp(-1, 1) + 1) / 2
        grid = make_grid(samples_vis, nrow=samples_per_class, padding=2, pad_value=1.0)
        grid_np = (grid.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        suffix = f"_cfg{cfg}" if cfg != 1.0 else ""
        path = f"eval_results/grid_{tag}{suffix}.png"
        Image.fromarray(grid_np).save(path)
        print(f"  [✓] 已保存: {path}")


def generate_fid_samples(model, sampler, config, device, tag, num_samples=10000, batch_size=128, cfg_scale=1.0, force=False):
    """生成用于 FID 计算的样本"""
    model_cfg = config["model"]
    num_classes = model_cfg["num_classes"]
    fid_dir = f"eval_results/fid_samples_{tag}"
    os.makedirs(fid_dir, exist_ok=True)

    if force:
        old = [f for f in os.listdir(fid_dir) if f.endswith(".png")]
        for f in old:
            os.remove(os.path.join(fid_dir, f))
        if old:
            print(f"  --force: 已清空 {len(old)} 张旧样本")

    existing = len([f for f in os.listdir(fid_dir) if f.endswith(".png")])
    if existing >= num_samples:
        print(f"  已有 {existing} 张样本，跳过生成")
        return fid_dir

    print(f"  生成 {num_samples} 张样本 (DDIM 50步)...")
    generated = existing
    while generated < num_samples:
        current_batch = min(batch_size, num_samples - generated)
        shape = (current_batch, model_cfg["in_channels"],
                 model_cfg["input_size"], model_cfg["input_size"])

        with torch.no_grad():
            batch_samples = sampler.ddim_sample(
                model, shape, num_classes, device,
                num_steps=50, cfg_scale=cfg_scale,
            )

        batch_samples = (batch_samples.clamp(-1, 1) + 1) / 2 * 255
        batch_samples = batch_samples.byte().cpu().permute(0, 2, 3, 1).numpy()
        for i, img_arr in enumerate(batch_samples):
            Image.fromarray(img_arr).save(os.path.join(fid_dir, f"{generated+i:06d}.png"))
        generated += current_batch
        print(f"  [{generated}/{num_samples}]")

    return fid_dir


def compute_fid(real_dir_or_dataset, fake_dir, device, batch_size=64, max_samples=10000):
    """计算 FID"""
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(device).eval()

    resize = transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()])

    def extract_folder(folder, n):
        files = sorted([f for f in os.listdir(folder) if f.endswith(".png")])[:n]
        feats = []
        for i in tqdm(range(0, len(files), batch_size), desc=f"  提取特征 ({folder.split('/')[-1]})"):
            imgs = []
            for f in files[i:i+batch_size]:
                img = Image.open(os.path.join(folder, f)).convert("RGB")
                img_t = resize(img)
                imgs.append((img_t * 255).to(torch.uint8))
            batch = torch.stack(imgs).to(device)
            out = inception(batch)
            if isinstance(out, dict):
                out = out["2048"]
            elif isinstance(out, (tuple, list)):
                out = out[0]
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0)

    def extract_dataset(dataset, n):
        feats = []
        for i in tqdm(range(0, n, batch_size), desc="  提取特征 (CIFAR-10 real)"):
            imgs = []
            for j in range(i, min(i+batch_size, n)):
                img, _ = dataset[j]
                if not isinstance(img, torch.Tensor):
                    img = transforms.ToTensor()(img)
                img = transforms.functional.resize(img, (299, 299))
                imgs.append((img * 255).to(torch.uint8))
            batch = torch.stack(imgs).to(device)
            out = inception(batch)
            if isinstance(out, dict):
                out = out["2048"]
            elif isinstance(out, (tuple, list)):
                out = out[0]
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0)

    # 生成样本特征
    fake_feats = extract_folder(fake_dir, max_samples)

    # 真实样本特征
    if isinstance(real_dir_or_dataset, str):
        real_feats = extract_folder(real_dir_or_dataset, max_samples)
    else:
        real_feats = extract_dataset(real_dir_or_dataset, max_samples)

    # FID
    mu_f, sigma_f = fake_feats.mean(0), np.cov(fake_feats, rowvar=False)
    mu_r, sigma_r = real_feats.mean(0), np.cov(real_feats, rowvar=False)
    diff = mu_f - mu_r
    covmean, _ = linalg.sqrtm(sigma_f @ sigma_r, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma_f + sigma_r - 2 * covmean))
    return fid


def main():
    parser = argparse.ArgumentParser(description="模型评估: 采样 + FID")
    parser.add_argument("--ckpt", type=str, required=True, help="检查点路径")
    parser.add_argument("--tag", type=str, required=True, help="实验标签 (用于文件命名)")
    parser.add_argument("--config", type=str, default="configs/cifar10.yaml", help="配置文件")
    parser.add_argument("--num_fid", type=int, default=10000, help="FID 采样数")
    parser.add_argument("--skip_grid", action="store_true", help="跳过网格图生成")
    parser.add_argument("--skip_fid", action="store_true", help="跳过 FID 计算")
    parser.add_argument("--cfg_scale", type=float, default=None, help="覆盖 FID 采样的 CFG scale")
    parser.add_argument("--force", action="store_true", help="强制重新生成 FID 样本（清空缓存目录）")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    model, epoch = load_model(args.ckpt, config, device)

    # 构建采样器
    diff_cfg = config.get("diffusion", {})
    sampler = DiffusionSampler(
        num_timesteps=diff_cfg.get("num_timesteps", 1000),
        beta_start=diff_cfg.get("beta_start", 0.0001),
        beta_end=diff_cfg.get("beta_end", 0.02),
        beta_schedule=diff_cfg.get("beta_schedule", "linear"),
        prediction_type=config["training"].get("prediction_type", "epsilon"),
    )

    # 1. 生成网格图
    if not args.skip_grid:
        print(f"\n{'='*60}")
        print(f"  [1/3] 生成样本网格图 ({args.tag}, epoch {epoch})")
        print(f"{'='*60}")
        generate_grid(model, sampler, config, device, args.tag, cfg_scales=[1.0, 2.0])

    # 2. 生成 FID 样本
    if not args.skip_fid:
        print(f"\n{'='*60}")
        print(f"  [2/3] 生成 {args.num_fid} 张 FID 样本")
        print(f"{'='*60}")
        cfg = args.cfg_scale if args.cfg_scale is not None else config.get("sampling", {}).get("cfg_scale", 1.0)
        fid_dir = generate_fid_samples(model, sampler, config, device, args.tag, args.num_fid, cfg_scale=cfg, force=args.force)

        # 3. 计算 FID
        print(f"\n{'='*60}")
        print(f"  [3/3] 计算 FID")
        print(f"{'='*60}")

        cifar_dataset = datasets.CIFAR10(
            root=config["data"]["data_dir"],
            train=True, download=False,
            transform=transforms.ToTensor(),
        )
        fid_value = compute_fid(cifar_dataset, fid_dir, device, max_samples=args.num_fid)

        print(f"\n{'='*60}")
        print(f"  评估结果: {args.tag}")
        print(f"  Epoch: {epoch}")
        print(f"  FID: {fid_value:.2f} ({args.num_fid} samples)")
        print(f"{'='*60}")

        # 保存结果
        with open(f"eval_results/result_{args.tag}.txt", "w") as f:
            f.write(f"tag: {args.tag}\n")
            f.write(f"epoch: {epoch}\n")
            f.write(f"checkpoint: {args.ckpt}\n")
            f.write(f"fid: {fid_value:.2f}\n")
            f.write(f"num_samples: {args.num_fid}\n")


if __name__ == "__main__":
    main()
