"""
快速采样脚本: 生成样本网格图 + 计算FID/IS
"""
import os
import sys
import torch
import numpy as np
from PIL import Image
from torchvision.utils import make_grid

from models import DiT_S_2
from utils import load_config, DiffusionSampler


def main():
    config = load_config("configs/cifar10.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 构建模型 ----
    model_cfg = config["model"]
    model = DiT_S_2(
        input_size=model_cfg["input_size"],
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
        learn_sigma=model_cfg.get("learn_sigma", False),
    ).to(device)

    # ---- 加载检查点 (EMA权重) ----
    ckpt_path = "outputs/cifar10_ema_gram/checkpoint_final.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    if "ema_model" in ckpt:
        model.load_state_dict(ckpt["ema_model"])
        print(f"[✓] 已加载 EMA 模型权重 (epoch {ckpt['epoch']})")
    else:
        model.load_state_dict(ckpt["model"])
        print(f"[✓] 已加载训练模型权重 (epoch {ckpt['epoch']})")
    
    model.eval()

    # ---- 构建采样器 ----
    diff_cfg = config.get("diffusion", {})
    sampler = DiffusionSampler(
        num_timesteps=diff_cfg.get("num_timesteps", 1000),
        beta_start=diff_cfg.get("beta_start", 0.0001),
        beta_end=diff_cfg.get("beta_end", 0.02),
        beta_schedule=diff_cfg.get("beta_schedule", "linear"),
        prediction_type=config["training"].get("prediction_type", "epsilon"),
    )

    # ---- 1. 生成网格图 (每类生成4张, 10类 = 40张) ----
    print("\n" + "="*60)
    print("  生成样本网格图 (每类4张, 共40张)")
    print("="*60)
    
    num_classes = model_cfg["num_classes"]
    samples_per_class = 4
    total = num_classes * samples_per_class
    
    # CIFAR-10 类别名
    cifar10_classes = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]
    
    # 为每个类别生成样本
    class_labels = torch.tensor(
        [c for c in range(num_classes) for _ in range(samples_per_class)],
        device=device
    )
    
    shape = (total, model_cfg["in_channels"], model_cfg["input_size"], model_cfg["input_size"])
    
    torch.manual_seed(42)
    samples = sampler.ddpm_sample(
        model, shape, num_classes, device,
        cfg_scale=1.0,  # 不使用CFG
        class_labels=class_labels,
    )
    
    # 保存网格图
    os.makedirs("eval_results", exist_ok=True)
    
    samples_vis = (samples.clamp(-1, 1) + 1) / 2  # [-1,1] -> [0,1]
    grid = make_grid(samples_vis, nrow=samples_per_class, padding=2, pad_value=1.0)
    grid_np = (grid.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(grid_np).save("eval_results/sample_grid_ema_gram.png")
    print(f"[✓] 样本网格图已保存: eval_results/sample_grid_ema_gram.png")
    
    # 也保存一张用CFG=2.0的网格图
    print("\n  生成 CFG=2.0 样本网格图...")
    torch.manual_seed(42)
    samples_cfg = sampler.ddpm_sample(
        model, shape, num_classes, device,
        cfg_scale=2.0,
        class_labels=class_labels,
    )
    samples_cfg_vis = (samples_cfg.clamp(-1, 1) + 1) / 2
    grid_cfg = make_grid(samples_cfg_vis, nrow=samples_per_class, padding=2, pad_value=1.0)
    grid_cfg_np = (grid_cfg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(grid_cfg_np).save("eval_results/sample_grid_ema_gram_cfg2.png")
    print(f"[✓] CFG=2.0 样本网格图已保存: eval_results/sample_grid_ema_gram_cfg2.png")

    # ---- 2. 生成样本用于 FID 计算 ----
    num_fid_samples = 10000  # 用10k样本计算FID（快速版）
    fid_dir = "eval_results/fid_samples_ema_gram"
    os.makedirs(fid_dir, exist_ok=True)
    
    existing = len([f for f in os.listdir(fid_dir) if f.endswith('.png')])
    if existing >= num_fid_samples:
        print(f"\n[FID] 已有 {existing} 张样本，跳过生成")
    else:
        print(f"\n{'='*60}")
        print(f"  生成 {num_fid_samples} 张样本用于 FID 计算")
        print(f"{'='*60}")
        
        batch_size = 128
        generated = existing
        
        while generated < num_fid_samples:
            current_batch = min(batch_size, num_fid_samples - generated)
            shape_fid = (current_batch, model_cfg["in_channels"], 
                        model_cfg["input_size"], model_cfg["input_size"])
            
            batch_samples = sampler.ddpm_sample(
                model, shape_fid, num_classes, device, cfg_scale=1.0
            )
            
            batch_samples = (batch_samples.clamp(-1, 1) + 1) / 2 * 255
            batch_samples = batch_samples.byte().cpu().permute(0, 2, 3, 1).numpy()
            
            for i, img_arr in enumerate(batch_samples):
                img = Image.fromarray(img_arr)
                img.save(os.path.join(fid_dir, f"{generated + i:06d}.png"))
            
            generated += current_batch
            print(f"[采样] {generated}/{num_fid_samples}")
    
    # ---- 3. 准备CIFAR-10真实图像用于FID对比 ----
    real_dir = "eval_results/cifar10_real"
    if not os.path.exists(real_dir) or len(os.listdir(real_dir)) < 10000:
        print(f"\n[FID] 准备 CIFAR-10 真实图像...")
        os.makedirs(real_dir, exist_ok=True)
        
        from torchvision import datasets, transforms
        transform = transforms.ToTensor()
        dataset = datasets.CIFAR10(root=config["data"]["data_dir"], train=True, 
                                    download=False, transform=transform)
        
        for i in range(min(num_fid_samples, len(dataset))):
            img_tensor, _ = dataset[i]
            img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            Image.fromarray(img_np).save(os.path.join(real_dir, f"{i:06d}.png"))
        
        print(f"[✓] 已保存 {min(num_fid_samples, len(dataset))} 张真实图像到 {real_dir}")
    else:
        print(f"\n[FID] 真实图像目录已存在 ({len(os.listdir(real_dir))} 张)")

    # ---- 4. 计算FID和IS ----
    print(f"\n{'='*60}")
    print(f"  计算 FID & IS 指标")
    print(f"{'='*60}")
    
    # FID
    try:
        import torch_fidelity
        print("\n[FID] 使用 torch-fidelity 计算...")
        metrics = torch_fidelity.calculate_metrics(
            input1=fid_dir,
            input2=real_dir,
            cuda=torch.cuda.is_available(),
            fid=True,
            isc=True,
            verbose=True,
        )
        fid_value = metrics.get("frechet_inception_distance", float("inf"))
        is_mean = metrics.get("inception_score_mean", 0)
        is_std = metrics.get("inception_score_std", 0)
        
        print(f"\n{'='*60}")
        print(f"  评估结果 (EMA Gram MCR²-Diffusion)")
        print(f"  Epoch: {ckpt['epoch']}")
        print(f"  FID: {fid_value:.2f}")
        print(f"  IS:  {is_mean:.2f} ± {is_std:.2f}")
        print(f"  样本数: {num_fid_samples}")
        print(f"{'='*60}")
        
    except ImportError:
        print("[错误] torch-fidelity 未安装")
        try:
            from cleanfid import fid
            fid_value = fid.compute_fid(real_dir, fid_dir)
            print(f"  FID (clean-fid): {fid_value:.2f}")
        except ImportError:
            print("[错误] clean-fid 也未安装，无法计算FID")


if __name__ == "__main__":
    main()
