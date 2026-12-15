"""
ImageNet VAE 潜变量预计算脚本
==============================
使用 Stable Diffusion 的 VAE 编码器将 ImageNet 训练集图像
编码为 32×32×4 的潜变量，供 DiT/SiT 训练使用。

输出:
  data/imagenet_latents/latents.npy  - 所有潜变量 (N, 4, 32, 32), float16
  data/imagenet_latents/labels.npy   - 所有标签 (N,), int32

使用方式:
  python scripts/encode_imagenet.py \
    --imagenet_dir /path/to/mcr2diff_project/data/imagenet50_real \
    --output_dir data/imagenet_latents \
    --vae_model /path/to/mcr2diff_project/pretrained/sd-vae-ft-ema \
    --batch_size 64
"""

import os
import sys
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import sitecustomize  # noqa: F401
except Exception:
    pass

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from vae_utils import DEFAULT_VAE_PATH, load_autoencoder_kl


def main():
    parser = argparse.ArgumentParser(description="ImageNet VAE 潜变量预计算")
    parser.add_argument("--imagenet_dir", type=str, required=True,
                        help="ImageNet 训练集目录 (ImageFolder 格式)")
    parser.add_argument("--output_dir", type=str, default="data/imagenet_latents",
                        help="潜变量输出目录")
    parser.add_argument("--vae_model", type=str,
                        default=DEFAULT_VAE_PATH,
                        help="离线 VAE 模型目录")
    parser.add_argument("--image_size", type=int, default=256,
                        help="目标图像尺寸 (center crop)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="编码批量大小")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="数据加载工作进程数")
    parser.add_argument("--use_fp16", action="store_true", default=True,
                        help="使用 FP16 存储潜变量 (节省空间)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 1. 加载 VAE ----
    print(f"[VAE] 加载模型: {args.vae_model}")
    vae, resolved_vae_path = load_autoencoder_kl(args.vae_model, device=device)
    vae.eval()
    vae_scale_factor = 0.18215
    print(f"[VAE] resolved path: {resolved_vae_path}")
    print(f"[VAE] 已加载, scale_factor={vae_scale_factor}")

    # ---- 2. 构建数据集 ----
    transform = transforms.Compose([
        transforms.Resize(args.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [-1, 1]
    ])

    dataset = datasets.ImageFolder(args.imagenet_dir, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    total_samples = len(dataset)
    print(f"[数据] ImageNet 训练集: {total_samples} 张图像, {len(dataset.classes)} 个类别")

    # ---- 3. 编码所有图像 ----
    all_latents = []
    all_labels = []
    dtype = np.float16 if args.use_fp16 else np.float32

    print(f"\n[编码] 开始编码 {total_samples} 张图像...")
    print(f"  批量大小: {args.batch_size}")
    print(f"  存储精度: {'float16' if args.use_fp16 else 'float32'}")
    print(f"  预计输出大小: ~{total_samples * 4 * 32 * 32 * (2 if args.use_fp16 else 4) / 1e9:.1f} GB")

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc="编码进度")):
            images = images.to(device)

            # VAE 编码: 图像 → 潜变量
            posterior = vae.encode(images).latent_dist
            latents = posterior.sample() * vae_scale_factor  # (B, 4, 32, 32)

            all_latents.append(latents.cpu().numpy().astype(dtype))
            all_labels.append(labels.numpy().astype(np.int32))

            # 每 500 批次报告进度
            if (batch_idx + 1) % 500 == 0:
                encoded = min((batch_idx + 1) * args.batch_size, total_samples)
                print(f"  已编码: {encoded}/{total_samples} ({100*encoded/total_samples:.1f}%)")

    # ---- 4. 合并并保存 ----
    print("\n[保存] 合并潜变量...")
    all_latents = np.concatenate(all_latents, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    print(f"  潜变量形状: {all_latents.shape}")
    print(f"  标签形状: {all_labels.shape}")
    print(f"  潜变量范围: [{all_latents.min():.4f}, {all_latents.max():.4f}]")
    print(f"  潜变量均值: {all_latents.mean():.4f}, 标准差: {all_latents.std():.4f}")

    latent_path = os.path.join(args.output_dir, "latents.npy")
    label_path = os.path.join(args.output_dir, "labels.npy")

    print(f"\n[保存] 写入 {latent_path}")
    np.save(latent_path, all_latents)

    print(f"[保存] 写入 {label_path}")
    np.save(label_path, all_labels)

    # 验证
    file_size = os.path.getsize(latent_path) / 1e9
    print(f"\n[完成] 潜变量文件大小: {file_size:.2f} GB")
    print(f"[完成] 共 {len(all_labels)} 个样本, {len(set(all_labels))} 个类别")

    # 快速验证: 解码第一个潜变量
    print("\n[验证] 解码第一个潜变量进行验证...")
    test_latent = torch.from_numpy(all_latents[:1].astype(np.float32)).to(device)
    test_decoded = vae.decode(test_latent / vae_scale_factor).sample
    test_decoded = (test_decoded.clamp(-1, 1) + 1) / 2 * 255
    test_img = test_decoded[0].byte().cpu().permute(1, 2, 0).numpy()
    from PIL import Image
    Image.fromarray(test_img).save(os.path.join(args.output_dir, "verify_decode.png"))
    print(f"  验证图像已保存: {args.output_dir}/verify_decode.png")

    print("\n✓ VAE 编码完成!")


if __name__ == "__main__":
    main()
