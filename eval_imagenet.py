"""
ImageNet 论文级评估脚本
========================
从检查点加载模型，生成 50K 样本，通过 VAE 解码为 256×256 像素图，
计算所有论文所需指标：FID-50K / sFID / IS / Precision / Recall

支持 DiT (DDPM/DDIM) 和 SiT (ODE Euler/Heun) 两种采样范式。

使用方式:
  python eval_imagenet.py \
    --config configs/imagenet_dit_baseline.yaml \
    --checkpoint outputs/dit_baseline/checkpoint_epoch0099.pt \
    --output_dir eval_results/dit_baseline_ep99 \
    --num_samples 50000 \
    --batch_size 64

  # 快速测试 (少量样本)
  python eval_imagenet.py \
    --config configs/imagenet_dit_baseline.yaml \
    --checkpoint outputs/dit_baseline/checkpoint_epoch0099.pt \
    --num_samples 5000 --skip_sfid
"""

import os
import sys
import argparse
import time
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import DiT, DiT_S_2, DiT_B_2, DiT_L_2, DiT_XL_2
from utils import load_config, set_seed, DiffusionSampler


# ============================================================================
# 模型加载
# ============================================================================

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


def build_model(config):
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
    return model


def load_model(config, checkpoint_path, device):
    model = build_model(config)
    model = model.to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if ckpt.get("ema_model") is not None:
        model.load_state_dict(ckpt["ema_model"])
        print(f"[模型] EMA 权重加载成功 (epoch {ckpt.get('epoch', '?')})")
    else:
        model.load_state_dict(ckpt["model"])
        print(f"[模型] 训练权重加载成功 (epoch {ckpt.get('epoch', '?')})")

    model.eval()
    return model, ckpt.get("epoch", -1)


# ============================================================================
# 样本生成
# ============================================================================

def generate_samples(model, sampler, config, device, output_dir,
                     num_samples=50000, batch_size=64, vae_decoder=None,
                     vae_scale_factor=0.18215):
    """生成样本并保存为 PNG (先 VAE 解码为 256×256)"""
    os.makedirs(output_dir, exist_ok=True)

    # 检查已有样本
    existing = len([f for f in os.listdir(output_dir) if f.endswith(".png")])
    if existing >= num_samples:
        print(f"  已有 {existing} 张样本，跳过生成")
        return

    model_cfg = config["model"]
    num_classes = model_cfg["num_classes"]
    sampling_cfg = config.get("sampling", {})
    sampler_type = sampling_cfg.get("sampler", "ddim")
    num_steps = sampling_cfg.get("num_steps", 50)
    cfg_scale = sampling_cfg.get("cfg_scale", 1.5)

    print(f"  采样器: {sampler_type}, 步数: {num_steps}, CFG: {cfg_scale}")
    print(f"  生成: {num_samples} 张 (从 {existing} 开始)")

    generated = existing
    while generated < num_samples:
        current_batch = min(batch_size, num_samples - generated)
        shape = (current_batch, model_cfg["in_channels"],
                 model_cfg["input_size"], model_cfg["input_size"])

        with torch.no_grad():
            if sampler_type == "ddpm":
                samples = sampler.ddpm_sample(
                    model, shape, num_classes, device, cfg_scale=cfg_scale)
            elif sampler_type == "ddim":
                samples = sampler.ddim_sample(
                    model, shape, num_classes, device,
                    num_steps=num_steps, cfg_scale=cfg_scale)
            else:
                samples = sampler.ode_sample(
                    model, shape, num_classes, device,
                    num_steps=num_steps, cfg_scale=cfg_scale,
                    method=sampler_type)

            # VAE 解码: 潜变量 → 256×256 像素
            if vae_decoder is not None:
                samples = samples / vae_scale_factor
                # 分批解码以节省显存
                decoded = []
                vae_batch = 8
                for i in range(0, len(samples), vae_batch):
                    dec = vae_decoder(samples[i:i+vae_batch]).sample
                    decoded.append(dec)
                samples = torch.cat(decoded, dim=0)

        # 保存为 PNG
        samples = (samples.clamp(-1, 1) + 1) / 2 * 255
        samples = samples.byte().cpu().permute(0, 2, 3, 1).numpy()
        for i, img_arr in enumerate(samples):
            img = Image.fromarray(img_arr)
            img.save(os.path.join(output_dir, f"{generated + i:06d}.png"))

        generated += current_batch
        if generated % (batch_size * 5) == 0 or generated >= num_samples:
            print(f"  [{generated}/{num_samples}]")


# ============================================================================
# 指标计算
# ============================================================================

def compute_inception_features(image_dir, batch_size=64, max_samples=None,
                               feature_layer="2048", device="cuda"):
    """
    提取 Inception-v3 特征

    feature_layer:
      "2048"  → pool3 输出 (2048维, 用于 FID)
      "768"   → 空间特征 (768×8×8, 用于 sFID)
    """
    from torchvision import transforms
    import torch_fidelity

    # 支持嵌套目录和多种图像格式 (PNG, JPEG, etc.)
    IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
    all_files = []
    for root, _, fnames in os.walk(image_dir, followlinks=True):
        for fname in fnames:
            if os.path.splitext(fname)[1].lower() in IMG_EXTS:
                all_files.append(os.path.join(root, fname))
    all_files.sort()
    if max_samples:
        all_files = all_files[:max_samples]
    use_full_path = True  # flag: all_files contains absolute paths

    # 使用 torch-fidelity 的 Inception 模型
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    features_list = [feature_layer]
    if feature_layer == "spatial":
        features_list = ["768"]  # mixed_6/pool3 spatial features

    inception = FeatureExtractorInceptionV3(
        "inception-v3-compat", features_list
    ).to(device).eval()

    resize = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
    ])

    all_feats = []
    for i in tqdm(range(0, len(all_files), batch_size),
                  desc=f"  提取 Inception 特征 ({feature_layer})"):
        imgs = []
        for f in all_files[i:i+batch_size]:
            img = Image.open(f).convert("RGB")
            img_t = resize(img)
            imgs.append((img_t * 255).to(torch.uint8))

        batch = torch.stack(imgs).to(device)
        with torch.no_grad():
            out = inception(batch)

        # 处理输出格式
        if isinstance(out, dict):
            feat = out[features_list[0]]
        elif isinstance(out, (tuple, list)):
            feat = out[0]
        else:
            feat = out

        all_feats.append(feat.cpu().numpy())

    return np.concatenate(all_feats, axis=0)


def compute_fid_from_features(feats_fake, feats_real):
    """从特征计算 FID"""
    from scipy import linalg

    mu_fake = np.mean(feats_fake, axis=0)
    sigma_fake = np.cov(feats_fake, rowvar=False)
    mu_real = np.mean(feats_real, axis=0)
    sigma_real = np.cov(feats_real, rowvar=False)

    diff = mu_fake - mu_real
    covmean, _ = linalg.sqrtm(sigma_fake @ sigma_real, disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff @ diff + np.trace(sigma_fake) + np.trace(sigma_real) - 2 * np.trace(covmean)
    return float(fid)


def compute_sfid(fake_dir, real_dir, batch_size=64, max_samples=None, device="cuda"):
    """
    计算 sFID (Spatial FID)
    使用 Inception 中间层的空间特征 (768维) 代替 pool3 (2048维)
    """
    from torchvision import transforms
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    from scipy import linalg

    # 用自定义方式提取 mixed_6 层空间特征
    inception = FeatureExtractorInceptionV3(
        "inception-v3-compat", ["768"]
    ).to(device).eval()

    resize = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
    ])

    def extract_spatial_feats(img_dir, n=None):
        IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
        files = []
        for root, _, fnames in os.walk(img_dir, followlinks=True):
            for fname in fnames:
                if os.path.splitext(fname)[1].lower() in IMG_EXTS:
                    files.append(os.path.join(root, fname))
        files.sort()
        if n:
            files = files[:n]
        feats = []
        for i in tqdm(range(0, len(files), batch_size), desc=f"  sFID 特征提取 ({os.path.basename(img_dir)})"):
            imgs = []
            for f in files[i:i+batch_size]:
                img = Image.open(f).convert("RGB")
                imgs.append((resize(img) * 255).to(torch.uint8))
            batch = torch.stack(imgs).to(device)
            with torch.no_grad():
                out = inception(batch)
            feat = out[0] if isinstance(out, (tuple, list)) else (out["768"] if isinstance(out, dict) else out)
            # 如果是空间特征 (B, 768, H, W)，展平为 (B, 768*H*W)
            if feat.dim() == 4:
                feat = feat.flatten(start_dim=1)
            feats.append(feat.cpu().numpy())
        return np.concatenate(feats, axis=0)

    feats_fake = extract_spatial_feats(fake_dir, max_samples)
    feats_real = extract_spatial_feats(real_dir, max_samples)

    return compute_fid_from_features(feats_fake, feats_real)


def compute_precision_recall(fake_dir, real_dir, batch_size=64,
                             max_samples=None, device="cuda", k=3):
    """
    计算 Precision 和 Recall (基于 k-NN manifold 估计)

    Precision: 生成样本落在真实数据流形内的比例
    Recall: 真实数据被生成样本覆盖的比例

    参考: Kynkäänniemi et al., 2019 "Improved Precision and Recall Metric"
    """
    print("  计算 Precision & Recall...")

    # 提取 2048 维特征
    feats_fake = compute_inception_features(fake_dir, batch_size, max_samples, "2048", device)
    feats_real = compute_inception_features(real_dir, batch_size, max_samples, "2048", device)

    # k-NN 距离
    def compute_knn_distance(feats, k):
        """计算每个样本到第 k 近邻的距离"""
        from scipy.spatial.distance import cdist
        # 分块计算避免内存溢出
        n = len(feats)
        knn_dists = np.zeros(n)
        chunk_size = 5000
        for i in range(0, n, chunk_size):
            end = min(i + chunk_size, n)
            dists = cdist(feats[i:end], feats, metric="euclidean")
            # 第 k+1 近（第一个是自身，距离为0）
            knn_dists[i:end] = np.partition(dists, k, axis=1)[:, k]
        return knn_dists

    print("    计算真实数据 k-NN 距离...")
    real_knn = compute_knn_distance(feats_real, k)

    print("    计算生成数据 k-NN 距离...")
    fake_knn = compute_knn_distance(feats_fake, k)

    # Precision: 生成样本 → 真实数据流形
    from scipy.spatial.distance import cdist
    n_fake = len(feats_fake)
    precision_count = 0
    chunk_size = 2000
    for i in range(0, n_fake, chunk_size):
        end = min(i + chunk_size, n_fake)
        dists = cdist(feats_fake[i:end], feats_real, metric="euclidean")
        min_dists = dists.min(axis=1)
        # 如果最近真实样本的距离 < 该真实样本的 k-NN 半径
        nearest_real_idx = dists.argmin(axis=1)
        precision_count += (min_dists < real_knn[nearest_real_idx]).sum()

    precision = precision_count / n_fake

    # Recall: 真实数据 → 生成数据流形
    n_real = len(feats_real)
    recall_count = 0
    for i in range(0, n_real, chunk_size):
        end = min(i + chunk_size, n_real)
        dists = cdist(feats_real[i:end], feats_fake, metric="euclidean")
        min_dists = dists.min(axis=1)
        nearest_fake_idx = dists.argmin(axis=1)
        recall_count += (min_dists < fake_knn[nearest_fake_idx]).sum()

    recall = recall_count / n_real

    return float(precision), float(recall)


def compute_is_score(fake_dir, batch_size=64, splits=10):
    """计算 Inception Score"""
    try:
        import torch_fidelity
        metrics = torch_fidelity.calculate_metrics(
            input1=fake_dir,
            isc=True,
            isc_splits=splits,
        )
        return metrics.get("inception_score_mean", 0.0), metrics.get("inception_score_std", 0.0)
    except Exception as e:
        print(f"  [警告] IS 计算失败: {e}")
        return 0.0, 0.0


def compute_fid_clean(fake_dir, real_dir=None, dataset_name=None):
    """使用 clean-fid 计算 FID"""
    try:
        from cleanfid import fid
        if dataset_name:
            # 使用预计算统计量
            score = fid.compute_fid(fake_dir, dataset_name=dataset_name,
                                     dataset_res=256, dataset_split="train")
        elif real_dir:
            score = fid.compute_fid(real_dir, fake_dir)
        else:
            raise ValueError("需要 real_dir 或 dataset_name")
        return score
    except Exception as e:
        print(f"  [警告] clean-fid 失败: {e}, 使用手动计算")
        return None


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="ImageNet 论文级评估")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="eval_results")
    parser.add_argument("--num_samples", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--real_dir", type=str, default=None,
                        help="真实图像目录 (用于 sFID/Precision/Recall)")
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--skip_sfid", action="store_true")
    parser.add_argument("--skip_pr", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg_scale", type=float, default=None,
                        help="覆盖配置文件中的 cfg_scale")
    parser.add_argument("--tag", type=str, default=None,
                        help="实验标签 (用于输出文件名)")
    args = parser.parse_args()

    # ---- 初始化 ----
    config = load_config(args.config)

    # CLI 覆盖 cfg_scale
    if args.cfg_scale is not None:
        config.setdefault("sampling", {})["cfg_scale"] = args.cfg_scale

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 推断标签
    if args.tag is None:
        ckpt_name = os.path.basename(args.checkpoint).replace(".pt", "")
        cfg_name = os.path.basename(args.config).replace(".yaml", "")
        args.tag = f"{cfg_name}_{ckpt_name}"

    sample_dir = os.path.join(args.output_dir, f"samples_{args.tag}")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  ImageNet 评估: {args.tag}")
    print(f"  配置: {args.config}")
    print(f"  检查点: {args.checkpoint}")
    print(f"  样本数: {args.num_samples}")
    print(f"  设备: {device}")
    print(f"{'='*60}\n")

    # ---- 加载模型 ----
    model, epoch = load_model(config, args.checkpoint, device)

    # ---- 构建采样器 ----
    diff_cfg = config.get("diffusion", {})
    sampler = DiffusionSampler(
        num_timesteps=diff_cfg.get("num_timesteps", 1000),
        beta_start=diff_cfg.get("beta_start", 0.0001),
        beta_end=diff_cfg.get("beta_end", 0.02),
        beta_schedule=diff_cfg.get("beta_schedule", "linear"),
        prediction_type=config["training"].get("prediction_type", "epsilon"),
    )

    # ---- 加载 VAE 解码器 ----
    vae_decoder = None
    vae_scale_factor = 0.18215
    vae_cfg = config.get("vae", None)
    if vae_cfg:
        try:
            from vae_utils import load_autoencoder_kl
            vae, resolved_vae_path = load_autoencoder_kl(vae_cfg["pretrained"], device=device)
            vae.eval()
            vae_decoder = vae.decode
            vae_scale_factor = vae_cfg.get("scale_factor", 0.18215)
            print(f"[VAE] 已加载: {vae_cfg['pretrained']} -> {resolved_vae_path}")
        except Exception as e:
            print(f"[警告] VAE 加载失败: {e}")

    # ---- 1. 生成样本 ----
    if not args.skip_generation:
        print(f"\n[1/5] 生成 {args.num_samples} 张样本")
        t_start = time.time()
        generate_samples(
            model, sampler, config, device, sample_dir,
            num_samples=args.num_samples, batch_size=args.batch_size,
            vae_decoder=vae_decoder, vae_scale_factor=vae_scale_factor,
        )
        gen_time = time.time() - t_start
        print(f"  生成用时: {gen_time/60:.1f} 分钟")
    else:
        print("[1/5] 跳过样本生成")
        gen_time = 0

    # ---- 2. FID ----
    print(f"\n[2/5] 计算 FID-{args.num_samples//1000}K")
    t_start = time.time()

    # 优先用 clean-fid + ImageNet 预计算统计量
    fid_value = compute_fid_clean(sample_dir, dataset_name="imagenet_256")
    if fid_value is None and args.real_dir:
        # 回退: 手动提取特征
        feats_fake = compute_inception_features(sample_dir, args.batch_size, args.num_samples, "2048", device)
        feats_real = compute_inception_features(args.real_dir, args.batch_size, args.num_samples, "2048", device)
        fid_value = compute_fid_from_features(feats_fake, feats_real)
    elif fid_value is None:
        print("  [警告] 无法计算 FID (需要 --real_dir 或安装 clean-fid)")
        fid_value = float("nan")

    fid_time = time.time() - t_start
    print(f"  FID = {fid_value:.2f}  ({fid_time/60:.1f} min)")

    # ---- 3. IS ----
    print(f"\n[3/5] 计算 Inception Score")
    t_start = time.time()
    is_mean, is_std = compute_is_score(sample_dir)
    is_time = time.time() - t_start
    print(f"  IS = {is_mean:.2f} ± {is_std:.2f}  ({is_time/60:.1f} min)")

    # ---- 4. sFID ----
    sfid_value = float("nan")
    if not args.skip_sfid and args.real_dir:
        print(f"\n[4/5] 计算 sFID")
        t_start = time.time()
        sfid_value = compute_sfid(sample_dir, args.real_dir,
                                   args.batch_size, args.num_samples, device)
        sfid_time = time.time() - t_start
        print(f"  sFID = {sfid_value:.2f}  ({sfid_time/60:.1f} min)")
    else:
        print(f"\n[4/5] 跳过 sFID (需要 --real_dir)")

    # ---- 5. Precision & Recall ----
    precision, recall = float("nan"), float("nan")
    if not args.skip_pr and args.real_dir:
        print(f"\n[5/5] 计算 Precision & Recall")
        t_start = time.time()
        precision, recall = compute_precision_recall(
            sample_dir, args.real_dir, args.batch_size,
            min(args.num_samples, 50000), device
        )
        pr_time = time.time() - t_start
        print(f"  Precision = {precision:.4f}")
        print(f"  Recall = {recall:.4f}")
        print(f"  ({pr_time/60:.1f} min)")
    else:
        print(f"\n[5/5] 跳过 Precision/Recall (需要 --real_dir)")

    # ---- 汇总结果 ----
    results = {
        "tag": args.tag,
        "config": args.config,
        "checkpoint": args.checkpoint,
        "epoch": epoch,
        "num_samples": args.num_samples,
        "FID": round(fid_value, 2) if not np.isnan(fid_value) else None,
        "sFID": round(sfid_value, 2) if not np.isnan(sfid_value) else None,
        "IS_mean": round(is_mean, 2),
        "IS_std": round(is_std, 2),
        "Precision": round(precision, 4) if not np.isnan(precision) else None,
        "Recall": round(recall, 4) if not np.isnan(recall) else None,
    }

    result_file = os.path.join(args.output_dir, f"result_{args.tag}.json")
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  评估结果: {args.tag} (epoch {epoch})")
    print(f"  {'─'*56}")
    print(f"  FID    = {results['FID']}")
    print(f"  sFID   = {results['sFID']}")
    print(f"  IS     = {results['IS_mean']} ± {results['IS_std']}")
    print(f"  Prec   = {results['Precision']}")
    print(f"  Recall = {results['Recall']}")
    print(f"  {'─'*56}")
    print(f"  结果保存: {result_file}")
    print(f"  样本目录: {sample_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
