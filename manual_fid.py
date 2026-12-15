"""
手动计算 FID — 使用本地已有的 inception 权重
不依赖 torch_fidelity 的下载功能
"""
import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms, datasets
from tqdm import tqdm
from scipy import linalg


def build_inception(weights_path):
    """从本地权重构建 InceptionV3 特征提取器"""
    from torch_fidelity.feature_extractor_inceptionfe import FeatureExtractorInceptionFE
    # 直接用 torch_fidelity 的模型但用本地权重
    # 或者用更简单的方式
    import torchvision.models as models
    
    # 使用 torchvision 的 inception_v3
    model = models.inception_v3(init_weights=False, transform_input=False)
    
    # 修改为特征提取器(去掉最后的FC层)
    # inception_v3 的 pool 输出是 2048 维
    class InceptionFeatures(nn.Module):
        def __init__(self, inception):
            super().__init__()
            self.inception = inception
            # 删除fc层
            self.inception.fc = nn.Identity()
            
        def forward(self, x):
            # x: [B, 3, 299, 299], range [0, 1]
            # InceptionV3 期望的输入
            x = x * 2 - 1  # [0,1] -> [-1,1]
            return self.inception(x)
    
    # 加载本地权重 (torch_fidelity 格式的权重)
    state_dict = torch.load(weights_path, map_location='cpu', weights_only=False)
    
    # torch_fidelity 的权重格式和 torchvision 不同
    # 直接使用 torch_fidelity 的特征提取器
    try:
        from torch_fidelity.helpers import vassert
        from torch_fidelity.feature_extractor_inceptionfe import FeatureExtractorInceptionFE
        
        fe = FeatureExtractorInceptionFE("inception-v3-compat", ["2048"])
        # 权重应该已经从缓存加载
        fe.eval()
        return fe
    except Exception as e:
        print(f"torch_fidelity 方式失败: {e}")
        # 回退到简单方式
        return None


@torch.no_grad()
def extract_features_from_folder(folder, model, device, batch_size=64, max_samples=None):
    """从图片文件夹提取 Inception 特征"""
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),  # -> [0, 1]
    ])
    
    files = sorted([f for f in os.listdir(folder) if f.endswith('.png')])
    if max_samples:
        files = files[:max_samples]
    
    all_features = []
    for i in tqdm(range(0, len(files), batch_size), desc="提取特征"):
        batch_files = files[i:i+batch_size]
        imgs = []
        for f in batch_files:
            img = Image.open(os.path.join(folder, f)).convert('RGB')
            img_t = transform(img)
            # torch_fidelity expects uint8 [0,255]
            img_t = (img_t * 255).to(torch.uint8)
            imgs.append(img_t)
        
        batch = torch.stack(imgs).to(device)
        features = model(batch)
        if isinstance(features, dict):
            features = features['2048']
        if isinstance(features, tuple):
            features = features[0]
        all_features.append(features.cpu().numpy())
    
    return np.concatenate(all_features, axis=0)


@torch.no_grad()
def extract_features_from_dataset(dataset, model, device, batch_size=64, max_samples=None):
    """从 torchvision dataset 提取特征"""
    transform_299 = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
    ])
    
    n = min(len(dataset), max_samples) if max_samples else len(dataset)
    
    all_features = []
    for i in tqdm(range(0, n, batch_size), desc="提取真实图像特征"):
        batch_imgs = []
        for j in range(i, min(i + batch_size, n)):
            img, _ = dataset[j]
            if not isinstance(img, torch.Tensor):
                img = transforms.ToTensor()(img)
            # Resize to 299x299
            img = transforms.functional.resize(img, (299, 299))
            # torch_fidelity expects uint8
            img = (img * 255).to(torch.uint8)
            batch_imgs.append(img)
        
        batch = torch.stack(batch_imgs).to(device)
        features = model(batch)
        if isinstance(features, dict):
            features = features['2048']
        if isinstance(features, tuple):
            features = features[0]
        all_features.append(features.cpu().numpy())
    
    return np.concatenate(all_features, axis=0)


def compute_fid(mu1, sigma1, mu2, sigma2):
    """计算 FID = |mu1 - mu2|^2 + Tr(sigma1 + sigma2 - 2*(sigma1*sigma2)^0.5)"""
    diff = mu1 - mu2
    
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fid)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ---- 加载 Inception 模型 ----
    weights_path = os.path.expanduser(
        "~/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth"
    )
    
    print("[1/4] 加载 Inception-v3 特征提取器...")
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    model = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"])
    model = model.to(device)
    model.eval()
    print("  [✓] 模型已加载")
    
    # ---- 提取生成图像特征 ----
    fake_dir = "eval_results/fid_samples_ema_gram"
    num_fake = len([f for f in os.listdir(fake_dir) if f.endswith('.png')])
    print(f"\n[2/4] 提取生成图像特征 ({num_fake} 张)...")
    fake_features = extract_features_from_folder(fake_dir, model, device, batch_size=64)
    print(f"  特征维度: {fake_features.shape}")
    
    # ---- 提取真实图像特征 ----
    print(f"\n[3/4] 提取 CIFAR-10 真实图像特征...")
    from utils import load_config
    config = load_config("configs/cifar10.yaml")
    
    cifar_dataset = datasets.CIFAR10(
        root=config["data"]["data_dir"],
        train=True, download=False,
        transform=transforms.ToTensor()
    )
    real_features = extract_features_from_dataset(
        cifar_dataset, model, device, batch_size=64, max_samples=num_fake
    )
    print(f"  特征维度: {real_features.shape}")
    
    # ---- 计算 FID ----
    print(f"\n[4/4] 计算 FID...")
    mu_fake = fake_features.mean(axis=0)
    sigma_fake = np.cov(fake_features, rowvar=False)
    
    mu_real = real_features.mean(axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    
    fid_value = compute_fid(mu_real, sigma_real, mu_fake, sigma_fake)
    
    print(f"\n{'='*60}")
    print(f"  EMA Gram MCR²-Diffusion (DiT-S/2, CIFAR-10)")
    print(f"  样本数: {num_fake}")
    print(f"  FID: {fid_value:.2f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
