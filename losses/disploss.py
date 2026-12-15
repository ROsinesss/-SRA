"""
Dispersive Loss 模块 (D&D 原论文实现)
====================================================
使用 L2 距离的 uniformity loss 作为分散正则项，鼓励扩散模型
的中间表征在特征空间中均匀分布。

核心公式 (Wang & He, 2025 "Diffuse and Disperse"):
    L_disp = log E_{i,j} [exp(-||z_i - z_j||² / d)]

与我们之前错误实现的 InfoNCE (cosine + normalize) 不同，
原论文直接在原始特征空间上算 L2 距离²，不做归一化。

关键性质:
    - 不需要 L2 归一化 → 梯度不会随 ||Z|| 衰减
    - L2 距离²自然约束范数 → 特征太大距离也大，loss 不会减小
    - 训练稳定，不会出现归一化导致的梯度消失/模式坍缩

参考文献:
    - Wang & He, 2025. "Diffuse and Disperse" (arXiv:2506.09027)
    - Wang & Isola, 2020. "Understanding Contrastive Representation Learning
      through Alignment and Uniformity on the Hypersphere"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DispersionLoss(nn.Module):
    """
    D&D 原论文的分散损失 (Wang & He, 2025)

    与原论文完全一致的实现:
        z = flatten(features)          # (B, T, D) → (B, T*D)
        d_ij = ||z_i - z_j||² / dim   # 归一化 L2 距离²
        L = log (1/B²) Σ_{i,j} exp(-d_ij)

    不做 L2 归一化，直接在原始特征空间上计算。
    除以维度 d 来归一化距离尺度，使梯度大小与维度无关。
    """

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        """
        计算分散损失

        参数:
            Z: 特征矩阵, 形状 (m, d)，不做归一化

        返回:
            loss: 标量，分散损失 (越小表示越分散)
        """
        m, d = Z.shape

        # pairwise L2 距离² / d (与原论文一致)
        diff = F.pdist(Z).pow(2) / d

        # 构造完整 m×m 矩阵: upper + lower + diagonal(=0)
        diff = torch.cat([diff, diff, torch.zeros(m, device=Z.device, dtype=Z.dtype)])

        # L = log mean exp(-diff)
        loss = torch.log(torch.exp(-diff).mean())

        return loss


class InfoNCEDiffusionLoss(nn.Module):
    """
    D&D 分散损失 + 扩散重建损失 (与原论文一致)

    结合扩散模型的重建损失与 D&D 分散损失:
        L_total = L_diff + λ · L_disp
        L_diff  = MSE(预测, 目标)
        L_disp  = log E[exp(-||z_i - z_j||² / d)]  (原始特征，不做归一化)

    与原论文一致的实现:
        - 对特征做 flatten (B, N, C) → (B, N*C)，不做 avg pool
        - 不做 L2 归一化，直接在原始特征空间计算
        - 距离除以维度 d 来归一化

    参数说明:
        lambda_ (float): 分散损失权重，默认 0.25
        feature_dim (int): 特征维度 d (用于日志)
    """

    def __init__(
        self,
        lambda_: float = 0.25,
        feature_dim: int = 384,
        pool_mode: str = "flatten",  # "flatten" (原论文) 或 "avg" (token 平均)
        **kwargs,  # 兼容旧配置中的 tau, disp_sub_batch 等
    ):
        super().__init__()
        self.lambda_ = lambda_
        self.feature_dim = feature_dim
        if pool_mode not in ("flatten", "avg"):
            raise ValueError(f"pool_mode 必须为 'flatten' 或 'avg', got {pool_mode}")
        self.pool_mode = pool_mode

        self.disp = DispersionLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        计算联合损失

        参数:
            pred: 模型预测 (B, C, H, W)
            target: 真实目标 (B, C, H, W)
            features: 中间层特征 (B, N, C)

        返回:
            loss: 总损失标量
            info: 监控指标字典
        """
        # ---- 扩散重建损失 (MSE, 全 batch) ----
        loss_diff = F.mse_loss(pred, target)

        # ---- D&D 分散损失 ----
        # pool_mode="flatten": 与原论文一致, Z=(B, N*C)
        # pool_mode="avg":     用 token 平均代替拼接, Z=(B, C)
        if self.pool_mode == "avg":
            Z = features.mean(dim=1)            # (B, N, C) → (B, C)
        else:
            Z = features.reshape(features.shape[0], -1)  # (B, N, C) → (B, N*C)
        loss_disp_raw = self.disp(Z)

        # ---- 总损失 ----
        loss_total = loss_diff + self.lambda_ * loss_disp_raw

        # ---- 监控信息 ----
        with torch.no_grad():
            rep_norm = Z.norm(dim=1).mean()

            # 平均 pairwise cosine similarity (在 pool 后的空间)
            Z_pool = features.mean(dim=1)  # (B, C) for monitoring
            Z_norm = F.normalize(Z_pool, p=2, dim=1)
            gram = Z_norm @ Z_norm.t()  # (B, B)
            m = Z_norm.shape[0]
            mask = ~torch.eye(m, device=Z.device, dtype=torch.bool)
            avg_sim = gram[mask].mean()

            # 有效秩: SVD (在 pool 后的空间)
            sv = torch.linalg.svdvals(Z_norm.float())
            sv_sq = sv.pow(2).clamp(min=1e-8)
            sv_norm = sv_sq / sv_sq.sum()
            eff_rank = torch.exp(-torch.sum(sv_norm * torch.log(sv_norm)))

        info = {
            "loss_total": loss_total.item(),
            "loss_diff": loss_diff.item(),
            "loss_disp": loss_disp_raw.item(),
            "coding_rate": -loss_disp_raw.item(),  # 兼容日志格式
            "representation_norm": rep_norm.item(),
            "avg_cosine_sim": avg_sim.item(),
            "effective_rank": eff_rank.item(),
        }

        return loss_total, info
