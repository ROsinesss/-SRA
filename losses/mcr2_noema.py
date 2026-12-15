"""
MCR²-Diffusion 損失函数模块 (Non-EMA 直接累积版本)
====================================================
与 EMA 版本的区别:
    - 不使用指数移動平均，而是在每个 epoch 内直接累积 Gram 矩阵:
        G_accum = Σ_b Z_b^T · Z_b
    - 每个 epoch 开始前重置 G_accum 和样本计数器
    - 编码率公式中使用实际累积的样本数 n_accum 作为 M

梯度传播:
    gram_combined = gram_accum.detach() + gram_batch
    只有当前 batch 的 gram_batch 传梯度，历史累积的 gram_accum 被 detach。
    ∇_{Z_b} R ∝ (I + α·G_combined)^{-1} · Z_b
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MCR2NoEMALoss(nn.Module):
    """
    MCR² 编码率损失 (直接累积 Gram 矩阵版本)

    每个 epoch 内逐 batch 累积 G = Σ_b Z_b^T · Z_b，
    epoch 结束后调用 reset() 清零。

    参数:
        eps (float): 编码率精度参数 ε，默认 0.5
        feature_dim (int): 特征维度 d
        normalize (bool): 是否 L2 归一化 Z
    """

    def __init__(
        self,
        eps: float = 0.5,
        feature_dim: int = 384,
        normalize: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.normalize = normalize
        self.feature_dim = feature_dim

        # 累积 Gram 矩阵缓冲区
        self.register_buffer("gram_accum", torch.zeros(feature_dim, feature_dim))
        # 累积样本计数
        self.register_buffer("n_accum", torch.tensor(0, dtype=torch.long))

    def compute_coding_rate(self, Z: torch.Tensor) -> torch.Tensor:
        """
        使用累积 Gram 矩阵计算编码率

        R = (1/2) · log det(I + d/(n_total·ε²) · G_accum)

        G_accum 是逐 batch 累积的原始求和，alpha 内部用 n_total 归一化，
        R 外部不再除以 n_total。每 epoch 重置。

        参数:
            Z: 当前 batch 的表征矩阵, 形状 (m, d)

        返回:
            coding_rate: 标量
        """
        m, d = Z.shape

        if self.normalize:
            Z = F.normalize(Z, p=2, dim=1)

        # 当前 batch 的 Gram: Z^T Z ∈ ℝ^{d×d}，有梯度
        gram_batch = Z.t() @ Z  # (d, d)

        # 累积 Gram: 历史 (detach) + 当前 batch (有梯度)
        gram_combined = self.gram_accum + gram_batch

        # 总样本数
        n_total = self.n_accum.item() + m

        # 更新缓冲区 (detach)
        self.gram_accum.add_(gram_batch.detach())
        self.n_accum.add_(m)

        # ---- 计算编码率 ----
        alpha = d / (n_total * self.eps ** 2)

        I = torch.eye(d, device=Z.device, dtype=Z.dtype)
        M = I + alpha * gram_combined + 1e-6 * I

        sign, logdet = torch.linalg.slogdet(M)

        # R = (1/2) * logdet，不除以 n_total
        coding_rate = 0.5 * logdet

        return coding_rate

    def reset(self):
        """重置累积状态 (每个 epoch 开始前调用)"""
        self.gram_accum.zero_()
        self.n_accum.zero_()

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        return self.compute_coding_rate(Z)


class MCR2NoEMADiffusionLoss(nn.Module):
    """
    MCR²-Diffusion 联合损失 (直接累积版本)

    L_total = L_diff + λ · L_disp
    L_disp  = -R(Z, ε)

    参数:
        lambda_ (float): 分散损失权重
        eps (float): 编码率精度超参数
        normalize (bool): 是否 L2 归一化中间特征
        pool_mode (str): 特征池化方式 ("avg" 或 "flatten")
        feature_dim (int): 特征维度 d
    """

    def __init__(
        self,
        lambda_: float = 0.5,
        eps: float = 0.5,
        normalize: bool = True,
        pool_mode: str = "avg",
        feature_dim: int = 384,
    ):
        super().__init__()
        self.lambda_ = lambda_
        self.pool_mode = pool_mode

        self.mcr2 = MCR2NoEMALoss(
            eps=eps,
            feature_dim=feature_dim,
            normalize=normalize,
        )

    def _pool_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.pool_mode == "avg":
            return features.mean(dim=1)
        elif self.pool_mode == "flatten":
            return features.flatten(start_dim=1)
        else:
            raise ValueError(f"未知的池化模式: {self.pool_mode}")

    def reset_gram(self):
        """重置 Gram 累积 (每个 epoch 开始前调用)"""
        self.mcr2.reset()

    def get_erank(self) -> float:
        """计算当前累积 Gram 矩阵的 effective rank"""
        with torch.no_grad():
            gram = self.mcr2.gram_accum
            if gram.sum() == 0:
                return 1.0
            eigs = torch.linalg.eigvalsh(gram.float())
            eigs_pos = eigs.clamp(min=1e-8)
            eigs_norm = eigs_pos / eigs_pos.sum()
            eff_rank = torch.exp(-torch.sum(eigs_norm * torch.log(eigs_norm)))
            return eff_rank.item()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        features: torch.Tensor,
        t: torch.Tensor = None,
        num_timesteps: int = 1000,
        weight_mode: str = "linear",
    ) -> tuple[torch.Tensor, dict]:
        # ---- 扩散重建损失 ----
        loss_diff = F.mse_loss(pred, target)

        # ---- MCR² 分散损失 ----
        Z = self._pool_features(features)
        coding_rate = self.mcr2(Z)
        loss_disp = -coding_rate

        # ---- 时间步加权 ----
        # w(t) 越大 → 高噪声时间步 (大 t) 越强调多样性
        timestep_weight = 1.0
        if t is not None:
            t_float = t.float() / num_timesteps  # 归一化到 [0, 1)
            if weight_mode == "linear":
                # w(t) = t/T: 线性, 高噪声权重大
                timestep_weight = t_float.mean().item()
            elif weight_mode == "quadratic":
                # w(t) = (t/T)²: 二次, 更强调高噪声
                timestep_weight = (t_float ** 2).mean().item()
            # 防止权重为 0 (t=0 时)
            timestep_weight = max(timestep_weight, 0.01)

        # ---- 总损失 ----
        loss_total = loss_diff + self.lambda_ * timestep_weight * loss_disp

        # ---- 监控信息 ----
        with torch.no_grad():
            rep_norm = Z.norm(dim=1).mean()
            gram_trace = self.mcr2.gram_accum.trace()
            eigs = torch.linalg.eigvalsh(self.mcr2.gram_accum.float())
            eigs_pos = eigs.clamp(min=1e-8)
            eigs_norm = eigs_pos / eigs_pos.sum()
            eff_rank = torch.exp(-torch.sum(eigs_norm * torch.log(eigs_norm)))

        info = {
            "loss_total": loss_total.item(),
            "loss_diff": loss_diff.item(),
            "loss_disp": loss_disp.item(),
            "coding_rate": coding_rate.item(),
            "representation_norm": rep_norm.item(),
            "gram_trace": gram_trace.item(),
            "effective_rank": eff_rank.item(),
            "n_accum": self.mcr2.n_accum.item(),
            "timestep_weight": timestep_weight if isinstance(timestep_weight, float) else 1.0,
        }

        return loss_total, info
