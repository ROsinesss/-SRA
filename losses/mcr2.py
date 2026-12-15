"""
MCR²-Diffusion 损失函数模块
============================
实现最大编码率缩减 (MCR²) 损失，结合扩散模型训练。

核心公式:
    编码率 R(Z, ε) = (1/2) · log det(I + d/(M·ε²) · Z_all^T · Z_all)

关键设计 — EMA 累积 Gram 矩阵:
    单个 batch 中 m < d (例如 128 < 384)，由 Cauchy-Binet 公式，
    Z·Z^T ∈ ℝ^{m×m} 的行列式退化 (det=0 when m < d for Z^T Z)。
    我们将整个 epoch 的样本视为大矩阵 Z_all 的行块:

        Z_all^T · Z_all = Σ_b Z_b^T · Z_b ∈ ℝ^{d×d}

    用 EMA 近似这个累积:
        G^(t) = β · G^(t-1) + (1-β) · Z_t^T · Z_t

    有效样本数 M_eff = m/(1-β)，当 β=0.99 时 M_eff=12800 >> d=384，
    Gram 矩阵满秩，编码率不再饱和。

    梯度仅通过当前 batch 的 (1-β)·Z_t^T·Z_t 传播，
    但 β·G^(t-1) (detached) 提供了全局协方差上下文:
        ∇_{Z_t} R ∝ (I + α·G^(t))^{-1} · Z_t
    将当前特征推向协方差小的方向，实现真正的"分散"。

参考文献:
    - Yu et al., 2020. "Learning Diverse and Discriminative Representations via
      the Principle of Maximal Coding Rate Reduction" (arXiv:2006.08558)
    - Wang & He, 2025. "Diffuse and Disperse: A Coding Rate Approach to
      Diffusion-based Generative Models" (arXiv:2506.09027)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MCR2Loss(nn.Module):
    """
    MCR² 编码率损失 (EMA 累积 Gram 矩阵版本)

    通过 EMA 累积跨 batch 的 Gram 矩阵 G = Z^T Z ∈ ℝ^{d×d}，
    解决单 batch 中 m < d 导致的行列式退化和编码率饱和问题。

    数学原理:
        G^(t) = β · G^(t-1) + (1-β) · Z_t^T · Z_t     (EMA 累积)
        M_eff  = m / (1-β)                              (有效样本数)
        R(G)   = 1/(2·M_eff) · log det(I_d + d/(M_eff·ε²) · G)

    注意: 不使用 Sylvester 恒等式 (不交换 Z 和 Z^T 的乘法顺序)，
    始终在 ℝ^{d×d} 空间工作，因为需要累积 d×d 的 Gram 矩阵。

    参数说明:
        eps (float): 编码率精度参数 ε，默认 0.5
        feature_dim (int): 特征维度 d，用于初始化 Gram 缓冲区
        ema_beta (float): EMA 衰减系数 β，默认 0.99
            β=0.99 → M_eff = m/(1-β) = 128/0.01 = 12800
            β=0.999 → M_eff = 128000
        normalize (bool): 是否 L2 归一化 Z (防止范数增长影响 Gram 尺度)
    """

    def __init__(
        self,
        eps: float = 0.5,
        feature_dim: int = 384,
        ema_beta: float = 0.99,
        normalize: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.ema_beta = ema_beta
        self.normalize = normalize
        self.feature_dim = feature_dim

        # EMA Gram 矩阵缓冲区 (不参与梯度，不保存到 checkpoint)
        # 初始化为零矩阵，前几步 G 较小，编码率偏低，这是正常的冷启动
        self.register_buffer("gram_ema", torch.zeros(feature_dim, feature_dim))
        # 标记是否已初始化 (第一步用当前 batch 直接初始化而非 EMA)
        self.register_buffer("initialized", torch.tensor(False))

    def compute_coding_rate(self, Z: torch.Tensor) -> torch.Tensor:
        """
        使用 EMA Gram 矩阵计算编码率

        参数:
            Z: 当前 batch 的表征矩阵, 形状 (m, d)

        返回:
            coding_rate: 标量，per-sample 编码率
        """
        m, d = Z.shape

        # 可选: L2 归一化
        if self.normalize:
            Z = F.normalize(Z, p=2, dim=1)

        # 当前 batch 的 Gram: Z^T Z ∈ ℝ^{d×d}
        gram_batch = Z.t() @ Z  # (d, d), 有梯度

        # ---- EMA 更新 Gram 矩阵 ----
        if not self.initialized:
            # 首步: 直接用当前 batch 初始化
            self.gram_ema.copy_(gram_batch.detach())
            self.initialized.fill_(True)
            gram_combined = gram_batch  # 首步完全依赖当前 batch 的梯度
        else:
            # EMA 更新: G^(t) = β·G^(t-1) + (1-β)·Z_t^T·Z_t
            # gram_ema 是 detached 的历史，不传梯度
            # gram_batch 是当前 batch，传梯度
            gram_combined = self.ema_beta * self.gram_ema + (1 - self.ema_beta) * gram_batch
            # 更新缓冲区 (detach，仅作为下一步的历史)
            self.gram_ema.copy_(gram_combined.detach())

        # ---- 计算编码率 ----
        # Gram 矩阵的 trace 稳态值 ≈ m (归一化后每步加 (1-β)·m，衰减 β)
        # 因此 α 和归一化分母都以 m 为基准，保持和标准 MCR² 公式一致
        # α = d / (m · ε²)
        alpha = d / (m * self.eps ** 2)

        # I_d + α · G^(t)
        I = torch.eye(d, device=Z.device, dtype=Z.dtype)
        M = I + alpha * gram_combined + 1e-6 * I  # 对角抖动

        # log det
        sign, logdet = torch.linalg.slogdet(M)

        # Per-sample 编码率: R / m (和标准公式一致)
        coding_rate = 0.5 * logdet / m

        return coding_rate

    def reset_ema(self):
        """重置 EMA 状态 (新 epoch 时可选调用)"""
        self.gram_ema.zero_()
        self.initialized.fill_(False)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        return self.compute_coding_rate(Z)


class MCR2DiffusionLoss(nn.Module):
    """
    MCR²-Diffusion 联合损失 (EMA Gram 版本)

    结合扩散模型的重建损失与MCR²分散损失:
        L_total = L_diff + λ · L_disp
        L_diff  = MSE(预测噪声, 真实噪声)
        L_disp  = -R(Z, ε)

    核心改进 (相比旧版):
        - 去掉投影头，直接在原始 d=384 特征空间工作
        - 通过 EMA 累积 Gram 矩阵 G^(t) = β·G + (1-β)·Z^T Z
        - 有效样本数 M_eff = m/(1-β) >> d，消除 Cauchy-Binet 退化
        - 梯度通过 (I + α·G)^{-1}·Z 将特征推向低协方差方向

    参数说明:
        lambda_ (float): 分散损失权重，默认 0.5
        eps (float): 编码率精度超参数，默认 0.5
        normalize (bool): 是否 L2 归一化中间特征
        pool_mode (str): 特征池化方式 ("avg" 或 "flatten")
        feature_dim (int): 特征维度 d (=hidden_size)
        ema_beta (float): EMA 衰减系数，默认 0.99
    """

    def __init__(
        self,
        lambda_: float = 0.5,
        eps: float = 0.5,
        normalize: bool = True,
        pool_mode: str = "avg",
        feature_dim: int = 384,
        ema_beta: float = 0.99,
        budget_mode: str = "fixed",
        budget_ratio: float = 0.5,
        lambda_max=None,
        budget_eps: float = 1e-8,
    ):
        super().__init__()
        self.lambda_ = lambda_
        self.pool_mode = pool_mode
        self.budget_mode = budget_mode
        self.budget_ratio = budget_ratio
        self.lambda_max = lambda_max
        self.budget_eps = budget_eps
        if self.budget_mode not in {"fixed", "loss_ratio"}:
            raise ValueError(f"Unknown MCRR budget_mode: {self.budget_mode}")

        self.mcr2 = MCR2Loss(
            eps=eps,
            feature_dim=feature_dim,
            ema_beta=ema_beta,
            normalize=normalize,
        )

    def _pool_features(self, features: torch.Tensor) -> torch.Tensor:
        """
        池化中间层特征

        参数:
            features: 形状为 (B, N, C) 的特征张量
                B = 批量大小, N = 序列长度 (patch数), C = 通道数

        返回:
            pooled: 形状为 (B, D) 的池化后特征
        """
        if self.pool_mode == "avg":
            return features.mean(dim=1)
        elif self.pool_mode == "flatten":
            return features.flatten(start_dim=1)
        else:
            raise ValueError(f"未知的池化模式: {self.pool_mode}，支持 'avg' 或 'flatten'")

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
        # ---- 扩散重建损失 (MSE) ----
        loss_diff = F.mse_loss(pred, target)

        # ---- MCR² 分散损失 ----
        Z = self._pool_features(features)

        # 在 EMA Gram 上下文中计算编码率
        coding_rate = self.mcr2(Z)

        # 分散损失 = -R(Z)，取负号以最大化编码率
        loss_disp = -coding_rate

        # ---- 正则预算控制 ----
        if self.budget_mode == "loss_ratio":
            # Keep |lambda_eff * loss_disp| close to budget_ratio * L_diff,
            # detached so the controller itself is not optimized.
            lambda_eff = (
                self.budget_ratio
                * loss_diff.detach()
                / coding_rate.detach().abs().clamp_min(self.budget_eps)
            )
            if self.lambda_max is not None and self.lambda_max > 0:
                lambda_eff = torch.clamp(lambda_eff, max=float(self.lambda_max))
        else:
            lambda_eff = torch.as_tensor(self.lambda_, device=loss_diff.device, dtype=loss_diff.dtype)

        # ---- 总损失 ----
        loss_total = loss_diff + lambda_eff * loss_disp

        # ---- 监控信息 ----
        with torch.no_grad():
            rep_norm = Z.norm(dim=1).mean()
            # Gram 矩阵的迹 ≈ 表征的总方差
            gram_trace = self.mcr2.gram_ema.trace()
            # Gram 矩阵有效秩 (衡量特征多样性)
            eigs = torch.linalg.eigvalsh(self.mcr2.gram_ema)
            eigs_pos = eigs.clamp(min=1e-8)
            eigs_norm = eigs_pos / eigs_pos.sum()
            eff_rank = torch.exp(-torch.sum(eigs_norm * torch.log(eigs_norm)))
            reg_abs = lambda_eff.detach().abs() * loss_disp.detach().abs()
            reg_to_diff = reg_abs / loss_diff.detach().abs().clamp_min(self.budget_eps)

        info = {
            "loss_total": loss_total.item(),
            "loss_diff": loss_diff.item(),
            "loss_disp": loss_disp.item(),
            "coding_rate": coding_rate.item(),
            "lambda_eff": float(lambda_eff.detach().item()),
            "reg_abs": float(reg_abs.item()),
            "reg_to_diff": float(reg_to_diff.item()),
            "representation_norm": rep_norm.item(),
            "gram_trace": gram_trace.item(),
            "effective_rank": eff_rank.item(),
        }

        return loss_total, info
