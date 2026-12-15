"""
Rate Reduction 损失函数模块
============================
完整 MCR² 目标: ΔR = R(Z) - R(Z|Y)

与 mcr2_noema.py 的区别:
    - mcr2_noema 只最大化 R(Z) (全局编码率, 盲目多样性)
    - rate_reduction 最大化 ΔR = R(Z) - R(Z|Y) (速率降低):
        - R(Z): 全体特征编码率 → 类间分离
        - R(Z|Y) = Σ_c (n_c/n) · R(Z_c): 类内编码率 → 类内紧凑
    - 效果: 形成紧凑且分离的类簇, 直接有助于条件生成质量

梯度传播:
    当前 batch 的 Z_batch 有梯度，历史 Gram 矩阵被 detach。
    同时维护全局 Gram 和每类 Gram 的累积。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RateReductionLoss(nn.Module):
    """
    Rate Reduction 损失: ΔR = R(Z) - R(Z|Y)

    参数:
        eps (float): 编码率精度参数 ε
        feature_dim (int): 特征维度 d
        num_classes (int): 类别数 C
        normalize (bool): 是否 L2 归一化 Z
    """

    def __init__(
        self,
        eps: float = 0.5,
        feature_dim: int = 384,
        num_classes: int = 10,
        normalize: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.normalize = normalize

        # 全局 Gram 矩阵累积
        self.register_buffer("gram_accum", torch.zeros(feature_dim, feature_dim))
        self.register_buffer("n_accum", torch.tensor(0, dtype=torch.long))

        # 每类 Gram 矩阵累积 (C, d, d)
        self.register_buffer(
            "gram_class_accum",
            torch.zeros(num_classes, feature_dim, feature_dim),
        )
        # 每类样本计数 (C,)
        self.register_buffer(
            "n_class_accum",
            torch.zeros(num_classes, dtype=torch.long),
        )

    def _coding_rate(
        self,
        gram_combined: torch.Tensor,
        n_total: int,
    ) -> torch.Tensor:
        """
        计算编码率 R = (1/2) · logdet(I + d/(n·ε²) · G)

        参数:
            gram_combined: 组合Gram矩阵 (d, d)，包含当前batch梯度
            n_total: 总样本数

        返回:
            coding_rate: 标量
        """
        d = self.feature_dim
        alpha = d / (max(n_total, 1) * self.eps ** 2)
        I = torch.eye(d, device=gram_combined.device, dtype=gram_combined.dtype)
        M = I + alpha * gram_combined + 1e-6 * I
        _, logdet = torch.linalg.slogdet(M)
        return 0.5 * logdet

    def forward(
        self,
        Z: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算 Rate Reduction: ΔR = R(Z) - R(Z|Y)

        参数:
            Z: 当前 batch 的表征, (m, d)
            labels: 类别标签, (m,)

        返回:
            rate_reduction: ΔR 标量
            R_total: R(Z) 标量
            R_conditional: R(Z|Y) 标量
        """
        m, d = Z.shape

        if self.normalize:
            Z = F.normalize(Z, p=2, dim=1)

        # ---- 全局 Gram ----
        gram_batch = Z.t() @ Z  # (d, d), 有梯度
        gram_total = self.gram_accum + gram_batch
        n_total = self.n_accum.item() + m

        # 更新全局累积 (detach)
        self.gram_accum.add_(gram_batch.detach())
        self.n_accum.add_(m)

        # R(Z): 全体编码率
        R_total = self._coding_rate(gram_total, n_total)

        # ---- 每类 Gram + R(Z|Y) ----
        R_conditional = torch.tensor(0.0, device=Z.device, dtype=Z.dtype)
        unique_labels = labels.unique()

        for c in unique_labels:
            c_int = c.item()
            mask = labels == c
            Z_c = Z[mask]  # (m_c, d)
            m_c = Z_c.shape[0]

            if m_c == 0:
                continue

            # 当前 batch 此类的 Gram, 有梯度
            gram_c_batch = Z_c.t() @ Z_c  # (d, d)

            # 组合: 历史(detach) + 当前(有梯度)
            gram_c_combined = self.gram_class_accum[c_int] + gram_c_batch
            n_c_total = self.n_class_accum[c_int].item() + m_c

            # 更新此类累积
            self.gram_class_accum[c_int].add_(gram_c_batch.detach())
            self.n_class_accum[c_int].add_(m_c)

            # 此类编码率, 按比例加权
            R_c = self._coding_rate(gram_c_combined, n_c_total)
            weight = n_c_total / max(n_total, 1)
            R_conditional = R_conditional + weight * R_c

        # ΔR = R(Z) - R(Z|Y)
        rate_reduction = R_total - R_conditional

        return rate_reduction, R_total, R_conditional

    def reset(self):
        """重置所有累积状态 (每个 epoch 开始前调用)"""
        self.gram_accum.zero_()
        self.n_accum.zero_()
        self.gram_class_accum.zero_()
        self.n_class_accum.zero_()

    def get_erank(self) -> float:
        """计算全局 Gram 矩阵的 effective rank"""
        with torch.no_grad():
            gram = self.gram_accum
            if gram.sum() == 0:
                return 1.0
            eigs = torch.linalg.eigvalsh(gram.float())
            eigs_pos = eigs.clamp(min=1e-8)
            eigs_norm = eigs_pos / eigs_pos.sum()
            eff_rank = torch.exp(-torch.sum(eigs_norm * torch.log(eigs_norm)))
            return eff_rank.item()


class RateReductionDiffusionLoss(nn.Module):
    """
    Rate Reduction + Diffusion 联合损失

    L_total = L_diff + λ · (-ΔR)
            = L_diff + λ · (R(Z|Y) - R(Z))

    最大化 ΔR = R(Z) - R(Z|Y), 即最小化 -ΔR。

    支持 λ warmup 和梯度平衡:
      - warmup_epochs > 0: 前 N epoch λ=0, 之后线性增到目标值
      - grad_balance=True: 动态调节 λ 使 ||∇L_disp||/||∇L_diff|| ≈ balance_ratio

    参数:
        lambda_ (float): 最大 λ 权重
        eps (float): 编码率精度
        num_classes (int): 类别数
        normalize (bool): 是否 L2 归一化
        pool_mode (str): "avg" 或 "flatten"
        feature_dim (int): 特征维度
    """

    def __init__(
        self,
        lambda_: float = 0.01,
        eps: float = 0.5,
        num_classes: int = 10,
        normalize: bool = True,
        pool_mode: str = "avg",
        feature_dim: int = 384,
    ):
        super().__init__()
        self.lambda_ = lambda_
        self.pool_mode = pool_mode

        self.rate_reduction = RateReductionLoss(
            eps=eps,
            feature_dim=feature_dim,
            num_classes=num_classes,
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
        """重置 Gram 累积"""
        self.rate_reduction.reset()

    def get_erank(self) -> float:
        return self.rate_reduction.get_erank()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        参数:
            pred: 模型预测
            target: 目标 (noise 或 velocity)
            features: 中间层特征, (B, seq_len, d)
            labels: 类别标签, (B,)
        """
        # ---- 扩散重建损失 ----
        loss_diff = F.mse_loss(pred, target)

        # ---- Rate Reduction 损失 ----
        Z = self._pool_features(features)
        delta_R, R_total, R_cond = self.rate_reduction(Z, labels)
        loss_disp = -delta_R  # 最小化 -ΔR = 最大化 ΔR

        # ---- 总损失 ----
        loss_total = loss_diff + self.lambda_ * loss_disp

        # ---- 监控信息 ----
        with torch.no_grad():
            rep_norm = Z.norm(dim=1).mean()
            gram_trace = self.rate_reduction.gram_accum.trace()
            eigs = torch.linalg.eigvalsh(self.rate_reduction.gram_accum.float())
            eigs_pos = eigs.clamp(min=1e-8)
            eigs_norm = eigs_pos / eigs_pos.sum()
            eff_rank = torch.exp(-torch.sum(eigs_norm * torch.log(eigs_norm)))

        info = {
            "loss_total": loss_total.item(),
            "loss_diff": loss_diff.item(),
            "loss_disp": loss_disp.item(),
            "rate_reduction": delta_R.item(),
            "coding_rate": R_total.item(),
            "coding_rate_cond": R_cond.item(),
            "representation_norm": rep_norm.item(),
            "gram_trace": gram_trace.item(),
            "effective_rank": eff_rank.item(),
            "n_accum": self.rate_reduction.n_accum.item(),
        }

        return loss_total, info
