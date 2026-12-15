"""Fixed mature SiT teacher: centered raw or truncated symmetric ZCA targets.

Top eigenvectors are variance directions, not established semantic directions.
All features are post-block, zero-based; model time runs from noise to data.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F
from scripts.places365_official_sit import self_distill_dynamics as dynamics
from scripts.places365_official_sit import run_self_distill_dynamics as previous


def validate_teacher(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get('step') != 50000:
        raise ValueError('Teacher must be the specified step-50000 checkpoint')
    if not checkpoint.get('model'):
        raise ValueError('Teacher raw model missing')
    args = checkpoint.get('args', {})
    args = args if isinstance(args, dict) else vars(args)
    if args.get('loss_type', 'baseline') != 'baseline' or args.get('disp', False):
        raise ValueError('Teacher is not a pure baseline')
    if args.get('num_classes', 365) != 365:
        raise ValueError('Wrong teacher class count')


@torch.no_grad()
def fit_targets(cross, count, rank=64):
    """Fit on spatial-centered tokens. No shallow subtraction or tail flooring.

    A scalar RMS normalizes the raw target without changing its spectrum.
    Exact inverse square root is used ONLY for the retained positive eigenvalues.
    Refuse a numerically singular retained subspace instead of silently changing K.
    """
    cov = cross.detach().double() / count if count > 1 else None
    if cov is None or cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError('Insufficient or invalid calibration moments')
    dim = len(cov)
    if not 1 <= rank <= dim or not torch.isfinite(cov).all():
        raise ValueError('Invalid retained rank or covariance')
    cov = (cov + cov.T) / 2
    values, vectors = torch.linalg.eigh(cov)
    if values[-1] <= 0 or values[0] < -1e-8 * values[-1]:
        raise ValueError('Non-positive / non-PSD calibration covariance')
    values = values.clamp_min(0).flip(0)
    vectors = vectors.flip(1)
    if values[rank - 1] <= values[0] * 1e-12:
        raise ValueError('Top-K includes numerically zero directions; stop, do not amplify')
    basis = vectors[:, :rank]
    gains = values[:rank].rsqrt()
    matrix = (basis * gains[None, :]) @ basis.T
    scale = (cov.trace() / dim).sqrt()
    gap = None if rank == dim else float((values[rank - 1] - values[rank]) / values[0])
    stats = dict(covariance=cov.cpu(), eigenvalues=values.cpu(), basis=basis.cpu(),
                 matrix=matrix.cpu(), raw_scale=scale.cpu(), rank=rank, count=count)
    diagnostics = dict(tokens=count, dimension=dim, rank=rank, raw_scalar_std=float(scale),
        eigenvalues_descending=values.cpu().tolist(), retained_variance_fraction=float(values[:rank].sum()/values.sum()),
        boundary_gap_relative_to_largest=gap, largest_gain=float(gains.max()),
        covariance_after_topk='orthogonal rank-K projector on fitted panel, not 768-D identity',
        interpretation='Variance truncation only; neither spatial-content purity nor tail-noise assumption established')
    return stats, diagnostics


class FrozenTargets(torch.nn.Module):
    def __init__(self, stats):
        super().__init__()
        for name in ('matrix', 'raw_scale'):
            value = stats[name].detach().double().clone()
            if not torch.isfinite(value).all():
                raise ValueError('Nonfinite frozen target operator')
            self.register_buffer(name, value)
        if self.raw_scale.ndim != 0 or self.raw_scale <= 0:
            raise ValueError('Raw scale must be a positive scalar')
        torch.testing.assert_close(self.matrix, self.matrix.T, rtol=1e-7, atol=1e-8)

    @torch.no_grad()
    def forward(self, deep, arm):
        centered = dynamics.center(deep)
        if arm == 'raw_h10':
            result = centered / self.raw_scale
        elif arm == 'top64_h10':
            result = centered @ self.matrix
        else:
            raise ValueError(arm)
        if not torch.isfinite(result).all():
            raise FloatingPointError('Nonfinite teacher target')
        return result.float()


def train_loss(model, head, teacher, targets, x, y, arm, coefficient=.5, *, t=None, noise=None):
    """Exact legacy FM sampling/RNG plus matched low-noise frozen-teacher input.

    Same x0, Gaussian noise and actually dropped class labels in both branches.
    All student times are active; no patch weights, gating, or auxiliary warmup.
    """
    noise = torch.randn_like(x) if noise is None else noise
    t = torch.rand(len(x), device=x.device) if t is None else t
    xt, tx, tt, _ = dynamics.paired_inputs(x, noise, t)
    pred, hs, actual_y = previous.student_forward(model, xt, t, y, 6)
    fm = F.mse_loss(pred.float(), (x-noise).float())
    aux = fm.new_zeros(())
    norm = near_zero = 0.
    if arm != 'baseline':
        with torch.no_grad():
            _, ht = previous.guide.forward_features(teacher, tx, tt, actual_y, (10,))
            target = targets(ht[10], arm)
        projected = head.heads['6'](hs[6].float())
        # Same negative-cosine objective and .5 coefficient as old whitened DINO.
        aux = -coefficient * F.cosine_similarity(projected, target, dim=-1, eps=1e-8).mean()
        norm = float(target.norm(dim=-1).mean())
        near_zero = float((target.norm(dim=-1) < 1e-6).float().mean())
    return fm, aux, dict(target_norm_mean=norm, near_zero_target_fraction=near_zero)
