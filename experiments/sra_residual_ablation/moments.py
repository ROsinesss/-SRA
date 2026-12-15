"""Two target-only ablations of the existing online ridge-residual pipeline.

The global-token moment updates, ridge map and refresh ordering are inherited
unchanged. Only the post-residual transform differs: Top-K symmetric soft ZCA
or identity. Top-K refers to covariance eigen-directions, not raw channels.
"""
from __future__ import annotations

import torch

from experiments.sra_residual_target.moments import OnlineResidual as FullResidual


MODES = ('top64', 'residual_only')


class OnlineResidual(FullResidual):
    """Keep the old residual fitter but select the final target transform.

    ``top64`` keeps the largest residual-covariance eigenvalues with gain
    ``(lambda + epsilon)**-0.5`` and zeroes all other eigen-directions. It still
    emits D channels in the original symmetric-ZCA coordinate system.
    ``residual_only`` uses identity with no token/variance normalization.

    The default effective K is min(64, D) for small test models. Production
    calls use D=768 and K=64. Modes and K are part of checkpoint identity.
    """

    VERSION = 2

    def __init__(self, mode, dim=768, decay=.95, refresh=50, ridge=.01,
                 epsilon=.05, device='cpu', top_k=None):
        if mode not in MODES:
            raise ValueError('Unknown residual ablation mode: ' + str(mode))
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError('dim must be a positive integer')
        if mode == 'top64':
            top_k = min(64, dim) if top_k is None else top_k
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= dim:
                raise ValueError('top_k must be an integer in [1, dim]')
        elif top_k is not None:
            raise ValueError('residual_only must not specify top_k')
        self.mode, self.top_k = mode, top_k
        super().__init__(dim=dim, decay=decay, refresh=refresh, ridge=ridge,
                         epsilon=epsilon, device=device)

    def _config(self):
        return dict(super()._config(), mode=self.mode, top_k=self.top_k)

    def _solve(self, ss, sd, dd, step):
        # Reusing this exact solver retains the original ridge fit, covariance
        # validation and roundoff policy. The inherited full W is not used.
        A, _, diagnostics = super()._solve(ss, sd, dd, step)
        rr = dd - sd.T @ A - A.T @ sd + A.T @ ss @ A
        rr = (rr + rr.T) * .5
        values, vectors = torch.linalg.eigh(rr)
        clipped = values.clamp_min(0)
        if self.mode == 'top64':
            gains = torch.zeros_like(clipped)
            gains[-self.top_k:] = (clipped[-self.top_k:] + self.epsilon).rsqrt()
            W = (vectors * gains.unsqueeze(0)) @ vectors.T
            W = (W + W.T) * .5
            target_variance = clipped * gains.square()
            retained_trace = clipped[-self.top_k:].sum()
            rank = self.top_k
        else:
            gains = torch.ones_like(clipped)
            W = torch.eye(self.dim, dtype=torch.float64)
            target_variance = clipped
            retained_trace = clipped.sum()
            rank = self.dim
        if not bool(torch.isfinite(W).all()):
            raise FloatingPointError('Nonfinite ablation transform')
        trace = float(clipped.sum())
        diagnostics.update(
            gain_min=float(gains.min()), gain_max=float(gains.max()),
            gain_mean=float(gains.mean()),
            # Legacy names now describe the actual selected target variance;
            # residual_only intentionally has no variance softening.
            softened_variance_min=float(target_variance.min()),
            softened_variance_max=float(target_variance.max()),
            transform_rank=rank,
            retained_residual_variance_fraction=(float(retained_trace) / trace if trace > 0 else 0.),
            output_cov_trace=float(target_variance.sum()),
        )
        return A, W, diagnostics
