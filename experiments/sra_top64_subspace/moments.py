"""Unchanged Top-64 targets plus a differentiable ambient-space projector."""
from __future__ import annotations

import torch

from experiments.sra_residual_ablation.moments import OnlineResidual as Top64Residual


PROJECTION_POLICY = 'student P(h) @ Q; Q=range(W); original coordinates; no rescaling'


class OnlineResidual(Top64Residual):
    """Refresh and persist Q together with the previous-completed teacher W.

    A/W and all covariance updates are inherited without changes.  Q projects
    the student, not the teacher target, and is never learned.  In particular,
    ``project`` must remain outside ``no_grad`` so gradients reach the head
    and backbone through the retained subspace.
    """

    VERSION = 3

    def __init__(self, dim=768, decay=.95, refresh=50, ridge=.01,
                 epsilon=.05, device='cpu', top_k=None):
        super().__init__('top64', dim=dim, decay=decay, refresh=refresh,
                         ridge=ridge, epsilon=epsilon, device=device, top_k=top_k)

    def _config(self):
        return dict(super()._config(), student_projection=PROJECTION_POLICY)

    def _cache_transforms(self):
        super()._cache_transforms()
        # The parent constructor calls this before it creates ``ready``.
        if not getattr(self, 'ready', False):
            self.Q = torch.zeros_like(self.W)
        elif self.top_k == self.dim:
            self.Q = torch.eye(self.dim, dtype=torch.float64)
        else:
            # W has exactly K positive eigenvalues and zero gain elsewhere.
            # Its range is the same retained eigenspace used by the old target.
            _, vectors = torch.linalg.eigh(self.W)
            basis = vectors[:, -self.top_k:]
            self.Q = basis @ basis.T
            self.Q = (self.Q + self.Q.T) * .5
        self._Q_device = self.Q.to(device=self.device, dtype=torch.float32)
        self._projection_error = float((self.Q @ self.Q-self.Q).abs().max())

    def project(self, value):
        """Project FP32 student outputs while retaining their autograd path."""
        if (not isinstance(value, torch.Tensor) or value.ndim != 3
                or value.shape[-1] != self.dim or value.numel() == 0
                or not value.is_floating_point() or value.device != self.device):
            raise ValueError('Expected student floating [B,N,D] on moments device')
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError('Nonfinite student projection input')
        with torch.autocast(device_type=self.device.type, enabled=False):
            result = value.float() @ self._Q_device
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError('Nonfinite projected student output')
        return result

    def summary(self):
        return dict(super().summary(), student_projection_rank=self.top_k if self.ready else 0,
                    student_projection_refresh_step=self.refresh_step,
                    projection_idempotence_error=self._projection_error)

    def state_dict(self):
        return dict(super().state_dict(), Q=self.Q.clone())

    @torch.no_grad()
    def load_state_dict(self, state):
        if not isinstance(state, dict) or 'Q' not in state:
            raise ValueError('Subspace checkpoint requires its persisted Q')
        q = state['Q']
        if (not isinstance(q, torch.Tensor) or q.shape != (self.dim, self.dim)
                or q.dtype != torch.float64 or not bool(torch.isfinite(q).all())):
            raise ValueError('Invalid subspace checkpoint Q')
        q = q.detach().cpu().clone()
        ready = state.get('ready')
        rank = self.top_k if ready is True else 0
        if (not torch.allclose(q, q.T, rtol=1e-10, atol=1e-12)
                or not torch.allclose(q @ q, q, rtol=1e-10, atol=1e-12)
                or abs(float(torch.trace(q))-rank) > 1e-8):
            raise ValueError('Q must be the expected symmetric orthogonal projector')
        w = state.get('W')
        if (not isinstance(w, torch.Tensor) or w.shape != q.shape
                or w.dtype != torch.float64 or not bool(torch.isfinite(w).all())):
            raise ValueError('Invalid subspace checkpoint W')
        w = w.detach().cpu()
        # Relative norm avoids accepting a wrong range merely because W is small.
        scale = max(float(torch.linalg.vector_norm(w)), 1e-30)
        if (float(torch.linalg.vector_norm(q @ w-w)) > 1e-9 * scale
                or float(torch.linalg.vector_norm(w @ q-w)) > 1e-9 * scale):
            raise ValueError('Persisted Q and teacher W use different subspaces')
        without_q = {key: value for key, value in state.items() if key != 'Q'}
        super().load_state_dict(without_q)
        # Restore the saved matrix verbatim rather than re-diagonalizing on
        # resume; CPU/GPU cached multiplication is then bitwise reproducible.
        self.Q = q
        self._Q_device = self.Q.to(device=self.device, dtype=torch.float32)
        self._projection_error = float((self.Q @ self.Q-self.Q).abs().max())
        return self
