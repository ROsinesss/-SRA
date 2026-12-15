"""Shared dynamics for fast-EMA self-distillation; code time runs noise to data."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def ema_decay(step):
    """One-based optimizer step; applied after the student optimizer update."""
    if step < 1:
        raise ValueError('EMA step must be positive')
    return min(.999, (1. + step)/(10. + step))


def warmup(step, steps=200):
    """Linear global alignment multiplier, full strength at step 200."""
    if step < 1 or steps < 1:
        raise ValueError('Invalid warmup step')
    return min(1., step/steps)


def paired_inputs(clean, noise, student_t):
    """Same clean latent/noise; noise-time sigma_teacher=.1*sigma_student."""
    if clean.shape != noise.shape or student_t.shape != (len(clean),):
        raise ValueError('Invalid paired input shapes')
    teacher_t = .9 + .1*student_t
    expand = (len(clean),) + (1,)*(clean.ndim-1)
    s, t = student_t.reshape(expand), teacher_t.reshape(expand)
    return ((1-s)*noise+s*clean, (1-t)*noise+t*clean, teacher_t,
            (1-student_t) > .25)


@torch.no_grad()
def update_teacher(teacher, student, step):
    beta = ema_decay(step)
    student_params, teacher_params = dict(student.named_parameters()), dict(teacher.named_parameters())
    if student_params.keys() != teacher_params.keys():
        raise ValueError('Teacher/student parameter mismatch')
    for name, value in teacher_params.items():
        value.lerp_(student_params[name].detach(), 1-beta)
    student_buffers = dict(student.named_buffers())
    for name, value in teacher.named_buffers():
        value.copy_(student_buffers[name])
    return beta


def center(features):
    h = features.detach().double()
    return h-h.mean(dim=1, keepdim=True)


@torch.no_grad()
def patch_energy_weights(residual):
    """Pre-whitening energy; not a semantic foreground segmentation."""
    energy = residual.detach().double().norm(dim=-1)
    return (energy/(energy.mean(dim=1, keepdim=True)+1e-6)).clamp(0., 2.).float()


def weighted_alignment(projected, target, weights, mask, loss):
    """Full B*N mean: gated images stay zero, without active-count rescaling."""
    if projected.shape != target.shape or weights.shape != projected.shape[:2]:
        raise ValueError('Alignment shape mismatch')
    if mask.shape != (len(projected),):
        raise ValueError('Gate shape mismatch')
    p, t = projected.float(), target.detach().float()
    if loss == 'cosine':
        per_patch = 1-F.cosine_similarity(p, t, dim=-1, eps=1e-6)
    elif loss == 'smooth_l1':
        per_patch = F.smooth_l1_loss(p, t, beta=.05, reduction='none').mean(dim=-1)
    else:
        raise ValueError(loss)
    return (per_patch*weights.detach().float()*mask.detach().float()[:, None]).mean()


class ResidualTarget(torch.nn.Module):
    """Online joint moments -> ridge residual -> additive-epsilon soft whitening.

    A is refreshed before W from the same joint moments. Deriving Sigma_RR
    algebraically avoids mixing residual covariances formed with different A.
    No per-token normalization follows W. Shrinkage does not make Cov(T)=I.
    """
    def __init__(self, dim=768, decay=.95, ridge_relative=.01, epsilon=.05):
        super().__init__()
        if not (0 <= decay < 1 and ridge_relative > 0 and epsilon > 0):
            raise ValueError('Invalid residual statistics settings')
        self.decay, self.ridge_relative, self.epsilon = decay, ridge_relative, epsilon
        for name in ('ss', 'sd', 'dd', 'A', 'W'):
            self.register_buffer(name, torch.zeros(dim, dim, dtype=torch.float64))
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))
        self.register_buffer('ready', torch.zeros((), dtype=torch.bool))
        self.register_buffer('refresh_step', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def moments(self, shallow, deep):
        s, d = center(shallow).flatten(0, 1), center(deep).flatten(0, 1)
        if s.shape != d.shape or s.shape[1] != len(self.ss):
            raise ValueError('Invalid teacher token shapes')
        return (s.T@s, s.T@d, d.T@d), len(s)

    @torch.no_grad()
    def update(self, sums, count):
        if count <= 0:
            raise ValueError('No teacher tokens')
        for name, total in zip(('ss', 'sd', 'dd'), sums):
            moment = total/count
            if not torch.isfinite(moment).all():
                raise FloatingPointError('Nonfinite teacher covariance')
            dest = getattr(self, name)
            if self.updates.item() == 0:
                dest.copy_(moment)
            else:
                dest.lerp_(moment, 1-self.decay)
        self.updates.add_(1)

    @torch.no_grad()
    def refresh(self, step):
        if self.updates.item() == 0:
            raise ValueError('No statistics collected')
        dim = len(self.ss)
        eye = torch.eye(dim, device=self.ss.device, dtype=torch.float64)
        ss, dd = (self.ss+self.ss.T)/2, (self.dd+self.dd.T)/2
        ridge = self.ridge_relative*(ss.trace()/dim).clamp_min(1e-12)
        A = torch.linalg.solve(ss+ridge*eye, self.sd)
        rr = dd-self.sd.T@A-A.T@self.sd+A.T@ss@A
        rr = (rr+rr.T)/2
        values, vectors = torch.linalg.eigh(rr)
        if values.min() < -1e-6*(dd.trace()/dim).clamp_min(1e-12):
            raise FloatingPointError('Non-PSD residual covariance')
        values = values.clamp_min(0.)
        W = (vectors*(values+self.epsilon).rsqrt()[None, :])@vectors.T
        if not torch.isfinite(A).all() or not torch.isfinite(W).all():
            raise FloatingPointError('Nonfinite residual transform')
        self.A.copy_(A); self.W.copy_(W); self.ready.fill_(True)
        self.refresh_step.fill_(step)
        return dict(step=step, updates=int(self.updates), ridge=float(ridge), epsilon=self.epsilon,
                    deep_trace=float(dd.trace()), residual_trace=float(values.sum()),
                    residual_fraction=float(values.sum()/dd.trace().clamp_min(1e-12)),
                    residual_eigen_min=float(values.min()), residual_eigen_max=float(values.max()),
                    transformed_eigen_min=float((values/(values+self.epsilon)).min()),
                    transformed_eigen_max=float((values/(values+self.epsilon)).max()))

    @torch.no_grad()
    def target(self, shallow, deep):
        if not self.ready.item():
            raise RuntimeError('Residual statistics not ready')
        residual = center(deep)-center(shallow)@self.A
        weights = patch_energy_weights(residual)
        target = (residual@self.W).float()
        if not torch.isfinite(target).all():
            raise FloatingPointError('Nonfinite teacher target')
        return target, weights
