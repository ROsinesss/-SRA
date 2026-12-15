"""Detached, global-batch residual moments and symmetric soft ZCA targets.

Inputs are already centered over the spatial-token axis, independently per
image.  Moments count every token and aggregate *all* microbatches before one
EMA update.  A target uses only transforms from completed optimizer steps.
"""
from __future__ import annotations

import math

import torch


def _finite(name, value):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"Nonfinite {name}")
    return value


def _sym(value):
    return (value + value.T) * .5


class OnlineResidual:
    """Online ridge residual followed by symmetric, regularized ZCA.

    ``begin_step`` and ``end_step`` delimit a whole optimizer/global-batch
    update, not a microbatch.  Checkpoints are allowed only at those boundaries.
    ``ridge`` multiplies mean shallow variance; ``epsilon`` is an absolute
    covariance-unit soft-whitening floor.  Soft whitening does NOT promise
    unit variance: its eigenvalues become lambda / (lambda + epsilon).
    """

    VERSION = 1

    def __init__(self, dim=768, decay=.95, refresh=50, ridge=.01,
                 epsilon=.05, device="cpu"):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer")
        if isinstance(refresh, bool) or not isinstance(refresh, int) or refresh < 1:
            raise ValueError("refresh must be a positive integer")
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("decay must lie in [0, 1)")
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.dim, self.decay, self.refresh = dim, float(decay), refresh
        self.ridge, self.epsilon = float(ridge), float(epsilon)
        self.device = torch.device(device)
        self.ss = torch.zeros(dim, dim, dtype=torch.float64)
        self.sd = torch.zeros_like(self.ss)
        self.dd = torch.zeros_like(self.ss)
        self.A = torch.zeros_like(self.ss)
        self.W = torch.zeros_like(self.ss)
        self._cache_transforms()
        self.updates = 0
        self.refresh_step = 0
        self.ready = False
        self.total_tokens = 0
        self.last_tokens = 0
        self._diagnostics = {}
        self._pending = None

    def _config(self):
        # Device is deliberately not identity: CPU/GPU resume is supported.
        return dict(dim=self.dim, decay=self.decay, refresh=self.refresh,
                    ridge=self.ridge, epsilon=self.epsilon)

    def _cache_transforms(self):
        self._A_device = self.A.to(device=self.device, dtype=torch.float32)
        self._W_device = self.W.to(device=self.device, dtype=torch.float32)
        # Canonicalize e.g. requested ``cuda`` to actual ``cuda:0`` so input
        # checks work for either form of the caller's device argument.
        self.device = self._A_device.device

    def _inputs(self, cs, cd):
        if (not isinstance(cs, torch.Tensor) or not isinstance(cd, torch.Tensor)
                or cs.ndim != 3 or cs.shape != cd.shape
                or cs.shape[-1] != self.dim or cs.numel() == 0
                or not cs.is_floating_point() or not cd.is_floating_point()):
            raise ValueError("Expected matching, nonempty floating [B,N,D] features")
        if cs.device != self.device or cd.device != self.device:
            raise ValueError(f"Feature device must equal moments device {self.device}")
        _finite("shallow features", cs)
        _finite("deep features", cd)

    @torch.no_grad()
    def begin_step(self):
        if self._pending is not None:
            raise RuntimeError("Previous global-batch step has not ended")
        zero = torch.zeros(self.dim, self.dim, dtype=torch.float64, device=self.device)
        self._pending = dict(ss=zero, sd=torch.zeros_like(zero),
                             dd=torch.zeros_like(zero), tokens=0)

    @torch.no_grad()
    def observe(self, cs, cd):
        if self._pending is None:
            raise RuntimeError("Call begin_step before observing microbatches")
        self._inputs(cs, cd)
        shallow = cs.detach().reshape(-1, self.dim).to(dtype=torch.float64)
        deep = cd.detach().reshape(-1, self.dim).to(dtype=torch.float64)
        self._pending["ss"].add_(shallow.T @ shallow)
        self._pending["sd"].add_(shallow.T @ deep)
        self._pending["dd"].add_(deep.T @ deep)
        self._pending["tokens"] += len(shallow)

    @torch.no_grad()
    def target(self, cs, cd):
        self._inputs(cs, cd)
        if not self.ready:
            return torch.zeros_like(cd)
        # Explicit FP32 avoids autocast-dependent whitening coordinates.
        with torch.autocast(device_type=self.device.type, enabled=False):
            residual = cd.detach().float() - cs.detach().float() @ self._A_device
            target = residual @ self._W_device
        return _finite("residual target", target)

    def _solve(self, ss, sd, dd, step):
        eye = torch.eye(self.dim, dtype=torch.float64)
        shallow_trace = float(torch.trace(ss))
        deep_trace = float(torch.trace(dd))
        if shallow_trace <= 0 or deep_trace < 0:
            raise FloatingPointError("Degenerate or invalid feature covariance")
        ridge_actual = self.ridge * shallow_trace / self.dim
        regularized = _sym(ss) + ridge_actual * eye
        chol, info = torch.linalg.cholesky_ex(regularized, check_errors=False)
        if int(info) != 0:
            raise FloatingPointError("Regularized shallow covariance is not positive definite")
        A = _finite("ridge map", torch.cholesky_solve(sd, chol))
        residual = _sym(dd - sd.T @ A - A.T @ sd + A.T @ ss @ A)
        values, vectors = torch.linalg.eigh(_finite("residual covariance", residual))
        _finite("residual eigenvalues", values)
        _finite("residual eigenvectors", vectors)
        # Cancellation in covariance algebra can yield roundoff-scale negatives.
        tolerance = 1e-8 * max(float(values.abs().max()), deep_trace / self.dim, 1e-12)
        if float(values.min()) < -tolerance:
            raise FloatingPointError(
                f"Residual covariance has significantly negative eigenvalue "
                f"{float(values.min()):.6g} (tolerance {tolerance:.6g})")
        clipped = values.clamp_min(0)
        gains = (clipped + self.epsilon).rsqrt()
        W = _sym((vectors * gains.unsqueeze(0)) @ vectors.T)
        _finite("symmetric soft ZCA", W)
        diagnostics = dict(
            refresh_step=int(step), ridge_actual=ridge_actual,
            shallow_trace=shallow_trace, deep_trace=deep_trace,
            residual_trace=float(clipped.sum()),
            residual_trace_ratio=(float(clipped.sum()) / deep_trace if deep_trace > 0 else None),
            residual_eigenvalue_min=float(values.min()),
            residual_eigenvalue_max=float(values.max()),
            negative_eigenvalue_tolerance=tolerance,
            clipped_negative_eigenvalues=int((values < 0).sum()),
            gain_min=float(gains.min()), gain_max=float(gains.max()),
            gain_mean=float(gains.mean()),
            softened_variance_min=float((clipped / (clipped + self.epsilon)).min()),
            softened_variance_max=float((clipped / (clipped + self.epsilon)).max()),
        )
        return A, W, diagnostics

    @torch.no_grad()
    def end_step(self, step):
        if (isinstance(step, bool) or not isinstance(step, int)
                or step != self.updates + 1):
            raise ValueError("step must be the next consecutive one-based global update")
        if self._pending is None or self._pending["tokens"] <= 0:
            raise RuntimeError("Cannot end a global batch without observations")
        count = self._pending["tokens"]
        batch = {key: _finite(f"batch {key}", self._pending[key].cpu() / count)
                 for key in ("ss", "sd", "dd")}
        updated = {}
        for key in ("ss", "sd", "dd"):
            value = (batch[key] if self.updates == 0 else
                     self.decay * getattr(self, key) + (1 - self.decay) * batch[key])
            updated[key] = _finite(f"EMA {key}", _sym(value) if key != "sd" else value)
        refresh_now = step == 1 or step % self.refresh == 0
        solved = self._solve(**updated, step=step) if refresh_now else None
        # Commit only after validation/solve succeeds.
        self.ss, self.sd, self.dd = updated["ss"], updated["sd"], updated["dd"]
        self.updates = step
        self.total_tokens += count
        self.last_tokens = count
        if solved is not None:
            self.A, self.W, self._diagnostics = solved
            self.refresh_step = step
            self.ready = True
            self._cache_transforms()
        self._pending = None
        return self.summary()

    def summary(self):
        result = dict(ready=bool(self.ready), updates=int(self.updates),
                      refresh_step=int(self.refresh_step), total_tokens=int(self.total_tokens),
                      last_tokens=int(self.last_tokens), config=self._config(),
                      diagnostics_scope="last transform refresh, not necessarily current EMA step")
        result.update(self._diagnostics)
        return result

    def state_dict(self):
        if self._pending is not None:
            raise RuntimeError("Residual checkpoints require a completed global-batch boundary")
        return dict(version=self.VERSION, config=self._config(),
                    updates=self.updates, refresh_step=self.refresh_step, ready=self.ready,
                    total_tokens=self.total_tokens, last_tokens=self.last_tokens,
                    diagnostics=dict(self._diagnostics),
                    **{key: getattr(self, key).clone() for key in ("ss", "sd", "dd", "A", "W")})

    @torch.no_grad()
    def load_state_dict(self, state):
        if self._pending is not None:
            raise RuntimeError("Cannot restore during a pending global batch")
        expected = {"version", "config", "updates", "refresh_step", "ready", "total_tokens",
                    "last_tokens", "diagnostics", "ss", "sd", "dd", "A", "W"}
        if (not isinstance(state, dict) or set(state) != expected
                or state["version"] != self.VERSION or state["config"] != self._config()):
            raise ValueError("Residual checkpoint schema/configuration mismatch")
        for key in ("updates", "refresh_step", "total_tokens", "last_tokens"):
            if isinstance(state[key], bool) or not isinstance(state[key], int) or state[key] < 0:
                raise ValueError(f"Invalid residual checkpoint counter {key}")
        if (not isinstance(state["ready"], bool)
                or state["ready"] != (state["updates"] > 0)
                or state["refresh_step"] > state["updates"]
                or state["refresh_step"] != (0 if not state["ready"] else
                   max(1, state["updates"] // self.refresh * self.refresh))):
            raise ValueError("Inconsistent residual checkpoint refresh counters")
        diagnostics = state["diagnostics"]
        if not isinstance(diagnostics, dict):
            raise ValueError("Invalid residual diagnostics")
        for key, value in diagnostics.items():
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value)):
                raise ValueError(f"Invalid residual diagnostic {key}")
        if state["ready"] and diagnostics.get("refresh_step") != state["refresh_step"]:
            raise ValueError("Residual diagnostic refresh does not match state")
        tensors = {}
        for key in ("ss", "sd", "dd", "A", "W"):
            value = state[key]
            if (not isinstance(value, torch.Tensor) or value.shape != (self.dim, self.dim)
                    or value.dtype != torch.float64):
                raise ValueError(f"Invalid residual checkpoint tensor {key}")
            tensors[key] = _finite(f"restored {key}", value.detach().cpu().clone())
        for key in ("ss", "dd", "W"):
            if not torch.allclose(tensors[key], tensors[key].T, rtol=1e-10, atol=1e-12):
                raise ValueError(f"Restored {key} is not symmetric")
        for key, value in tensors.items():
            setattr(self, key, value)
        for key in ("updates", "refresh_step", "ready", "total_tokens", "last_tokens"):
            setattr(self, key, state[key])
        self._diagnostics = dict(diagnostics)
        self._cache_transforms()
        return self
