"""Deterministic, fixed-input SRA feature probes.

These are descriptive diagnostics, not generation-quality estimators.  The
native pretrained SiT clock is ``r=1-sigma`` and its velocity target is
``clean-noise``.  Probes deliberately bypass stochastic training-time label
dropout: any desired unconditional labels must already be in ``labels``.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Mapping

import torch
import torch.nn.functional as F


@contextmanager
def evaluation_modes(*models):
    """Restore every submodule's original flag, including mixed train modes."""
    modules = {id(module): module for model in models for module in model.modules()}
    flags = [(module, module.training) for module in modules.values()]
    try:
        for model in models:
            model.eval()
        yield
    finally:
        # Calling model.train(old_flag) would destroy mixed submodule modes.
        for module, flag in flags:
            module.training = flag


def paired_features(model, teacher, clean, labels, noise, sigma, delta):
    """Extract paired native features without hidden RNG draws.

    Student gradients are allowed so callers may fit the projector while
    freezing its backbone.  The teacher always runs under ``no_grad``.  For
    a pure observation call, wrap this function in ``torch.no_grad``.
    All feature layers are zero-indexed: student h2 and teacher h7.
    """
    if clean.ndim != 4 or not len(clean) or noise.shape != clean.shape or labels.shape != (len(clean),):
        raise ValueError('Invalid clean/noise/labels batch shape')
    if not clean.is_floating_point() or clean.dtype != noise.dtype or clean.device != noise.device:
        raise ValueError('Clean and noise must have the same floating dtype/device')
    if labels.device != clean.device:
        raise ValueError('Labels and latents must share a device')
    sigma = torch.as_tensor(sigma, device=clean.device, dtype=clean.dtype)
    delta = torch.as_tensor(delta, device=clean.device, dtype=clean.dtype)
    if sigma.shape != (len(clean),) or delta.shape not in ((), sigma.shape):
        raise ValueError('Sigma must have shape [B]; delta must be scalar or [B]')
    if not bool(torch.isfinite(clean).all() and torch.isfinite(noise).all()):
        raise FloatingPointError('Nonfinite probe inputs')
    if not bool(torch.isfinite(sigma).all() and torch.isfinite(delta).all()):
        raise FloatingPointError('Nonfinite probe times')
    if not bool(((sigma >= 0) & (sigma <= 1)).all()):
        raise ValueError('Student sigma is outside [0,1]')
    if not bool(((delta >= 0) & (delta <= .2 + 1e-7)).all()):
        raise ValueError('Teacher offset is outside [0,.2]')
    if len(model.blocks) < 8 or len(teacher.blocks) < 8:
        raise ValueError('The h2/h7 probe needs at least eight SiT blocks')
    teacher_sigma = (sigma-delta).clamp(0, 1)
    shape = (len(clean),) + (1,)*(clean.ndim-1)
    student_input = (1-sigma.reshape(shape))*clean + sigma.reshape(shape)*noise
    teacher_input = (1-teacher_sigma.reshape(shape))*clean + teacher_sigma.reshape(shape)*noise
    captured = {}

    def capture(name):
        def hook(_module, _inputs, output):
            captured[name] = output
        return hook

    hooks = [model.blocks[2].register_forward_hook(capture('student_raw')),
             model.blocks[7].register_forward_hook(capture('student_deep'))]
    try:
        with evaluation_modes(model, teacher):
            velocity, raw, observed_labels = model(student_input, 1-sigma, labels, ad=3)
            if not torch.equal(observed_labels, labels):
                raise RuntimeError('A probe unexpectedly changed student class labels')
            if not torch.equal(raw, captured['student_raw']):
                raise RuntimeError('Student eval return is not the raw third-block feature')
            student_raw = captured['student_raw']
            student_deep = captured['student_deep']
            projected = model.ap_head(student_raw)
            with torch.no_grad():
                teacher_velocity, target, teacher_labels = teacher(
                    teacher_input, 1-teacher_sigma, labels, ad=8)
            if not torch.equal(teacher_labels, labels):
                raise RuntimeError('A probe unexpectedly changed teacher class labels')
    finally:
        for hook in hooks:
            hook.remove()
    return dict(student_raw=student_raw, student_deep=student_deep,
                projected=projected, teacher_raw=target, velocity=velocity,
                teacher_velocity=teacher_velocity, velocity_target=clean-noise)


def _finite_tensor(value, name):
    value = value.detach().to(device='cpu', dtype=torch.float64)
    if value.numel() == 0 or not bool(torch.isfinite(value).all()):
        raise FloatingPointError('Empty or nonfinite '+name)
    return value


def feature_stats(prediction, target, beta=.05):
    """Token-wise scale/direction diagnostics, with an exact MSE decomposition.

    Spatial variance is the mean squared departure from each image's spatial
    mean (population variance, not a covariance fitted across images).  Cosine
    excludes pairs containing zero-length tokens and explicitly reports their
    frequency.  The MSE decomposition includes these tokens with cosine zero.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Feature tensors must have identical [B,N,D] shapes')
    if beta <= 0:
        raise ValueError('Smooth-L1 beta must be positive')
    prediction = _finite_tensor(prediction, 'prediction')
    target = _finite_tensor(target, 'target')
    dim = prediction.shape[-1]
    pn = torch.linalg.vector_norm(prediction, dim=-1)
    tn = torch.linalg.vector_norm(target, dim=-1)
    valid = (pn > 1e-12) & (tn > 1e-12)
    cosine = (prediction*target).sum(-1)/(pn*tn).clamp_min(1e-24)
    cosine = torch.where(valid, cosine.clamp(-1, 1), torch.zeros_like(cosine))
    normalized_prediction = prediction/pn.clamp_min(1e-12).unsqueeze(-1)
    normalized_target = target/tn.clamp_min(1e-12).unsqueeze(-1)
    radial_mse = ((pn-tn).square()/dim).mean()
    angular_mse = (2*pn*tn*(1-cosine)/dim).mean()
    mse = (prediction-target).square().mean()
    target_norm = float(tn.mean())
    return dict(
        smooth_l1=float(F.smooth_l1_loss(prediction, target, beta=beta)),
        mse=float(mse), radial_mse=float(radial_mse), angular_mse=float(angular_mse),
        mse_decomposition_abs_error=float((mse-radial_mse-angular_mse).abs()),
        cosine_mean=float(cosine[valid].mean()) if bool(valid.any()) else None,
        cosine_valid_fraction=float(valid.double().mean()),
        normalized_mse=float((normalized_prediction-normalized_target).square().mean()),
        prediction_token_norm_mean=float(pn.mean()), target_token_norm_mean=target_norm,
        token_norm_ratio=float(pn.mean())/target_norm if target_norm > 1e-12 else None,
        prediction_rms=float(prediction.square().mean().sqrt()),
        target_rms=float(target.square().mean().sqrt()),
        prediction_spatial_variance=float((prediction-prediction.mean(1, keepdim=True)).square().mean()),
        target_spatial_variance=float((target-target.mean(1, keepdim=True)).square().mean()),
        prediction_zero_token_fraction=float((pn <= 1e-12).double().mean()),
        target_zero_token_fraction=float((tn <= 1e-12).double().mean()),
    )


def drift_metrics(current, previous):
    """Fixed-input changes; zero-reference relative norms are undefined, not 0."""
    if current.shape != previous.shape or current.ndim < 2:
        raise ValueError('Drift inputs must have identical shapes with >=2 dimensions')
    current = _finite_tensor(current, 'current drift tensor')
    previous = _finite_tensor(previous, 'previous drift tensor')
    flat_current = current.reshape(len(current), -1)
    flat_previous = previous.reshape(len(previous), -1)
    cn = torch.linalg.vector_norm(flat_current, dim=-1)
    pn = torch.linalg.vector_norm(flat_previous, dim=-1)
    valid = (cn > 1e-12) & (pn > 1e-12)
    cosine = (flat_current*flat_previous).sum(-1)/(cn*pn).clamp_min(1e-24)
    cosine = cosine.clamp(-1, 1)
    base = float(previous.square().sum().sqrt())
    now = float(current.square().sum().sqrt())
    result = dict(
        relative_l2=float((current-previous).square().sum().sqrt())/base if base > 1e-12 else None,
        rms_change=float((current-previous).square().mean().sqrt()),
        norm_ratio=now/base if base > 1e-12 else None,
        cosine_mean=float(cosine[valid].mean()) if bool(valid.any()) else None,
        angle_degrees_mean=float(torch.rad2deg(torch.acos(cosine[valid])).mean()) if bool(valid.any()) else None,
        cosine_valid_fraction=float(valid.double().mean()),
        current_zero_example_fraction=float((cn <= 1e-12).double().mean()),
        previous_zero_example_fraction=float((pn <= 1e-12).double().mean()),
    )
    if current.ndim == 3:
        token = feature_stats(current, previous)
        result.update(token_cosine_mean=token['cosine_mean'],
                      token_norm_ratio=token['token_norm_ratio'],
                      token_radial_mse=token['radial_mse'],
                      token_angular_mse=token['angular_mse'])
    return result


def evaluate_probe(model, teacher, batches: Iterable[Mapping], previous=None):
    """Return JSON-ready metrics and CPU fixed-input reference tensors.

    Each batch has ``clean``, ``labels``, ``noise``, ``sigma``, ``delta`` and
    optional ``bin`` (one descriptive noise-bin label for that whole batch).
    Input order must remain fixed when supplying a previous reference.  Equal
    weighting is by examples/tokens, never by the number of microbatches.
    """
    device = next(model.parameters()).device
    collected = {}
    bins = []
    with torch.no_grad():
        for batch in batches:
            values = paired_features(model, teacher,
                batch['clean'].to(device=device, dtype=torch.float32),
                batch['labels'].to(device=device, dtype=torch.long),
                batch['noise'].to(device=device, dtype=torch.float32),
                torch.as_tensor(batch['sigma'], device=device, dtype=torch.float32),
                torch.as_tensor(batch['delta'], device=device, dtype=torch.float32))
            count = len(values['velocity'])
            bins.extend([str(batch.get('bin', 'all'))]*count)
            for name, value in values.items():
                collected.setdefault(name, []).append(value.detach().cpu())
    if not bins:
        raise ValueError('A fixed probe cannot be empty')
    full = {name: torch.cat(chunks) for name, chunks in collected.items()}
    token_count = full['teacher_raw'].shape[1]
    reference_tokens = min(16, token_count)
    token_indices = (torch.linspace(0, token_count-1, reference_tokens)
                     .round().long())
    feature_names = ('student_raw', 'student_deep', 'projected', 'teacher_raw')
    # Measurement uses every token; only between-probe drift is token-thinned.
    # Clone prevents a compact reference from retaining full tensor storage.
    reference = {name: (value[:, token_indices].clone() if name in feature_names else value)
                 for name, value in full.items()}
    reference['bin_labels'] = bins

    def summarize(indices):
        current = {name: value[indices] for name, value in full.items()}
        report = dict(examples=len(indices),
            alignment=feature_stats(current['projected'], current['teacher_raw']),
            raw_h2_to_teacher_h7=feature_stats(current['student_raw'], current['teacher_raw']),
            student_h7_to_teacher_h7=feature_stats(current['student_deep'], current['teacher_raw']),
            velocity_mse=float((current['velocity'].double()-current['velocity_target'].double()).square().mean()),
            teacher_velocity_mse_lower_noise=float((current['teacher_velocity'].double()-current['velocity_target'].double()).square().mean()))
        if previous is not None:
            report['drift_from_previous'] = {name: drift_metrics(value[indices], previous[name][indices])
                for name, value in reference.items() if name not in ('bin_labels', 'velocity_target')}
        return report

    if previous is not None:
        if previous.get('bin_labels') != bins:
            raise ValueError('Previous probe ordering/bin labels differ')
        for name, tensor in reference.items():
            if name != 'bin_labels' and (name not in previous or previous[name].shape != tensor.shape):
                raise ValueError('Previous probe tensor shape differs: '+name)
        if not torch.equal(previous['velocity_target'], reference['velocity_target']):
            raise ValueError('Previous probe clean/noise pairs differ')
    report = dict(overall=summarize(list(range(len(bins)))), by_bin={},
                  reference_tokens=reference_tokens,
                  reference_token_indices=token_indices.tolist(),
                  drift_scope='feature drift uses fixed evenly spaced token subset; velocity drift uses full output',
                  feature_measurement_scope='all spatial tokens')
    for label in dict.fromkeys(bins):
        indices = [index for index, value in enumerate(bins) if value == label]
        report['by_bin'][label] = summarize(indices)
    return report, reference
