"""Non-short-circuiting observations for the mature-source mapping gate.

This module does not change the production gate or its tolerances.  In
particular, a small aggregate error does not override a failed elementwise
``isclose`` check.  Optional frequency harmonization is a temporary change to
the legacy instance only, and remains a separately reported diagnostic case.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch


RELATIVE_L2_LIMIT = 2e-5
FORWARD_ORDER = (
    'patch_output', 'time_output', 'class_embedding', 'preblock_x', 'condition',
    *(f'h{index}' for index in range(12)), 'velocity4',
)


def _finite_scalar(value):
    """Use JSON null, never a nonstandard NaN/Infinity numeric literal."""
    value = float(value)
    return value if math.isfinite(value) else None


def _index(flat_index, shape):
    remainder = int(flat_index)
    indices = []
    for extent in reversed(shape):
        indices.append(remainder % extent)
        remainder //= extent
    return list(reversed(indices))


def tensor_metrics(a, b, atol=1e-4, rtol=1e-4):
    """Return the original gate's FP32 verdict plus scale-aware diagnostics.

    ``a`` is the reference; ``b`` is the candidate.  PyTorch's ``isclose(a,b)``
    uses ``atol + rtol*abs(b)``.  The strict verdict also retains the original
    FP32 ``norm(a-b)/clamp_min(norm(a),1e-12) <= 2e-5`` condition.  FP64 metrics
    are descriptive only and cannot turn a strict mismatch into a match.

    Shape, type, empty and nonfinite failures are non-raising ``FAIL`` records,
    so callers can finish all other observations and save a strict JSON report.
    """
    result = dict(status='FAIL', strict_match=False, bit_identical=False,
                  atol=_finite_scalar(atol), rtol=_finite_scalar(rtol),
                  relative_l2_limit=RELATIVE_L2_LIMIT)
    if (result['atol'] is None or result['rtol'] is None
            or result['atol'] < 0 or result['rtol'] < 0):
        return dict(result, reason='invalid_tolerance')
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        return dict(result, reason='not_two_tensors', reference_type=type(a).__name__,
                    candidate_type=type(b).__name__)
    result.update(reference_shape=list(a.shape), candidate_shape=list(b.shape),
                  reference_dtype=str(a.dtype), candidate_dtype=str(b.dtype))
    if a.shape != b.shape:
        return dict(result, reason='shape_mismatch')
    if a.is_complex() or b.is_complex():
        return dict(result, reason='unsupported_complex_tensor')
    if not a.numel():
        return dict(result, reason='empty_tensor', elements=0)
    try:
        acpu = a.detach().cpu().contiguous()
        bcpu = b.detach().cpu().contiguous()
        bit_identical = (acpu.dtype == bcpu.dtype
            and torch.equal(acpu.reshape(-1).view(torch.uint8),
                            bcpu.reshape(-1).view(torch.uint8)))
        # Do not replace this conversion or the following norms with FP64:
        # they are the production _difference() acceptance computation.
        af, bf = acpu.float(), bcpu.float()
    except (RuntimeError, TypeError, ValueError) as error:
        return dict(result, reason='tensor_conversion_failed', error=str(error))
    result.update(elements=af.numel(), bit_identical=bool(bit_identical))
    finite_a, finite_b = torch.isfinite(af), torch.isfinite(bf)
    if not bool(finite_a.all()) or not bool(finite_b.all()):
        nonfinite = ~finite_a | ~finite_b
        first = int(nonfinite.reshape(-1).nonzero()[0].item())
        return dict(result, reason='nonfinite_tensor',
            reference_nonfinite_elements=int((~finite_a).sum()),
            candidate_nonfinite_elements=int((~finite_b).sum()),
            first_nonfinite=dict(flat_index=first, index=_index(first, af.shape),
                reference=str(float(af.reshape(-1)[first])),
                candidate=str(float(bf.reshape(-1)[first]))))

    delta = af-bf
    relative = float(delta.norm()/af.norm().clamp_min(1e-12))
    close = torch.isclose(af, bf, atol=atol, rtol=rtol)
    failed = int((~close).sum())
    relative_passed = math.isfinite(relative) and relative <= RELATIVE_L2_LIMIT
    strict = failed == 0 and relative_passed
    result.update(status='MATCH' if strict else 'MISMATCH', strict_match=strict,
                  max_abs=_finite_scalar(delta.abs().max()),
                  relative_l2=_finite_scalar(relative),
                  relative_l2_is_finite=math.isfinite(relative),
                  relative_l2_passed=relative_passed,
                  isclose_all=failed == 0, failed_elements=failed,
                  failed_fraction=failed/af.numel(), tolerance_reference='candidate')

    # Difference/RMS in double avoid a norm's FP32 accumulation overflow and
    # show scale.  They never change the verdict immediately above.
    ad, bd = af.double(), bf.double()
    error = (ad-bd).abs()
    allowance = float(atol)+float(rtol)*bd.abs()
    ratio = torch.where(allowance > 0, error/allowance,
                        torch.where(error == 0, torch.zeros_like(error),
                                    torch.full_like(error, float('inf'))))
    worst = int(ratio.reshape(-1).argmax())

    def element(flat):
        rat = float(ratio.reshape(-1)[flat])
        return dict(flat_index=flat, index=_index(flat, af.shape),
            reference=_finite_scalar(ad.reshape(-1)[flat]),
            candidate=_finite_scalar(bd.reshape(-1)[flat]),
            abs_error=_finite_scalar(error.reshape(-1)[flat]),
            allowance=_finite_scalar(allowance.reshape(-1)[flat]),
            tolerance_ratio=_finite_scalar(rat),
            tolerance_ratio_is_finite=math.isfinite(rat),
            isclose=bool(close.reshape(-1)[flat]))

    result.update(reference_rms=float(ad.square().mean().sqrt()),
        candidate_rms=float(bd.square().mean().sqrt()),
        rms_error=float(error.square().mean().sqrt()),
        relative_l2_fp64=_finite_scalar((ad-bd).norm()/ad.norm().clamp_min(1e-12)),
        max_tolerance_ratio=_finite_scalar(ratio.reshape(-1)[worst]),
        max_tolerance_ratio_is_finite=bool(torch.isfinite(ratio.reshape(-1)[worst])),
        worst_element=element(worst),
        first_bad=element(int((~close).reshape(-1).nonzero()[0].item())) if failed else None)
    return result


def _restore_instance_attribute(instance, name, had_own, previous):
    if had_own:
        setattr(instance, name, previous)
    elif name in instance.__dict__:
        delattr(instance, name)


@contextmanager
def common_frequency(old, native):
    """Temporarily give only the legacy instance the pinned CPU-freq path.

    The official forward assigns ``timestep_embedding`` on every invocation.
    Its stable ``positional_embedding`` function is therefore used as source;
    the official model itself and the legacy class definition are not patched.
    """
    embedder = old.t_embedder
    name = 'timestep_embedding'
    had_own = name in embedder.__dict__
    previous = embedder.__dict__.get(name)
    setattr(embedder, name, native.t_embedder.positional_embedding)
    try:
        yield
    finally:
        _restore_instance_attribute(embedder, name, had_own, previous)


def capture_forward(model, x, t, y, legacy: bool):
    """Capture one real eval forward, all blocks, without persistent changes.

    Each value is a detached CPU clone.  Hooks are always removed, mixed module
    training flags are restored individually, and the native timestep forward's
    dynamic function attribute is restored even when the forward raises.
    """
    values, handles = {}, []
    modes = [(module, module.training) for module in model.modules()]
    embedder = model.t_embedder
    had_frequency = 'timestep_embedding' in embedder.__dict__
    previous_frequency = embedder.__dict__.get('timestep_embedding')

    def save(name, tuple_first=False):
        def hook(_module, _args, output):
            if tuple_first and isinstance(output, tuple):
                output = output[0]
            values[name] = output.detach().cpu().clone()
        return hook

    def preblock(_module, args):
        values['preblock_x'] = args[0].detach().cpu().clone()
        values['condition'] = args[1].detach().cpu().clone()

    try:
        model.eval()
        handles.append(model.x_embedder.register_forward_hook(save('patch_output')))
        handles.append(model.t_embedder.register_forward_hook(save('time_output')))
        handles.append(model.y_embedder.register_forward_hook(save('class_embedding', True)))
        handles.append(model.blocks[0].register_forward_pre_hook(preblock))
        for index, block in enumerate(model.blocks):
            handles.append(block.register_forward_hook(save(f'h{index}')))
        with torch.no_grad():
            output = model(x, t, y) if legacy else model(x, t, y, ad=3)
        velocity = output[0]
        if velocity.ndim != 4 or velocity.shape[1] != (8 if legacy else 4):
            raise ValueError('Unexpected model velocity shape for mapping diagnostic')
        values['velocity4'] = velocity[:, :4].detach().cpu().clone()
        return values
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes:
            module.training = training
        _restore_instance_attribute(embedder, 'timestep_embedding',
                                    had_frequency, previous_frequency)


def compare_forward(a, b):
    """Compare the full fixed observation list without early termination."""
    rows = []
    for name in FORWARD_ORDER:
        if name not in a or name not in b:
            metrics = dict(status='FAIL', strict_match=False, bit_identical=False,
                           reason='missing_observation', reference_present=name in a,
                           candidate_present=name in b)
        else:
            metrics = tensor_metrics(a[name], b[name])
        rows.append(dict(name=name, **metrics))
    status = ('FAIL' if any(row['status'] == 'FAIL' for row in rows)
              else 'MISMATCH' if any(row['status'] == 'MISMATCH' for row in rows)
              else 'MATCH')
    return dict(status=status, rows=rows,
        first_nonidentical=next((row['name'] for row in rows if not row['bit_identical']), None),
        first_over_tolerance=next((row['name'] for row in rows if row['status'] != 'MATCH'), None),
        bit_identical=all(row['bit_identical'] for row in rows))
