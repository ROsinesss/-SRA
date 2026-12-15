"""Read-only gradient decomposition and discarded one-step Adam counterfactuals.

No training loop, sampling, checkpoint writes, teacher updates or EMA updates.
All branches start from identical weights AND the same inherited Adam state.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import math
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from experiments.sra_cosine_ablation_1k import core as substrate

base, legacy = substrate.base, substrate.legacy
LAMBDAS = (0., .2, .5)
BINS = dict(uniform=(0., 1.), low=(0., .25), mid=(.25, .75), high=(.75, 1.))


def clone_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k:clone_cpu(v) for k,v in value.items()}
    if isinstance(value, list):
        return [clone_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_cpu(v) for v in value)
    return copy.deepcopy(value)


def equal_tree(left, right):
    if torch.is_tensor(left) or torch.is_tensor(right):
        return (torch.is_tensor(left) and torch.is_tensor(right)
                and left.shape == right.shape and left.dtype == right.dtype
                and torch.equal(left.detach().cpu(), right.detach().cpu()))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict) or isinstance(right, dict):
        return (isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys()
                and all(equal_tree(left[k], right[k]) for k in left))
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(equal_tree(a,b) for a,b in zip(left,right)))
    return left == right


@contextmanager
def fixed_labels(model, drop_mask):
    """Keep the training-mode head, but replay the SAME actual label drop."""
    embed = model.y_embedder
    had_override = 'forward' in embed.__dict__
    old_override = embed.__dict__.get('forward')
    forward = embed.forward

    def replay(labels, train, force_drop_ids=None):
        if len(labels) != len(drop_mask):
            raise ValueError('Label mask has a different batch size')
        return forward(labels, train, force_drop_ids=drop_mask.to(labels.device))

    embed.forward = replay
    try:
        yield
    finally:
        if had_override:
            embed.forward = old_override
        else:
            del embed.forward


def _batch(model, batch):
    required = {'x', 'y', 'sigma', 'teacher_sigma', 'noise', 'drop_mask'}
    if not required.issubset(batch):
        raise ValueError('Incomplete explicit paired-noise fixture')
    device = next(model.parameters()).device
    x = batch['x'].to(device=device, dtype=torch.float32)
    noise = batch['noise'].to(device=device, dtype=x.dtype)
    y = batch['y'].to(device=device, dtype=torch.long)
    sigma = batch['sigma'].reshape(-1).to(device=device, dtype=x.dtype)
    teacher_sigma = batch['teacher_sigma'].reshape(-1).to(device=device, dtype=x.dtype)
    mask = batch['drop_mask'].reshape(-1).to(device=device, dtype=torch.bool)
    if (x.ndim != 4 or x.shape != noise.shape or len(x) == 0
            or any(len(v) != len(x) for v in (y, sigma, teacher_sigma, mask))
            or not all(bool(torch.isfinite(v).all()) for v in (x, noise, sigma, teacher_sigma))
            or bool(((sigma < 0)|(sigma > 1)|(teacher_sigma < 0)|(teacher_sigma > sigma)).any())):
        raise ValueError('Invalid paired fixture shape, values or noise ordering')
    return x, y, sigma, teacher_sigma, noise, mask


def _student_forward(model, x, y, sigma, noise, mask):
    time = sigma.reshape(-1, 1, 1, 1)
    noisy = (1-time)*x + time*noise
    with fixed_labels(model, mask):
        velocity, feature, actual_labels = base.ReferenceClock(model)(noisy, sigma, y, ad=3)
    expected = torch.where(mask, model.y_embedder.num_classes, y)
    if not torch.equal(actual_labels, expected):
        raise RuntimeError('Student class drop does not match the fixed fixture')
    return velocity, feature, actual_labels


def paired_losses(model, teacher, batch):
    """Unmodified official formula, with explicit shared draws instead of resampling."""
    if not model.training or teacher.training:
        raise ValueError('Use student.train() and teacher.eval() for official head/raw targets')
    x, y, sigma, ts, noise, mask = _batch(model, batch)
    velocity, student_feature, actual_labels = _student_forward(model, x, y, sigma, noise, mask)
    teacher_time = ts.reshape(-1, 1, 1, 1)
    teacher_input = (1-teacher_time)*x + teacher_time*noise
    with torch.no_grad():
        _, teacher_feature, teacher_labels = base.ReferenceClock(teacher)(
            teacher_input, ts, actual_labels, ad=8)
    if not torch.equal(teacher_labels, actual_labels):
        raise RuntimeError('Teacher did not receive the actual student conditioning')
    if student_feature.shape != teacher_feature.shape or student_feature.ndim != 3:
        raise ValueError('Expected matched official [B,N,D] head/teacher outputs')
    target = -1*x + 1*noise
    fm = ((velocity-target)**2).mean(dim=tuple(range(1, velocity.ndim))).mean()
    # Official code intentionally uses the default token dimension, NOT dim=-1.
    auxiliary = (1-F.cosine_similarity(student_feature, teacher_feature, dim=1)).mean()
    if not bool(torch.isfinite(fm)) or not bool(torch.isfinite(auxiliary)):
        raise FloatingPointError('Nonfinite diagnostic loss')
    return fm, auxiliary


def check_official_loss_parity(model, teacher, batch):
    """Compare explicit replay against the pinned, unmodified upstream SRALoss."""
    if 'teacher_u' not in batch:
        raise ValueError('Parity fixture must retain the original teacher U draw')
    x, y, sigma, ts, noise, mask = _batch(model, batch)
    sigma_cpu = batch['sigma'].reshape(-1,1,1,1).cpu().float()
    u_cpu = batch['teacher_u'].reshape(-1,1,1,1).cpu().float()
    if not torch.equal((sigma_cpu-.2*u_cpu).clamp(0,1).flatten(), ts.cpu()):
        raise ValueError('Teacher timestep is not the unchanged official paired rule')
    state = legacy.capture_rng_state()

    def rand(shape, *args, **kwargs):
        if tuple(shape) != tuple(sigma_cpu.shape) or args or kwargs:
            raise RuntimeError('Unexpected upstream uniform draw')
        return sigma_cpu.clone()

    def rand_like(value, *args, **kwargs):
        if value.shape != sigma_cpu.shape or args or kwargs:
            raise RuntimeError('Unexpected upstream teacher-offset draw')
        return u_cpu.clone()

    def randn_like(value, *args, **kwargs):
        if value.shape != x.shape or args or kwargs:
            raise RuntimeError('Unexpected upstream noise draw')
        return noise.clone()

    try:
        with torch.no_grad():
            fm, aux = paired_losses(model, teacher, batch)
            criterion = substrate.make_loss()
            with fixed_labels(model, mask), mock.patch.object(torch, 'rand', side_effect=rand), \
                    mock.patch.object(torch, 'rand_like', side_effect=rand_like), \
                    mock.patch.object(torch, 'randn_like', side_effect=randn_like):
                reference_fm, reference_aux = criterion(
                    base.ReferenceClock(model), x, base.ReferenceClock(teacher), y)
            reference_fm, reference_aux = reference_fm.mean(), reference_aux.mean()
        if not (torch.allclose(fm, reference_fm, atol=1e-6, rtol=1e-6)
                and torch.allclose(aux, reference_aux, atol=1e-6, rtol=1e-6)):
            raise RuntimeError('Diagnostic loss replay differs from pinned official SRALoss')
        return dict(status='PASS', fm_abs=float((fm-reference_fm).abs()),
                    alignment_abs=float((aux-reference_aux).abs()), atol=1e-6, rtol=1e-6)
    finally:
        legacy.restore_rng_state(state)


def accumulate_gradients(model, teacher, batches):
    """Accumulate TWO global gradients first; never average microbatch norms."""
    named = tuple((n,p) for n,p in model.named_parameters() if p.requires_grad)
    if not named or not batches:
        raise ValueError('Missing trainable model or global batch')
    names, parameters = zip(*named)
    count = sum(len(b['x']) for b in batches)
    if count <= 0:
        raise ValueError('Empty global batch')
    gf, ga = [None]*len(parameters), [None]*len(parameters)
    total_fm = total_aux = 0.
    for batch in batches:
        fm, aux = paired_losses(model, teacher, batch)
        weight = len(batch['x'])/count
        fm_grad = torch.autograd.grad(fm*weight, parameters, retain_graph=True, allow_unused=True)
        aux_grad = torch.autograd.grad(aux*weight, parameters, allow_unused=True)
        for target, values in ((gf,fm_grad), (ga,aux_grad)):
            for i, value in enumerate(values):
                if value is not None:
                    if not bool(torch.isfinite(value).all()):
                        raise FloatingPointError('Nonfinite separate diagnostic gradient')
                    if target[i] is None:
                        target[i] = value.detach().clone()
                    else:
                        target[i].add_(value.detach())
        total_fm += float(fm.detach())*weight
        total_aux += float(aux.detach())*weight
    return tuple(names), gf, ga, dict(fm=total_fm, alignment=total_aux, examples=count)


def parameter_groups(names):
    groups = dict(backbone_all=[], early_shared=[], late_backbone=[], projector=[],
                  embedding_x=[], embedding_t=[], embedding_y=[], velocity_head=[])
    groups.update({'block_'+str(k):[] for k in range(12)})
    for i,name in enumerate(names):
        if name.startswith('ap_head.'):
            groups['projector'].append(i)
            continue
        groups['backbone_all'].append(i)
        if name.startswith(('x_embedder.', 't_embedder.', 'y_embedder.')):
            key = 'embedding_'+name[0]
            groups[key].append(i)
            groups['early_shared'].append(i)
        elif name.startswith('blocks.'):
            index = int(name.split('.')[1])
            if not 0 <= index < 12:
                raise ValueError('Expected twelve-block SiT-B model')
            groups['block_'+str(index)].append(i)
            groups['early_shared' if index <= 2 else 'late_backbone'].append(i)
        elif name.startswith('final_layer.'):
            groups['velocity_head'].append(i)
            groups['late_backbone'].append(i)
        else:
            raise ValueError('Unknown trainable model role: '+name)
    return groups


def _dot(a, b):
    return 0. if a is None or b is None else float((a.detach().double()*b.detach().double()).sum())


def gradient_reports(names, gf, ga):
    groups = parameter_groups(names)
    components = [(_dot(a,a), _dot(b,b), _dot(a,b)) for a,b in zip(gf,ga)]
    result = {}
    for coefficient in LAMBDAS:
        rows = result[format(coefficient,'g')] = {}
        for group, indices in groups.items():
            ff, aa, fa = (math.fsum(components[i][k] for i in indices) for k in range(3))
            f, a = math.sqrt(ff), math.sqrt(aa)
            rows[group] = dict(fm_norm=f, aux_norm=a, weighted_aux_norm=coefficient*a,
                aux_to_fm_norm_ratio=coefficient*a/f if f > 0 else None,
                cosine_fm_aux_unweighted=max(-1.,min(1.,fa/(f*a))) if f*a > 0 else None,
                aux_parallel_to_fm_ratio=coefficient*fa/ff if ff > 0 else None,
                combined_norm=math.sqrt(max(0., ff+2*coefficient*fa+coefficient**2*aa)),
                parameter_tensors=len(indices),
                fm_nonzero_tensors=sum(components[i][0] > 0 for i in indices),
                aux_nonzero_tensors=sum(components[i][1] > 0 for i in indices))
    return result


def probe_fm(model, batches):
    count = sum(len(b['x']) for b in batches)
    if count <= 0:
        raise ValueError('Empty independent probe batch')
    total = 0.
    with torch.no_grad():
        for batch in batches:
            x, y, sigma, _, noise, mask = _batch(model,batch)
            velocity, _, _ = _student_forward(model,x,y,sigma,noise,mask)
            fm = ((velocity-(-1*x+1*noise))**2).mean(dim=tuple(range(1,velocity.ndim))).mean()
            if not bool(torch.isfinite(fm)):
                raise FloatingPointError('Nonfinite independent FM probe')
            total += float(fm)*len(x)/count
    return total


def _restore_weights_opt(model, opt, weights, optimizer):
    model.load_state_dict(weights, strict=True)
    opt.load_state_dict(copy.deepcopy(optimizer))
    opt.zero_grad(set_to_none=True)


def _assign_combined_gradient(model, names, gf, ga, coefficient):
    named = dict(model.named_parameters())
    for name, fm, aux in zip(names, gf, ga):
        if coefficient == 0.:
            value = fm.detach().clone() if fm is not None else None
        elif fm is None:
            value = coefficient*aux if aux is not None else None
        else:
            value = fm.detach().clone()
            if aux is not None:
                value.add_(aux, alpha=coefficient)
        named[name].grad = value


def _update_report(names, delta, fm_grad, reference_delta=None):
    rows = {}
    for group, indices in parameter_groups(names).items():
        norm2 = math.fsum(_dot(delta[names[i]],delta[names[i]]) for i in indices)
        row = dict(norm=math.sqrt(norm2),
            fm_first_order_change=math.fsum(_dot(fm_grad[i].cpu() if fm_grad[i] is not None else None,
                                               delta[names[i]]) for i in indices))
        if reference_delta is not None:
            base_norm2 = math.fsum(_dot(reference_delta[names[i]],reference_delta[names[i]]) for i in indices)
            difference2 = math.fsum(_dot(delta[names[i]]-reference_delta[names[i]],
                                        delta[names[i]]-reference_delta[names[i]]) for i in indices)
            row.update(difference_from_fm_only_norm=math.sqrt(difference2),
                difference_over_fm_only=math.sqrt(difference2/base_norm2) if base_norm2 > 0 else None)
        rows[group] = row
    return rows


def diagnose(model, teacher, opt, update_batches, probe_batches):
    """Run a bounded measurement, then strictly return model/Adam/RNG/modes/grads."""
    if model is teacher or any(p.data_ptr() == q.data_ptr()
                              for p,q in zip(model.parameters(),teacher.parameters())):
        raise ValueError('Student and frozen training teacher must not alias')
    if not update_batches or not probe_batches:
        raise ValueError('Need both update and independent probe fixtures')
    weights, teacher_weights = clone_cpu(model.state_dict()), clone_cpu(teacher.state_dict())
    optimizer = clone_cpu(opt.state_dict())
    rng = legacy.capture_rng_state()
    modes = [(m,m.training) for network in (model,teacher) for m in network.modules()]
    parameters = [(p,p.requires_grad,clone_cpu(p.grad)) for network in (model,teacher) for p in network.parameters()]
    result = None
    try:
        model.train()
        teacher.eval().requires_grad_(False)
        # Existing caller gradients are preserved, but must not enter this measurement.
        for p,_,_ in parameters:
            p.grad = None
        official = check_official_loss_parity(model,teacher,update_batches[0])
        names, gf, ga, losses = accumulate_gradients(model,teacher,update_batches)
        groups = parameter_groups(names)
        if any(gf[i] is not None for i in groups['projector']):
            raise RuntimeError('FM unexpectedly differentiates the auxiliary projector')
        if any(ga[i] is not None for i in groups['late_backbone']):
            raise RuntimeError('Auxiliary gradient unexpectedly reaches later student blocks')
        if any(p.grad is not None for p in teacher.parameters()):
            raise RuntimeError('Training teacher unexpectedly received a gradient')
        gradients = gradient_reports(names,gf,ga)
        before = probe_fm(model,probe_batches)
        shadows, fm_delta, fm_probe = {}, None, None
        for coefficient in LAMBDAS:
            _restore_weights_opt(model,opt,weights,optimizer)
            _assign_combined_gradient(model,names,gf,ga,coefficient)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            head_before = [clone_cpu(opt.state.get(p,{})) for p in model.ap_head.parameters()]
            opt.step()  # One discarded counterfactual, NOT persisted training.
            if coefficient == 0.:
                if not equal_tree(head_before,[clone_cpu(opt.state.get(p,{})) for p in model.ap_head.parameters()]):
                    raise RuntimeError('FM-only shadow advanced projector Adam history')
            after = probe_fm(model,probe_batches)
            current = model.state_dict()
            delta = {name:current[name].detach().cpu()-weights[name] for name in names}
            if coefficient == 0.:
                fm_delta, fm_probe = delta, after
            shadows[format(coefficient,'g')] = dict(
                probe_fm=after, probe_fm_delta_from_original=after-before,
                probe_fm_delta_from_fm_only=after-fm_probe,
                preclip_grad_norm=float(norm), clip_factor=min(1.,1./(float(norm)+1e-6)),
                updates=_update_report(names,delta,gf,fm_delta),
                head_adam_unchanged=(coefficient == 0.),
                actual_learning_rates=[group['lr'] for group in opt.param_groups])
        result = dict(losses=losses, gradients=gradients, shadow=shadows,
            probe_fm_before=before, official_loss_parity=official,
            scope='Fixed raw student and its training teacher; separately accumulated global gradients; '
                  'same-state SAME-ADAM shadow steps, no EMA update; probe is a disjoint training-cache batch, '
                  'not unseen validation; no FID or causal generation claim')
    finally:
        # Check BEFORE restoring: restoration itself must not hide an accidental
        # teacher/EMA update made by a faulty diagnostic branch.
        teacher_was_unchanged = equal_tree(teacher.state_dict(),teacher_weights)
        _restore_weights_opt(model,opt,weights,optimizer)
        teacher.load_state_dict(teacher_weights,strict=True)
        for p,requires_grad,grad in parameters:
            p.requires_grad_(requires_grad)
            p.grad = grad.to(device=p.device,dtype=p.dtype) if grad is not None else None
        for module, mode in modes:
            module.training = mode
        legacy.restore_rng_state(rng)
        restored_model = equal_tree(model.state_dict(),weights)
        restored_teacher = equal_tree(teacher.state_dict(),teacher_weights)
        restored_opt = equal_tree(opt.state_dict(),optimizer)
        restored_rng = equal_tree(legacy.capture_rng_state(),rng)
        restored_flags = (all(module.training == mode for module,mode in modes)
                          and all(p.requires_grad == flag and equal_tree(p.grad,grad) for p,flag,grad in parameters))
        if not all((restored_model,restored_teacher,restored_opt,restored_rng,restored_flags,teacher_was_unchanged)):
            raise RuntimeError('Read-only diagnostic failed to restore state, optimizer, RNG or modes/gradients')
        if result is not None:
            result['sanity'] = dict(restored=True,teacher_unchanged=teacher_was_unchanged,
                optimizer_restored=restored_opt,rng_restored=restored_rng,modes_grads_restored=restored_flags,
                late_aux_gradients_absent=True,projector_fm_gradients_absent=True)
    return result
