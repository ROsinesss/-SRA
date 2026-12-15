"""Short-budget SRA adaptation; the original official pilot stays immutable."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_official_pilot import core as base

COMMIT, INIT_HASH = base.COMMIT, base.INIT_HASH
EMA_DECAY = .99
WARMUP_UPDATES = 200
MAX_ALIGNMENT = .2
STEPS = 1000
atomic_json, sha256, signature = base.atomic_json, base.sha256, base.signature
seed_all, attention_context = base.seed_all, base.attention_context
optimizer, save_torch = base.optimizer, base.save_torch
verified_training, legacy = base.verified_training, base.legacy


def assert_initial_sync(student, teacher, expected_hash=None):
    """Check every state tensor, including the new class table and fixed buffers."""
    source, target = student.state_dict(), teacher.state_dict()
    if set(source) != set(target):
        raise ValueError('Initial teacher state keys differ from student')
    for name, value in source.items():
        other = target[name]
        if value.shape != other.shape or value.dtype != other.dtype or not torch.equal(value, other):
            raise ValueError('Initial teacher is not synchronized: '+name)
    digest = base.state_digest(source)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError('Student changed after pretrained initialization')
    key = 'y_embedder.embedding_table.weight'
    return dict(status='EXACT_ALL_STATE', tensors=len(source),
        student_state_sha256=digest, teacher_state_sha256=digest,
        class_embedding_shape=list(source[key].shape),
        class_embedding_sha256=base.state_digest({key:source[key]}),
        order='initialize Places365 class rows -> load matching pretrained/copy null row -> map channels -> deepcopy teacher')


def initialize(checkpoint, device):
    # The original initializer ALREADY clones only after loading and class reset.
    # No reinitialization or changed RNG draws are introduced here.
    student, teacher, receipt = base.initialize(checkpoint, device)
    receipt = dict(receipt, initial_teacher_sync=assert_initial_sync(
        student, teacher, receipt['initial_state_sha256']))
    return student, teacher, receipt


def alignment_weight(arm, step):
    """One-based global update: 1 -> 0, 200 -> .2, then fixed .2."""
    if arm not in ('baseline', 'sra'):
        raise ValueError('Invalid arm')
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError('step must be a positive one-based optimizer update')
    return 0. if arm == 'baseline' else MAX_ALIGNMENT*min((step-1)/(WARMUP_UPDATES-1), 1.)


def update(model, teacher, opt, batches, arm, step):
    """Same official loss/RNG, fast teacher, one schedule value per global batch."""
    coefficient = alignment_weight(arm, step)
    if not batches or any(len(x) == 0 or len(x) != len(y) for x, y in batches):
        raise ValueError('Invalid empty/mismatched accumulation')
    model.train()
    teacher.eval().requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    criterion = base.make_loss()
    total_fm = total_aux = 0.
    count = sum(len(x) for x, _ in batches)
    for x, y in batches:
        fm, aux = criterion(base.ReferenceClock(model), x, base.ReferenceClock(teacher), y)
        fm = fm.mean()
        # At zero weight, do not create Adam state or zero gradients for ap_head.
        loss = fm if coefficient == 0. else fm+coefficient*aux
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(aux)):
            raise FloatingPointError('Nonfinite SRA adaptation loss')
        (loss*(len(x)/count)).backward()
        total_fm += float(fm.detach())*len(x)/count
        total_aux += float(aux.detach())*len(x)/count
    head_has_grad = any(p.grad is not None for p in model.ap_head.parameters())
    if head_has_grad != (coefficient > 0.):
        raise RuntimeError('Unexpected auxiliary-head gradient path')
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError('Teacher received gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    # Exactly ONCE after the complete accumulated optimizer update, not per microbatch.
    base.upstream()[2](teacher, model, decay=EMA_DECAY)
    return dict(step=step, fm=total_fm, alignment=total_aux,
        alignment_weight=coefficient, weighted_alignment=coefficient*total_aux,
        objective=total_fm+coefficient*total_aux, ema_decay=EMA_DECAY,
        preclip_grad_norm=float(norm), head_has_grad=head_has_grad,
        teacher_gradients_absent=True)


def tracking(model, teacher):
    """Small endpoint diagnostics, not a test of teacher feature usefulness."""
    result = {}
    for label, source, target in (
        ('class_embedding', model.y_embedder.embedding_table.weight, teacher.y_embedder.embedding_table.weight),
        ('velocity_weight', model.final_layer.linear.weight, teacher.final_layer.linear.weight),
    ):
        with torch.no_grad():
            difference = torch.linalg.vector_norm(source-target).item()
            scale = max(torch.linalg.vector_norm(source).item(), 1e-12)
        result[label+'_relative_l2'] = difference/scale
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError('Nonfinite teacher tracking diagnostic')
    return result


def training_protocol(cfg, arm):
    alignment_weight(arm, 1)
    return dict(workflow=signature(cfg), arm=arm, steps=STEPS,
        ema_decay=EMA_DECAY, auxiliary_max=MAX_ALIGNMENT if arm == 'sra' else 0.,
        warmup_updates=WARMUP_UPDATES,
        schedule='lambda(k)=0.2*min((k-1)/199,1), one-based global optimizer update k; baseline=0')


def train(root, run, cfg, arm, arrays, train_rows, device='cuda'):
    root, run = Path(root), Path(run)
    protocol = training_protocol(cfg, arm)
    folder = run/'train'/arm
    folder.mkdir(parents=True, exist_ok=True)
    if verified_training(folder, protocol):
        print('[skip] verified training', arm, flush=True)
        return
    sig = signature(protocol)
    model, teacher, receipt = initialize(root/cfg['initial_checkpoint'], device)
    metadata = dict(signature=sig, protocol=protocol, initialization=receipt)
    meta_path = folder/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Training initialization/metadata changed')
    atomic_json(meta_path, metadata)
    opt = optimizer(model)
    sampler = legacy.ShuffledMemmapSampler(len(train_rows), cfg['seed'])
    latest = folder/'latest.pt'
    step = 0
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        if saved['signature'] != sig or saved['initialization'] != receipt:
            raise ValueError('Invalid resume identity')
        step = saved['step']
        if isinstance(step, bool) or not isinstance(step, int) or not 0 < step <= STEPS:
            raise ValueError('Invalid resume step')
        model.load_state_dict(saved['model'], strict=True)
        teacher.load_state_dict(saved['ema'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        legacy.restore_rng_state(saved['rng'])
        del saved
        print('[resume]', arm, step, 'next lambda', alignment_weight(arm, step+1), flush=True)
    logs = folder/'records'
    logs.mkdir(exist_ok=True)
    start = time.monotonic()
    with attention_context(device):
        while step < STEPS:
            ids = train_rows[sampler.next_indices(256)]
            batches = []
            for offset in range(0, 256, 8):
                rows = ids[offset:offset+8]
                x = torch.from_numpy(np.array(arrays['latents'][rows], copy=True)).to(device=device, dtype=torch.float32)
                y = torch.from_numpy(np.array(arrays['labels'][rows], copy=True)).to(device=device, dtype=torch.long)
                batches.append((x, y))
            values = update(model, teacher, opt, batches, arm, step+1)
            step += 1
            if step in (1, 2, 199, 200, 201) or step % 10 == 0:
                atomic_json(logs/f'step_{step:06d}.json', dict(signature=sig, **values,
                    teacher_tracking=tracking(model, teacher),
                    elapsed_current_session=time.monotonic()-start))
            if step == 1 or step % 100 == 0:
                save_torch(latest, dict(step=step, signature=sig, initialization=receipt,
                    model=model.state_dict(), ema=teacher.state_dict(), optimizer=opt.state_dict(),
                    sampler=sampler.state_dict(), rng=legacy.capture_rng_state()))
                print('[train]', arm, step, values, flush=True)
    save_torch(folder/'checkpoint_final.pt', dict(step=STEPS, signature=sig,
        model=model.state_dict(), ema=teacher.state_dict()))
    files = ['metadata.json', 'checkpoint_final.pt', 'latest.pt']
    files += [p.relative_to(folder).as_posix() for p in sorted(logs.glob('*.json'))]
    atomic_json(folder/'TRAIN_DONE.json', dict(signature=sig, step=STEPS,
        files={name:sha256(folder/name) for name in files}))
    print('[done] training', arm, flush=True)
