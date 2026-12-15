"""Top-64 target control with only the student's nullspace penalty removed."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_official_pilot import core as base
from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_residual_ablation import core as old
from experiments.sra_residual_target.core import TeacherTargetClock, spatial_center
from experiments.sra_top64_subspace.moments import OnlineResidual


ARM = 'sra'
STEPS = 1000
STUDENT_PROJECTION = dict(
    type='orthogonal retained Top64 subspace in original768 coordinates',
    formula='SmoothL1(P(h) Q, T768)', loss='smooth_l1', beta=.05,
    reduction='mean over B*N*768', dimension=768, scale_multiplier=1.,
    nullspace_penalty=False,
    refresh='same previous completed transform as teacher target')


def _validate(cfg):
    if old.mode(cfg) != 'top64':
        raise ValueError('Subspace loss requires the unchanged Top64 teacher target')
    if cfg.get('student_projection') != STUDENT_PROJECTION:
        raise ValueError('Student projection protocol differs from the matched ablation')
    if cfg['target'].get('top_k') != 64 or cfg['target'].get('epsilon') != .05:
        raise ValueError('Top64 and epsilon=0.05 must remain unchanged')


def make_statistics(cfg, device, dim=768):
    _validate(cfg)
    return OnlineResidual(dim=dim, decay=.95, refresh=50, ridge=.01,
                          epsilon=.05, device=device, top_k=min(64, dim))


class SubspaceReferenceClock(base.ReferenceClock):
    """Only replace official ad=3 head outputs by their retained projection."""
    def __init__(self, model, stats):
        super().__init__(model)
        self.stats = stats

    def forward(self, x, t, y, ad):
        if ad != 3:
            raise ValueError('Expected unchanged official student call ad=3')
        velocity, hidden, labels = super().forward(x, t, y, ad)
        return velocity, self.stats.project(hidden), labels


def update(model, teacher, opt, batches, stats, step):
    coefficient = fast.alignment_weight(ARM, step)
    if not batches or any(len(x) == 0 or len(x) != len(y) for x, y in batches):
        raise ValueError('Invalid accumulation')
    if stats.updates != step-1:
        raise ValueError('Statistics and optimizer update are not synchronized')
    used = stats.summary()
    if coefficient > 0. and not used['ready']:
        raise RuntimeError('Nonzero alignment without a completed target transform')
    model.train()
    teacher.eval().requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    stats.begin_step()
    criterion = base.make_loss()  # Original Smooth-L1 beta=.05, ambient mean.
    student_model = SubspaceReferenceClock(model, stats)
    target_model = TeacherTargetClock(teacher, stats)
    count = sum(len(x) for x, _ in batches)
    fm_sum = aux_sum = 0.
    for x, y in batches:
        fm, aux = criterion(student_model, x, target_model, y)
        fm = fm.mean()
        loss = fm if coefficient == 0. else fm + coefficient * aux
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(aux)):
            raise FloatingPointError('Nonfinite subspace-target loss')
        (loss * (len(x) / count)).backward()
        fm_sum += float(fm.detach()) * len(x) / count
        aux_sum += float(aux.detach()) * len(x) / count
    head_has_grad = any(p.grad is not None for p in model.ap_head.parameters())
    if head_has_grad != (coefficient > 0.):
        raise RuntimeError('Unexpected auxiliary-head gradient path')
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError('Teacher received gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    base.upstream()[2](teacher, model, decay=fast.EMA_DECAY)
    stats.end_step(step)
    return dict(step=step, fm=fm_sum, alignment=aux_sum,
        alignment_weight=coefficient, weighted_alignment=coefficient*aux_sum,
        objective=fm_sum+coefficient*aux_sum, ema_decay=fast.EMA_DECAY,
        preclip_grad_norm=float(norm), head_has_grad=head_has_grad,
        teacher_gradients_absent=True, statistics_used=used,
        statistics_after=stats.summary(), target_cold_start=not used['ready'])


def training_protocol(cfg):
    _validate(cfg)
    return dict(fast.training_protocol(cfg, ARM), steps=STEPS,
        method='residual_top64_student_subspace_h2', ablation_mode='top64',
        target=cfg['target'], student_projection=cfg['student_projection'],
        first_step='FM-only; collect first transform at end of update1')


def train(root, run, cfg, arrays, train_rows, device='cuda'):
    root, run = Path(root), Path(run)
    protocol = training_protocol(cfg)
    folder = run / 'train' / ARM
    folder.mkdir(parents=True, exist_ok=True)
    if base.verified_training(folder, protocol):
        print('[skip] verified Top64 student-subspace training', flush=True)
        return
    sig = base.signature(protocol)
    model, teacher, receipt = fast.initialize(root / cfg['initial_checkpoint'], device)
    expected = cfg.get('comparison', {}).get('initialization')
    if expected is not None and expected != receipt:
        raise ValueError('New subspace initialization differs from existing controls')
    metadata = dict(signature=sig, protocol=protocol, initialization=receipt)
    path = folder / 'metadata.json'
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError('Subspace training initialization changed')
    base.atomic_json(path, metadata)
    stats = make_statistics(cfg, device, dim=model.y_embedder.embedding_table.weight.shape[1])
    opt = base.optimizer(model)
    sampler = base.legacy.ShuffledMemmapSampler(len(train_rows), cfg['seed'])
    latest, step = folder / 'latest.pt', 0
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        if saved['signature'] != sig or saved['initialization'] != receipt:
            raise ValueError('Resume identity changed')
        step = saved['step']
        if isinstance(step, bool) or not isinstance(step, int) or not 0 < step <= STEPS:
            raise ValueError('Invalid resume step')
        model.load_state_dict(saved['model'], strict=True)
        teacher.load_state_dict(saved['ema'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        stats.load_state_dict(saved['statistics'])
        if stats.updates != step:
            raise ValueError('Resume statistics step differs')
        sampler.load_state_dict(saved['sampler'])
        base.legacy.restore_rng_state(saved['rng'])
        del saved
        print('[resume] Top64 student subspace', step, flush=True)
    logs = folder / 'records'
    logs.mkdir(exist_ok=True)
    start = time.monotonic()
    with base.attention_context(device):
        while step < STEPS:
            ids = train_rows[sampler.next_indices(256)]
            batches = [(torch.from_numpy(np.array(arrays['latents'][r], copy=True)).to(device=device, dtype=torch.float32),
                        torch.from_numpy(np.array(arrays['labels'][r], copy=True)).to(device=device, dtype=torch.long))
                       for r in (ids[o:o+8] for o in range(0, 256, 8))]
            values = update(model, teacher, opt, batches, stats, step + 1)
            step += 1
            if step in (1, 2, 199, 200, 201) or step % 10 == 0:
                base.atomic_json(logs / f'step_{step:06d}.json', dict(signature=sig, **values,
                    teacher_tracking=fast.tracking(model, teacher),
                    elapsed_current_session=time.monotonic()-start))
            if step == 1 or step % 100 == 0 or step == STEPS:
                base.save_torch(latest, dict(step=step, signature=sig, initialization=receipt,
                    model=model.state_dict(), ema=teacher.state_dict(), optimizer=opt.state_dict(),
                    statistics=stats.state_dict(), sampler=sampler.state_dict(),
                    rng=base.legacy.capture_rng_state()))
                print('[train] Top64 student subspace', step, 'fm', values['fm'], 'aux', values['alignment'],
                      'lambda', values['alignment_weight'], 'stats', stats.summary(), flush=True)
    base.save_torch(folder / 'checkpoint_final.pt', dict(step=STEPS, signature=sig,
        model=model.state_dict(), ema=teacher.state_dict()))
    base.save_torch(folder / 'statistics.pt', dict(signature=sig, statistics=stats.state_dict()))
    names = ['metadata.json', 'checkpoint_final.pt', 'latest.pt', 'statistics.pt']
    names += [p.relative_to(folder).as_posix() for p in sorted(logs.glob('*.json'))]
    base.atomic_json(folder / 'TRAIN_DONE.json', dict(signature=sig, step=STEPS,
        files={name: base.sha256(folder / name) for name in names}))
    print('[done] Top64 student-subspace training', flush=True)
