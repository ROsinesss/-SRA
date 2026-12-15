"""Independent 1K target-only ablations on the unchanged h2 SRA substrate."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_official_pilot import core as base
from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_residual_target import core as previous
from experiments.sra_residual_ablation.moments import MODES, OnlineResidual


ARM = 'sra'  # Legacy evaluator slot, always within its own new run directory.
STEPS = 1000
update = previous.update
TeacherTargetClock = previous.TeacherTargetClock
spatial_center = previous.spatial_center


def mode(cfg):
    value = cfg.get('ablation_mode')
    if value not in MODES:
        raise ValueError('Expected ablation_mode in ' + str(MODES))
    if cfg.get('target', {}).get('ablation_mode') != value:
        raise ValueError('Top-level and target ablation modes differ')
    return value


def make_statistics(cfg, device, dim=768):
    value = mode(cfg)
    target = cfg['target']
    expected_k = 64 if value == 'top64' else None
    if target.get('top_k') != expected_k:
        raise ValueError('Production Top-K target configuration differs')
    if target.get('epsilon') != .05:
        raise ValueError('Target epsilon must remain the matched value 0.05')
    # Only synthetic small models reduce K; production SiT-B has exactly 768.
    effective_k = min(64, dim) if value == 'top64' else None
    return OnlineResidual(value, dim=dim, decay=.95, refresh=50, ridge=.01,
                          epsilon=.05, device=device, top_k=effective_k)


def training_protocol(cfg):
    value = mode(cfg)
    return dict(fast.training_protocol(cfg, ARM), steps=STEPS,
                method='residual_ablation_' + value + '_h2', ablation_mode=value,
                target=cfg['target'],
                first_step='FM-only; collect first transform at end of update1')


def train(root, run, cfg, arrays, train_rows, device='cuda'):
    root, run = Path(root), Path(run)
    value = mode(cfg)
    protocol = training_protocol(cfg)
    folder = run / 'train' / ARM
    folder.mkdir(parents=True, exist_ok=True)
    if base.verified_training(folder, protocol):
        print('[skip] verified residual ablation', value, flush=True)
        return
    sig = base.signature(protocol)
    model, teacher, receipt = fast.initialize(root / cfg['initial_checkpoint'], device)
    expected = cfg.get('comparison', {}).get('initialization')
    if expected is not None and expected != receipt:
        raise ValueError('New ablation initialization differs from existing controls')
    metadata = dict(signature=sig, protocol=protocol, initialization=receipt)
    path = folder / 'metadata.json'
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError('Residual ablation training initialization changed')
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
        print('[resume]', value, step, flush=True)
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
                print('[train]', value, step, 'fm', values['fm'], 'aux', values['alignment'],
                      'lambda', values['alignment_weight'], 'stats', stats.summary(), flush=True)
    base.save_torch(folder / 'checkpoint_final.pt', dict(step=STEPS, signature=sig,
        model=model.state_dict(), ema=teacher.state_dict()))
    base.save_torch(folder / 'statistics.pt', dict(signature=sig, statistics=stats.state_dict()))
    names = ['metadata.json', 'checkpoint_final.pt', 'latest.pt', 'statistics.pt']
    names += [p.relative_to(folder).as_posix() for p in sorted(logs.glob('*.json'))]
    base.atomic_json(folder / 'TRAIN_DONE.json', dict(signature=sig, step=STEPS,
        files={name: base.sha256(folder / name) for name in names}))
    print('[done] residual ablation training', value, flush=True)
