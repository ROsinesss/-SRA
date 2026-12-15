"""Exact original-Top64 continuation, changing only the auxiliary schedule."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_continue_5k import core as continuation
from experiments.sra_residual_ablation import core as ablation
from experiments.sra_fast_ema_pilot import core as fast

base, legacy = fast.base, fast.legacy
atomic_json, sha256, signature = fast.atomic_json, fast.sha256, fast.signature
seed_all, attention_context = fast.seed_all, fast.attention_context
initialize, optimizer, save_torch = fast.initialize, fast.optimizer, fast.save_torch
verified_training, tracking = fast.verified_training, fast.tracking
TeacherTargetClock = ablation.TeacherTargetClock
make_statistics = ablation.make_statistics
ARM = 'sra'
ALIGNMENT_SCHEDULE = dict(kind='cosine', start_step=1000, end_step=5000,
                          max_weight=.2, min_weight=0.)


def alignment_weight(step):
    """Original historical warmup, then a fixed global-1K-to-5K half cosine."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError('step must be a positive one-based optimizer update')
    if step <= 1000:
        return fast.alignment_weight(ARM, step)
    if step >= 5000:
        return 0.
    return .1*(1.+math.cos(math.pi*(step-1000)/4000.))


def training_protocol(cfg, arm=ARM):
    if arm != ARM:
        raise ValueError('Only the original Top64 residual arm is trained')
    if (cfg.get('alignment_schedule') != ALIGNMENT_SCHEDULE
            or ablation.mode(cfg) != 'top64'):
        raise ValueError('Original Top64 target and fixed cosine schedule are required')
    # Validates epsilon/K without changing the target state schema (version 2).
    make_statistics(cfg, 'cpu', dim=1)
    proto = continuation.training_protocol(cfg, arm)
    if not 1000 <= proto['start_step'] < proto['steps'] <= 5000:
        raise ValueError('Top64 cosine continuation must stay within global steps 1000..5000')
    return dict(proto, method='original_top64_residual_cosine_continuation_h2',
        ablation_mode='top64', target=cfg['target'], alignment_schedule=ALIGNMENT_SCHEDULE.copy(),
        schedule='lambda(k)=0.1*(1+cos(pi*(k-1000)/4000)), 1000<=k<=5000; historical original 200-update warmup is not restarted',
        resume='restore model, fast EMA, AdamW, sampler, all RNG and original version2 Top64 moments/A/W; no refit or schedule reset')


def validate_source(root, cfg, arm, source_path, source_protocol, initialization):
    """Certify full source bytes before deserializing; never modify the source."""
    proto = training_protocol(cfg, arm)
    source = proto['continuation_source']
    root = Path(root).resolve()
    path = continuation._relative(root, source['relative'])
    if Path(source_path).resolve() != path or path.name != 'latest.pt':
        raise ValueError('Continuation requires the declared full latest.pt')
    if (signature(source_protocol) != source['signature']
            or source_protocol.get('arm') != arm
            or source_protocol.get('steps') != proto['start_step']
            or source_protocol.get('ablation_mode') != 'top64'
            or source_protocol.get('target') != cfg['target']):
        raise ValueError('Top64 continuation source protocol/step/target mismatch')
    if initialization != source['initialization']:
        raise ValueError('Continuation initialization receipt changed')
    folder = path.parent
    done = json.loads((folder/'TRAIN_DONE.json').read_text())
    required = {'metadata.json', 'latest.pt', 'checkpoint_final.pt', 'statistics.pt'}
    if (done.get('step') != proto['start_step']
            or done.get('signature') != source['signature']
            or not required.issubset(done.get('files', {}))
            or done['files']['latest.pt'] != source['latest_sha256']):
        raise ValueError('Source DONE does not certify the required full Top64 state')
    for name, digest in done['files'].items():
        candidate = continuation._relative(root, (folder/str(name)).relative_to(root).as_posix())
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('Malformed source artifact hash receipt')
        if name not in ('latest.pt', 'checkpoint_final.pt'):
            if name != 'statistics.pt' and not name.endswith('.json'):
                raise ValueError('Unexpected source artifact: '+name)
            if sha256(candidate) != digest:
                raise ValueError('Source training artifact changed: '+name)
    metadata = json.loads((folder/'metadata.json').read_text())
    if (metadata.get('signature') != source['signature']
            or metadata.get('protocol') != source_protocol
            or metadata.get('initialization') != initialization
            or sha256(path) != source['latest_sha256']):
        raise ValueError('Source initialization or full checkpoint changed')
    # Source final is redundant for restore and may be absent. New final files
    # remain mandatory for their own evaluation/completion gate.
    return path


def _restore(path, expected_signature, initialization, model, teacher, opt, sampler,
             stats, min_step, max_step):
    # The hash-verified locally produced full state includes NumPy/Python RNG.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    required = {'step', 'signature', 'initialization', 'model', 'ema', 'optimizer',
                'statistics', 'sampler', 'rng'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('Full Top64 optimizer/statistics/sampler/RNG state required')
    step = continuation._positive_int(saved['step'], 'saved step')
    if (saved['signature'] != expected_signature or saved['initialization'] != initialization
            or not min_step <= step <= max_step):
        raise ValueError('Invalid Top64 resume identity or step')
    adam = saved['optimizer']
    if (not isinstance(adam, dict) or not {'param_groups', 'state'}.issubset(adam)
            or not adam['state']):
        raise ValueError('Missing AdamW resume state')
    for group in adam['param_groups']:
        if (group.get('lr') != 1e-4 or group.get('betas') != (.9, .999)
                or group.get('eps') != 1e-8 or group.get('weight_decay') != 0.
                or group.get('foreach') is not False):
            raise ValueError('Source optimizer hyperparameters changed')
    state = saved['sampler']
    if (not isinstance(state, dict) or state.get('n') != sampler.n
            or isinstance(state.get('pos'), bool) or not isinstance(state.get('pos'), int)
            or not 0 <= state['pos'] <= sampler.n
            or isinstance(state.get('epoch'), bool) or not isinstance(state.get('epoch'), int)
            or state['epoch'] < 0):
        raise ValueError('Invalid sampler resume state')
    perm = state.get('perm')
    if (not torch.is_tensor(perm) or perm.dtype != torch.int64
            or perm.shape != (sampler.n,)
            or not torch.equal(torch.sort(perm).values, torch.arange(sampler.n))):
        raise ValueError('Invalid sampler permutation')
    rng = saved['rng']
    if not isinstance(rng, dict) or not {'python', 'numpy', 'torch_cpu'}.issubset(rng):
        raise ValueError('Missing RNG state')
    if next(model.parameters()).is_cuda and 'torch_cuda' not in rng:
        raise ValueError('CUDA continuation requires saved CUDA RNG state')
    stats.load_state_dict(saved['statistics'])
    if stats.updates != step or not stats.ready:
        raise ValueError('Resume statistics step differs from the optimizer step')
    model.load_state_dict(saved['model'], strict=True)
    teacher.load_state_dict(saved['ema'], strict=True)
    opt.load_state_dict(adam)
    sampler.load_state_dict(state)
    teacher.eval().requires_grad_(False)
    model.train()
    legacy.restore_rng_state(rng)
    del saved
    return step


def load_for_continuation(root, cfg, arm, model, teacher, opt, sampler,
                          source_path, source_protocol, initialization, stats):
    path = validate_source(root, cfg, arm, source_path, source_protocol, initialization)
    proto = training_protocol(cfg, arm)
    step = proto['start_step']
    return _restore(path, proto['continuation_source']['signature'], initialization,
                    model, teacher, opt, sampler, stats, step, step)


def update(model, teacher, opt, batches, stats, step):
    """Original full-768 Smooth-L1 Top64 update, with only lambda replaced."""
    coefficient = alignment_weight(step)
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
    criterion = base.make_loss()
    target_model = TeacherTargetClock(teacher, stats)
    count = sum(len(x) for x, _ in batches)
    fm_sum = aux_sum = 0.
    for x, y in batches:
        fm, aux = criterion(base.ReferenceClock(model), x, target_model, y)
        fm = fm.mean()
        loss = fm if coefficient == 0. else fm+coefficient*aux
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(aux)):
            raise FloatingPointError('Nonfinite Top64 cosine loss')
        (loss*(len(x)/count)).backward()
        fm_sum += float(fm.detach())*len(x)/count
        aux_sum += float(aux.detach())*len(x)/count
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


def train(root, run, cfg, arm, arrays, train_rows, source_path, source_protocol, device='cuda'):
    root, run = Path(root).resolve(), Path(run)
    proto = training_protocol(cfg, arm)
    source, target = proto['continuation_source'], proto['steps']
    folder = run/'train'/arm
    if folder.resolve() == Path(source_path).resolve().parent:
        raise ValueError('Continuation cannot write into the source training folder')
    folder.mkdir(parents=True, exist_ok=True)
    if verified_training(folder, proto):
        done = json.loads((folder/'TRAIN_DONE.json').read_text())
        if done.get('step') != target or 'statistics.pt' not in done['files']:
            raise ValueError('Completed Top64 stage lacks final statistics or global step')
        validate_source(root, cfg, arm, source_path, source_protocol, source['initialization'])
        print('[skip] verified Top64 cosine continuation', target, flush=True)
        return
    model, teacher, initialization = initialize(root/cfg['initial_checkpoint'], device)
    validate_source(root, cfg, arm, source_path, source_protocol, initialization)
    sig = signature(proto)
    metadata = dict(signature=sig, protocol=proto, initialization=initialization)
    meta_path = folder/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Continuation metadata changed')
    stats = make_statistics(cfg, device, dim=model.y_embedder.embedding_table.weight.shape[1])
    opt = optimizer(model)
    sampler = legacy.ShuffledMemmapSampler(len(train_rows), cfg['seed'])
    latest = folder/'latest.pt'
    if latest.exists():
        step = _restore(latest, sig, initialization, model, teacher, opt, sampler,
                        stats, proto['start_step'], target)
    else:
        step = load_for_continuation(root, cfg, arm, model, teacher, opt, sampler,
                                    source_path, source_protocol, initialization, stats)
    atomic_json(meta_path, metadata)
    print('[continue] Top64 cosine global step', step, 'target', target,
          'next lambda', alignment_weight(step+1), flush=True)
    records = folder/'records'
    records.mkdir(exist_ok=True)
    start, first_step = time.monotonic(), step+1
    with attention_context(device):
        while step < target:
            ids = train_rows[sampler.next_indices(256)]
            batches = [(torch.from_numpy(np.array(arrays['latents'][r], copy=True)).to(device=device, dtype=torch.float32),
                        torch.from_numpy(np.array(arrays['labels'][r], copy=True)).to(device=device, dtype=torch.long))
                       for r in (ids[o:o+8] for o in range(0, 256, 8))]
            values = update(model, teacher, opt, batches, stats, step+1)
            step += 1
            if step == first_step or step % 10 == 0 or step == target:
                atomic_json(records/f'step_{step:06d}.json', dict(signature=sig, **values,
                    teacher_tracking=tracking(model, teacher), elapsed_current_session=time.monotonic()-start))
            if step == first_step or step % 100 == 0 or step == target:
                save_torch(latest, dict(step=step, signature=sig, initialization=initialization,
                    model=model.state_dict(), ema=teacher.state_dict(), optimizer=opt.state_dict(),
                    statistics=stats.state_dict(), sampler=sampler.state_dict(), rng=legacy.capture_rng_state()))
                print('[train] Top64 cosine', step, values, flush=True)
    save_torch(folder/'checkpoint_final.pt', dict(step=target, signature=sig,
        model=model.state_dict(), ema=teacher.state_dict()))
    save_torch(folder/'statistics.pt', dict(signature=sig, statistics=stats.state_dict()))
    names = ['metadata.json', 'checkpoint_final.pt', 'latest.pt', 'statistics.pt']
    names += [p.relative_to(folder).as_posix() for p in sorted(records.glob('*.json'))]
    atomic_json(folder/'TRAIN_DONE.json', dict(signature=sig, step=target,
        files={name:sha256(folder/name) for name in names}))
    validate_source(root, cfg, arm, source_path, source_protocol, initialization)
    print('[done] Top64 cosine continuation', target, flush=True)
