"""Matched 50K raw-baseline forks: FM, original SRA, and Top64 target.

Only the teacher target differs between the two auxiliary conditions. The
immutable official SRA and original Top64 update functions remain unchanged.
The old source lacks full RNG/sampler history; every branch deliberately
starts the same new local RNG/sampler stream. New rolling states are complete.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_residual_ablation import core as ablation
from experiments.sra_official_pilot import evaluate as ev

base, legacy = fast.base, fast.legacy
atomic_json, sha256, signature = fast.atomic_json, fast.sha256, fast.signature
seed_all, attention_context = fast.seed_all, fast.attention_context
save_torch, tracking = fast.save_torch, fast.tracking
CONDITIONS = ('baseline', 'sra', 'top64')
ARM = 'sra'  # Evaluator slot, under three separate condition directories.
ORIGIN_STEP = 50000
STEPS = 1000


def initialize(checkpoint, device='cpu'):
    # Lazy import also makes real tiny-model tests independent of large files.
    from experiments.sra_warm50k_1k import source50k
    return source50k.initialize(checkpoint, device)


def _condition(condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown warm50K condition: '+str(condition))
    return condition


def alignment_weight(condition, step):
    _condition(condition)
    return fast.alignment_weight('baseline' if condition == 'baseline' else 'sra', step)


def make_statistics(condition, cfg, device, dim=768):
    _condition(condition)
    if condition != 'top64':
        return None
    if cfg.get('ablation_mode') != 'top64':
        raise ValueError('Warm50K target must remain original Top64')
    return ablation.make_statistics(cfg, device, dim=dim)


def training_protocol(cfg, condition):
    _condition(condition)
    steps = cfg.get('steps')
    if (isinstance(steps, bool) or not isinstance(steps, int)
            or not 1 <= steps <= STEPS or cfg.get('origin_step') != ORIGIN_STEP):
        raise ValueError('Expected a local1..1000 update fork from global50000')
    receipt = cfg.get('source_receipt')
    if not isinstance(receipt, dict) or not receipt:
        raise ValueError('Missing mature-source initialization receipt')
    digest = receipt.get('source_sha256')
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Missing mature-source byte identity')
    if condition == 'top64':
        make_statistics(condition, cfg, 'cpu', dim=1)
    return dict(workflow=signature(cfg), arm=ARM, condition=condition,
        steps=steps, origin_step=ORIGIN_STEP, global_step=ORIGIN_STEP+steps,
        source_receipt=receipt, source=cfg['initial_checkpoint'],
        ema_decay=fast.EMA_DECAY,
        auxiliary_max=0. if condition == 'baseline' else fast.MAX_ALIGNMENT,
        warmup_updates=fast.WARMUP_UPDATES,
        schedule='lambda(k)=0.2*min((k-1)/199,1), LOCAL one-based fork update k; baseline=0; no cosine',
        target=('none; FM-only backward with matched official diagnostic/RNG forwards' if condition == 'baseline'
                else 'raw online EMA h7 from original SRALoss' if condition == 'sra' else cfg['target']),
        head='unchanged official h2 head and ambient-channel mean Smooth-L1 beta0.05',
        optimizer=cfg.get('optimizer'),
        fork='same mature raw/model+mapped backbone Adam; fresh head and synchronized raw teacher; common new seed/sampler, not exact old RNG trajectory',
        resume='new latest restores model/EMA/Adam/sampler/all RNG plus VERSION2 Top64 moments/A/W where applicable')


def _verify_source(root, cfg):
    root = Path(root).resolve()
    source = ev._inside(root/cfg['initial_checkpoint'], root)
    if not source.is_file() or sha256(source) != cfg['source_receipt']['source_sha256']:
        raise ValueError('Mature source checkpoint changed or is missing')
    return source


def verified_training(folder, protocol):
    folder = Path(folder)
    done_path = folder/'TRAIN_DONE.json'
    if not done_path.exists():
        return None
    done = json.loads(done_path.read_text())
    required = {'metadata.json', 'checkpoint_final.pt', 'latest.pt'}
    if protocol['condition'] == 'top64':
        required.add('statistics.pt')
    if (done.get('step') != protocol['steps']
            or done.get('global_step') != protocol['global_step']
            or not required.issubset(done.get('files', {}))):
        raise ValueError('Incomplete or wrong-step warm50K training receipt')
    for name in done['files']:
        path = ev._inside(folder/name, folder)
        if (not name or '\\' in name or ':' in name or Path(name).is_absolute()
                or '..' in name.split('/') or path.suffix not in ('.json', '.pt')):
            raise ValueError('Unsafe training artifact receipt')
    return base.verified_training(folder, protocol)


def update(model, teacher, opt, batches, condition, stats, step):
    _condition(condition)
    if condition == 'top64':
        if stats is None:
            raise ValueError('Top64 update requires its original online target statistics')
        values = ablation.update(model, teacher, opt, batches, stats, step)
    else:
        if stats is not None:
            raise ValueError('Original SRA and baseline must not use residual statistics')
        values = fast.update(model, teacher, opt, batches, condition, step)
    return dict(values, condition=condition, local_step=step, global_step=ORIGIN_STEP+step)


def _validate_optimizer(saved, opt, local_step, condition):
    if (not isinstance(saved, dict) or not {'param_groups', 'state'}.issubset(saved)
            or not saved['state']):
        raise ValueError('Missing restored mature-backbone Adam state')
    expected = opt.state_dict()['param_groups']
    if len(saved['param_groups']) != len(expected):
        raise ValueError('Resume optimizer group count differs')
    for group_index, (got, want, live) in enumerate(zip(saved['param_groups'], expected, opt.param_groups)):
        if ({k:v for k,v in got.items() if k != 'params'}
                != {k:v for k,v in want.items() if k != 'params'}
                or len(got['params']) != len(want['params'])):
            raise ValueError('Resume optimizer hyperparameters/group layout changed')
        for identifier, parameter in zip(got['params'], live['params']):
            item = saved['state'].get(identifier)
            old = opt.state.get(parameter, {})
            if 'step' in old:
                expected_step = float(old['step'])+local_step
            elif group_index == 1:  # All conditions have the same fresh head group.
                expected_step = max(local_step-1, 0) if condition != 'baseline' else 0
            else:
                expected_step = local_step if parameter.requires_grad else 0
            if item is None:  # First-step unused head legitimately has no state.
                if expected_step > 0:
                    raise ValueError('Missing active Adam parameter state')
                continue
            if (expected_step <= 0 or 'step' not in item
                    or not bool(torch.isfinite(torch.as_tensor(item['step'])).all())
                    or float(item['step']) != expected_step):
                raise ValueError('Resume Adam parameter update count changed')
            for name in ('exp_avg', 'exp_avg_sq'):
                value = item.get(name)
                if (not torch.is_tensor(value) or value.shape != parameter.shape
                        or not bool(torch.isfinite(value).all())):
                    raise ValueError('Resume Adam tensor shape or value changed')


def _restore(path, expected_signature, initialization, model, teacher, opt,
             sampler, stats, condition, max_step):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    required = {'step', 'local_step', 'global_step', 'signature', 'initialization',
                'condition', 'model', 'ema', 'optimizer', 'statistics', 'sampler', 'rng'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('New resume requires full model/EMA/Adam/RNG/sampler/statistics state')
    step = saved['local_step']
    if (isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= max_step
            or saved['step'] != step or saved['global_step'] != ORIGIN_STEP+step
            or saved['signature'] != expected_signature or saved['condition'] != condition
            or saved['initialization'] != initialization):
        raise ValueError('Warm50K resume condition, identity or local/global step changed')
    _validate_optimizer(saved['optimizer'], opt, step, condition)
    state = saved['sampler']
    if (not isinstance(state, dict) or state.get('n') != sampler.n
            or isinstance(state.get('pos'), bool) or not isinstance(state.get('pos'), int)
            or not 0 <= state['pos'] <= sampler.n
            or isinstance(state.get('epoch'), bool) or not isinstance(state.get('epoch'), int)
            or state['epoch'] < 0):
        raise ValueError('Invalid sampler resume state')
    permutation = state.get('perm')
    if (not torch.is_tensor(permutation) or permutation.dtype != torch.int64
            or permutation.shape != (sampler.n,)
            or not torch.equal(torch.sort(permutation).values, torch.arange(sampler.n))):
        raise ValueError('Invalid sampler resume permutation')
    rng = saved['rng']
    if not isinstance(rng, dict) or not {'python', 'numpy', 'torch_cpu'}.issubset(rng):
        raise ValueError('Missing resume RNG state')
    if next(model.parameters()).is_cuda and 'torch_cuda' not in rng:
        raise ValueError('CUDA resume requires saved CUDA RNG state')
    if condition == 'top64':
        if stats is None or not isinstance(saved['statistics'], dict):
            raise ValueError('Missing Top64 statistics resume state')
        stats.load_state_dict(saved['statistics'])
        if stats.updates != step or not stats.ready:
            raise ValueError('Top64 statistics and local optimizer updates differ')
    elif stats is not None or saved['statistics'] is not None:
        raise ValueError('Unexpected residual statistics in original SRA/baseline resume')
    model.load_state_dict(saved['model'], strict=True)
    teacher.load_state_dict(saved['ema'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    sampler.load_state_dict(state)
    teacher.eval().requires_grad_(False)
    model.train()
    legacy.restore_rng_state(rng)
    return step


def train(root, run, cfg, condition, arrays, train_rows, device='cuda'):
    root, run = Path(root).resolve(), Path(run)
    protocol = training_protocol(cfg, condition)
    source = _verify_source(root, cfg)
    ev._inside(run, root/'results')
    folder = ev._inside(run/'train'/ARM, run)
    if source.is_relative_to(folder.resolve()):
        raise ValueError('New run cannot contain or overwrite the mature source')
    folder.mkdir(parents=True, exist_ok=True)
    if verified_training(folder, protocol):
        print('[skip] verified warm50K training', condition, flush=True)
        return
    model, teacher, opt, initialization = initialize(source, device)
    if initialization != cfg['source_receipt']:
        raise ValueError('Mature source/model/optimizer initialization receipt changed')
    sig = signature(protocol)
    metadata = dict(signature=sig, protocol=protocol, initialization=initialization)
    meta_path = folder/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Warm50K training metadata changed')
    stats = make_statistics(condition, cfg, device,
        dim=model.y_embedder.embedding_table.weight.shape[1])
    # There is no complete source RNG/sampler history; every condition starts
    # the SAME declared local fork stream, after head/teacher initialization.
    seed_all(cfg['seed'])
    sampler = legacy.ShuffledMemmapSampler(len(train_rows), cfg['seed'])
    latest, step = folder/'latest.pt', 0
    if latest.exists():
        step = _restore(latest, sig, initialization, model, teacher, opt, sampler,
                        stats, condition, protocol['steps'])
        print('[resume]', condition, 'local', step, 'global', ORIGIN_STEP+step, flush=True)
    atomic_json(meta_path, metadata)
    records = folder/'records'
    records.mkdir(exist_ok=True)
    started, first = time.monotonic(), step+1
    with attention_context(device):
        while step < protocol['steps']:
            ids = train_rows[sampler.next_indices(256)]
            batches = [(torch.from_numpy(np.array(arrays['latents'][r], copy=True)).to(device=device, dtype=torch.float32),
                        torch.from_numpy(np.array(arrays['labels'][r], copy=True)).to(device=device, dtype=torch.long))
                       for r in (ids[o:o+8] for o in range(0, 256, 8))]
            values = update(model, teacher, opt, batches, condition, stats, step+1)
            step += 1
            if step == first or step in (1, 2, 199, 200, 201) or step % 10 == 0 or step == protocol['steps']:
                atomic_json(records/f'step_{step:06d}.json', dict(signature=sig, **values,
                    teacher_tracking=tracking(model, teacher),
                    elapsed_current_session=time.monotonic()-started))
            if step == first or step % 100 == 0 or step == protocol['steps']:
                save_torch(latest, dict(step=step, local_step=step, global_step=ORIGIN_STEP+step,
                    signature=sig, initialization=initialization, condition=condition,
                    model=model.state_dict(), ema=teacher.state_dict(), optimizer=opt.state_dict(),
                    statistics=None if stats is None else stats.state_dict(),
                    sampler=sampler.state_dict(), rng=legacy.capture_rng_state()))
                print('[train]', condition, step, values, flush=True)
    save_torch(folder/'checkpoint_final.pt', dict(step=ORIGIN_STEP+step, local_step=step,
        signature=sig, model=model.state_dict(), ema=teacher.state_dict()))
    names = ['metadata.json', 'checkpoint_final.pt', 'latest.pt']
    if stats is not None:
        save_torch(folder/'statistics.pt', dict(signature=sig, statistics=stats.state_dict()))
        names.append('statistics.pt')
    names += [p.relative_to(folder).as_posix() for p in sorted(records.glob('*.json'))]
    atomic_json(folder/'TRAIN_DONE.json', dict(signature=sig, step=step,
        global_step=ORIGIN_STEP+step, files={name:sha256(folder/name) for name in names}))
    _verify_source(root, cfg)
    print('[done] warm50K', condition, 'global', ORIGIN_STEP+step, flush=True)
