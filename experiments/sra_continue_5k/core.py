"""Exact continuation of the accepted fast-EMA pilot; no new learning rule."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import time

import numpy as np
import torch

from experiments.sra_fast_ema_pilot import core as fast

base, legacy = fast.base, fast.legacy
atomic_json, sha256, signature = fast.atomic_json, fast.sha256, fast.signature
seed_all, attention_context = fast.seed_all, fast.attention_context
initialize, optimizer, save_torch = fast.initialize, fast.optimizer, fast.save_torch
update, tracking = fast.update, fast.tracking
verified_training = fast.verified_training


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(name+' must be a positive integer')
    return value


def _relative(root, name):
    """Reject traversals and links before opening any provenance-bearing file."""
    path = PurePosixPath(name) if isinstance(name, str) else None
    if (path is None or not name or '\\' in name or ':' in name or path.is_absolute()
            or any(part in ('..', '.') for part in name.split('/'))):
        raise ValueError('Unsafe continuation source path')
    root = Path(root).resolve()
    candidate = root.joinpath(*path.parts)
    for part in (candidate, *candidate.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError('Continuation source cannot contain symbolic links')
    if not candidate.resolve().is_relative_to(root):
        raise ValueError('Continuation source leaves project root')
    return candidate


def training_protocol(cfg, arm):
    fast.alignment_weight(arm, 1)
    continuation = cfg['continuation']
    start = _positive_int(continuation['start_step'], 'start_step')
    target = _positive_int(continuation['target_step'], 'target_step')
    if target <= start or cfg['steps'] != target:
        raise ValueError('Continuation must increase the same global update count')
    source = continuation['sources'][arm]
    for name in ('signature', 'latest_sha256'):
        value = source[name]
        if (not isinstance(value, str) or len(value) != 64
                or any(c not in '0123456789abcdef' for c in value)):
            raise ValueError('Invalid source '+name)
    if not isinstance(source['initialization'], dict):
        raise ValueError('Missing source initialization receipt')
    return dict(workflow=signature(cfg), arm=arm, steps=target,
        start_step=start, continuation_source=source,
        ema_decay=fast.EMA_DECAY,
        auxiliary_max=fast.MAX_ALIGNMENT if arm == 'sra' else 0.,
        warmup_updates=fast.WARMUP_UPDATES,
        schedule='lambda(k)=0.2*min((k-1)/199,1), original one-based global optimizer update k; baseline=0',
        resume='restore model, EMA, AdamW, sampler and Python/NumPy/Torch RNG; no schedule or EMA reset')


def validate_source(root, cfg, arm, source_path, source_protocol, initialization):
    """Verify the original read-only DONE chain before deserializing latest.pt."""
    protocol = training_protocol(cfg, arm)
    source = protocol['continuation_source']
    path = _relative(root, source['relative'])
    if Path(source_path).resolve() != path or path.name != 'latest.pt':
        raise ValueError('Continuation requires the exact declared latest.pt')
    if (signature(source_protocol) != source['signature']
            or source_protocol.get('arm') != arm
            or source_protocol.get('steps') != protocol['start_step']):
        raise ValueError('Continuation source protocol/step/arm mismatch')
    if initialization != source['initialization']:
        raise ValueError('Continuation initialization receipt changed')
    folder = path.parent
    done = json.loads((folder/'TRAIN_DONE.json').read_text())
    for name, digest in done['files'].items():
        _relative(root, (folder/str(name)).relative_to(Path(root).resolve()).as_posix())
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('Malformed source artifact hash receipt')
        if name not in ('latest.pt', 'checkpoint_final.pt'):
            if not name.endswith('.json') or sha256(folder/name) != digest:
                raise ValueError('Source JSON training artifact changed: '+name)
    if (done.get('step') != protocol['start_step']
            or done.get('signature') != source['signature']
            or not {'metadata.json', 'latest.pt', 'checkpoint_final.pt'}.issubset(done['files'])
            or done['files']['latest.pt'] != source['latest_sha256']):
        raise ValueError('Source training receipt does not certify the required latest.pt')
    metadata = json.loads((folder/'metadata.json').read_text())
    if (metadata.get('signature') != source['signature']
            or metadata.get('protocol') != source_protocol
            or metadata.get('initialization') != initialization
            or sha256(path) != source['latest_sha256']):
        raise ValueError('Continuation source initialization or checkpoint changed')
    # Source final weights are redundant for continuation: only the complete
    # rolling state carries Adam/sampler/RNG. Its original final hash receipt is
    # retained above, but the large final file need not still be present. The
    # new milestone's own completion/evaluation gate DOES verify its final file.
    return path


def _restore(path, expected_signature, initialization, model, teacher, opt, sampler,
             min_step, max_step):
    # These are locally created, hash-verified full training states, not untrusted
    # downloaded model pickles. NumPy/Python RNG tuples require weights_only=False.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    required = {'step', 'signature', 'initialization', 'model', 'ema',
                'optimizer', 'sampler', 'rng'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('Resume requires full optimizer/sampler/RNG state, not final weights')
    step = _positive_int(saved['step'], 'saved step')
    if (saved['signature'] != expected_signature or saved['initialization'] != initialization
            or not min_step <= step <= max_step):
        raise ValueError('Invalid continuation resume identity or step')
    if (not isinstance(saved['optimizer'], dict)
            or not {'param_groups', 'state'}.issubset(saved['optimizer'])
            or not saved['optimizer']['state']):
        raise ValueError('Missing AdamW resume state')
    for group in saved['optimizer']['param_groups']:
        if (group.get('lr') != 1e-4 or group.get('betas') != (.9, .999)
                or group.get('eps') != 1e-8 or group.get('weight_decay') != 0.
                or group.get('foreach') is not False):
            raise ValueError('Source optimizer hyperparameters changed')
    sampler_state = saved['sampler']
    if (not isinstance(sampler_state, dict)
            or sampler_state.get('n') != sampler.n
            or isinstance(sampler_state.get('pos'), bool)
            or not isinstance(sampler_state.get('pos'), int)
            or not 0 <= sampler_state['pos'] <= sampler.n
            or not isinstance(sampler_state.get('epoch'), int)
            or sampler_state['epoch'] < 0):
        raise ValueError('Invalid sampler resume state')
    permutation = sampler_state.get('perm')
    if (not torch.is_tensor(permutation) or permutation.dtype != torch.int64
            or permutation.shape != (sampler.n,)
            or not torch.equal(torch.sort(permutation).values, torch.arange(sampler.n))):
        raise ValueError('Invalid sampler permutation')
    rng = saved['rng']
    if not isinstance(rng, dict) or not {'python', 'numpy', 'torch_cpu'}.issubset(rng):
        raise ValueError('Missing RNG state')
    if next(model.parameters()).is_cuda and 'torch_cuda' not in rng:
        raise ValueError('CUDA continuation requires saved CUDA RNG state')
    model.load_state_dict(saved['model'], strict=True)
    teacher.load_state_dict(saved['ema'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    sampler.load_state_dict(sampler_state)
    teacher.eval().requires_grad_(False)
    model.train()
    legacy.restore_rng_state(rng)
    del saved
    return step


def load_for_continuation(root, cfg, arm, model, teacher, opt, sampler,
                          source_path, source_protocol, initialization):
    """Reusable GPU smoke entry: restore the source without writing into it."""
    path = validate_source(root, cfg, arm, source_path, source_protocol, initialization)
    protocol = training_protocol(cfg, arm)
    step = protocol['start_step']
    return _restore(path, protocol['continuation_source']['signature'], initialization,
                    model, teacher, opt, sampler, step, step)


def train(root, run, cfg, arm, arrays, train_rows, source_path, source_protocol, device='cuda'):
    root, run = Path(root).resolve(), Path(run)
    protocol = training_protocol(cfg, arm)
    source = protocol['continuation_source']
    target = protocol['steps']
    folder = run/'train'/arm
    if folder.resolve() == Path(source_path).resolve().parent:
        raise ValueError('Continuation cannot write into the source training folder')
    folder.mkdir(parents=True, exist_ok=True)
    if verified_training(folder, protocol):
        done = json.loads((folder/'TRAIN_DONE.json').read_text())
        if done.get('step') != target:
            raise ValueError('Completed continuation has wrong global step')
        validate_source(root, cfg, arm, source_path, source_protocol, source['initialization'])
        print('[skip] verified continuation', arm, target, flush=True)
        return
    model, teacher, initialization = initialize(root/cfg['initial_checkpoint'], device)
    validate_source(root, cfg, arm, source_path, source_protocol, initialization)
    sig = signature(protocol)
    metadata = dict(signature=sig, protocol=protocol, initialization=initialization)
    meta_path = folder/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Continuation metadata changed')
    # A full state restore is mandatory before any optimizer update. Creating the
    # architecture above does not reset the restored EMA, Adam, sampler or RNG.
    opt = optimizer(model)
    sampler = legacy.ShuffledMemmapSampler(len(train_rows), cfg['seed'])
    latest = folder/'latest.pt'
    if latest.exists():
        step = _restore(latest, sig, initialization, model, teacher, opt, sampler,
                        protocol['start_step'], target)
    else:
        step = load_for_continuation(root, cfg, arm, model, teacher, opt, sampler,
                                    source_path, source_protocol, initialization)
    atomic_json(meta_path, metadata)
    print('[continue]', arm, 'global step', step, 'target', target,
          'next lambda', fast.alignment_weight(arm, step+1), flush=True)
    records = folder/'records'
    records.mkdir(exist_ok=True)
    session_start, first_step = time.monotonic(), step+1
    with attention_context(device):
        while step < target:
            ids = train_rows[sampler.next_indices(256)]
            batches = []
            for offset in range(0, 256, 8):
                rows = ids[offset:offset+8]
                x = torch.from_numpy(np.array(arrays['latents'][rows], copy=True)).to(device=device, dtype=torch.float32)
                y = torch.from_numpy(np.array(arrays['labels'][rows], copy=True)).to(device=device, dtype=torch.long)
                batches.append((x, y))
            values = update(model, teacher, opt, batches, arm, step+1)
            step += 1
            if step == first_step or step % 10 == 0 or step == target:
                atomic_json(records/f'step_{step:06d}.json', dict(signature=sig, **values,
                    teacher_tracking=tracking(model, teacher),
                    elapsed_current_session=time.monotonic()-session_start))
            if step == first_step or step % 100 == 0 or step == target:
                save_torch(latest, dict(step=step, signature=sig, initialization=initialization,
                    model=model.state_dict(), ema=teacher.state_dict(), optimizer=opt.state_dict(),
                    sampler=sampler.state_dict(), rng=legacy.capture_rng_state()))
                print('[train]', arm, step, values, flush=True)
    save_torch(folder/'checkpoint_final.pt', dict(step=target, signature=sig,
        model=model.state_dict(), ema=teacher.state_dict()))
    files = ['metadata.json', 'checkpoint_final.pt', 'latest.pt']
    files += [p.relative_to(folder).as_posix() for p in sorted(records.glob('*.json'))]
    atomic_json(folder/'TRAIN_DONE.json', dict(signature=sig, step=target,
        files={name:sha256(folder/name) for name in files}))
    # Never rewrite or clean the source, including its latest.pt or receipts.
    validate_source(root, cfg, arm, source_path, source_protocol, initialization)
    print('[done] continuation', arm, target, flush=True)
