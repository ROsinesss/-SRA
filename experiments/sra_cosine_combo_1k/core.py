"""Single matched cosine-SRA combination: lambda0.2 and head learning rate1e-4.

Restart the same mature50K raw backbone and inherited Adam history, not an
existing51K auxiliary checkpoint. Old sources and outputs remain immutable.
The only new arm completes the fixed lambda/head-LR two-by-two comparison.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_warm50k_1k import core as warm

fast, base, legacy = warm.fast, warm.base, warm.legacy
ev = warm.ev
CONDITIONS = ('combo',)
TEACHER_DECAYS = dict(combo=.99)
MAX_ALIGNMENTS = dict(combo=.2)
HEAD_LRS = dict(combo=1e-4)
BACKBONE_LR = 2e-5
EVAL_EMA_DECAY = .99
WARMUP_UPDATES = 200
ORIGIN_STEP, STEPS, ARM = 50000, 1000, 'sra'
atomic_json, sha256, signature = warm.atomic_json, warm.sha256, warm.signature
seed_all, attention_context = warm.seed_all, warm.attention_context
save_torch, tracking = warm.save_torch, warm.tracking


def teacher_decay(condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown cosine/teacher condition: '+str(condition))
    return TEACHER_DECAYS[condition]


def alignment_weight(condition, step):
    teacher_decay(condition)
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError('step must be a positive one-based optimizer update')
    return MAX_ALIGNMENTS[condition]*min((step-1)/(WARMUP_UPDATES-1), 1.)


def make_loss():
    # No transpose or replacement criterion: preserve the official default dim.
    return base.upstream()[0].SRALoss(prediction='v', path_type='linear',
        weighting='uniform', block_out_s=3, block_out_t=8,
        t_max=.2, loss_type='cos')


def _optimizer_groups(model, opt):
    """Fail closed on role layout; never modify/rebuild inherited Adam states."""
    if len(opt.param_groups) != 2:
        raise ValueError('Expected inherited backbone and fresh-head Adam groups')
    backbone, head = opt.param_groups
    wanted_head = {id(p) for p in model.ap_head.parameters()}
    wanted_backbone = {id(p) for p in model.parameters() if p.requires_grad and id(p) not in wanted_head}
    got_head = [id(p) for p in head['params']]
    got_backbone = [id(p) for p in backbone['params']]
    if (set(got_head) != wanted_head or len(got_head) != len(wanted_head)
            or set(got_backbone) != wanted_backbone or len(got_backbone) != len(wanted_backbone)):
        raise ValueError('Backbone/head optimizer roles differ from the declared model')
    return backbone, head


def configure_optimizer(model, opt, condition):
    """Only set the fresh head group's LR; keep every mature moment/counter."""
    teacher_decay(condition)
    backbone, head = _optimizer_groups(model, opt)
    if backbone['lr'] != BACKBONE_LR or head['lr'] != BACKBONE_LR:
        raise ValueError('Source optimizer is not the unchanged mature2e-5 recipe')
    if any(p in opt.state for p in head['params']):
        raise ValueError('Fresh head unexpectedly has inherited Adam history')
    head['lr'] = HEAD_LRS[condition]
    return effective_lrs(model, opt, condition)


def effective_lrs(model, opt, condition):
    teacher_decay(condition)
    backbone, head = _optimizer_groups(model, opt)
    if backbone['lr'] != BACKBONE_LR or head['lr'] != HEAD_LRS[condition]:
        raise ValueError('Runtime backbone/head learning rate differs from the condition')
    return dict(backbone=backbone['lr'], head=head['lr'])


def initialize(checkpoint, condition, device='cpu'):
    teacher_decay(condition)
    model, teacher, opt, receipt = warm.initialize(checkpoint, device)
    configure_optimizer(model, opt, condition)
    evaluation_ema = copy.deepcopy(teacher).eval().requires_grad_(False)
    fast.assert_initial_sync(model, evaluation_ema)
    return model, teacher, evaluation_ema, opt, receipt


def update(model, teacher, evaluation_ema, opt, batches, condition, step):
    """One global update: accumulated backward -> Adam -> two independent EMAs."""
    decay = teacher_decay(condition)
    coefficient = alignment_weight(condition, step)
    lrs = effective_lrs(model, opt, condition)
    if teacher is evaluation_ema or model is teacher or model is evaluation_ema:
        raise ValueError('Student, training teacher and evaluation EMA must be distinct')
    if not batches or any(len(x) == 0 or len(x) != len(y) for x, y in batches):
        raise ValueError('Invalid empty/mismatched accumulation')
    model.train()
    teacher.eval().requires_grad_(False)
    evaluation_ema.eval().requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    criterion = make_loss()
    count = sum(len(x) for x, _ in batches)
    total_fm = total_aux = 0.
    for x, y in batches:
        fm, aux = criterion(base.ReferenceClock(model), x, base.ReferenceClock(teacher), y)
        fm, aux = fm.mean(), aux.mean()  # Official train.py reduces [B,D] to a scalar.
        loss = fm if coefficient == 0. else fm+coefficient*aux
        if not all(bool(torch.isfinite(value)) for value in (fm, aux, loss)):
            raise FloatingPointError('Nonfinite cosine SRA loss')
        (loss*(len(x)/count)).backward()
        total_fm += float(fm.detach())*len(x)/count
        total_aux += float(aux.detach())*len(x)/count
    head_has_grad = any(p.grad is not None for p in model.ap_head.parameters())
    if head_has_grad != (coefficient > 0.):
        raise RuntimeError('Unexpected cosine-head gradient path')
    if any(p.grad is not None for net in (teacher, evaluation_ema) for p in net.parameters()):
        raise RuntimeError('A teacher/evaluation EMA received gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    update_ema = base.upstream()[2]
    update_ema(teacher, model, decay=decay)
    update_ema(evaluation_ema, model, decay=EVAL_EMA_DECAY)
    return dict(step=step, local_step=step, global_step=ORIGIN_STEP+step,
        condition=condition, fm=total_fm, alignment=total_aux,
        alignment_weight=coefficient, weighted_alignment=coefficient*total_aux,
        objective=total_fm+coefficient*total_aux,
        teacher_ema_decay=decay, eval_ema_decay=EVAL_EMA_DECAY,
        cosine_dim=1, optimizer_lrs=lrs, preclip_grad_norm=float(norm), head_has_grad=head_has_grad,
        teacher_gradients_absent=True, evaluation_ema_gradients_absent=True)


def training_protocol(cfg, condition):
    decay = teacher_decay(condition)
    steps, align = cfg.get('steps'), cfg.get('alignment', {})
    if (isinstance(steps, bool) or not isinstance(steps, int)
            or not 1 <= steps <= STEPS or cfg.get('origin_step') != ORIGIN_STEP):
        raise ValueError('Expected a local1..1000 fork from global50000')
    expected = dict(type='cos', coefficients=MAX_ALIGNMENTS, warmup_updates=200, cosine_dim=1,
        eval_ema_decay=.99, teacher_decays=TEACHER_DECAYS)
    if any(align.get(name) != value for name, value in expected.items()):
        raise ValueError('Cosine/EMA schedule differs from the declared experiment')
    if cfg.get('head_learning_rates') != HEAD_LRS or cfg.get('optimizer', {}).get('lr') != BACKBONE_LR:
        raise ValueError('Backbone/head learning-rate protocol changed')
    receipt = cfg.get('source_receipt')
    digest = receipt.get('source_sha256') if isinstance(receipt, dict) else None
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Missing mature-source byte identity')
    return dict(workflow=signature(cfg), arm=ARM, condition=condition,
        steps=steps, origin_step=ORIGIN_STEP, global_step=ORIGIN_STEP+steps,
        source_receipt=receipt, source=cfg['initial_checkpoint'],
        teacher_ema_decay=decay, eval_ema_decay=EVAL_EMA_DECAY,
        auxiliary_max=MAX_ALIGNMENTS[condition], warmup_updates=WARMUP_UPDATES,
        schedule=f'lambda(k)={MAX_ALIGNMENTS[condition]}*min((k-1)/199,1), LOCAL one-based optimizer update k',
        loss='unchanged official SRALoss cos default dim=1 on [B,N,D]; scalar mean of [B,D]',
        target='online training-teacher raw h7, paired lower-noise input; no whitening/residual',
        head='official h2 head 768->1536->768',
        optimizer=dict(cfg.get('optimizer') or {}, head_lr=HEAD_LRS[condition]),
        backbone_lr=BACKBONE_LR, head_lr=HEAD_LRS[condition],
        ema_order='each once after the complete accumulated Adam step; eval EMA never supplies targets',
        fork='same mature raw backbone+mapped Adam; identical fresh head and synchronized teacher/eval EMA; common new RNG/sampler',
        comparison='combo versus A changes only headLR2e-5->1e-4; versus B changes only max lambda.5->.2; baseline and all controls share the same mature50K origin and added1K updates',
        resume='full model/teacher/eval EMA/Adam/sampler/all RNG; no restart of LOCAL warmup')


def verified_training(folder, protocol):
    folder = Path(folder)
    if not (folder/'TRAIN_DONE.json').exists():
        return None
    done = json.loads((folder/'TRAIN_DONE.json').read_bytes())
    required = {'metadata.json', 'checkpoint_final.pt', 'latest.pt'}
    if (done.get('step') != protocol['steps'] or done.get('global_step') != protocol['global_step']
            or not required.issubset(done.get('files', {}))):
        raise ValueError('Incomplete/wrong-step cosine training receipt')
    for name in done['files']:
        ev._inside(folder/name, folder)
        if (not name or '\\' in name or ':' in name or Path(name).is_absolute()
                or '..' in name.split('/') or Path(name).suffix not in ('.json', '.pt')):
            raise ValueError('Unsafe cosine training artifact receipt')
    return base.verified_training(folder, protocol)


def _restore(path, expected_signature, initialization, model, teacher,
             evaluation_ema, opt, sampler, condition, max_step):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    required = {'step', 'local_step', 'global_step', 'signature', 'initialization',
        'condition', 'model', 'teacher', 'ema', 'optimizer', 'sampler', 'rng',
        'teacher_ema_decay', 'eval_ema_decay'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('Resume requires separate teacher/eval EMA and full training state')
    step = saved['local_step']
    if (isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= max_step
            or saved['step'] != step or saved['global_step'] != ORIGIN_STEP+step
            or saved['signature'] != expected_signature or saved['condition'] != condition
            or saved['initialization'] != initialization
            or saved['teacher_ema_decay'] != teacher_decay(condition)
            or saved['eval_ema_decay'] != EVAL_EMA_DECAY):
        raise ValueError('Resume identity, LOCAL/global step or EMA coefficients changed')
    warm._validate_optimizer(saved['optimizer'], opt, step, condition)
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
    for net, name in ((model, 'model'), (teacher, 'teacher'), (evaluation_ema, 'ema')):
        net.load_state_dict(saved[name], strict=True)
    opt.load_state_dict(saved['optimizer'])
    effective_lrs(model, opt, condition)
    sampler.load_state_dict(state)
    teacher.eval().requires_grad_(False)
    evaluation_ema.eval().requires_grad_(False)
    model.train()
    legacy.restore_rng_state(rng)
    return step


def train(root, run, cfg, condition, arrays, train_rows, device='cuda'):
    root, run = Path(root).resolve(), Path(run)
    protocol = training_protocol(cfg, condition)
    source = warm._verify_source(root, cfg)
    ev._inside(run, root/'results')
    folder = ev._inside(run/'train'/ARM, run)
    if source.is_relative_to(folder.resolve()):
        raise ValueError('Output cannot contain the mature source')
    folder.mkdir(parents=True, exist_ok=True)
    if verified_training(folder, protocol):
        print('[skip] verified cosine training', condition, flush=True)
        return
    model, teacher, evaluation_ema, opt, initialization = initialize(source, condition, device)
    if initialization != cfg['source_receipt']:
        raise ValueError('Mature-source initialization receipt changed')
    sig = signature(protocol)
    metadata = dict(signature=sig, protocol=protocol, initialization=initialization)
    meta_path = folder/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_bytes()) != metadata:
        raise ValueError('Cosine training metadata changed')
    seed_all(cfg['seed'])
    sampler = legacy.ShuffledMemmapSampler(len(train_rows), cfg['seed'])
    latest, step = folder/'latest.pt', 0
    if latest.exists():
        step = _restore(latest, sig, initialization, model, teacher, evaluation_ema,
            opt, sampler, condition, protocol['steps'])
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
            values = update(model, teacher, evaluation_ema, opt, batches, condition, step+1)
            step += 1
            if step == first or step in (1, 2, 199, 200, 201) or step % 10 == 0 or step == protocol['steps']:
                atomic_json(records/f'step_{step:06d}.json', dict(signature=sig, **values,
                    teacher_tracking=tracking(model, teacher),
                    evaluation_ema_tracking=tracking(model, evaluation_ema),
                    elapsed_current_session=time.monotonic()-started))
            if step == first or step % 100 == 0 or step == protocol['steps']:
                save_torch(latest, dict(step=step, local_step=step, global_step=ORIGIN_STEP+step,
                    signature=sig, initialization=initialization, condition=condition,
                    teacher_ema_decay=teacher_decay(condition), eval_ema_decay=EVAL_EMA_DECAY,
                    model=model.state_dict(), teacher=teacher.state_dict(), ema=evaluation_ema.state_dict(),
                    optimizer=opt.state_dict(), sampler=sampler.state_dict(), rng=legacy.capture_rng_state()))
                print('[train]', condition, step, values, flush=True)
    save_torch(folder/'checkpoint_final.pt', dict(step=ORIGIN_STEP+step, local_step=step,
        signature=sig, condition=condition, teacher_ema_decay=teacher_decay(condition),
        eval_ema_decay=EVAL_EMA_DECAY, model=model.state_dict(),
        teacher=teacher.state_dict(), ema=evaluation_ema.state_dict()))
    names = ['metadata.json', 'checkpoint_final.pt', 'latest.pt']
    names += [p.relative_to(folder).as_posix() for p in sorted(records.glob('*.json'))]
    atomic_json(folder/'TRAIN_DONE.json', dict(signature=sig, step=step,
        global_step=ORIGIN_STEP+step, files={name:sha256(folder/name) for name in names}))
    warm._verify_source(root, cfg)
    print('[done] cosine teacher', condition, 'global', ORIGIN_STEP+step, flush=True)
