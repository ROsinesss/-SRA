"""Matched50K-to51K backbone-LR experiment with a same-LR FM baseline.

Source Adam history is validated at2e-5, then only both parameter-group LRs
change to1e-4. No optimizer moments or counters are reset. The old low-LR
experiments remain immutable and are references, not replacement baselines.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_cosine_targets_1k import core as previous
from experiments.sra_residual_ablation.moments import OnlineResidual
from experiments.sra_residual_target.core import TeacherTargetClock

warm, fast, base, legacy = previous.warm, previous.fast, previous.base, previous.legacy
ev = previous.ev
CONDITIONS = ('baseline', 'sra', 'residual_top64')
TEACHER_DECAYS = dict(baseline=.99, sra=.99, residual_top64=.99)
MAX_ALIGNMENTS = dict(baseline=0., sra=.2, residual_top64=.2)
HEAD_LRS = dict(baseline=1e-4, sra=1e-4, residual_top64=1e-4)
LOSS_TYPES = dict(baseline='cos', sra='cos', residual_top64='sml1')
SMOOTH_L1_BETA = .05
SOURCE_LR = 2e-5
BACKBONE_LR, EVAL_EMA_DECAY, WARMUP_UPDATES = 1e-4, .99, 200
ORIGIN_STEP, STEPS, ARM = 50000, 1000, 'sra'
TARGET_CONFIG = dict(shallow_h=2, deep_h=10, spatial_center=True, mode='top64',
    top_k=64, moment_decay=.95, refresh=50, ridge=.01, epsilon=.05,
    coordinates='symmetric_768_channels', normalization=None, patch_weights=None)
atomic_json, sha256, signature = previous.atomic_json, previous.sha256, previous.signature
seed_all, attention_context = previous.seed_all, previous.attention_context
save_torch, tracking = previous.save_torch, previous.tracking
_optimizer_groups = previous._optimizer_groups


def teacher_decay(condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown backbone-LR condition: '+str(condition))
    return TEACHER_DECAYS[condition]


def make_loss(condition='sra'):
    """Use the official per-arm criterion, without changing the target clock.

    Raw-h7 SRA uses official cosine dim1; residual targets use the original
    ambient-channel Smooth-L1 beta0.05. Baseline's cosine is diagnostic only.
    """
    teacher_decay(condition)
    return base.upstream()[0].SRALoss(prediction='v',path_type='linear',
        weighting='uniform',block_out_s=3,block_out_t=8,t_max=.2,
        loss_type=LOSS_TYPES[condition])


def alignment_weight(condition, step):
    teacher_decay(condition)
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError('step must be a positive one-based optimizer update')
    return MAX_ALIGNMENTS[condition]*min((step-1)/(WARMUP_UPDATES-1), 1.)


def make_statistics(condition, cfg, device, dim=768):
    teacher_decay(condition)
    if cfg.get('residual_target') != TARGET_CONFIG:
        raise ValueError('Residual target configuration differs from the locked recipe')
    if condition != 'residual_top64':
        return None
    return OnlineResidual('top64', dim=dim, decay=.95, refresh=50, ridge=.01,
        epsilon=.05, device=device, top_k=min(64, dim))


def effective_lrs(model, opt, condition):
    teacher_decay(condition)
    backbone, head = _optimizer_groups(model, opt)
    if backbone['lr'] != BACKBONE_LR or head['lr'] != HEAD_LRS[condition]:
        raise ValueError('Runtime backbone/head LR differs from the declared condition')
    return dict(backbone=backbone['lr'], head=head['lr'])


def configure_optimizer(model, opt, condition):
    teacher_decay(condition)
    backbone, head = _optimizer_groups(model, opt)
    if backbone['lr'] != SOURCE_LR or head['lr'] != SOURCE_LR:
        raise ValueError('Source Adam is not the unchanged mature2e-5 recipe')
    if any(p in opt.state for p in head['params']):
        raise ValueError('Fresh head must not inherit Adam history')
    backbone['lr'] = BACKBONE_LR
    head['lr'] = HEAD_LRS[condition]
    return effective_lrs(model, opt, condition)


def initialize(checkpoint, condition, device='cpu'):
    teacher_decay(condition)
    model, teacher, opt, receipt = warm.initialize(checkpoint, device)
    configure_optimizer(model, opt, condition)
    evaluation_ema = copy.deepcopy(teacher).eval().requires_grad_(False)
    fast.assert_initial_sync(model, evaluation_ema)
    return model, teacher, evaluation_ema, opt, receipt


def _statistics_for_update(condition, stats, step):
    if condition == 'residual_top64':
        if not isinstance(stats, OnlineResidual):
            raise ValueError('Residual target requires the original Top64 moments')
        expected = dict(dim=stats.dim,decay=.95,refresh=50,ridge=.01,
            epsilon=.05,mode='top64',top_k=min(64,stats.dim))
        if stats._config() != expected or stats.updates != step-1:
            raise ValueError('Residual statistics configuration/update counter changed')
        used = stats.summary()
        if alignment_weight(condition, step) > 0 and not used['ready']:
            raise ValueError('Positive residual alignment requires a completed transform')
        return used
    if stats is not None:
        raise ValueError('Raw SRA must not use residual moments')
    return None


def update(model, teacher, evaluation_ema, opt, batches, condition, step, stats=None):
    """Global backward, one Adam step, two EMAs, then one moments commit.

    The residual wrapper uses h2/h10 from one paired teacher forward and only
    previously completed A/W. Global moments include every accumulation token.
    SRA cosine remains across spatial dimension1 of[B,N,D], not channels;
    residual Smooth-L1 averages the original ambient[B,N,D] coordinates.
    """
    decay = teacher_decay(condition)
    coefficient = alignment_weight(condition, step)
    lrs = effective_lrs(model, opt, condition)
    if teacher is evaluation_ema or model is teacher or model is evaluation_ema:
        raise ValueError('Student, teacher and evaluation EMA must be separate')
    if not batches or any(len(x) == 0 or len(x) != len(y) for x,y in batches):
        raise ValueError('Invalid empty/mismatched accumulation')
    used = _statistics_for_update(condition, stats, step)
    model.train()
    teacher.eval().requires_grad_(False)
    evaluation_ema.eval().requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    criterion = make_loss(condition)
    if stats is None:
        target_model = base.ReferenceClock(teacher)
    else:
        stats.begin_step()
        target_model = TeacherTargetClock(teacher, stats)
    count = sum(len(x) for x,_ in batches)
    total_fm = total_aux = 0.
    for x,y in batches:
        fm, aux = criterion(base.ReferenceClock(model), x, target_model, y)
        fm, aux = fm.mean(), aux.mean()
        loss = fm if coefficient == 0. else fm+coefficient*aux
        if not all(bool(torch.isfinite(value)) for value in (fm,aux,loss)):
            raise FloatingPointError('Nonfinite backbone-LR loss')
        (loss*(len(x)/count)).backward()
        total_fm += float(fm.detach())*len(x)/count
        total_aux += float(aux.detach())*len(x)/count
    head_has_grad = any(p.grad is not None for p in model.ap_head.parameters())
    if head_has_grad != (coefficient > 0):
        raise RuntimeError('Unexpected auxiliary-head gradient path')
    if any(p.grad is not None for net in (teacher,evaluation_ema) for p in net.parameters()):
        raise RuntimeError('A teacher/evaluation EMA received gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    update_ema = base.upstream()[2]
    update_ema(teacher,model,decay=decay)
    update_ema(evaluation_ema,model,decay=EVAL_EMA_DECAY)
    if stats is not None:
        stats.end_step(step)
    result = dict(step=step,local_step=step,global_step=ORIGIN_STEP+step,condition=condition,
        fm=total_fm,alignment=total_aux,alignment_weight=coefficient,
        weighted_alignment=coefficient*total_aux,objective=total_fm+coefficient*total_aux,
        teacher_ema_decay=decay,eval_ema_decay=EVAL_EMA_DECAY,
        loss_type=LOSS_TYPES[condition],
        smooth_l1_beta=SMOOTH_L1_BETA if LOSS_TYPES[condition] == 'sml1' else None,
        cosine_dim=1 if LOSS_TYPES[condition] == 'cos' else None,
        optimizer_lrs=lrs,source_optimizer_lr=SOURCE_LR,
        preclip_grad_norm=float(norm),head_has_grad=head_has_grad,
        teacher_gradients_absent=True,evaluation_ema_gradients_absent=True)
    if stats is not None:
        result.update(statistics_used=used,statistics_after=stats.summary(),
            target_cold_start=not used['ready'])
    return result


def training_protocol(cfg, condition):
    decay = teacher_decay(condition)
    steps, align = cfg.get('steps'),cfg.get('alignment',{})
    if (isinstance(steps,bool) or not isinstance(steps,int) or not 1 <= steps <= STEPS
            or cfg.get('origin_step') != ORIGIN_STEP):
        raise ValueError('Expected local1..1000 updates from mature global50000')
    expected = dict(type='per_condition',loss_types=LOSS_TYPES,smooth_l1_beta=SMOOTH_L1_BETA,
        coefficients=MAX_ALIGNMENTS,warmup_updates=200,
        cosine_dim=1,eval_ema_decay=.99,teacher_decays=TEACHER_DECAYS)
    if any(align.get(k) != v for k,v in expected.items()):
        raise ValueError('Declared per-condition loss/EMA/warmup recipe changed')
    if cfg.get('head_learning_rates') != HEAD_LRS or cfg.get('optimizer',{}).get('lr') != BACKBONE_LR:
        raise ValueError('Declared backbone/head LR changed')
    make_statistics(condition,cfg,'cpu',dim=1)
    receipt = cfg.get('source_receipt')
    digest = receipt.get('source_sha256') if isinstance(receipt,dict) else None
    if (not isinstance(digest,str) or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Missing mature-source byte identity')
    target = (copy.deepcopy(TARGET_CONFIG) if condition == 'residual_top64' else
        'none; FM-only backward with matched raw-h7 diagnostic/RNG forward' if condition == 'baseline' else
        'online raw teacher h7; no residual, centering or whitening')
    return dict(workflow=signature(cfg),arm=ARM,condition=condition,steps=steps,
        origin_step=ORIGIN_STEP,global_step=ORIGIN_STEP+steps,source_receipt=receipt,
        source=cfg['initial_checkpoint'],teacher_ema_decay=decay,eval_ema_decay=EVAL_EMA_DECAY,
        auxiliary_max=MAX_ALIGNMENTS[condition],warmup_updates=WARMUP_UPDATES,
        schedule=f'lambda(k)={MAX_ALIGNMENTS[condition]}*min((k-1)/199,1), LOCAL one-based update',
        loss=('official Smooth-L1 beta0.05, scalar mean of ambient[B,N,D]' if LOSS_TYPES[condition] == 'sml1'
              else 'official SRALoss cos default dim1 on[B,N,D], scalar mean of[B,D]'),
        loss_type=LOSS_TYPES[condition],
        smooth_l1_beta=SMOOTH_L1_BETA if LOSS_TYPES[condition] == 'sml1' else None,
        cosine_dim=1 if LOSS_TYPES[condition] == 'cos' else None,
        target=target,head='unchanged official h2 head 768->1536->768',
        optimizer=dict(cfg.get('optimizer') or {},head_lr=HEAD_LRS[condition]),
        backbone_lr=BACKBONE_LR,head_lr=HEAD_LRS[condition],source_optimizer_lr=SOURCE_LR,
        ema_order='teacher and independent evaluation EMA once after complete accumulated Adam step',
        residual_order=('previous completed A/W target; collect all pre-update teacher tokens; '
            'moments commit once after Adam/EMAs; solve at local1 and multiples50'
            if condition == 'residual_top64' else None),
        fork='same mature raw backbone+mapped Adam at source2e-5; change only group LRs to1e-4; same fresh head and synchronized teacher/eval EMA; common new RNG/sampler',
        comparison='all three arms use backbone1e-4; auxiliary gains use this same-LR baseline; SRA uses cosine while residual uses Smooth-L1, so their contrast includes both target and criterion',
        resume='full model/teacher/eval EMA/Adam/sampler/RNG and completed VERSION2 residual moments/A/W; LOCAL warmup retained')


def verified_training(folder, protocol):
    folder = Path(folder)
    if not (folder/'TRAIN_DONE.json').exists():
        return None
    done = json.loads((folder/'TRAIN_DONE.json').read_bytes())
    if (protocol['condition'] == 'residual_top64'
            and not {'statistics.pt','statistics_summary.json'}.issubset(done.get('files',{}))):
        raise ValueError('Completed residual run is missing its statistics artifacts')
    return previous.verified_training(folder,protocol)


def _restore(path, expected_signature, initialization, model, teacher,
             evaluation_ema, opt, sampler, condition, max_step, stats=None):
    teacher_decay(condition)
    saved = torch.load(path,map_location='cpu',weights_only=False)
    required = {'step','local_step','global_step','signature','initialization','condition',
        'model','teacher','ema','optimizer','sampler','rng','teacher_ema_decay',
        'eval_ema_decay','statistics','loss_type','smooth_l1_beta'}
    if not isinstance(saved,dict) or not required.issubset(saved):
        raise ValueError('Resume requires full independent EMA and residual-state schema')
    step = saved['local_step']
    if (isinstance(step,bool) or not isinstance(step,int) or not 1 <= step <= max_step
            or saved['step'] != step or saved['global_step'] != ORIGIN_STEP+step
            or saved['signature'] != expected_signature or saved['condition'] != condition
            or saved['initialization'] != initialization
            or saved['loss_type'] != LOSS_TYPES[condition]
            or saved['smooth_l1_beta'] != (SMOOTH_L1_BETA if LOSS_TYPES[condition] == 'sml1' else None)
            or saved['teacher_ema_decay'] != teacher_decay(condition)
            or saved['eval_ema_decay'] != EVAL_EMA_DECAY):
        raise ValueError('Resume condition/loss/identity/LOCAL step or EMA coefficient changed')
    warm._validate_optimizer(saved['optimizer'],opt,step,condition)
    state = saved['sampler']
    if (not isinstance(state,dict) or state.get('n') != sampler.n
            or isinstance(state.get('pos'),bool) or not isinstance(state.get('pos'),int)
            or not 0 <= state['pos'] <= sampler.n or isinstance(state.get('epoch'),bool)
            or not isinstance(state.get('epoch'),int) or state['epoch'] < 0):
        raise ValueError('Invalid sampler resume state')
    permutation = state.get('perm')
    if (not torch.is_tensor(permutation) or permutation.dtype != torch.int64
            or permutation.shape != (sampler.n,)
            or not torch.equal(torch.sort(permutation).values,torch.arange(sampler.n))):
        raise ValueError('Invalid sampler resume permutation')
    rng = saved['rng']
    if not isinstance(rng,dict) or not {'python','numpy','torch_cpu'}.issubset(rng):
        raise ValueError('Missing resume RNG state')
    if next(model.parameters()).is_cuda and 'torch_cuda' not in rng:
        raise ValueError('CUDA resume requires saved CUDA RNG state')
    if condition == 'residual_top64':
        if not isinstance(stats,OnlineResidual) or not isinstance(saved['statistics'],dict):
            raise ValueError('Missing residual moments/A/W for resume')
        _statistics_for_update(condition,stats,stats.updates+1)
        stats.load_state_dict(saved['statistics'])
        if stats.updates != step or not stats.ready:
            raise ValueError('Residual moments and optimizer step differ')
    elif stats is not None or saved['statistics'] is not None:
        raise ValueError('Unexpected residual statistics in raw-SRA checkpoint')
    for net,name in ((model,'model'),(teacher,'teacher'),(evaluation_ema,'ema')):
        net.load_state_dict(saved[name],strict=True)
    opt.load_state_dict(saved['optimizer'])
    effective_lrs(model,opt,condition)
    sampler.load_state_dict(state)
    teacher.eval().requires_grad_(False)
    evaluation_ema.eval().requires_grad_(False)
    model.train()
    legacy.restore_rng_state(rng)
    return step


def train(root, run, cfg, condition, arrays, train_rows, device='cuda'):
    root,run = Path(root).resolve(),Path(run)
    protocol = training_protocol(cfg,condition)
    source = warm._verify_source(root,cfg)
    ev._inside(run,root/'results')
    folder = ev._inside(run/'train'/ARM,run)
    if source.is_relative_to(folder.resolve()):
        raise ValueError('Output cannot contain or overwrite the mature source')
    folder.mkdir(parents=True,exist_ok=True)
    if verified_training(folder,protocol):
        print('[skip] verified backbone-LR training',condition,flush=True)
        return
    model,teacher,evaluation_ema,opt,initialization = initialize(source,condition,device)
    if initialization != cfg['source_receipt']:
        raise ValueError('Mature-source initialization receipt changed')
    sig = signature(protocol)
    metadata = dict(signature=sig,protocol=protocol,initialization=initialization)
    meta_path = folder/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_bytes()) != metadata:
        raise ValueError('Cosine-target training metadata changed')
    stats = make_statistics(condition,cfg,device,dim=model.y_embedder.embedding_table.weight.shape[1])
    seed_all(cfg['seed'])
    sampler = legacy.ShuffledMemmapSampler(len(train_rows),cfg['seed'])
    latest,step = folder/'latest.pt',0
    if latest.exists():
        step = _restore(latest,sig,initialization,model,teacher,evaluation_ema,opt,
            sampler,condition,protocol['steps'],stats=stats)
        print('[resume]',condition,'local',step,'global',ORIGIN_STEP+step,flush=True)
    atomic_json(meta_path,metadata)
    records = folder/'records'
    records.mkdir(exist_ok=True)
    started,first = time.monotonic(),step+1
    with attention_context(device):
        while step < protocol['steps']:
            ids = train_rows[sampler.next_indices(256)]
            batches = [(torch.from_numpy(np.array(arrays['latents'][r],copy=True)).to(device=device,dtype=torch.float32),
                        torch.from_numpy(np.array(arrays['labels'][r],copy=True)).to(device=device,dtype=torch.long))
                       for r in (ids[o:o+8] for o in range(0,256,8))]
            values = update(model,teacher,evaluation_ema,opt,batches,condition,step+1,stats=stats)
            step += 1
            if step == first or step in (1,2,199,200,201) or step % 10 == 0 or step == protocol['steps']:
                atomic_json(records/f'step_{step:06d}.json',dict(signature=sig,**values,
                    teacher_tracking=tracking(model,teacher),evaluation_ema_tracking=tracking(model,evaluation_ema),
                    elapsed_current_session=time.monotonic()-started))
            if step == first or step % 100 == 0 or step == protocol['steps']:
                save_torch(latest,dict(step=step,local_step=step,global_step=ORIGIN_STEP+step,
                    signature=sig,initialization=initialization,condition=condition,
                    teacher_ema_decay=teacher_decay(condition),eval_ema_decay=EVAL_EMA_DECAY,
                    loss_type=LOSS_TYPES[condition],
                    smooth_l1_beta=SMOOTH_L1_BETA if LOSS_TYPES[condition] == 'sml1' else None,
                    model=model.state_dict(),teacher=teacher.state_dict(),ema=evaluation_ema.state_dict(),
                    optimizer=opt.state_dict(),statistics=None if stats is None else stats.state_dict(),
                    sampler=sampler.state_dict(),rng=legacy.capture_rng_state()))
                print('[train]',condition,step,values,flush=True)
    save_torch(folder/'checkpoint_final.pt',dict(step=ORIGIN_STEP+step,local_step=step,
        signature=sig,condition=condition,teacher_ema_decay=teacher_decay(condition),
        eval_ema_decay=EVAL_EMA_DECAY,model=model.state_dict(),teacher=teacher.state_dict(),
        loss_type=LOSS_TYPES[condition],
        smooth_l1_beta=SMOOTH_L1_BETA if LOSS_TYPES[condition] == 'sml1' else None,
        ema=evaluation_ema.state_dict()))
    names = ['metadata.json','checkpoint_final.pt','latest.pt']
    if stats is not None:
        save_torch(folder/'statistics.pt',dict(signature=sig,statistics=stats.state_dict()))
        atomic_json(folder/'statistics_summary.json',dict(signature=sig,statistics=stats.summary()))
        names += ['statistics.pt','statistics_summary.json']
    names += [p.relative_to(folder).as_posix() for p in sorted(records.glob('*.json'))]
    atomic_json(folder/'TRAIN_DONE.json',dict(signature=sig,step=step,global_step=ORIGIN_STEP+step,
        files={name:sha256(folder/name) for name in names}))
    warm._verify_source(root,cfg)
    print('[done] backbone-LR',condition,'global',ORIGIN_STEP+step,flush=True)


