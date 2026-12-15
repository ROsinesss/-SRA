"""Milestone training with exact optimizer/RNG/sampler/EMA/residual resume."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cifar10_sra_scratch20k import core
from experiments.cifar10_sra_scratch20k.protocol import inside

LEGACY = core.base.legacy


def training_protocol(cfg,condition):
    core.validate_condition(condition)
    train = cfg.get('training',{})
    expected = dict(lr=core.LR,head_lr=core.HEAD_LR,betas=[.9,.999],eps=1e-8,
        weight_decay=0.,clip=1.,teacher_ema_decay=.99,eval_ema_decay=.99,
        cold_steps=core.COLD_STEPS,ramp_steps=core.RAMP_STEPS,seed=0)
    if any(train.get(k)!=v for k,v in expected.items()) or cfg.get('seed')!=0:
        raise ValueError('Scratch training recipe differs from the declared protocol')
    batch,micro = train.get('global_batch'),train.get('micro_batch')
    if (isinstance(batch,bool) or not isinstance(batch,int) or batch<1
            or isinstance(micro,bool) or not isinstance(micro,int) or micro<1 or batch%micro):
        raise ValueError('Global batch must be divisible by positive micro batch')
    if cfg.get('steps')!=core.STEPS:
        raise ValueError('Scratch experiment must retain the20K budget')
    milestones = cfg.get('milestones')
    if (not isinstance(milestones,list) or milestones!=sorted(set(milestones))
            or not milestones or any(isinstance(s,bool) or not isinstance(s,int)
                or not 1<=s<=core.STEPS for s in milestones)):
        raise ValueError('Invalid immutable training milestones')
    return dict(workflow=core.signature(cfg),condition=condition,origin_step=0,
        steps=core.STEPS,model=core.model_kwargs(cfg.get('model')),training=copy.deepcopy(train),
        loss_type=core.LOSS_TYPES[condition],smooth_l1_beta=.05 if condition=='residual_top64' else None,
        cosine_dim=None if condition=='residual_top64' else 1,
        source='random scratch; no pretrained weights or optimizer',
        schedule='lambda=0 for updates1..1000; .2*(step-1000)/1000 for1001..2000; then.2; baseline0',
        target=('h10 minus h2 ridge residual,Top64 symmetric softZCA,ambient channels'
            if condition=='residual_top64' else 'raw teacher h7' if condition=='sra' else 'FM-only;matched diagnostic forward'),
        time='native noise-to-data r; pinned SRALoss sigma uses ReferenceClock r=1-sigma and velocity sign reversal',
        resume='full student/teacher/independent evalEMA/Adam/sampler/allRNG/VERSION2 residual matrices')


def folder(run,condition):
    core.validate_condition(condition)
    return inside(Path(run)/condition/'train',run)


def verify_checkpoint(run,cfg,condition,step):
    location = folder(run,condition)
    path = location/f'checkpoint_{step:07d}.pt'
    sidecar = location/f'checkpoint_{step:07d}.json'
    metadata = json.loads((location/'metadata.json').read_bytes())
    protocol = training_protocol(cfg,condition)
    sig = core.signature(protocol)
    if metadata.get('signature')!=sig or metadata.get('protocol')!=protocol:
        raise ValueError('Training metadata differs from checkpoint protocol')
    receipt = json.loads(sidecar.read_bytes())
    if (receipt.get('step')!=step or receipt.get('condition')!=condition
            or receipt.get('signature')!=sig or receipt.get('checkpoint')!=path.name
            or receipt.get('sha256')!=core.sha256(path) or receipt.get('bytes')!=path.stat().st_size):
        raise ValueError('Milestone checkpoint changed or belongs to another protocol')
    done = json.loads((location/f'STEP_{step:07d}_DONE.json').read_bytes())
    if done.get('signature')!=sig or done.get('step')!=step or done.get('condition')!=condition:
        raise ValueError('Missing/mismatched completed milestone')
    for name,digest in done['files'].items():
        selected = inside(location/name,location)
        if core.sha256(selected)!=digest:
            raise ValueError('Changed completed milestone artifact: '+name)
    return receipt,path


def _validate_optimizer(saved,opt,condition,step):
    if not isinstance(saved,dict) or set(saved)!={'state','param_groups'} or not isinstance(saved['state'],dict):
        raise ValueError('Invalid scratch Adam state')
    expected = opt.state_dict()['param_groups']
    if len(saved['param_groups'])!=2:
        raise ValueError('Scratch Adam requires two parameter groups')
    for index,(got,want,live) in enumerate(zip(saved['param_groups'],expected,opt.param_groups)):
        if ({k:v for k,v in got.items() if k!='params'}!={k:v for k,v in want.items() if k!='params'}
                or got['params']!=want['params']):
            raise ValueError('Scratch Adam group identity or hyperparameters changed')
        count = step if index==0 else max(step-core.COLD_STEPS,0) if condition!='baseline' else 0
        for identifier,parameter in zip(got['params'],live['params']):
            item = saved['state'].get(identifier)
            if count==0:
                if item is not None:
                    raise ValueError('Inactive auxiliary head has Adam history')
            elif (not isinstance(item,dict) or set(item)!={'step','exp_avg','exp_avg_sq'}
                    or float(item['step'])!=count):
                raise ValueError('Missing or shifted active Adam state')
            else:
                for name in ('exp_avg','exp_avg_sq'):
                    value = item[name]
                    if not torch.is_tensor(value) or value.shape!=parameter.shape or not bool(torch.isfinite(value).all()):
                        raise ValueError('Invalid Adam moment tensor')
    allowed = {p for group in saved['param_groups'] for p in group['params']}
    if set(saved['state'])-allowed:
        raise ValueError('Unexpected Adam parameter state')


def _restore(path,sig,initialization,model,teacher,evaluation,opt,sampler,stats,condition,max_step):
    saved = torch.load(path,map_location='cpu',weights_only=False)
    required = {'step','training_signature','initialization','condition','loss_type','smooth_l1_beta',
        'model','teacher','ema','optimizer','sampler','rng','statistics'}
    if not isinstance(saved,dict) or not required.issubset(saved):
        raise ValueError('Resume needs a full scratch training state')
    step = saved['step']
    if (isinstance(step,bool) or not isinstance(step,int) or not 1<=step<=max_step
            or saved['training_signature']!=sig or saved['initialization']!=initialization
            or saved['condition']!=condition or saved['loss_type']!=core.LOSS_TYPES[condition]
            or saved['smooth_l1_beta']!=(.05 if condition=='residual_top64' else None)):
        raise ValueError('Resume condition/loss/signature/update identity changed')
    _validate_optimizer(saved['optimizer'],opt,condition,step)
    state = saved['sampler']
    if (not isinstance(state,dict) or state.get('n')!=sampler.n
            or isinstance(state.get('pos'),bool) or not isinstance(state.get('pos'),int)
            or not 0<=state['pos']<=sampler.n or isinstance(state.get('epoch'),bool)
            or not isinstance(state.get('epoch'),int) or state['epoch']<0):
        raise ValueError('Invalid scratch sampler state')
    perm = state.get('perm')
    if (not torch.is_tensor(perm) or perm.dtype!=torch.int64 or perm.shape!=(sampler.n,)
            or not torch.equal(torch.sort(perm).values,torch.arange(sampler.n))):
        raise ValueError('Invalid sampler permutation')
    rng = saved['rng']
    if not isinstance(rng,dict) or not {'python','numpy','torch_cpu'}.issubset(rng):
        raise ValueError('Missing scratch RNG state')
    if next(model.parameters()).is_cuda and 'torch_cuda' not in rng:
        raise ValueError('Missing CUDA RNG state')
    if condition=='residual_top64':
        if stats is None or not isinstance(saved['statistics'],dict):
            raise ValueError('Missing scratch residual matrices')
        stats.load_state_dict(saved['statistics'])
        if stats.updates!=step or not stats.ready:
            raise ValueError('Residual matrices and optimizer counter differ')
    elif stats is not None or saved['statistics'] is not None:
        raise ValueError('Unexpected residual statistics in non-residual arm')
    for net,key in ((model,'model'),(teacher,'teacher'),(evaluation,'ema')):
        net.load_state_dict(saved[key],strict=True)
    opt.load_state_dict(saved['optimizer'])
    core.effective_lrs(model,opt)
    sampler.load_state_dict(state)
    LEGACY.restore_rng_state(rng)
    model.train()
    teacher.eval().requires_grad_(False)
    evaluation.eval().requires_grad_(False)
    return step


def train(run,cfg,condition,images,labels,target_step,device='cuda'):
    protocol = training_protocol(cfg,condition)
    if isinstance(target_step,bool) or target_step not in cfg['milestones']:
        raise ValueError('Train only to predeclared milestones')
    location = folder(run,condition)
    location.mkdir(parents=True,exist_ok=True)
    if (location/f'STEP_{target_step:07d}_DONE.json').exists():
        verify_checkpoint(run,cfg,condition,target_step)
        print('[skip] verified scratch milestone',condition,target_step,flush=True)
        return
    args = core.model_kwargs(cfg['model'])
    if (images.dtype!=np.uint8 or images.shape[1:]!=(args['size'],args['size'],3)
            or len(images)<cfg['training']['global_batch'] or labels.shape!=(len(images),)
            or not np.issubdtype(labels.dtype,np.integer) or labels.min()<0 or labels.max()>=args['classes']):
        raise ValueError('Scratch training data shape/dtype/labels differ')
    model,teacher,evaluation,opt,initialization = core.initialize(condition,device,args)
    sig = core.signature(protocol)
    metadata = dict(signature=sig,protocol=protocol,initialization=initialization)
    meta_path = location/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_bytes())!=metadata:
        raise ValueError('Scratch metadata/initialization changed')
    stats = core.make_statistics(condition,device,dim=args['hidden'])
    core.seed_all(0)
    sampler = LEGACY.ShuffledMemmapSampler(len(images),0)
    latest,step = location/'latest.pt',0
    if latest.exists():
        step = _restore(latest,sig,initialization,model,teacher,evaluation,opt,sampler,
            stats,condition,cfg['steps'])
        if step>target_step:
            raise ValueError('Later latest cannot reconstruct a missing earlier milestone')
        # The final global update and latest save may have succeeded before a
        # preemption interrupted checkpoint/sidecar/DONE export. At equality,
        # restore the exact boundary and finish exporting without another update.
        print('[resume]',condition,step,'to',target_step,flush=True)
    core.atomic_json(meta_path,metadata)
    records = location/'records'
    records.mkdir(exist_ok=True)
    started,first = time.monotonic(),step+1
    with core.attention_context(device):
        while step<target_step:
            indices = sampler.next_indices(cfg['training']['global_batch'])
            batches = core.pixel_batches(images,labels,indices,cfg['training']['micro_batch'],device)
            value = core.update(model,teacher,evaluation,opt,batches,condition,step+1,stats)
            step += 1
            if step==first or step in (1,2,1000,1001,1999,2000,2001) or step%100==0 or step==target_step:
                core.atomic_json(records/f'step_{step:07d}.json',dict(signature=sig,**value,
                    teacher_tracking=core.tracking(model,teacher),evaluation_ema_tracking=core.tracking(model,evaluation),
                    elapsed_current_session=time.monotonic()-started))
            if step==first or step%250==0 or step==target_step:
                core.save_torch(latest,dict(step=step,training_signature=sig,initialization=initialization,
                    condition=condition,loss_type=core.LOSS_TYPES[condition],
                    smooth_l1_beta=.05 if condition=='residual_top64' else None,
                    model=model.state_dict(),teacher=teacher.state_dict(),ema=evaluation.state_dict(),
                    optimizer=opt.state_dict(),sampler=sampler.state_dict(),rng=LEGACY.capture_rng_state(),
                    statistics=None if stats is None else stats.state_dict()))
                print('[train]',condition,step,dict(fm=value['fm'],alignment=value['alignment'],
                    alignment_weight=value['alignment_weight'],loss_type=value['loss_type']),flush=True)
    checkpoint = location/f'checkpoint_{step:07d}.pt'
    core.save_torch(checkpoint,dict(model=model.state_dict(),teacher=teacher.state_dict(),ema=evaluation.state_dict(),
        step=step,condition=condition,training_signature=sig,initialization=initialization,model_config=args))
    sidecar = checkpoint.with_suffix('.json')
    receipt = dict(step=step,condition=condition,signature=sig,checkpoint=checkpoint.name,
        sha256=core.sha256(checkpoint),bytes=checkpoint.stat().st_size)
    core.atomic_json(sidecar,receipt)
    if stats is not None:
        core.save_torch(location/f'statistics_{step:07d}.pt',dict(signature=sig,step=step,statistics=stats.state_dict()))
        core.atomic_json(location/f'statistics_{step:07d}.json',dict(signature=sig,step=step,statistics=stats.summary()))
    names = ['metadata.json',checkpoint.name,sidecar.name]
    if stats is not None:
        names += [f'statistics_{step:07d}.pt',f'statistics_{step:07d}.json']
    names += [p.relative_to(location).as_posix() for p in sorted(records.glob('*.json'))
              if int(p.stem.removeprefix('step_'))<=step]
    core.atomic_json(location/f'STEP_{step:07d}_DONE.json',dict(signature=sig,step=step,condition=condition,
        files={name:core.sha256(location/name) for name in names}))
    verify_checkpoint(run,cfg,condition,step)
    print('[done] scratch',condition,step,flush=True)
