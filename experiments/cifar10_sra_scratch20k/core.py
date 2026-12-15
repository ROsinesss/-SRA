"""Native pinned-SRA RGB training from identical random initialization.

No pretrained checkpoint or old optimizer is loaded.  Raw RGB is normalized to
[-1,1]; the audited native noise-to-data clock is retained for training/sampling.
"""
from __future__ import annotations
import copy
import math
import numpy as np
import torch

from experiments.sra_official_pilot import core as base
from experiments.sra_residual_ablation.moments import OnlineResidual
from experiments.sra_residual_target.core import TeacherTargetClock

CONDITIONS = ('baseline', 'sra', 'residual_top64')
LOSS_TYPES = dict(baseline='cos', sra='cos', residual_top64='sml1')
STEPS, COLD_STEPS, RAMP_STEPS = 20000, 1000, 1000
LR, HEAD_LR, EMA_DECAY, ALIGNMENT_MAX = 1e-4, 1e-4, .99, .2
seed_all, attention_context = base.seed_all, base.attention_context
save_torch, sha256, signature = base.save_torch, base.sha256, base.signature
atomic_json = base.atomic_json


def validate_condition(condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown CIFAR scratch condition: '+str(condition))


def model_kwargs(config=None):
    """Canonical small-RGB constructor arguments; never use the broken S factory."""
    config = dict(config or {})
    aliases = dict(hidden_size='hidden', input_size='size', num_classes='classes', num_heads='heads')
    for old,new in aliases.items():
        if old in config:
            if new in config and config[new] != config[old]:
                raise ValueError('Conflicting model dimensions')
            config[new] = config.pop(old)
    for name,expected in (('in_channels',3),('patch_size',2),('class_dropout_prob',.1)):
        if name in config and config.pop(name) != expected:
            raise ValueError('CIFAR RGB model setting changed: '+name)
    config.pop('name',None)
    expected = dict(hidden=384,size=32,classes=10,heads=6,depth=12)
    if set(config)-set(expected):
        raise ValueError('Unknown model constructor setting')
    expected.update(config)
    if any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in expected.values()):
        raise ValueError('Model dimensions must be positive integers')
    if expected['depth']<11 or expected['size']%2 or expected['hidden']%expected['heads']:
        raise ValueError('Need >=11 blocks, even image size and valid attention heads')
    return expected


def make_model(device='cpu', hidden=384, size=32, classes=10, heads=6, depth=12):
    args = model_kwargs(dict(hidden=hidden,size=size,classes=classes,heads=heads,depth=depth))
    _,sit,_ = base.upstream()
    return sit.SiT(input_size=args['size'],patch_size=2,in_channels=3,
        hidden_size=args['hidden'],decoder_hidden_size=args['hidden'],depth=args['depth'],
        num_heads=args['heads'],num_classes=args['classes'],class_dropout_prob=.1,
        qk_norm=False,fused_attn=True).to(device)


def optimizer(model):
    backbone,head = [],[]
    for name,parameter in model.named_parameters():
        if parameter.requires_grad:
            (head if name.startswith('ap_head.') else backbone).append(parameter)
    return torch.optim.AdamW([dict(params=backbone,lr=LR),dict(params=head,lr=HEAD_LR)],
        lr=LR,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)


def initialize(condition, device='cpu', model_config=None):
    validate_condition(condition)
    args = model_kwargs(model_config)
    seed_all(0)
    model = make_model('cpu',**args)
    digest = base.state_digest(model.state_dict())
    model.to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    evaluation = copy.deepcopy(model).eval().requires_grad_(False)
    opt = optimizer(model)
    if opt.state:
        raise RuntimeError('Scratch optimizer must be empty')
    receipt = dict(mode='identical_random_scratch',seed=0,pretrained_loaded=False,
        optimizer_states=0,model_config=args,initial_state_sha256=digest,
        class_embedding_shape=list(model.y_embedder.embedding_table.weight.shape),
        teacher_initialization='exact deepcopy AFTER all random model/head initialization',
        evaluation_ema_initialization='independent exact deepcopy; not training teacher')
    seed_all(0)  # model construction cannot shift the common training RNG stream
    return model,teacher,evaluation,opt,receipt


def alignment_weight(condition, step):
    validate_condition(condition)
    if isinstance(step,bool) or not isinstance(step,int) or not 1<=step<=STEPS:
        raise ValueError('Expected one-based scratch update1..20000')
    if condition == 'baseline':
        return 0.
    return ALIGNMENT_MAX*min(max((step-COLD_STEPS)/RAMP_STEPS,0.),1.)


def make_loss(condition):
    validate_condition(condition)
    return base.upstream()[0].SRALoss(prediction='v',path_type='linear',weighting='uniform',
        block_out_s=3,block_out_t=8,t_max=.2,loss_type=LOSS_TYPES[condition])


def make_statistics(condition, device='cpu', dim=384):
    validate_condition(condition)
    return (OnlineResidual('top64',dim=dim,decay=.95,refresh=50,ridge=.01,
        epsilon=.05,device=device,top_k=min(64,dim)) if condition=='residual_top64' else None)


def effective_lrs(model,opt):
    if len(opt.param_groups)!=2 or [g['lr'] for g in opt.param_groups] != [LR,HEAD_LR]:
        raise ValueError('Scratch backbone/head LR changed')
    names = {id(p):n for n,p in model.named_parameters() if p.requires_grad}
    expected = [[id(p) for n,p in model.named_parameters() if p.requires_grad and
                 n.startswith('ap_head.') is role] for role in (False,True)]
    if [[id(p) for p in g['params']] for g in opt.param_groups] != expected:
        raise ValueError('Scratch backbone/head parameter groups changed')
    if sum(len(g['params']) for g in opt.param_groups)!=len(names):
        raise ValueError('Missing or duplicate optimizer parameter')
    return dict(backbone=LR,head=HEAD_LR)


def tracking(model,other):
    result = {}
    for label,a,b in (
        ('class_embedding',model.y_embedder.embedding_table.weight,other.y_embedder.embedding_table.weight),
        ('velocity_weight',model.final_layer.linear.weight,other.final_layer.linear.weight)):
        with torch.no_grad():
            result[label+'_relative_l2'] = float(torch.linalg.vector_norm(a-b))/max(float(torch.linalg.vector_norm(a)),1e-12)
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError('Nonfinite EMA tracking')
    return result


def update(model,teacher,evaluation,opt,batches,condition,step,stats=None):
    validate_condition(condition)
    coefficient = alignment_weight(condition,step)
    if model is teacher or model is evaluation or teacher is evaluation:
        raise ValueError('Student, training teacher and evaluationEMA must be separate')
    if not batches or any(len(x)==0 or len(x)!=len(y) for x,y in batches):
        raise ValueError('Empty or mismatched global batch')
    lrs = effective_lrs(model,opt)
    used = None
    if condition=='residual_top64':
        if not isinstance(stats,OnlineResidual) or stats.updates!=step-1:
            raise ValueError('Residual statistics and optimizer update differ')
        expected = dict(dim=stats.dim,decay=.95,refresh=50,ridge=.01,epsilon=.05,mode='top64',top_k=min(64,stats.dim))
        if stats._config()!=expected:
            raise ValueError('Residual statistics configuration changed')
        used = stats.summary()
        if coefficient>0 and not used['ready']:
            raise ValueError('Positive residual loss needs completed matrices')
        stats.begin_step()
    elif stats is not None:
        raise ValueError('Only residual arm uses residual statistics')
    model.train()
    teacher.eval().requires_grad_(False)
    evaluation.eval().requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    criterion = make_loss(condition)
    target = TeacherTargetClock(teacher,stats) if stats is not None else base.ReferenceClock(teacher)
    count = sum(len(x) for x,_ in batches)
    fm_sum = aux_sum = 0.
    for x,y in batches:
        fm,aux = criterion(base.ReferenceClock(model),x,target,y)
        fm,aux = fm.mean(),aux.mean()
        loss = fm if coefficient==0 else fm+coefficient*aux
        if not all(bool(torch.isfinite(v)) for v in (fm,aux,loss)):
            raise FloatingPointError('Nonfinite scratch training loss')
        (loss*(len(x)/count)).backward()
        fm_sum += float(fm.detach())*len(x)/count
        aux_sum += float(aux.detach())*len(x)/count
    active = any(p.grad is not None for p in model.ap_head.parameters())
    if active != (coefficient>0):
        raise RuntimeError('Auxiliary-head gradient path differs from schedule')
    if any(p.grad is not None for net in (teacher,evaluation) for p in net.parameters()):
        raise RuntimeError('Detached teacher/EMA received gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    base.upstream()[2](teacher,model,decay=EMA_DECAY)
    base.upstream()[2](evaluation,model,decay=EMA_DECAY)
    if stats is not None:
        stats.end_step(step)
    result = dict(condition=condition,step=step,fm=fm_sum,alignment=aux_sum,
        alignment_weight=coefficient,weighted_alignment=coefficient*aux_sum,
        objective=fm_sum+coefficient*aux_sum,loss_type=LOSS_TYPES[condition],
        smooth_l1_beta=.05 if condition=='residual_top64' else None,
        cosine_dim=None if condition=='residual_top64' else 1,
        optimizer_lrs=lrs,global_batch=count,teacher_ema_decay=EMA_DECAY,eval_ema_decay=EMA_DECAY,
        preclip_grad_norm=float(norm),head_has_grad=active,
        teacher_gradients_absent=True,evaluation_ema_gradients_absent=True)
    if stats is not None:
        result.update(statistics_used=used,statistics_after=stats.summary(),target_cold_start=not used['ready'])
    return result


def pixel_batches(images,labels,indices,micro_batch,device):
    if images.dtype!=np.uint8 or images.ndim!=4 or images.shape[-1]!=3:
        raise ValueError('Expected uint8 RGB NHWC training images')
    if labels.shape!=(len(images),) or not np.issubdtype(labels.dtype,np.integer):
        raise ValueError('Expected one integer label per image')
    result = []
    for start in range(0,len(indices),micro_batch):
        rows = indices[start:start+micro_batch]
        x = torch.from_numpy(np.array(images[rows],copy=True)).permute(0,3,1,2).to(device=device,dtype=torch.float32)
        x = x.div(127.5).sub(1.)
        y = torch.from_numpy(np.array(labels[rows],copy=True)).to(device=device,dtype=torch.long)
        result.append((x,y))
    return result


def smoke(condition,images,labels,device='cuda',model_config=None):
    """Two real cold updates and a separately discarded auxiliary-backward probe.

    This is a correctness smoke, not throughput measurement. The probe does
    not call optimizer/EMA/end_step, advance the declared training schedule,
    or alter the two-update matrices. Production reinitializes everything.
    """
    args = model_kwargs(model_config)
    if len(images)<2 or images.shape[1:]!=(args['size'],args['size'],3):
        raise ValueError('Smoke images must match the actual RGB model')
    model,teacher,evaluation,opt,receipt = initialize(condition,device,args)
    stats = make_statistics(condition,device,args['hidden'])
    count = min(32,len(images))
    batches = pixel_batches(images,labels,np.arange(count),count,device)
    before = model.final_layer.linear.weight.detach().clone()
    with attention_context(device):
        updates = [update(model,teacher,evaluation,opt,batches,condition,step,stats) for step in (1,2)]
        if torch.equal(before,model.final_layer.linear.weight):
            raise RuntimeError('Cold smoke did not update velocity output weights')
        if any(row['alignment_weight']!=0 or row['head_has_grad'] for row in updates):
            raise RuntimeError('Scratch cold updates unexpectedly enabled auxiliary gradients')
        model_before = base.state_digest(model.state_dict())
        teacher_before = base.state_digest(teacher.state_dict())
        evaluation_before = base.state_digest(evaluation.state_dict())
        stats_before = None if stats is None else copy.deepcopy(stats.summary())
        opt.zero_grad(set_to_none=True)
        target = base.ReferenceClock(teacher)
        probe_stats = None
        if stats is not None:
            probe_stats = make_statistics(condition,device,args['hidden'])
            probe_stats.load_state_dict(stats.state_dict())
            probe_stats.begin_step()
            target = TeacherTargetClock(teacher,probe_stats)
        images_t,labels_t = batches[0]
        _,aux = make_loss(condition)(base.ReferenceClock(model),images_t,target,labels_t)
        auxiliary = aux.mean()
        if not bool(torch.isfinite(auxiliary)):
            raise FloatingPointError('Nonfinite auxiliary smoke probe')
        if condition!='baseline':
            auxiliary.backward()
        head_grad = any(parameter.grad is not None for parameter in model.ap_head.parameters())
        norm = sum(float(parameter.grad.square().sum()) for parameter in model.ap_head.parameters()
                   if parameter.grad is not None)**.5
        if head_grad!=(condition!='baseline') or (head_grad and (not math.isfinite(norm) or norm<=0)):
            raise RuntimeError('Auxiliary smoke failed to reach the intended projection head')
        if any(parameter.grad is not None for net in (teacher,evaluation) for parameter in net.parameters()):
            raise RuntimeError('Detached teacher/evaluationEMA received smoke gradients')
        if (base.state_digest(model.state_dict())!=model_before
                or base.state_digest(teacher.state_dict())!=teacher_before
                or base.state_digest(evaluation.state_dict())!=evaluation_before
                or (stats is not None and stats.summary()!=stats_before)):
            raise RuntimeError('Discarded auxiliary smoke probe mutated training state')
    return dict(status='PASS',condition=condition,initialization=receipt,updates=updates,
        auxiliary_probe=dict(backward=condition!='baseline',head_has_grad=head_grad,
            head_gradient_norm=norm,teacher_gradients_absent=True,evaluation_ema_gradients_absent=True,
            no_optimizer_step=True,no_ema_update=True,original_statistics_unchanged=True,
            all_model_states_unchanged=True,loss_type=LOSS_TYPES[condition]),
        effective_learning_rates=effective_lrs(model,opt),micro_batch=count,
        scope='Two cold optimizer updates plus separate discarded auxiliary backward; production restarts random init/RNG; no benchmark')
