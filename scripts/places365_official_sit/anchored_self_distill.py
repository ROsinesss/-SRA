"""Frozen residual ZCA operators and a matched fork from a mature baseline."""
from __future__ import annotations
import copy
import hashlib
import random
import numpy as np
import torch
from scripts.places365_official_sit import self_distill_dynamics as dynamics
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy


def tensor_digest(state):
    out=hashlib.sha256()
    for name,value in sorted(state.items()):
        value=value.detach().cpu().contiguous()
        out.update((name+str(value.dtype)+str(tuple(value.shape))).encode())
        out.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return out.hexdigest()


def validate_source(checkpoint, expected_step=50000):
    if not isinstance(checkpoint,dict) or int(checkpoint.get('step',-1))!=expected_step:
        raise ValueError('Source is not the requested mature baseline step')
    if not checkpoint.get('model') or 'opt' not in checkpoint:
        raise ValueError('Mature source must contain raw model and backbone optimizer')
    args=checkpoint.get('args',{})
    args=args if isinstance(args,dict) else vars(args)
    if args.get('loss_type','baseline')!='baseline' or args.get('disp',False):
        raise ValueError('Refusing a regularized source checkpoint')
    if args.get('num_classes',365)!=365:
        raise ValueError('Wrong class count')
    groups=checkpoint['opt']['param_groups']
    if len(groups)!=1 or groups[0]['lr']!=2e-5 or groups[0].get('weight_decay',0)!=0:
        raise ValueError('Unexpected source optimizer settings')
    return dict(step=expected_step,has_rng='rng_state' in checkpoint,
                has_sampler='sampler_state' in checkpoint,optimizer_restored=True)


def fork_optimizer(model, head, checkpoint, rows, seed=0):
    """Restore backbone moments; attach a fresh head without resetting backbone Adam."""
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0)
    opt.load_state_dict(copy.deepcopy(checkpoint['opt']))
    if head is not None:
        opt.add_param_group(dict(params=list(head.parameters()),lr=2e-5,weight_decay=0))
    sampler=legacy.ShuffledMemmapSampler(rows,seed)
    if 'sampler_state' in checkpoint and 'rng_state' in checkpoint:
        sampler.load_state_dict(checkpoint['sampler_state'])
        legacy.restore_rng_state(checkpoint['rng_state'])
        mode='source RNG and sampler restored'
    else:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        mode='common fork seed/sampler; source lacks complete trajectory state'
    return opt,sampler,mode


@torch.no_grad()
def solve_anchor(sums,count,ridge_relative=.01,epsilon=.05):
    """Exact empirical joint moments on the calibration panel, not population covariance."""
    state=dynamics.ResidualTarget(len(sums[0]),decay=0.,ridge_relative=ridge_relative,epsilon=epsilon)
    state=state.to(sums[0].device)
    state.update(sums,count)
    diag=state.refresh(0)
    return {k:v.cpu() for k,v in state.state_dict().items()},diag


class FrozenAnchor(torch.nn.Module):
    def __init__(self,state):
        super().__init__()
        if not bool(state['ready']):raise ValueError('Anchor not fitted')
        for name in ('A','W'):
            value=state[name].detach().double().clone()
            if not torch.isfinite(value).all():raise ValueError('Invalid anchor')
            self.register_buffer(name,value)
        torch.testing.assert_close(self.W,self.W.T,rtol=1e-7,atol=1e-8)

    @torch.no_grad()
    def target(self,shallow,deep):
        residual=dynamics.center(deep)-dynamics.center(shallow)@self.A
        weights=dynamics.patch_energy_weights(residual)
        target=(residual@self.W).float()
        if not torch.isfinite(target).all():raise FloatingPointError('Nonfinite frozen target')
        return target,weights


def pack_training(model,head,opt,sampler,step,signature,anchor_signature):
    return dict(model=model.state_dict(),objective={} if head is None else head.state_dict(),
                opt=opt.state_dict(),sampler=sampler.state_dict(),rng=legacy.capture_rng_state(),
                step=step,signature=signature,anchor_signature=anchor_signature)


def restore_training(checkpoint,model,head,opt,sampler,signature,anchor_signature):
    if checkpoint['signature']!=signature or checkpoint['anchor_signature']!=anchor_signature:
        raise ValueError('Changed continuation or anchor')
    model.load_state_dict(checkpoint['model'],strict=True)
    if head is None:
        if checkpoint['objective']:raise ValueError('Unexpected baseline head')
    else:head.load_state_dict(checkpoint['objective'],strict=True)
    opt.load_state_dict(checkpoint['opt']);sampler.load_state_dict(checkpoint['sampler'])
    legacy.restore_rng_state(checkpoint['rng'])
    return checkpoint['step']
