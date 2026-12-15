"""Matched single-seed early/late/dual REPA pilot; retains every checkpoint."""
from __future__ import annotations
import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import mechanism_pilot as base
from scripts.places365_official_sit import core_content_followup as content
from scripts.places365_official_sit.geometry_pilot import atomic_json,signature,sha256,DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links

LAYERS={'early':(2,),'late':(8,),'dual':(2,8)}
COEFFICIENT=.5

class MultiObjective(nn.Module):
    def __init__(self,layers,dim=768,target_dim=768,hidden=2048):
        super().__init__();self.layers=tuple(layers)
        # Identical initialization for each independently trainable head; no training RNG consumed.
        heads={}
        for k in layers:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(12345)
                heads[str(k)]=base.Objective('repa',dim,target_dim,hidden).head
        self.heads=nn.ModuleDict(heads)
    def forward(self,features,target):
        return {k:-F.cosine_similarity(self.heads[str(k)](features[k].float()),target.detach().float(),dim=-1).mean() for k in self.layers}

def forward_features(model,x,t,y,layers):
    features={};handles=[]
    try:
        for k in layers:
            def capture(_m,_i,out,k=k):features[k]=out  # Preserve autograd for auxiliary loss.
            handles.append(model.blocks[k].register_forward_hook(capture))
        pred,_=model(x,t,y)
        return base.legacy.velocity_channels(pred,x),features
    finally:
        for h in handles:h.remove()

def losses(model,objective,teacher,x,y,rgb,t=None,noise=None):
    noise=torch.randn_like(x) if noise is None else noise
    t=torch.rand(len(x),device=x.device) if t is None else t
    xt=(1-t[:,None,None,None])*noise+t[:,None,None,None]*x
    pred,hs=forward_features(model,xt,t,y,objective.layers)
    fm=F.mse_loss(pred.float(),(x-noise).float())
    with torch.no_grad():target=teacher(rgb)
    components=objective(hs,target)
    weighted=sum(components.values())*(COEFFICIENT/len(components))
    return fm,weighted,components

def diagnose(model,objective,teacher,arrays,ids,device):
    state=base.legacy.capture_rng_state();mode=model.training;model.eval();records=[]
    params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('final_layer.') and
            (not n.startswith('blocks.') or int(n.split('.')[1])<=8)]
    try:
        for ti,tau in enumerate((.1,.5,.9)):
            # Same fixed heldout microbatch, never used for optimizer updates.
            torch.manual_seed(88100+ti)
            x,y,rgb=base.batch(arrays,ids[:8],device)
            fm,aux,components=losses(model,objective,teacher,x,y,rgb,torch.full((len(x),),tau,device=device))
            row=dict(t=tau,flow=float(fm.detach()),weighted_aux=float(aux.detach()),parameter_scope='embedding_and_blocks_0_to_8_no_final_layer',
                per_layer={str(k):float(v.detach()) for k,v in components.items()},
                gradients=base.grad_stats(fm,aux,params,1.))
            row['per_layer_gradients']={str(k):base.grad_stats(fm,v,params,COEFFICIENT/len(components)) for k,v in components.items()}
            records.append(row)
            del fm,aux,components
    finally:model.train(mode);base.legacy.restore_rng_state(state)
    return records

def verify_done(out,sig):
    p=out/'TRAIN_DONE.json'
    if not p.exists():return False
    d=json.loads(p.read_text())
    if d['signature']!=sig:raise ValueError('Training signature changed')
    for name,h in d['files'].items():
        if Path(name).name!=name or sha256(out/name)!=h:raise ValueError('Completed training file changed')
    return True

def run(arm,steps,accum,smoke=False):
    arrays,_,repo,teacher_weights,prior,_=content.prepare()
    split=base.split_rows(arrays)
    init=ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'
    if sha256(init)!=prior['previous_protocol']['protocol']['provenance']['baseline']['metadata']['protocol']['init']:raise ValueError('Initial model changed')
    cfg=dict(schema=1,arm=arm,layers=list(LAYERS[arm]),total_coefficient=COEFFICIENT,
        steps=steps,accum=accum,micro_batch=8,seed=0,head_seed=12345,lr=2e-5,weight_decay=0,
        sources={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),Path(content.__file__),Path(base.__file__)]},
        previous_protocol=prior['previous_protocol'],init=sha256(init),smoke=smoke)
    sig=signature(cfg);name='places365_layer_function_v1'+('_smoke' if smoke else '')
    out=ROOT/'results'/name/'train'/arm;reject_links(out)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'metadata.json'
    if path.exists():
        if json.loads(path.read_text())['signature']!=sig:raise ValueError('Changed training protocol')
    elif any(out.iterdir()):raise ValueError('Unowned training directory')
    if verify_done(out,sig):print('[skip] training',arm,flush=True);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda');random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    model=base.legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
    info=base.legacy.load_init_checkpoint(model,str(init),device,365,True)
    if info['missing_keys']!=['y_embedder.embedding_table.weight'] or info['unexpected_keys']:raise ValueError('Initialization mismatch')
    rng=base.legacy.capture_rng_state()
    objective=MultiObjective(LAYERS[arm]).to(device);teacher=DinoTeacher(repo,teacher_weights,device)
    base.legacy.restore_rng_state(rng)
    params=list(model.parameters())+list(objective.parameters());opt=torch.optim.AdamW(params,lr=2e-5,weight_decay=0)
    sampler=base.legacy.ShuffledMemmapSampler(len(split['train']),0)
    start=0;latest=out/'latest.pt'
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=False)
        if ck['signature']!=sig:raise ValueError('Resume mismatch')
        model.load_state_dict(ck['model']);objective.load_state_dict(ck['objective']);opt.load_state_dict(ck['opt'])
        sampler.load_state_dict(ck['sampler']);base.legacy.restore_rng_state(ck['rng']);start=ck['step'];del ck
    if not path.exists():atomic_json(path,dict(signature=sig,protocol=cfg,init_info=info,
        environment=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))))
    ids=np.random.default_rng(31).permutation(split['valid'][::2])[:8]
    def snapshot(step):atomic_json(out/f'diagnostics_{step:04d}.json',dict(step=step,rows=ids.tolist(),records=diagnose(model,objective,teacher,arrays,ids,device)))
    if start==0:snapshot(0)
    begun=time.monotonic()
    for step in range(start,steps):
        model.train();opt.zero_grad(set_to_none=True);values=[]
        for _ in range(accum):
            idx=split['train'][sampler.next_indices(8)];x,y,rgb=base.batch(arrays,idx,device)
            fm,aux,components=losses(model,objective,teacher,x,y,rgb)
            loss=fm+aux
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            (loss/accum).backward();values.append([float(fm.detach()),float(aux.detach())])
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):raise FloatingPointError('Nonfinite gradient')
        opt.step()
        if (step+1)%100==0 or step==start:
            row=dict(step=step+1,flow=float(np.mean(values,0)[0]),weighted_aux=float(np.mean(values,0)[1]),elapsed=time.monotonic()-begun)
            atomic_json(out/f'log_{step+1:04d}.json',row);print('[train]',arm,row,flush=True)
        if step+1 in (steps//2,steps):snapshot(step+1)
        if (step+1)%100==0 or step+1==steps:
            base.save(latest,dict(model=model.state_dict(),objective=objective.state_dict(),opt=opt.state_dict(),sampler=sampler.state_dict(),rng=base.legacy.capture_rng_state(),step=step+1,signature=sig))
    base.save(out/'checkpoint_final.pt',dict(model=model.state_dict()))
    base.save(out/'projector_final.pt',dict(objective=objective.state_dict(),signature=sig))
    files={p.name:sha256(p) for p in out.iterdir() if p.suffix in ('.json','.pt') and p.name!='TRAIN_DONE.json'}
    atomic_json(out/'TRAIN_DONE.json',dict(signature=sig,files=files))
    print('[done] training; all weights retained',arm,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arm',choices=LAYERS,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run(a.arm,2 if a.smoke else 1000,1 if a.smoke else 32,a.smoke)
