"""Small within-model inference intervention; no parameter updates or cross-model swaps."""
from __future__ import annotations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import core_content_followup as content
from scripts.places365_official_sit import observe_core_models as obs
from scripts.places365_official_sit.geometry_pilot import atomic_json,signature,sha256,DinoTeacher
from scripts.places365_official_sit.mechanism_pilot import batch
from scripts.places365_official_sit.restore_core_weights import reject_links

LAYER=2
RANK=16
DOSES=(.05,.10)

def fit_directions(x,y,labels,classes=365,rank=RANK):
    target=F.normalize(y,dim=-1)
    xm=content.class_means(x,labels,classes);ym=content.class_means(target,labels,classes)
    fit=obs.fit_ridge((x-xm[labels]).flatten(0,1),(target-ym[labels]).flatten(0,1))
    # Map standardized ridge slopes back to raw hidden coordinates, then take
    # leading sensitivity directions. Not a unique semantic/information subspace.
    raw=fit[2][:-1]/fit[1].double()[:,None]
    u,s,_=torch.linalg.svd(raw,full_matrices=False)
    if not 0<rank< x.shape[-1] or rank>len(s) or s[rank-1]<1e-12:raise ValueError('Degenerate readout subspace')
    q=u[:,:rank].float()
    return fit,xm,ym,q,s.tolist()

def random_basis(dim,rank,seed):
    g=torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(dim,rank,generator=g),mode='reduced').Q

def perturb(h,template,target_q,q,alpha,match):
    residual=h-template
    target=(residual@target_q)@target_q.T
    delta=(residual@q)@q.T
    if match:
        tn=target.flatten(1).norm(dim=1);dn=delta.flatten(1).norm(dim=1)
        if ((dn<1e-12)&(tn>1e-8)).any():raise ValueError('Degenerate matched random direction')
        scale=tn/dn.clamp_min(1e-12)
        delta=delta*scale[:,None,None]
    else:scale=torch.ones(len(h),device=h.device)
    delta=alpha*delta
    return h-delta,dict(delta_norm=delta.flatten(1).norm(dim=1),
        relative_residual_norm=delta.flatten(1).norm(dim=1)/residual.flatten(1).norm(dim=1).clamp_min(1e-12),
        relative_hidden_norm=delta.flatten(1).norm(dim=1)/h.flatten(1).norm(dim=1).clamp_min(1e-12),
        random_scale=scale)

@torch.no_grad()
def intervened_forward(model,x,t,y,layer,template,target_q,q,alpha,match):
    captured={}
    def hook(_m,_i,h):
        changed,stats=perturb(h,template,target_q,q,alpha,match)
        captured['tokens']=changed[:,obs.positions(h.shape[1]).to(h.device)].float().cpu()
        captured['stats']={k:v.cpu().tolist() for k,v in stats.items()}
        return changed
    handle=model.blocks[layer].register_forward_hook(hook)
    try:pred,_=model(x,t,y)
    finally:handle.remove()
    return obs.legacy.velocity_channels(pred,x).float(),captured

@torch.no_grad()
def fit_features(model,arrays,rows,tau,condition,device,classes=365,layer=LAYER):
    tokens=[];sums=None;counts=torch.zeros(classes)
    for start in range(0,len(rows),8):
        ids=rows[start:start+8];x,y,_=batch(arrays,ids,device);noise=obs.noise_for(x,ids)
        yy=y if condition=='conditional' else torch.full_like(y,classes)
        _,hs=obs.forward_layers(model,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy,(layer,))
        h=hs[layer].float().cpu();yc=y.cpu()
        if sums is None:sums=torch.zeros(classes,h.shape[1],h.shape[2])
        sums.index_add_(0,yc,h);counts.index_add_(0,yc,torch.ones(len(yc)))
        tokens.append(h[:,obs.positions(h.shape[1])])
    if (counts==0).any():raise ValueError('Missing fit class')
    return torch.cat(tokens),sums/counts[:,None,None]

@torch.no_grad()
def evaluate_cell(model,arrays,rows,tau,condition,device,fit,xm,ym,template,q,teacher_test,
                  classes=365,layer=LAYER,doses=DOSES):
    bases={'target':q,**{f'random_{s}':random_basis(q.shape[0],q.shape[1],s) for s in (7001,7002,7003)}}
    records={};before=[];sham_diff=[]
    for alpha in doses:
        for name in bases:records[f'{name}_a{alpha}']={k:[] for k in ('flow_mse','velocity_change_mse','teacher_residual_mse','delta_norm','relative_residual_norm','relative_hidden_norm','random_scale')}
    for start in range(0,len(rows),8):
        ids=rows[start:start+8];x,y,_=batch(arrays,ids,device);noise=obs.noise_for(x,ids)
        t=torch.full((len(x),),tau,device=device);xt=(1-tau)*noise+tau*x
        yy=y if condition=='conditional' else torch.full_like(y,classes)
        pred,_=obs.forward_layers(model,xt,t,yy,(layer,));truth=x-noise
        before.extend((pred-truth).square().mean((1,2,3)).cpu().tolist())
        yc=y.cpu();temp=template[yc].to(device);tq=q.to(device)
        sham,_=intervened_forward(model,xt,t,yy,layer,temp,tq,tq,0.,False)
        err=float((sham-pred).abs().max());sham_diff.append(err)
        if err>1e-6:raise ValueError('Sham intervention changed output')
        target=F.normalize(teacher_test[start:start+len(x)],dim=-1)-ym[yc]
        for alpha in doses:
            for name,basis in bases.items():
                changed,c=intervened_forward(model,xt,t,yy,layer,temp,tq,basis.to(device),alpha,name!='target')
                r=records[f'{name}_a{alpha}'];z=c['tokens']-xm[yc]
                readout=obs.predict_ridge(fit,z.flatten(0,1)).reshape_as(target)
                r['flow_mse'].extend((changed-truth).square().mean((1,2,3)).cpu().tolist())
                r['velocity_change_mse'].extend((changed-pred).square().mean((1,2,3)).cpu().tolist())
                r['teacher_residual_mse'].extend((readout-target).square().mean((1,2)).tolist())
                for k,v in c['stats'].items():r[k].extend(v)
    # Store baseline readout too; attenuation need not harm heldout teacher prediction.
    unmodified=[]
    for start in range(0,len(rows),8):
        ids=rows[start:start+8];x,y,_=batch(arrays,ids,device);noise=obs.noise_for(x,ids);yy=y if condition=='conditional' else torch.full_like(y,classes)
        _,hs=obs.forward_layers(model,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy,(layer,))
        h=hs[layer][:,obs.positions(hs[layer].shape[1]).to(device)].float().cpu();yc=y.cpu()
        prediction=obs.predict_ridge(fit,(h-xm[yc]).flatten(0,1)).reshape_as(teacher_test[start:start+len(x)])
        target=F.normalize(teacher_test[start:start+len(x)],dim=-1)-ym[yc]
        unmodified.extend((prediction-target).square().mean((1,2)).tolist())
    for alpha in doses:
        norm=records[f'target_a{alpha}']['delta_norm']
        for s in (7001,7002,7003):
            if not np.allclose(norm,records[f'random_{s}_a{alpha}']['delta_norm'],rtol=1e-5,atol=1e-6):raise ValueError('Random norm mismatch')
    return dict(baseline_flow_mse=before,baseline_teacher_residual_mse=unmodified,sham_max_abs=max(sham_diff),
        interventions={k:dict(means={n:float(np.mean(v)) for n,v in r.items()},per_image=r) for k,r in records.items()})

def run():
    arrays,panel,repo,weights,previous,_=content.prepare()
    panel['test']=panel['test'][::4]  # One fixed heldout original per class; never fit here.
    run=ROOT/'results/places365_layer_function_v1/function';reject_links(run);run.mkdir(parents=True,exist_ok=True)
    cfg=dict(previous=previous,code=sha256(Path(__file__)),layer=LAYER,rank=RANK,doses=DOSES,
        random_seeds=[7001,7002,7003],test_rows=panel['test'].tolist(),times=list(obs.TIMES))
    sig=signature(cfg);p=run/'PROTOCOL.json'
    if p.exists():
        if json.loads(p.read_text())['signature']!=sig:raise ValueError('Function protocol changed')
    elif any(run.iterdir()):raise ValueError('Unowned function output')
    atomic_json(p,dict(signature=sig,protocol=cfg))
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    device=torch.device('cuda');teacher=DinoTeacher(repo,weights,device)
    td=content.collect_tokens(teacher,arrays,panel,device);del teacher;torch.cuda.empty_cache()
    labels=torch.as_tensor(np.array(arrays['labels'][panel['fit']])).long()
    for arm in obs.ARMS:
        model=obs.legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
        ck=torch.load(ROOT/'results/places365_core_weights_v1/train'/arm/'checkpoint_final.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model'],strict=True);del ck;model.eval().requires_grad_(False)
        for tau in obs.TIMES:
            for condition in ('conditional','unconditional'):
                path=run/f'{arm}_t{tau:.1f}_{condition}.json'
                if obs.completed(path,sig):print('[skip]',path.name,flush=True);continue
                print('[function]',path.name,flush=True)
                h,template=fit_features(model,arrays,panel['fit'],tau,condition,device)
                fit,xm,ym,q,s=fit_directions(h,td['fit']['teacher'],labels);del h
                result=evaluate_cell(model,arrays,panel['test'],tau,condition,device,fit,xm,ym,template,q,td['test']['teacher'])
                json.dumps(result,allow_nan=False)
                atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,basis=q.tolist(),singular_values=s,**result))
                atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))
                del fit,xm,ym,template,q
        del model;torch.cuda.empty_cache()

if __name__=='__main__':run()
