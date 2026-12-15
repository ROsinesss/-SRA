"""Frozen SiT spatial-centered, whitened deep residual teacher pilot."""
from __future__ import annotations
import json
from pathlib import Path
import sys
from contextlib import contextmanager
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import whiten_full as w
s=w.serial
RUN='places365_self_residual_teacher_v1'
PREPARE=w.prepare
COLLECT=w.collect

def center(x):
    return x-x.mean(1,keepdim=True)

def fit_statistics(n,total,dd,ss,sd,ridge_relative=1e-3):
    stats=w.zca(n,total,dd)
    cov=ss.double()/n
    ridge=ridge_relative*torch.trace(cov)/len(cov)
    if not torch.isfinite(ridge) or ridge<=0:raise ValueError('Degenerate shallow covariance')
    matrix=stats['matrix'].double().to(sd.device)
    a=torch.linalg.solve(cov+ridge*torch.eye(len(cov),device=cov.device,dtype=cov.dtype),sd.double()/n@matrix)
    cross=sd.double()/n@matrix
    mean=total.double()/n
    zcov=matrix.T@(dd.double()/n-mean[:,None]*mean[None,:])@matrix
    residual_trace=torch.trace(zcov)-2*torch.sum(a*cross)+torch.trace(a.T@cov@a)
    stats.update(projection=a.float().cpu(),ridge=float(ridge),
        residual_energy_fraction=float(residual_trace/torch.trace(zcov)))
    return stats

def residual(deep,shallow,stats):
    return (center(deep).float()-stats['mean'])@stats['matrix']-center(shallow).float()@stats['projection']

def teacher_path():
    return ROOT/'results'/s.RUN/'train/baseline/checkpoint_final.pt'

def load_teacher(device):
    model=s.build_model(device)
    ck=torch.load(teacher_path(),map_location='cpu',weights_only=False)
    model.load_state_dict(ck['model'],strict=True)
    return model.eval().requires_grad_(False)

def prepare(smoke):
    arrays,panel,repo,weights,cfg=PREPARE(smoke)
    s.checked_training(ROOT/'results'/s.RUN,'baseline')
    cfg.update(workflow=RUN,scope='frozen same-architecture deep residual teacher; not SRA reproduction',
        self_teacher=dict(checkpoint=w.sha256(teacher_path()),deep=11,shallow=2,student=8,
        teacher_t=.9,student_interval=[.1,.3],time='noise_to_data',ridge_relative=1e-3,
        operation_order=['per-image spatial center','full ZCA','subtract shallow ridge prediction'],
        frozen=True,ema=False,paired_noise=True,aux_reduction='masked sum / full microbatch; no window reweighting'))
    cfg['whitening']['method']='spatial center then full ZCA then shallow ridge residual'
    for name in ('self_residual_teacher.py','slurm_self_residual_teacher.sh','README_self_residual_teacher_zh.md'):
        rel='scripts/places365_official_sit/'+name;cfg['sources'][rel]=w.sha256(ROOT/rel)
    return arrays,panel,repo,weights,cfg

@torch.no_grad()
def calibrate(run,inputs):
    arrays,panel,_,_,cfg=inputs;sig=w.signature(cfg)
    path=run/'whitening.pt';receipt=run/'whitening.DONE.json'
    if receipt.exists():
        d=json.loads(receipt.read_text())
        if d['signature']!=sig or w.sha256(path)!=d['digest']:raise ValueError('Calibration identity changed')
        return torch.load(path,map_location='cpu',weights_only=False)
    device=torch.device('cuda');model=load_teacher(device)
    total=torch.zeros(768,device=device,dtype=torch.float64)
    dd=torch.zeros(768,768,device=device,dtype=torch.float64);ss=dd.clone();sd=dd.clone();n=0
    for start in range(0,len(panel['fit']),8):
        ids=panel['fit'][start:start+8];x,y,_=s.base.batch(arrays,ids,device)
        noise=s.obs.noise_for(x,ids)
        _,hs=s.guide.forward_features(model,.9*x+.1*noise,torch.full((len(x),),.9,device=device),y,(2,11))
        deep=center(hs[11]).flatten(0,1).double();shallow=center(hs[2]).flatten(0,1).double()
        total+=deep.sum(0);dd+=deep.T@deep;ss+=shallow.T@shallow;sd+=shallow.T@deep;n+=len(deep)
        if start%256==0:print('[calibrate]',start,'/',len(panel['fit']),flush=True)
    stats=fit_statistics(n,total,dd,ss,sd)
    if not all(torch.isfinite(v).all() for v in stats.values() if isinstance(v,torch.Tensor)):raise ValueError('Nonfinite statistics')
    s.base.save(path,stats)
    w.atomic_json(run/'whitening.json',dict(signature=sig,images=len(panel['fit']),tokens=n,dimension=768,
        floor=stats['floor'],ridge=stats['ridge'],regularized_dimensions=stats['regularized_dimensions'],
        fit_residual_energy_fraction=stats['residual_energy_fraction'],
        note='Residual after whitening is NOT itself whitened; calibration uses conditional training-fit rows only.'))
    w.atomic_json(receipt,dict(signature=sig,digest=w.sha256(path)))
    return stats

class SelfTeacher(torch.nn.Module):
    def __init__(self,stats,device):
        super().__init__();self.model=load_teacher(device)
        for k in ('mean','matrix','projection'):self.register_buffer(k,stats[k].to(device))
        self.eval().requires_grad_(False)
    @torch.no_grad()
    def forward(self,x,y,noise):
        _,hs=s.guide.forward_features(self.model,.9*x+.1*noise,torch.full((len(x),),.9,device=x.device),y,(2,11))
        return residual(hs[11],hs[2],{k:getattr(self,k) for k in ('mean','matrix','projection')})

def loss(model,objective,teacher,x,y,rgb,arm,key,t=None,noise=None):
    noise=torch.randn_like(x) if noise is None else noise
    t=torch.rand(len(x),device=x.device) if t is None else t
    # Observe the labels AFTER the original classifier-free dropout. No new RNG draws.
    labels=[]
    handle=model.y_embedder.embedding_table.register_forward_pre_hook(lambda _m,args:labels.append(args[0].detach()))
    try:pred,hidden=s.guide.forward_features(model,(1-t[:,None,None,None])*noise+t[:,None,None,None]*x,t,y,(8,))
    finally:handle.remove()
    fm=F.mse_loss(pred.float(),(x-noise).float())
    mask=(t>=.1)&(t<=.3)
    if not mask.any():return fm,fm.new_zeros(())
    if len(labels)!=1:raise RuntimeError('Cannot identify effective CFG labels')
    target=teacher(x[mask],labels[0][mask],noise[mask])
    aux=objective({8:hidden[8][mask]},target)[8]
    return fm,.5*aux*mask.float().mean()

def train(run,inputs,stats):
    arrays,panel,repo,weights,cfg=inputs
    old_teacher,old_loss=s.DinoTeacher,s.train_loss
    try:
        s.DinoTeacher=lambda _r,_w,device:SelfTeacher(stats,device)
        if cfg['smoke']:
            # Exercise the auxiliary branch deterministically, not by lucky t draws.
            def smoke_loss(model,objective,teacher,x,y,rgb,arm,key):
                return loss(model,objective,teacher,x,y,rgb,arm,key,
                    t=torch.full((len(x),),.2,device=x.device))
            s.train_loss=smoke_loss
        else:s.train_loss=loss
        s.train(run,'full',(arrays,panel,repo,weights,{},None,cfg))
    finally:s.DinoTeacher,s.train_loss=old_teacher,old_loss

def collect(run,inputs):
    # Reuse the checked metric collector then give the new arm an unambiguous name.
    COLLECT(run,inputs)
    summary=json.loads((run/'SUMMARY.json').read_text())
    summary['metrics']['self_residual']=summary['metrics'].pop('whiten_full')
    summary['note']='Single-seed frozen baseline teacher, center/ZCA/shallow residual composite. Not isolated whitening or SRA reproduction; teacher training is extra sunk cost.'
    w.atomic_json(run/'SUMMARY.json',summary)
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    files['whitening.pt']=run/'whitening.pt'
    for arm in ('baseline','full'):
        old=ROOT/'results'/s.RUN
        for name in ('metadata.json','TRAIN_DONE.json'):files['reference/'+arm+'/'+name]=old/'train'/arm/name
        done=old/'eval'/arm/'DONE.json';files['reference/'+arm+'/eval_DONE.json']=done
        files['reference/'+arm+'/metrics.json']=Path(json.loads(done.read_text())['metrics'])
    for name in inputs[-1]['sources']:files['source/'+name]=ROOT/name
    out=run.parent/(run.name+'_RESULTS.tar.gz');w.make_archive(out,files);print('[download]',out,flush=True)

if __name__=='__main__':
    w.RUN=RUN;w.prepare=prepare;w.calibrate=calibrate;w.train=train;w.collect=collect
    w.main()
