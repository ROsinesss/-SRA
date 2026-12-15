"""Frozen h8 spatial-relation attenuation, independent probes, paired velocity risk."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import random
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import content_readability as cr
from scripts.places365_official_sit.geometry_pilot import atomic_json,signature,sha256,DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive

obs,content,prior,serial=cr.obs,cr.content,cr.prior,cr.serial
RUN='places365_relation_dose_v1'
DOSES=(0.,.1,.25,.5,1.)
SEEDS=(7001,7002,7003)

def projection(d):
    return torch.randn(d,32,generator=torch.Generator().manual_seed(9021))/32**.5

def probe(x,y,labels,classes):
    xm=content.class_means(x,labels,classes); ym=content.class_means(y,labels,classes)
    fit=obs.fit_ridge(x-xm[labels],y-ym[labels],ridge=1.)
    return dict(xm=xm,ym=ym,fit=fit)

def predict(p,x,labels):
    return obs.predict_ridge(p['fit'],x-p['xm'][labels])+p['ym'][labels]

def directions(h,target,labels,classes,rank=16):
    x=cr.project(h).flatten(1); p=probe(x,target,labels,classes)
    # Convert standardized compressed ridge slopes to raw hidden coordinates.
    slope=p['fit'][2][:-1].float()/p['fit'][1][:,None]
    raw=torch.einsum('dc,pco->pdo',projection(h.shape[-1]),slope.reshape(h.shape[1],32,-1)).flatten(0,1)
    q,s,_=torch.linalg.svd(raw,full_matrices=False)
    if rank>int((s>s[0]*1e-6).sum()): raise ValueError('Insufficient relation readout rank')
    return q[:,:rank],content.class_means(h,labels,classes),s

def observers(features,targets,labels,classes):
    result={}
    for layer in ('8','11'):
        h=features[layer]
        result[layer]=dict(relation=probe(cr.project(h['patch']).flatten(1),
                                         torch.cat([targets['relation_s0'],targets['relation_s4']],1),labels,classes),
                          classification=obs.fit_ridge(h['mean'],torch.nn.functional.one_hot(labels,classes).float()))
    return result

def observe(hs,probes,labels,targets):
    result={}
    for layer in ('8','11'):
        h=hs[int(layer)].float().cpu()
        x=cr.project(h[:,obs.positions(h.shape[1])]).flatten(1)
        pred=predict(probes[layer]['relation'],x,labels)
        for i,name in enumerate(('relation_s0','relation_s4')):
            result[layer+'_'+name]=(pred[:,i*120:(i+1)*120]-targets[name]).square().mean(1)
        cls=obs.predict_ridge(probes[layer]['classification'],h.mean(1))
        result[layer+'_class_correct']=(cls.argmax(1)==labels).float()
    return result

def perturb(h,template,q,r,alpha):
    pos=obs.positions(h.shape[1]).to(h.device)
    z=(h[:,pos].float()-template).flatten(1)
    target=(z@q)@q.T
    candidate=target if r is None else (z@r)@r.T
    nt=target.norm(dim=1); nr=candidate.norm(dim=1)
    if ((nr<1e-12)&(nt>1e-10)).any(): raise ValueError('Cannot match random perturbation norm')
    scale=torch.where(nr>1e-12,nt/nr.clamp_min(1e-12),torch.zeros_like(nr))
    delta=-alpha*candidate*scale[:,None]
    changed=h.clone(); changed[:,pos]=(h[:,pos].float()+delta.reshape_as(template)).to(h.dtype)
    norm=delta.norm(dim=1)
    if not torch.allclose(norm,alpha*nt,rtol=1e-4,atol=1e-6): raise ValueError('Hidden norm match failed')
    return changed,dict(hidden_delta_norm=norm,hidden_relative_norm=norm/h.float().flatten(1).norm(dim=1).clamp_min(1e-12),random_scale=scale)

@torch.no_grad()
def forward(model,x,t,y,intervention=None):
    handles=[]; stats={}
    try:
        if intervention is not None:
            template,q,r,alpha=intervention
            def hook(_m,_i,h):
                out,values=perturb(h,template,q,r,alpha); stats.update(values); return out
            handles.append(model.blocks[8].register_forward_hook(hook))
        v,hs=obs.forward_layers(model,x,t,y,(8,11))
        return v,hs,stats
    finally:
        for handle in handles: handle.remove()

@torch.no_grad()
def evaluate(model,arrays,rows,targets,probes,template,q,tau,condition,device,classes,doses=DOSES,seeds=SEEDS):
    bases={'target':None}
    for seed in seeds:
        a=torch.randn(q.shape,generator=torch.Generator().manual_seed(seed))
        bases['random_'+str(seed)]=torch.linalg.qr(a,mode='reduced')[0].to(device)
    q=q.to(device); template=template.to(device)
    result=dict(rows=rows.tolist(),baseline={},interventions={},observer_template_mse={})
    def append(dest,values):
        for k,v in values.items(): dest.setdefault(k,[]).extend(v.detach().cpu().tolist())
    for start in range(0,len(rows),8):
        ids=rows[start:start+8]; x,y,_=serial.base.batch(arrays,ids,device)
        noise=obs.noise_for(x,ids); xt=(1-tau)*noise+tau*x; time=torch.full((len(x),),tau,device=device)
        yy=y if condition=='conditional' else torch.full_like(y,365)
        truth=x-noise; labels=y.cpu()
        targets_batch={k:v[start:start+len(ids)] for k,v in targets.items()}
        v0,hs0,_=forward(model,xt,time,yy)
        metrics=observe(hs0,probes,labels,targets_batch)
        null={}
        for layer in ('8','11'):
            means=probes[layer]['relation']['ym'][labels]
            for i,name in enumerate(('relation_s0','relation_s4')):
                null[layer+'_'+name]=(means[:,i*120:(i+1)*120]-targets_batch[name]).square().mean(1)
        append(result['observer_template_mse'],null)
        mse0=(v0.double()-truth.double()).square().flatten(1).mean(1)
        append(result['baseline'],dict(metrics,flow_mse=mse0))
        for dose in doses:
            for name,r in bases.items():
                if dose==0 and name!='target': continue
                v,hs,stats=forward(model,xt,time,yy,(template[y],q,r,dose))
                if dose==0 and not torch.allclose(v,v0,atol=1e-6,rtol=1e-6): raise ValueError('Sham changed velocity')
                delta=v.double()-v0.double()
                values=observe(hs,probes,labels,targets_batch)
                values.update(stats)
                values.update(flow_mse=(v.double()-truth.double()).square().flatten(1).mean(1),
                              flow_mse_delta=(v.double()-truth.double()).square().flatten(1).mean(1)-mse0,
                              velocity_change_mse=delta.square().flatten(1).mean(1),
                              velocity_relative_norm=delta.flatten(1).norm(dim=1)/v0.double().flatten(1).norm(dim=1).clamp_min(1e-12))
                for layer in (8,11):
                    values[str(layer)+'_hidden_relative_change']=(hs[layer]-hs0[layer]).float().flatten(1).norm(dim=1)/hs0[layer].float().flatten(1).norm(dim=1).clamp_min(1e-12)
                append(result['interventions'].setdefault(f'{name}_a{dose}',{}),values)
        print('[batch]',condition,tau,start+len(ids),'/',len(rows),flush=True)
    result['summary']={}
    for dose in doses:
        target=result['interventions'][f'target_a{dose}']
        summary={k:prior.ci(v) for k,v in target.items()}
        for key in result['baseline']:
            summary[key+'_minus_unperturbed']=prior.ci(np.array(target[key])-result['baseline'][key])
        if dose:
            for key in target:
                average=np.mean([result['interventions'][f'random_{s}_a{dose}'][key] for s in seeds],axis=0)
                summary[key+'_random_average']=prior.ci(average)
                summary[key+'_target_minus_random']=prior.ci(np.array(target[key])-average)
        result['summary'][str(dose)]=summary
    return result

def collect(run,cfg,sig):
    summary={}
    for arm in prior.ARMS:
        for tau in cfg['times']:
            for condition in serial.CONDITIONS:
                name=f'{arm}_t{tau:.1f}_{condition}'; path=run/'cells'/(name+'.json')
                if not obs.completed(path,sig): raise ValueError('Incomplete '+name)
                summary[name]=json.loads(path.read_text())['summary']
    atomic_json(run/'SUMMARY.json',dict(signature=sig,cells=summary,warning='Fixed-model, image-bootstrap sensitivity; not FID or causal mediation proof. Strong doses may be off-distribution.'))
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    for name in cfg['sources']: files['source/'+name.replace('\\','/')]=ROOT/name
    output=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(output,files); print('[download]',output,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=('all','smoke','precheck','collect'),default='all'); args=p.parse_args()
    arrays,panel,repo,weights,checkpoints,old=prior.prepare(args.stage=='smoke')
    classes=old['classes']; count=len(panel['fit'])//classes
    rows=panel['fit'].reshape(classes,count)
    panel=dict(direction=rows[:,:count//2].flatten(),observer=rows[:,count//2:].flatten(),test=panel['test'])
    cfg=dict(old,workflow=RUN,times=[.5] if old['smoke'] else [.5,.9],panel={k:v.tolist() for k,v in panel.items()},
             doses=DOSES,random_seeds=SEEDS,rank=2 if old['smoke'] else 16,noise_streams=[0],
             scope='h8 sparse relational readout attenuation; separate observer fit; velocity MSE only; no CFG evaluation',
             support='same 16 spatial tokens for target/random; raw hidden Euclidean orthogonal rank16 projection',
             blur_sigma_original_pixels=[0,2,4],cleanup=False)
    cfg['sources']=dict(old['sources'])
    for name in ('content_readability.py','relation_dose.py','slurm_relation_dose.sh','README_relation_dose_zh.md'):
        rel='scripts/places365_official_sit/'+name; cfg['sources'][rel]=sha256(ROOT/rel)
    sig=signature(cfg)
    if args.stage=='precheck': print('[ready] frozen baseline/full inputs verified'); return
    run=ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else '')); reject_links(run); run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['signature']!=sig or signature(saved['protocol'])!=sig: raise ValueError('Changed protocol; do not reuse folder')
        elif any(x.name!='LOCK' for x in run.iterdir()): raise ValueError('Unowned output folder')
        atomic_json(path,dict(signature=sig,protocol=cfg))
        if args.stage=='collect': collect(run,cfg,sig); return
        if not torch.cuda.is_available(): raise RuntimeError('Submit on GPU')
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
        device=torch.device('cuda'); (run/'cells').mkdir(exist_ok=True)
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),tf32=False,bitwise_determinism_guaranteed=False))
        teacher=DinoTeacher(repo,weights,device); targets=cr.teacher_targets(teacher,arrays,panel,device)
        del teacher; torch.cuda.empty_cache()
        labels={k:torch.as_tensor(np.array(arrays['labels'][r])).long() for k,r in panel.items()}
        for arm in prior.ARMS:
            model=serial.build_model(device); ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model'],strict=True); del ck; model.eval().requires_grad_(False)
            for tau in cfg['times']:
                for condition in serial.CONDITIONS:
                    path=run/'cells'/f'{arm}_t{tau:.1f}_{condition}.json'
                    if obs.completed(path,sig): continue
                    print('[fit]',arm,tau,condition,flush=True)
                    a=prior.features(model,arrays,panel['direction'],tau,condition,device)
                    q,template,s= directions(a['8']['patch'],targets['direction']['relation_s0'],labels['direction'],classes,cfg['rank']); del a
                    b=prior.features(model,arrays,panel['observer'],tau,condition,device)
                    probes=observers(b,targets['observer'],labels['observer'],classes); del b
                    result=evaluate(model,arrays,panel['test'],targets['test'],probes,template,q,tau,condition,device,classes)
                    result['direction_singular_values']=s.tolist()
                    prior.write_cell(path,sig,result)
            del model; torch.cuda.empty_cache()
        collect(run,cfg,sig)

if __name__=='__main__': main()
