"""Frozen models: teacher-readout versus channel-wise velocity Jacobian subspaces."""
from __future__ import annotations
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import late_function_audit as audit
from scripts.places365_official_sit.geometry_pilot import atomic_json,signature,sha256,load_paired
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive

RUN='places365_teacher_velocity_overlap_v1'
ARMS=('baseline','late')
TIMES=(.5,.9)
RANKS=(16,32,64)
PROBES=4


def prepare(smoke=False):
    source=ROOT/'results/places365_intervention_calibration_v1'
    receipt=json.loads((source/'PROTOCOL.json').read_text());prior=receipt['protocol']
    if signature(prior)!=receipt['signature'] or prior['smoke']:
        raise ValueError('Invalid calibration protocol')
    old=prior['previous']['protocol']
    if signature(old)!=prior['previous']['signature']:raise ValueError('Invalid prior protocol')
    for name,digest in prior['sources'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Calibration dependency changed: '+name)
    arrays,meta=load_paired(ROOT/'data/places365_geometry_pilot_spc64',verify_hashes=True)
    if signature(meta)!=old['paired']:raise ValueError('Paired data changed')
    train=np.asarray(prior['panel']['fit'],dtype=np.int64).reshape(365,16)
    valid=np.asarray(prior['panel']['test'],dtype=np.int64)
    if len(valid)!=365 or set(train.flatten()//2)&set(valid//2):raise ValueError('Invalid original split')
    panel=dict(fit=train[:,:4].flatten(),test=valid)
    if smoke:panel=dict(fit=train[:4,:4].flatten(),test=valid[:4])
    checkpoints={};provenance={};teachers={}
    for arm in ARMS:
        record=old['provenance'][arm];ckpt=ROOT/record['path']
        ckpt.resolve().relative_to((ROOT/'results').resolve());reject_links(ckpt.parent)
        if sha256(ckpt)!=record['digest'] or json.loads((ckpt.parent/'metadata.json').read_text())!=record['metadata']:
            raise ValueError('Weight/metadata mismatch: '+arm)
        checkpoints[arm]=ckpt;provenance[arm]=record
        for tau in ((.5,) if smoke else TIMES):
            for condition in audit.CONDITIONS:
                key=f'{arm}_t{tau:.1f}_{condition}'
                path=source/'cells'/f'{key}_rank64.json'
                if not audit.obs.completed(path,receipt['signature']):raise ValueError('Missing calibrated teacher basis: '+key)
                cell=json.loads(path.read_text())
                if (cell['arm'],cell['t'],cell['condition'],cell['rank'])!=(arm,tau,condition,64) or cell['signature']!=receipt['signature']:
                    raise ValueError('Wrong teacher basis identity')
                q=np.asarray(cell['basis'],dtype=np.float64)
                if q.shape!=(768,64) or not np.allclose(q.T@q,np.eye(64),atol=2e-5):raise ValueError('Invalid teacher basis')
                teachers[key]=dict(basis=cell['basis'],source=str(path.relative_to(ROOT)),digest=sha256(path))
    names=set(prior['sources'])|{str(Path(__file__).relative_to(ROOT))}
    protocol=dict(schema=1,smoke=smoke,source_signature=receipt['signature'],provenance=provenance,
        paired=old['paired'],panel={k:v.tolist() for k,v in panel.items()},teachers=teachers,
        arms=ARMS,times=(.5,) if smoke else TIMES,conditions=audit.CONDITIONS,ranks=RANKS,layer=8,
        probes=PROBES,batch_size=2,random_basis_seeds=list(range(8100,8132)),
        estimator='C=mean_images,probes sum_tokens g_p g_p^T; g=J^T z; E zz^T=I/output_dim',
        interpretation='channel metric for independent token perturbations, not coherent-token or residual-removal metric',
        fit_half_definition='alternating images within each four-image class block',
        sources={n:sha256(ROOT/n) for n in sorted(names)},tf32=False,cleanup=False)
    return arrays,panel,checkpoints,teachers,protocol


def output_probe(pred,ids,index,stream):
    d=pred[0].numel()
    return torch.stack([torch.randint(0,2,pred.shape[1:],device=pred.device,
        generator=torch.Generator(device=pred.device).manual_seed(930000+int(i)*97+index+stream*10000000),
        dtype=torch.int64).to(pred.dtype).mul_(2).sub_(1)/(d**.5) for i in ids])


def batch_covariances(model,x,t,y,ids,layer=8,probes=PROBES,stream=0):
    """Hutchinson VJP estimate. Model parameters frozen; only post-block h differentiable."""
    captured={}
    def hook(_m,_inputs,h):
        leaf=h.detach().requires_grad_(True);captured['leaf']=leaf;return leaf
    handle=model.blocks[layer].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            raw,_=model(x,t,y)
            pred=audit.obs.legacy.velocity_channels(raw,x).float()
            h=captured['leaf']
            cov=torch.zeros(len(x),h.shape[-1],h.shape[-1],dtype=torch.float64,device=x.device)
            for index in range(probes):
                z=output_probe(pred,ids,index,stream)
                g=torch.autograd.grad((pred*z).sum(),h,retain_graph=index+1<probes)[0]
                # Per-image independent output probes; no batch averaging in the VJP.
                gd=g.double();cov.add_(gd.transpose(1,2)@gd,alpha=1/probes)
            if not torch.isfinite(cov).all():raise FloatingPointError('Nonfinite Jacobian covariance')
            return cov.detach().cpu()
    finally:handle.remove()


def covariance_panel(model,arrays,rows,tau,condition,device,stream,classes=365,probes=PROBES,layer=8,batch_size=2):
    halves=[None,None];counts=[0,0]
    for start in range(0,len(rows),batch_size):
        ids=rows[start:start+batch_size];x,y,_=audit.fn.batch(arrays,ids,device)
        noise=audit.obs.noise_for(x,ids)
        yy=y if condition=='conditional' else torch.full_like(y,classes)
        cov=batch_covariances(model,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy,ids,layer,probes,stream)
        for j,matrix in enumerate(cov):
            k=(start+j)%2
            if halves[k] is None:halves[k]=torch.zeros_like(matrix)
            halves[k]+=matrix;counts[k]+=1
        if start==0 or (start+batch_size)%200==0:print('[jacobian]',stream,min(start+batch_size,len(rows)),'/',len(rows),flush=True)
    if min(counts)==0:raise ValueError('At least two images required')
    return (halves[0]+halves[1])/sum(counts),[h/n for h,n in zip(halves,counts)]


def eigenbasis(cov):
    values,vectors=torch.linalg.eigh((cov+cov.T)/2)
    if values[-1]<=1e-20 or values[0]<-1e-8*values[-1]:raise ValueError('Degenerate/invalid covariance')
    return values.flip(0).clamp_min(0),vectors.flip(1)


def overlap(q,u):
    s=torch.linalg.svdvals(q.double().T@u.double()).clamp(0,1)
    return dict(mean_squared_cosine=float(s.square().mean()),
        principal_angles_degrees=(torch.acos(s)*180/np.pi).tolist())


def energy(cov,q):
    trace=float(torch.trace(cov))
    if trace<=0:raise ValueError('Zero output sensitivity')
    return float(torch.trace(q.T@cov@q)/trace)


def compare_subspaces(train,test,halves,teacher,ranks=RANKS,seeds=range(8100,8132)):
    vals,u=eigenbasis(train);half_bases=[eigenbasis(c)[1] for c in halves]
    teacher=torch.as_tensor(teacher,dtype=torch.float64)
    result={}
    for r in ranks:
        q=teacher[:,:r];v=u[:,:r]
        nulls=[audit.fn.random_basis(len(u),r,s).double() for s in seeds]
        result[str(r)]=dict(teacher_velocity_overlap=overlap(q,v),
            random_overlap_expectation=r/len(u),
            random_overlap_quantiles=np.quantile([overlap(n,v)['mean_squared_cosine'] for n in nulls],[.025,.5,.975]).tolist(),
            velocity_fit_split_stability=overlap(half_bases[0][:,:r],half_bases[1][:,:r]),
            eigen_gap_relative=float((vals[r-1]-vals[r])/vals[0]) if r<len(vals) else None,
            teacher_train_energy=energy(train,q),teacher_heldout_energy=energy(test,q),
            velocity_train_energy=energy(train,v),velocity_heldout_energy=energy(test,v),
            random_heldout_energy_quantiles=np.quantile([energy(test,n) for n in nulls],[.025,.5,.975]).tolist())
    return dict(ranks=result,velocity_basis=u[:,:max(ranks)].tolist(),spectrum=vals.tolist(),
        fit_trace=float(torch.trace(train)),test_trace=float(torch.trace(test)),
        note='heldout covariance evaluates fixed fit directions; no directions selected using heldout data')


def archive_results(run,sig,cfg):
    summaries={};rows=[]
    for key in cfg['teachers']:
        path=run/'cells'/f'{key}.json'
        if not audit.obs.completed(path,sig):raise ValueError('Incomplete cell: '+key)
        cell=json.loads(path.read_text())
        if cell['signature']!=sig:raise ValueError('Cell protocol mismatch')
        if sha256(path.with_suffix('.npz'))!=cell['covariance_digest']:raise ValueError('Covariance artifact changed')
        summaries[key]=cell['analysis']
        for r,s in cell['analysis']['ranks'].items():
            rows.append(dict(cell=key,rank=r,overlap=s['teacher_velocity_overlap']['mean_squared_cosine'],
                random_expected=s['random_overlap_expectation'],stability=s['velocity_fit_split_stability']['mean_squared_cosine'],
                teacher_heldout_energy=s['teacher_heldout_energy'],velocity_heldout_energy=s['velocity_heldout_energy'],
                random_energy_median=s['random_heldout_energy_quantiles'][1],eigen_gap_relative=s['eigen_gap_relative']))
    atomic_json(run/'SUMMARY.json',dict(signature=sig,cells=summaries,
        warning='random-subspace ranges are not image or training confidence intervals; low overlap is inconclusive if fit stability is low'))
    with (run/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    # Small channel covariance matrices, not model weights. Enable audit without GPU rerun.
    files.update({str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.npz')})
    files['summary.csv']=run/'summary.csv'
    for n in cfg['sources']:files['source/'+n]=ROOT/n
    files['README_zh.md']=ROOT/'scripts/places365_official_sit/README_teacher_velocity_overlap_zh.md'
    target=run.parent/(run.name+'_RESULTS.tar.gz');make_archive(target,files)
    print('[download]',target,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','collect'),default='all');args=parser.parse_args()
    arrays,panel,checkpoints,teachers,cfg=prepare(args.stage=='smoke');sig=signature(cfg)
    if args.stage=='precheck':print('[ready] two frozen models and eight saved teacher bases');return
    run=ROOT/'results'/(RUN+('_smoke' if args.stage=='smoke' else ''));reject_links(run);run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            previous=json.loads(path.read_text())
            if previous['signature']!=sig or signature(previous['protocol'])!=sig:raise ValueError('Changed input/code; do not mix runs')
        elif any(p.name!='LOCK' for p in run.iterdir()):raise ValueError('Unowned run')
        atomic_json(path,dict(signature=sig,protocol=cfg))
        if args.stage=='collect':archive_results(run,sig,cfg);return
        if not torch.cuda.is_available():raise RuntimeError('Submit to GPU node')
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        device=torch.device('cuda')
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            numpy=np.__version__,timm=importlib.metadata.version('timm'),gpu=torch.cuda.get_device_name(0),
            cpu_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),tf32=False))
        (run/'cells').mkdir(exist_ok=True)
        for arm in ARMS:
            model=audit.obs.legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
            ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True);del ck
            model.eval().requires_grad_(False)
            for tau in cfg['times']:
                for condition in audit.CONDITIONS:
                    key=f'{arm}_t{tau:.1f}_{condition}';path=run/'cells'/f'{key}.json'
                    if audit.obs.completed(path,sig):
                        cell=json.loads(path.read_text())
                        if sha256(path.with_suffix('.npz'))!=cell['covariance_digest']:raise ValueError('Covariance changed')
                        continue
                    start=time.monotonic();print('[cell]',key,flush=True)
                    train,halves=covariance_panel(model,arrays,panel['fit'],tau,condition,device,0)
                    test,_=covariance_panel(model,arrays,panel['test'],tau,condition,device,1)
                    analysis=compare_subspaces(train,test,halves,teachers[key]['basis'])
                    covpath=path.with_suffix('.npz');tmp=covpath.with_suffix('.tmp')
                    with tmp.open('wb') as f:
                        np.savez_compressed(f,fit=train.numpy(),test=test.numpy(),half0=halves[0].numpy(),half1=halves[1].numpy())
                    tmp.replace(covpath)
                    atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,
                        covariance_digest=sha256(covpath),analysis=analysis,elapsed_seconds=time.monotonic()-start))
                    atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))
                    print('[done]',key,'seconds',round(time.monotonic()-start,1),flush=True)
            del model;torch.cuda.empty_cache()
        archive_results(run,sig,cfg)


if __name__=='__main__':main()
