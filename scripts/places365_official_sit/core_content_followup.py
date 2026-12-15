"""Retained core weights: class-controlled teacher readout and matched 10K evaluation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import observe_core_models as obs
from scripts.places365_official_sit.geometry_pilot import atomic_json,sha256,signature,load_paired,DinoTeacher
from scripts.places365_official_sit.mechanism_pilot import split_rows,batch
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive
from scripts.places365_official_sit import run_places365_geometry_pilot as evaluation
from scripts.places365_official_sit.run_mechanism_pilot import contract as prior_contract

RUN='places365_core_content_v1'
ARMS=obs.ARMS

def panel_rows(arrays,split,classes=365):
    result={}
    for name,key,n in [('fit','train',16),('test','valid',4)]:
        ids=split[key];ids=ids[ids%2==0];labels=arrays['labels']
        result[name]=np.array([i for c in range(classes) for i in ids[labels[ids]==c][:n]],dtype=np.int64)
        if len(result[name])!=classes*n:raise ValueError('Insufficient balanced originals')
    if set(result['fit']//2)&set(result['test']//2):raise ValueError('Split leakage')
    return result

def class_means(x,labels,classes):
    counts=torch.bincount(labels,minlength=classes)
    if len(counts)!=classes or (counts==0).any():raise ValueError('Missing/invalid class')
    means=torch.zeros((classes,*x.shape[1:]),dtype=x.dtype)
    means.index_add_(0,labels,x)
    return means/counts.reshape(classes,*([1]*(x.ndim-1)))

def within_class_rotate(labels):
    # Whole images move together, preserving the token-position structure.
    order=torch.arange(len(labels))
    for c in labels.unique():
        ids=torch.where(labels==c)[0]
        if len(ids)<2:raise ValueError('Need two images per class')
        order[ids]=ids.roll(1)
    return order

def readout_scores(pred,target,template,labels):
    mse=(pred-target).square().mean((1,2));null=(template-target).square().mean((1,2))
    cos=F.cosine_similarity(pred-template,target-template,dim=-1).mean(1)
    pair_error=[];pair_null=[];pair_cos=[];retrieval=[]
    for c in labels.unique():
        ids=torch.where(labels==c)[0];p=pred[ids];y=target[ids]
        # Same-class candidate retrieval; ties receive fractional credit.
        distance=(p[:,None]-y[None]).square().mean((2,3))
        best=distance.min(1).values[:,None]
        ties=torch.isclose(distance,best,atol=1e-10,rtol=1e-6)
        retrieval.append((ties.diag().float()/ties.sum(1)).mean().item())
        ij=torch.triu_indices(len(ids),len(ids),1)
        dp=p[ij[0]]-p[ij[1]];dy=y[ij[0]]-y[ij[1]]
        pair_error.append((dp-dy).square().mean().item())
        pair_null.append(dy.square().mean().item())
        pair_cos.append(F.cosine_similarity(dp.flatten(1),dy.flatten(1),dim=-1).mean().item())
    return dict(mse=float(mse.mean()),class_mean_null_mse=float(null.mean()),
        mse_per_image=mse.tolist(),residual_cosine=float(cos.mean()),residual_cosine_per_image=cos.tolist(),
        same_class_retrieval=float(np.mean(retrieval)),retrieval_per_class=retrieval,
        pair_difference_mse=float(np.mean(pair_error)),pair_difference_zero_null=float(np.mean(pair_null)),
        pair_difference_cosine=float(np.mean(pair_cos)),pair_mse_per_class=pair_error,
        pair_null_per_class=pair_null,pair_cosine_per_class=pair_cos)

def content_readout(fit_x,fit_y,test_x,test_y,fit_labels,test_labels,classes=365):
    # Teacher normalization precedes train-only per-class/position centering.
    fy=F.normalize(fit_y,dim=-1);ty=F.normalize(test_y,dim=-1)
    xm=class_means(fit_x,fit_labels,classes);ym=class_means(fy,fit_labels,classes)
    xr=fit_x-xm[fit_labels];yr=fy-ym[fit_labels];xt=test_x-xm[test_labels]
    order=within_class_rotate(fit_labels)
    targets=torch.cat([yr,yr[order]],dim=-1).flatten(0,1)
    fit=obs.fit_ridge(xr.flatten(0,1),targets)
    pred=obs.predict_ridge(fit,xt.flatten(0,1)).reshape(len(test_x),test_x.shape[1],-1)
    d=ty.shape[-1];template=ym[test_labels]
    return dict(matched=readout_scores(pred[:,:,:d]+template,ty,template,test_labels),
        shuffled_same_class_fit=readout_scores(pred[:,:,d:]+template,ty,template,test_labels),
        class_mean_only=readout_scores(template,ty,template,test_labels),ridge=1.)

@torch.no_grad()
def collect_tokens(network,arrays,panel,device,tau=None,condition=None,layers=obs.LAYERS,classes=365):
    result={}
    for key,rows in panel.items():
        features={k:[] for k in layers} if tau is not None else {'teacher':[]}
        for start in range(0,len(rows),8):
            ids=rows[start:start+8];x,y,rgb=batch(arrays,ids,device)
            if tau is None:hs={'teacher':network(rgb)}
            else:
                noise=obs.noise_for(x,ids);yy=y if condition=='conditional' else torch.full_like(y,classes)
                _,hs=obs.forward_layers(network,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy,layers)
            for k,h in hs.items():features[k].append(h[:,obs.positions(h.shape[1]).to(device)].float().cpu())
        result[key]={k:torch.cat(v) for k,v in features.items()}
    return result

def evaluation_contract(a,arm):
    # Reuse EXACT old sampling settings but point at current retained checkpoints.
    proxy=SimpleNamespace(root=a.root,run_key='places365_core_weights_v1',samples=10000)
    training,checkpoint,config,ref,graph,value=prior_contract(proxy,arm)
    value['content_workflow']=sha256(Path(__file__))
    value['model_code']={n:sha256(ROOT/n) for n in ('models/dit.py','scripts/places365_official_sit/observe_core_models.py')}
    return training,checkpoint,config,ref,graph,value

def prepare():
    prior=ROOT/'results/places365_core_observation_v1/PROTOCOL.json'
    old=json.loads(prior.read_text());cfg=old['protocol']
    if signature(cfg)!=old['signature']:raise ValueError('Old protocol signature changed')
    if sha256(ROOT/'scripts/places365_official_sit/observe_core_models.py')!=cfg['code']:raise ValueError('Observer changed')
    for n,h in cfg['dependencies'].items():
        if sha256(ROOT/n)!=h:raise ValueError('Dependency changed: '+n)
    core=ROOT/'results/places365_core_weights_v1';reject_links(core)
    for arm in ARMS:
        for name in ('checkpoint_final.pt','projector_final.pt'):
            if sha256(core/'train'/arm/name)!=cfg['weights'][arm+'/'+name]:raise ValueError('Weight identity changed')
        if json.loads((core/'train'/arm/'metadata.json').read_text())!=cfg['provenance'][arm]['metadata']:raise ValueError('Metadata changed')
    arrays,meta=load_paired(ROOT/'data/places365_geometry_pilot_spc64',verify_hashes=True)
    if signature(meta)!=cfg['paired']:raise ValueError('Paired data changed')
    repo=ROOT/'pretrained/dinov2';weights=ROOT/'pretrained/dinov2_vitb14_pretrain.pth'
    if sha256(weights)!=cfg['teacher'] or signature({str(x.relative_to(repo)):sha256(x) for x in sorted(repo.rglob('*.py'))})!=cfg['teacher_source']:raise ValueError('Teacher changed')
    panel=panel_rows(arrays,split_rows(arrays,meta['variants']))
    opts=SimpleNamespace(root=ROOT,run_key=RUN,samples=10000,sample_seed=42,eval_weights='model')
    contracts={arm:evaluation_contract(opts,arm)[-1] for arm in ARMS}
    protocol=dict(schema=1,previous_protocol=old,code=sha256(Path(__file__)),panel={k:v.tolist() for k,v in panel.items()},
        layers=list(obs.LAYERS),times=list(obs.TIMES),ridge=1.,within_class_shuffle='rotate_one_whole_image',
        evaluation=contracts,environment=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda),
        cleanup=False)
    return arrays,panel,repo,weights,protocol,opts

def run_readout(run,arrays,panel,repo,weights,sig):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    device=torch.device('cuda');teacher=DinoTeacher(repo,weights,device)
    td=collect_tokens(teacher,arrays,panel,device);del teacher;torch.cuda.empty_cache()
    fy=torch.as_tensor(np.array(arrays['labels'][panel['fit']])).long()
    ty=torch.as_tensor(np.array(arrays['labels'][panel['test']])).long()
    for arm in ARMS:
        model=obs.legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
        ck=torch.load(ROOT/'results/places365_core_weights_v1/train'/arm/'checkpoint_final.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model'],strict=True);del ck
        model.eval().requires_grad_(False)
        for tau in obs.TIMES:
            for condition in ('conditional','unconditional'):
                path=run/f'{arm}_t{tau:.1f}_{condition}.json'
                if obs.completed(path,sig):print('[skip]',path.name,flush=True);continue
                print('[readout]',path.name,flush=True)
                features=collect_tokens(model,arrays,panel,device,tau,condition)
                results={str(k):content_readout(features['fit'][k],td['fit']['teacher'],features['test'][k],td['test']['teacher'],fy,ty) for k in obs.LAYERS}
                del features
                json.dumps(results,allow_nan=False)
                atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,layers=results))
                atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))
                print('[done]',path.name,flush=True)
        del model;torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('precheck','readout','eval','all'),default='all');a=p.parse_args()
    run=ROOT/'results'/RUN;reject_links(run)
    if run.parent.is_symlink():raise ValueError('Symlink results')
    run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        arrays,panel,repo,weights,protocol,opts=prepare();sig=signature(protocol)
        path=run/'PROTOCOL.json'
        if path.exists():
            if json.loads(path.read_text())['signature']!=sig:raise ValueError('Workflow changed; do not reuse results')
        elif any(x.name!='LOCK' for x in run.iterdir()):raise ValueError('Unowned output directory')
        atomic_json(path,dict(signature=sig,protocol=protocol))
        evaluation.preflight_evaluation(ROOT)
        if a.stage=='precheck':print('[ready] no model training or cleanup');return
        if a.stage in ('all','readout'):run_readout(run,arrays,panel,repo,weights,sig)
        del arrays;torch.cuda.empty_cache()
        if a.stage in ('all','eval'):
            old=evaluation.evaluation_contract
            try:
                evaluation.evaluation_contract=evaluation_contract
                evaluation.evaluate(opts,ARMS)
            finally:evaluation.evaluation_contract=old
        # Only declare the combined result complete when both stages verify.
        complete=all(obs.completed(run/f'{arm}_t{tau:.1f}_{c}.json',sig) for arm in ARMS for tau in obs.TIMES for c in ('conditional','unconditional'))
        complete=complete and all((run/'eval'/arm/'DONE.json').exists() for arm in ARMS)
        if not complete:print('[partial] stage complete; run --stage all to finish');return
        files={x.name:x for x in run.glob('*.json')}
        for arm in ARMS:
            done=run/'eval'/arm/'DONE.json';d=json.loads(done.read_text())
            metric=Path(d['metrics']);metric.resolve().relative_to((run/'eval'/arm).resolve())
            if d['signature']!=signature(protocol['evaluation'][arm]) or sha256(metric)!=d['metrics_sha256']:raise ValueError('Evaluation changed')
            files[f'eval/{arm}/DONE.json']=done;files[f'eval/{arm}/adm_metrics.json']=metric
        files['source/core_content_followup.py']=Path(__file__)
        target=ROOT/'results'/f'{RUN}_RESULTS.tar.gz';make_archive(target,files)
        print('[download]',target,flush=True)
        print('[done] all weights and sampling artifacts retained',flush=True)

if __name__=='__main__':main()
