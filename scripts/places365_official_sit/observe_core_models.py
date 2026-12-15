"""Read-only core model observations. Local resources, paired holdout, no model cleanup."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit.geometry_pilot import atomic_json,load_paired,sha256,signature,DinoTeacher
from scripts.places365_official_sit.mechanism_pilot import split_rows,Objective,batch
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive

ARMS=('baseline','repa','repa_linear')
LAYERS=(2,5,8,11)  # zero based, post-block
TIMES=(0.,.1,.5,.9)  # noise to data
RUN='places365_core_observation_v1'


def select_panel(arrays,split,classes=365):
    labels=arrays['labels']
    def choose(key,n):
        ids=split[key];ids=ids[ids%2==0]
        return np.array([i for c in range(classes) for i in ids[labels[ids]==c][:n]],dtype=np.int64)
    fit,test=choose('train',4),choose('valid',2)
    if len(fit)!=4*classes or len(test)!=2*classes or set(fit//2)&set(test//2):raise ValueError('Panel mismatch')
    spatial=np.random.default_rng(2718).permutation(len(test))[:min(64,len(test))]
    return dict(fit=fit,test=test,spatial=spatial)


def positions(tokens):
    side=math.isqrt(tokens)
    if side*side!=tokens:raise ValueError('Non-square grid')
    axis=np.linspace(0,side-1,min(4,side),dtype=int)
    return torch.tensor([int(r*side+c) for r in axis for c in axis],dtype=torch.long)


def noise_for(x,ids,stream=0):
    # Per-image RNG independent of batching, model, condition, and timestep.
    return torch.stack([torch.randn(x.shape[1:],generator=torch.Generator(device=x.device).manual_seed(
        410000+int(i)*17+stream*10000000),device=x.device,dtype=x.dtype) for i in ids])


@torch.no_grad()
def forward_layers(model,x,t,y,layers):
    features={};handles=[]
    try:
        for k in layers:
            def capture(_m,_i,out,k=k):features[k]=out.detach()
            handles.append(model.blocks[k].register_forward_hook(capture))
        pred,_=model(x,t,y)
        if set(features)!=set(layers):raise ValueError('Missing hook')
        return legacy.velocity_channels(pred,x).float(),features
    finally:
        for h in handles:h.remove()


def fit_ridge(x,y,ridge=1.):
    mu=x.mean(0);sd=x.std(0).clamp_min(1e-4)
    a=torch.cat([(x-mu)/sd,torch.ones(len(x),1)],1).double()
    reg=torch.eye(a.shape[1],dtype=torch.float64)*ridge;reg[-1,-1]=0
    w=torch.linalg.solve(a.T@a/len(a)+reg,a.T@y.double()/len(a))
    return mu,sd,w


def predict_ridge(fit,x):
    mu,sd,w=fit
    return (torch.cat([(x-mu)/sd,torch.ones(len(x),1)],1).double()@w).float()


def classification(fit_x,fit_y,test_x,test_y,classes=365):
    perm=torch.randperm(len(fit_y),generator=torch.Generator().manual_seed(1717))
    targets=torch.cat([F.one_hot(fit_y,classes),F.one_hot(fit_y[perm],classes)],1).float()
    pred=predict_ridge(fit_ridge(fit_x,targets),test_x)
    def score(p):
        correct=(p.argmax(1)==test_y).float()
        return dict(top1=float(correct.mean()),top5=float((p.topk(min(5,classes),1).indices==test_y[:,None]).any(1).float().mean()),
                    top1_per_image=correct.tolist())
    return dict(true_labels=score(pred[:,:classes]),shuffled_fit_labels=score(pred[:,classes:]),ridge=1.)


def teacher_readout(fit_x,fit_y,test_x,test_y):
    # Each image contributes the same 16 fixed locations. Fit only training rows.
    shape=test_y.shape
    pred=predict_ridge(fit_ridge(fit_x.flatten(0,1),F.normalize(fit_y,dim=-1).flatten(0,1)),test_x.flatten(0,1)).reshape(shape)
    target=F.normalize(test_y,dim=-1)
    cosine=F.cosine_similarity(pred,target,dim=-1).mean(1)
    mse=(pred-target).square().mean((1,2))
    template=F.normalize(fit_y,dim=-1).mean(0)[None]
    null_cos=F.cosine_similarity(template.expand_as(target),target,dim=-1).mean(1)
    null_mse=(template-target).square().mean((1,2))
    residual_cos=F.cosine_similarity(pred-template,target-template,dim=-1).mean(1)
    return dict(cosine=float(cosine.mean()),mse=float(mse.mean()),cosine_per_image=cosine.tolist(),mse_per_image=mse.tolist(),ridge=1.,
        positional_mean_null=dict(cosine=float(null_cos.mean()),mse=float(null_mse.mean()),mse_per_image=null_mse.tolist()),
        residual_cosine=float(residual_cos.mean()),residual_cosine_per_image=residual_cos.tolist())


def linear_cka(x,y):
    x=x.double()-x.double().mean(0);y=y.double()-y.double().mean(0)
    gx=x@x.T;gy=y@y.T
    den=torch.linalg.vector_norm(gx)*torch.linalg.vector_norm(gy)
    return float((gx*gy).sum()/den) if den>1e-20 else None


def geometry(z,labels,classes=365):
    def erank(x):
        s=torch.linalg.svdvals(x.double()).square();total=s.sum()
        if total<1e-20:return None
        p=s/total;return float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum()))
    def scatter(y):
        counts=torch.bincount(y,minlength=classes).to(z.dtype)
        sums=torch.zeros(classes,z.shape[1],dtype=z.dtype);sums.index_add_(0,y,z)
        means=sums/counts.clamp_min(1)[:,None]
        within=(z-means[y]).square().sum()
        between=((means-z.mean(0)).square().sum(1)*counts).sum()
        return float(between/within) if within>1e-20 else None
    perm=torch.randperm(len(labels),generator=torch.Generator().manual_seed(1919))
    return dict(images=len(z),mean_pooled_norm=float(z.norm(dim=1).mean()),
        centered_pooled_erank=erank(z-z.mean(0)),normalized_uncentered_pooled_erank=erank(F.normalize(z,dim=-1)),
        between_within_ratio=scatter(labels),permuted_between_within_ratio=scatter(labels[perm]))


def unflip_tokens(x):
    side=math.isqrt(x.shape[1]);return x.reshape(len(x),side,side,-1).flip(2).flatten(1,2)


def spatial_scores(original,flipped,template):
    # Subtract training-image position means, then each image mean. Never fit on heldout.
    a=original-template[None];b=flipped-template[None]
    a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
    degenerate=(a.norm(dim=-1)<1e-8).float().mean()
    a=F.normalize(a,dim=-1);b=F.normalize(b,dim=-1)
    pos=positions(a.shape[1]).to(a.device)
    aligned=unflip_tokens(b)
    sim=a[:,pos]@aligned.transpose(1,2)
    correct=(sim.argmax(-1)==pos[None]).float().mean(1)
    content=(a[:,pos]*aligned[:,pos]).sum(-1).mean(1)
    absolute=(a[:,pos]*b[:,pos]).sum(-1).mean(1)
    return dict(match_top1=float(correct.mean()),aligned_cosine=float(content.mean()),same_absolute_position_cosine=float(absolute.mean()),
        match_top1_per_image=correct.tolist(),aligned_cosine_per_image=content.tolist(),chance_if_uniform_no_ties=1/a.shape[1],
        degenerate_query_fraction=float(degenerate))


def completed(target,sig):
    done=target.with_suffix('.DONE.json')
    if not done.exists():return False
    d=json.loads(done.read_text())
    if d['signature']!=sig or sha256(target)!=d['digest']:raise ValueError('Completed observation changed')
    return True


@torch.no_grad()
def collect_teacher(teacher,arrays,panel,device):
    result={}
    for key in ('fit','test'):
        pooled=[];tokens=[];total=None
        for start in range(0,len(panel[key]),8):
            ids=panel[key][start:start+8];_,_,rgb=batch(arrays,ids,device)
            h=teacher(rgb).float().cpu();pos=positions(h.shape[1])
            pooled.append(h.mean(1));tokens.append(h[:,pos]);total=h.sum(0) if total is None else total+h.sum(0)
        result[key]=dict(pooled=torch.cat(pooled),tokens=torch.cat(tokens),template=total/len(panel[key]))
    ids=panel['test'][panel['spatial']];orig=[];flip=[]
    for start in range(0,len(ids),8):
        _,_,rgb=batch(arrays,ids[start:start+8],device)
        _,_,rgbf=batch(arrays,ids[start:start+8]+1,device)
        orig.append(teacher(rgb).cpu());flip.append(teacher(rgbf).cpu())
    result['spatial']=spatial_scores(torch.cat(orig),torch.cat(flip),result['fit']['template'])
    return result


@torch.no_grad()
def observe(model,head,teacher_data,arrays,panel,tau,condition,device,layers=LAYERS,classes=365):
    features={};flow=[];native=[];spatial_features={}
    for key in ('fit','test'):
        pooled={k:[] for k in layers};tokens={k:[] for k in layers};totals={}
        selected={int(j):i for i,j in enumerate(panel['spatial'])}
        held={k:{} for k in layers}
        for start in range(0,len(panel[key]),8):
            ids=panel[key][start:start+8];x,y,_=batch(arrays,ids,device);noise=noise_for(x,ids)
            yy=y if condition=='conditional' else torch.full_like(y,classes)
            pred,hs=forward_layers(model,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy,layers)
            if key=='test':
                flow.extend((pred-(x-noise)).square().mean((1,2,3)).cpu().tolist())
            for k,h in hs.items():
                h=h.float().cpu();pos=positions(h.shape[1]);pooled[k].append(h.mean(1));tokens[k].append(h[:,pos])
                if key=='fit':totals[k]=h.sum(0) if k not in totals else totals[k]+h.sum(0)
                if key=='test':
                    for offset in range(len(ids)):
                        if start+offset in selected:held[k][selected[start+offset]]=h[offset]
        features[key]={k:dict(pooled=torch.cat(pooled[k]),tokens=torch.cat(tokens[k]),
                            template=totals[k]/len(panel[key]) if key=='fit' else None) for k in layers}
        if key=='test':spatial_features={k:torch.stack([held[k][i] for i in range(len(panel['spatial']))]) for k in layers}
    if head is not None:
        h=features['test'][2]['tokens']
        target=F.normalize(teacher_data['test']['tokens'],dim=-1)
        for start in range(0,len(h),8):native.extend(F.cosine_similarity(head(h[start:start+8].to(device)).cpu(),target[start:start+8],dim=-1).mean(1).tolist())
    spatial={}
    ids=panel['test'][panel['spatial']]
    for mode in ('coupled_noise','independent_noise'):
        flips={k:[] for k in layers};latent_error=[]
        for start in range(0,len(ids),8):
            rows=ids[start:start+8];x,y,_=batch(arrays,rows,device);xf,_,_=batch(arrays,rows+1,device)
            n=noise_for(x,rows).flip(-1) if mode=='coupled_noise' else noise_for(x,rows,stream=1)
            yy=y if condition=='conditional' else torch.full_like(y,classes)
            _,hs=forward_layers(model,(1-tau)*n+tau*xf,torch.full((len(x),),tau,device=device),yy,layers)
            for k,h in hs.items():flips[k].append(h.cpu())
            latent_error.extend((xf-x.flip(-1)).square().mean((1,2,3)).cpu().tolist())
        spatial[mode]={k:spatial_scores(spatial_features[k],torch.cat(flips[k]),features['fit'][k]['template']) for k in layers}
    fit_y=torch.as_tensor(np.array(arrays['labels'][panel['fit']])).long()
    test_y=torch.as_tensor(np.array(arrays['labels'][panel['test']])).long()
    metrics={}
    for k in layers:
        tr=features['fit'][k];te=features['test'][k]
        metrics[k]=dict(classification=classification(tr['pooled'],fit_y,te['pooled'],test_y,classes),
            teacher_readout=teacher_readout(tr['tokens'],teacher_data['fit']['tokens'],te['tokens'],teacher_data['test']['tokens']),
            geometry=geometry(te['pooled'],test_y,classes),teacher_pooled_cka=linear_cka(te['pooled'],teacher_data['test']['pooled']))
    return dict(t=tau,condition=condition,layers=metrics,spatial=spatial,
        layer_pair_cka={f'{a}-{b}':linear_cka(features['test'][a]['pooled'],features['test'][b]['pooled']) for a,b in zip(layers[:-1],layers[1:])},
        flow_mse=float(np.mean(flow)),flow_mse_per_image=flow,
        native_head_cosine=float(np.mean(native)) if native else None,native_head_cosine_per_image=native,
        cached_vae_flip_mse=float(np.mean(latent_error)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--precheck',action='store_true');args=p.parse_args()
    core=ROOT/'results/places365_core_weights_v1';run=ROOT/'results'/RUN
    reject_links(core)
    arrays,meta=load_paired(ROOT/'data/places365_geometry_pilot_spc64',verify_hashes=True)
    split=split_rows(arrays,meta['variants']);panel=select_panel(arrays,split)
    weights={};metas={};provenance={}
    for arm in ARMS:
        receipt=json.loads((core/(arm+'_COMPLETE.json')).read_text());folder=core/'train'/arm
        if receipt['status']!='COMPLETE_ALL_WEIGHTS_RETAINED':raise ValueError('Incomplete restored model')
        for name in ('checkpoint_final.pt','projector_final.pt'):
            h=sha256(folder/name)
            if h!=receipt['weights'][name]:raise ValueError('Restored weights changed')
            weights[arm+'/'+name]=h
        metas[arm]=json.loads((folder/'metadata.json').read_text())
        provenance[arm]=dict(metadata=metas[arm],metadata_digest=sha256(folder/'metadata.json'),
            receipt=receipt,receipt_digest=sha256(core/(arm+'_COMPLETE.json')))
        expected=metas[arm]['protocol']
        if signature(meta)!=expected['paired_manifest'] or expected['split']!={k:v.tolist() for k,v in split.items()}:raise ValueError('Changed paired cache/split')
        for n,h in expected['sources'].items():
            if sha256(ROOT/n)!=h:raise ValueError('Training dependency changed: '+n)
    teacher_repo=ROOT/'pretrained/dinov2';teacher_weights=ROOT/'pretrained/dinov2_vitb14_pretrain.pth'
    teacher_hash=sha256(teacher_weights)
    teacher_source=signature({str(x.relative_to(teacher_repo)):sha256(x) for x in sorted(teacher_repo.rglob('*.py'))})
    if any(m['protocol']['teacher_weights']!=teacher_hash or m['protocol']['teacher_source']!=teacher_source for m in metas.values()):raise ValueError('Teacher changed')
    config=dict(schema=1,layers=list(LAYERS),times=list(TIMES),weights=weights,provenance=provenance,teacher=teacher_hash,teacher_source=teacher_source,
        panel={k:v.tolist() for k,v in panel.items()},paired=signature(meta),code=sha256(Path(__file__)),ridge=1.,classes=365,
        environment=dict(torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,platform=platform.platform()),
        dependencies={n:sha256(ROOT/n) for n in ('scripts/places365_official_sit/geometry_pilot.py','scripts/places365_official_sit/mechanism_pilot.py','scripts/places365_official_sit/restore_core_weights.py','models/dit.py')})
    sig=signature(config)
    reject_links(run)
    if run.parent.is_symlink():raise ValueError('Symlink results path')
    run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            if json.loads(path.read_text())['signature']!=sig:raise ValueError('Observation protocol changed')
        elif any(x.name!='LOCK' for x in run.iterdir()):raise ValueError('Unowned output directory')
        atomic_json(path,dict(signature=sig,protocol=config))
        if args.precheck:print('[ready] three weights, teacher, split verified; no analysis');return
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        device=torch.device('cuda');teacher=DinoTeacher(teacher_repo,teacher_weights,device)
        print('[teacher] collecting fixed clean-image panel',flush=True)
        td=collect_teacher(teacher,arrays,panel,device)
        fy=torch.as_tensor(np.array(arrays['labels'][panel['fit']])).long();ty=torch.as_tensor(np.array(arrays['labels'][panel['test']])).long()
        atomic_json(run/'teacher.json',dict(signature=sig,classification=classification(td['fit']['pooled'],fy,td['test']['pooled'],ty),
            geometry=geometry(td['test']['pooled'],ty),spatial=td['spatial']))
        del teacher;torch.cuda.empty_cache()
        for arm in ARMS:
            folder=core/'train'/arm
            model=legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
            ck=torch.load(folder/'checkpoint_final.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True);del ck
            model.eval().requires_grad_(False)
            objective=Objective(arm).to(device)
            ck=torch.load(folder/'projector_final.pt',map_location='cpu',weights_only=False)
            if ck['signature']!=metas[arm]['signature']:raise ValueError('Head provenance mismatch')
            objective.load_state_dict(ck['objective'],strict=True);del ck
            head=None if arm=='baseline' else objective.head.eval().requires_grad_(False)
            for tau in TIMES:
                for condition in ('conditional','unconditional'):
                    target=run/f'{arm}_t{tau:.1f}_{condition}.json';done=target.with_suffix('.DONE.json')
                    if completed(target,sig):
                        print('[skip]',target.name,flush=True);continue
                    started=time.monotonic();print('[observe]',arm,tau,condition,flush=True)
                    result=observe(model,head,td,arrays,panel,tau,condition,device)
                    json.dumps(result,allow_nan=False)  # Fail rather than report silent NaN/Inf metrics.
                    atomic_json(target,dict(signature=sig,arm=arm,elapsed_seconds=time.monotonic()-started,**result))
                    atomic_json(done,dict(signature=sig,digest=sha256(target)))
                    print('[done]',target.name,round(time.monotonic()-started,1),'seconds',flush=True)
            del model,objective,head;torch.cuda.empty_cache()
        files={x.name:x for x in run.glob('*.json')};files['source/observe_core_models.py']=Path(__file__)
        target=ROOT/'results'/f'{RUN}_RESULTS.tar.gz';make_archive(target,files)
        print('[download]',target,flush=True)
        print('[done] weights untouched; no sampling or feature-cache files',flush=True)


if __name__=='__main__':main()
