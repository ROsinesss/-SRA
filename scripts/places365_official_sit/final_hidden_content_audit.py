"""Track teacher components to final hidden states and actual velocity-head computation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import teacher_mechanism_serial as serial
from scripts.places365_official_sit import late_function_audit as audit
from scripts.places365_official_sit.geometry_pilot import load_paired,atomic_json,signature,sha256,DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive

obs=serial.obs; content=serial.content; fn=audit.fn
RUN='places365_final_hidden_content_v1'
COMPONENTS=('image_mean','patch_residual')
ARMS=serial.ARMS
DOSES=(.1,.25)
RANDOM_SEEDS=(8100,8101,8102)


def components(tokens):
    """Exact additive split of normalized teacher patch tokens BEFORE spatial subsampling."""
    normalized=F.normalize(tokens.float(),dim=-1)
    mean=normalized.mean(1,keepdim=True)
    return dict(image_mean=mean.expand_as(normalized),patch_residual=normalized-mean)


@torch.no_grad()
def collect_teacher(teacher,arrays,panel,device):
    result={}
    for split,rows in panel.items():
        buffers={k:[] for k in COMPONENTS}
        for start in range(0,len(rows),8):
            _,_,rgb=serial.base.batch(arrays,rows[start:start+8],device)
            targets=components(teacher(rgb))
            for name,target in targets.items():
                buffers[name].append(target[:,obs.positions(target.shape[1]).to(device)].cpu())
        result[split]={name:torch.cat(values) for name,values in buffers.items()}
    return result


def fit_probe(h,target,labels,classes,rank):
    xm=content.class_means(h,labels,classes); ym=content.class_means(target,labels,classes)
    hr=h-xm[labels]; yr=target-ym[labels]
    shuffled=content.within_class_rotate(labels)
    fit=obs.fit_ridge(hr.flatten(0,1),yr.flatten(0,1))
    nullfit=obs.fit_ridge(hr.flatten(0,1),yr[shuffled].flatten(0,1))
    raw=fit[2][:-1]/fit[1].double()[:,None]
    q,s,_=torch.linalg.svd(raw,full_matrices=False)
    if rank>=len(s) or s[rank-1]<1e-12: raise ValueError('Degenerate teacher readout directions')
    return dict(fit=fit,nullfit=nullfit,xm=xm,ym=ym,q=q[:,:rank].float(),spectrum=s.tolist())


def probe_errors(h,probe,labels,target):
    h=h.float().cpu(); pos=obs.positions(h.shape[1]); h=h[:,pos]-probe['xm'][labels]
    expected=target-probe['ym'][labels]
    result={}
    for key in ('fit','nullfit'):
        pred=obs.predict_ridge(probe[key],h.flatten(0,1)).reshape_as(target)
        result[key]=(pred-expected).square().mean((1,2))
    result['class_mean']=expected.square().mean((1,2))
    return result


@torch.no_grad()
def head_forward(model,h,c,x):
    captured={}
    handle=model.final_layer.linear.register_forward_pre_hook(lambda _m,args: captured.update(z=args[0].detach()))
    try:
        raw=model.unpatchify(model.final_layer(h,c))
        return serial.base.legacy.velocity_channels(raw,x).float(),captured['z']
    finally: handle.remove()


@torch.no_grad()
def capture(model,x,t,y):
    captured={}
    def hook(_m,args):
        captured['h']=args[0].detach(); captured['c']=args[1].detach()
    handle=model.final_layer.register_forward_pre_hook(hook)
    try: pred,hs=obs.forward_layers(model,x,t,y,(8,11))
    finally: handle.remove()
    if not torch.equal(captured['h'],hs[11]): raise ValueError('Final head is not directly after block11')
    reproduced,z=head_forward(model,captured['h'],captured['c'],x)
    if not torch.allclose(pred,reproduced,rtol=1e-5,atol=1e-6): raise ValueError('Head replay mismatch')
    return pred,hs,captured['c'],z


def error_decomposition(pred,changed,truth):
    error=pred.double()-truth.double(); delta=changed.double()-pred.double()
    dims=tuple(range(1,pred.ndim))
    signed=2*(error*delta).mean(dims); squared=delta.square().mean(dims)
    difference=((changed.double()-truth.double()).square()-(pred.double()-truth.double()).square()).mean(dims)
    if not torch.allclose(difference,signed+squared,rtol=1e-5,atol=1e-9): raise ValueError('MSE decomposition failed')
    return dict(flow_delta=difference,velocity_change_mse=squared,error_cross_term=signed)


@torch.no_grad()
def fit_panel(model,arrays,rows,targets,tau,condition,device,classes=365,rank=16):
    hidden={8:[],11:[]}; total=None; counts=torch.zeros(classes)
    for start in range(0,len(rows),8):
        ids=rows[start:start+8]; x,y,_=serial.base.batch(arrays,ids,device)
        noise=obs.noise_for(x,ids); yy=y if condition=='conditional' else torch.full_like(y,365)
        _,hs=obs.forward_layers(model,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy,(8,11))
        for layer,h in hs.items(): hidden[layer].append(h[:,obs.positions(h.shape[1]).to(device)].float().cpu())
        h=hs[11].float().cpu()
        if total is None: total=torch.zeros(classes,*h.shape[1:])
        total.index_add_(0,y.cpu(),h); counts.index_add_(0,y.cpu(),torch.ones(len(y)))
    if (counts==0).any(): raise ValueError('Missing fitting class')
    labels=torch.as_tensor(np.array(arrays['labels'][rows])).long()
    probes={}
    for layer,chunks in hidden.items():
        h=torch.cat(chunks)
        probes[layer]={name:fit_probe(h,targets[name],labels,classes,rank) for name in COMPONENTS}
    return probes,total/counts[:,None,None]


@torch.no_grad()
def evaluate(model,arrays,rows,targets,probes,templates,tau,condition,device,
             doses=DOSES,seeds=RANDOM_SEEDS):
    result=dict(rows=rows.tolist(),baseline_flow_mse=[],readout={},interventions={},sham_max_abs=0.)
    for layer in (8,11):
        result['readout'][str(layer)]={name:{key:[] for key in ('fit','nullfit','class_mean')} for name in COMPONENTS}
    for start in range(0,len(rows),8):
        ids=rows[start:start+8]; x,y,_=serial.base.batch(arrays,ids,device); yc=y.cpu()
        noise=obs.noise_for(x,ids); yy=y if condition=='conditional' else torch.full_like(y,365)
        pred,hs,c,z=capture(model,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy)
        truth=x-noise; h=hs[11]; template=templates[yc].to(device)
        result['baseline_flow_mse'].extend((pred-truth).square().mean((1,2,3)).cpu().tolist())
        batch_targets={name:value[start:start+len(x)] for name,value in targets.items()}
        for layer in (8,11):
            for name in COMPONENTS:
                scores=probe_errors(hs[layer],probes[layer][name],yc,batch_targets[name])
                for key,values in scores.items(): result['readout'][str(layer)][name][key].extend(values.tolist())
        for name in COMPONENTS:
            q=probes[11][name]['q'].to(device)
            sham,_=fn.perturb(h,template,q,q,0.,False)
            sham_pred,_=head_forward(model,sham,c,x)
            result['sham_max_abs']=max(result['sham_max_abs'],float((sham_pred-pred).abs().max()))
            if result['sham_max_abs']>1e-6: raise ValueError('Nonzero sham effect')
            bases={'target':q,**{str(seed):fn.random_basis(q.shape[0],q.shape[1],seed).to(device) for seed in seeds}}
            for dose in doses:
                norm=None
                for basis_name,basis in bases.items():
                    modified,stats=fn.perturb(h,template,q,basis,dose,basis_name!='target')
                    if norm is None: norm=stats['delta_norm']
                    elif not torch.allclose(norm,stats['delta_norm'],rtol=1e-5,atol=1e-6): raise ValueError('Norm control mismatch')
                    changed,changed_z=head_forward(model,modified,c,x)
                    values=error_decomposition(pred,changed,truth)
                    # Exact affine-head transfer check after normalization/modulation, no bias in delta.
                    linear_delta=F.linear(changed_z-z,model.final_layer.linear.weight,None)
                    recovered=serial.base.legacy.velocity_channels(model.unpatchify(linear_delta),x).float()
                    if not torch.allclose(recovered,changed-pred,rtol=2e-3,atol=2e-5): raise ValueError('Linear head transfer mismatch')
                    values.update(stats)
                    values['post_modulation_relative_norm']=(changed_z-z).flatten(1).norm(dim=1)/z.flatten(1).norm(dim=1).clamp_min(1e-12)
                    for other in COMPONENTS:
                        values['readout_'+other]=probe_errors(modified,probes[11][other],yc,batch_targets[other])['fit']
                    key=f'{name}_a{dose}_{basis_name}'
                    item=result['interventions'].setdefault(key,{k:[] for k in values})
                    for k,v in values.items(): item[k].extend(v.cpu().tolist())
    result['component_direction_overlap']=serial.tv.overlap(probes[11]['image_mean']['q'],probes[11]['patch_residual']['q'])
    result['basis']={name:probes[11][name]['q'].tolist() for name in COMPONENTS}
    result['summary']={}
    for name in COMPONENTS:
        for dose in doses:
            target=result['interventions'][f'{name}_a{dose}_target']
            randoms=[result['interventions'][f'{name}_a{dose}_{seed}'] for seed in seeds]
            row={k:audit.mean_ci(target[k]) for k in ('flow_delta','velocity_change_mse','error_cross_term','relative_hidden_norm','post_modulation_relative_norm')}
            row['target_minus_random_flow']=audit.mean_ci(np.asarray(target['flow_delta'])-np.mean([r['flow_delta'] for r in randoms],axis=0))
            for other in COMPONENTS:
                baseline=result['readout']['11'][other]['fit']
                row['readout_delta_'+other]=audit.mean_ci(np.asarray(target['readout_'+other])-baseline)
                row['readout_target_minus_random_'+other]=audit.mean_ci(np.asarray(target['readout_'+other])-np.mean([r['readout_'+other] for r in randoms],axis=0))
            base_mse=float(np.mean(result['readout']['11'][name]['fit']))
            gain=float(np.mean(result['readout']['11'][name]['class_mean']))-base_mse
            row['fraction_readout_gain_lost']=row['readout_delta_'+name]['mean']/gain if gain>1e-12 else None
            row['note']='readout gain loss is not information fraction; two readout subspaces may overlap'
            result['summary'][f'{name}_a{dose}']=row
    json.dumps(result,allow_nan=False)
    return result


def prepare(smoke=False):
    previous=ROOT/'results'/serial.RUN
    receipt=json.loads((previous/'PROTOCOL.json').read_text()); old=receipt['protocol']
    if signature(old)!=receipt['signature'] or old['smoke']: raise ValueError('Need completed formal serial pilot')
    for name,h in old['sources'].items():
        if sha256(ROOT/name)!=h: raise ValueError('Prior source changed: '+name)
    core=old['previous']['previous_protocol']['protocol']
    arrays,meta=load_paired(ROOT/'data/places365_geometry_pilot_spc64',verify_hashes=True)
    if signature(meta)!=core['paired']: raise ValueError('Data identity changed')
    repo=ROOT/'pretrained/dinov2'; weights=ROOT/'pretrained/dinov2_vitb14_pretrain.pth'
    if sha256(weights)!=core['teacher'] or signature({str(p.relative_to(repo)):sha256(p) for p in sorted(repo.rglob('*.py'))})!=core['teacher_source']:
        raise ValueError('Teacher identity changed')
    checkpoints={}; provenance={}
    for arm in ARMS:
        folder=previous/'train'/arm; reject_links(folder)
        metadata=json.loads((folder/'metadata.json').read_text()); done=json.loads((folder/'TRAIN_DONE.json').read_text())
        if signature(metadata['protocol'])!=metadata['signature'] or metadata['signature']!=done['signature']: raise ValueError('Training signature changed')
        for name in ('metadata.json','checkpoint_final.pt'):
            if sha256(folder/name)!=done['files'][name]: raise ValueError('Final artifact changed: '+arm)
        if metadata['protocol']['workflow']!=receipt['signature'] or metadata['protocol']['arm']!=arm: raise ValueError('Wrong training run')
        checkpoints[arm]=folder/'checkpoint_final.pt'; provenance[arm]=dict(metadata=metadata,digest=done['files']['checkpoint_final.pt'])
    panel={k:np.asarray(v,dtype=np.int64) for k,v in old['panel'].items()}
    panel['test']=panel['test'].reshape(365,4)[:,0]
    if smoke:
        panel['fit']=panel['fit'].reshape(365,16)[:4,:4].flatten(); panel['test']=panel['test'][:4]
    if set(panel['fit']//2)&set(panel['test']//2): raise ValueError('Original split leakage')
    names=set(old['sources'])|{str(Path(__file__).relative_to(ROOT)),str(Path(audit.__file__).relative_to(ROOT)),str(Path(fn.__file__).relative_to(ROOT))}
    cfg=dict(schema=1,smoke=smoke,prior_signature=receipt['signature'],provenance=provenance,
        paired=core['paired'],teacher=core['teacher'],teacher_source=core['teacher_source'],
        panel={k:v.tolist() for k,v in panel.items()},rank=8 if smoke else 16,doses=DOSES,random_seeds=RANDOM_SEEDS,
        arms=ARMS,times=(.5,) if smoke else (.1,.5,.9),conditions=serial.CONDITIONS,
        layers=(8,11),intervene=11,classes=4 if smoke else 365,tf32=False,cleanup=False,
        sources={n:sha256(ROOT/n) for n in sorted(names)},
        target='normalized patch mean plus normalized patch residual; exact additive split; fit-only class-position centering',
        scope='frozen-model interpolant analysis; no training or sampling; not a causal explanation of FID')
    return arrays,panel,repo,weights,checkpoints,cfg


def collect(run,cfg,sig):
    summaries={}
    for arm in ARMS:
        for tau in cfg['times']:
            for condition in cfg['conditions']:
                key=f'{arm}_t{tau:.1f}_{condition}'; path=run/'cells'/(key+'.json')
                if not obs.completed(path,sig): raise ValueError('Missing/changed cell: '+key)
                summaries[key]=json.loads(path.read_text())['summary']
    atomic_json(run/'SUMMARY.json',dict(signature=sig,cells=summaries,
        warning='image intervals conditional on checkpoint/noise, not training uncertainty; positive flow delta means damage, not mere sensitivity'))
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    for name in cfg['sources']: files['source/'+name]=ROOT/name
    target=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(target,files); print('[download]',target,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','collect'),default='all'); args=parser.parse_args()
    arrays,panel,repo,weights,checkpoints,cfg=prepare(args.stage=='smoke'); sig=signature(cfg)
    if args.stage=='precheck': print('[ready] five retained final checkpoints; no optimizer/midpoint needed'); return
    run=ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else '')); reject_links(run); run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=run/'PROTOCOL.json'
        if p.exists():
            saved=json.loads(p.read_text())
            if saved['signature']!=sig or signature(saved['protocol'])!=sig: raise ValueError('Changed inputs/code')
        elif any(x.name!='LOCK' for x in run.iterdir()): raise ValueError('Unowned run')
        atomic_json(p,dict(signature=sig,protocol=cfg))
        if args.stage=='collect': collect(run,cfg,sig); return
        if not torch.cuda.is_available(): raise RuntimeError('Submit to GPU node')
        device=torch.device('cuda'); torch.manual_seed(0); np.random.seed(0)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),numpy=np.__version__,tf32=False))
        teacher=DinoTeacher(repo,weights,device); targets=collect_teacher(teacher,arrays,panel,device)
        del teacher; torch.cuda.empty_cache(); (run/'cells').mkdir(exist_ok=True)
        for arm in ARMS:
            model=serial.build_model(device); ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model'],strict=True); del ck; model.eval().requires_grad_(False)
            for tau in cfg['times']:
                for condition in cfg['conditions']:
                    path=run/'cells'/f'{arm}_t{tau:.1f}_{condition}.json'
                    if obs.completed(path,sig): continue
                    print('[cell]',arm,tau,condition,flush=True)
                    probes,template=fit_panel(model,arrays,panel['fit'],targets['fit'],tau,condition,device,cfg['classes'],cfg['rank'])
                    result=evaluate(model,arrays,panel['test'],targets['test'],probes,template,tau,condition,device)
                    atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,**result))
                    atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))
                    del probes,template,result
            del model; torch.cuda.empty_cache()
        collect(run,cfg,sig)


if __name__=='__main__': main()
