"""Frozen baseline/full content probes. No generator training or sampling."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import random
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import noise_content_readout as prior
from scripts.places365_official_sit.geometry_pilot import atomic_json, signature, sha256, DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links, make_archive

RUN = 'places365_content_readability_v1'
obs, content, serial = prior.obs, prior.content, prior.serial


def project(x, width=32, seed=9021):
    """Fixed data-independent channel projection, shared across models and targets."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(x.shape[-1], width, generator=g) / width ** .5
    return x.float() @ w.to(x.device)


def blur_rgb(rgb, sigma):
    """Gaussian in original RGB pixel units; no re-quantization or new crop."""
    if sigma == 0:
        return rgb.float()
    radius = int(3*sigma)
    axis = torch.arange(-radius, radius+1, device=rgb.device).float()
    k = torch.exp(-axis.square()/(2*sigma*sigma)); k = k/k.sum()
    x = rgb.permute(0,3,1,2).float()
    x = F.conv2d(F.pad(x,(radius,radius,0,0),mode='reflect'), k[None,None,None,:].expand(3,1,1,-1),groups=3)
    x = F.conv2d(F.pad(x,(0,0,radius,radius),mode='reflect'), k[None,None,:,None].expand(3,1,-1,1),groups=3)
    return x.permute(0,2,3,1)


@torch.no_grad()
def teacher_targets(teacher, arrays, panel, device):
    result = {}
    for split, rows in panel.items():
        buffers = {}
        for start in range(0,len(rows),8):
            _,_,rgb = serial.base.batch(arrays,rows[start:start+8],device)
            tokens = {}
            for sigma in (0,2,4):
                z = F.normalize(teacher(blur_rgb(rgb,sigma)).float(),dim=-1)
                tokens[sigma] = z[:,obs.positions(z.shape[1]).to(device)]
                buffers.setdefault(f'mean_s{sigma}',[]).append(z.mean(1).cpu())
                buffers.setdefault(f'relation_s{sigma}',[]).append(prior.relation(tokens[sigma]).cpu())
                buffers.setdefault(f'patch_s{sigma}',[]).append(project(tokens[sigma]).flatten(1).cpu())
            for sigma in (2,4):
                value = project(tokens[0]-tokens[sigma]).flatten(1)
                buffers.setdefault(f'blur_change_s{sigma}',[]).append(value.cpu())
        result[split] = {k:torch.cat(v) for k,v in buffers.items()}
    return result


def regress(fx,tx,fy,ty,fl,tl,classes,spatial=False):
    """Direct image-level ridge; labels only supply fit-derived nuisance templates."""
    xm = content.class_means(fx,fl,classes); ym = content.class_means(fy,fl,classes)
    xr, yr = fx-xm[fl],fy-ym[fl]
    order = content.within_class_rotate(fl)
    fit = obs.fit_ridge(xr,torch.cat((yr,yr[order]),-1),ridge=1.)
    out = obs.predict_ridge(fit,tx-xm[tl]); d=fy.shape[-1]
    pred = out[:,:d]+ym[tl]
    values = dict(matched=pred,mismatched_fit=out[:,d:]+ym[tl],class_position=ym[tl],
                  positional_mean=fy.mean(0)[None].expand_as(ty))
    if spatial:
        ij=torch.triu_indices(16,16,1)
        distance=(ij[0]//4-ij[1]//4).abs()+(ij[0]%4-ij[1]%4).abs()
        template=fy.mean(0).clone()
        for dist in distance.unique(): template[distance==dist]=fy.mean(0)[distance==dist].mean()
        values['distance_only']=template[None].expand_as(ty)
    errors={k:(v-ty).square().mean(1).tolist() for k,v in values.items()}
    errors['wrong_image_target']=(pred-ty[content.within_class_rotate(tl)]).square().mean(1).tolist()
    denom=float((ty-ym[tl]).square().mean())
    return dict(errors=errors,summary={k:prior.ci(v) for k,v in errors.items()},
                excess_over_class_template=prior.ci(np.array(errors['class_position'])-errors['matched']),
                class_template_relative_mse=(float(np.mean(errors['matched']))/denom if denom>1e-15 else None))


def score(fit_features,test_features,targets,labels,classes):
    fx=project(fit_features['patch']).flatten(1); tx=project(test_features['patch']).flatten(1)
    result = {k:regress(fx,tx,targets['fit'][k],targets['test'][k],labels['fit'],labels['test'],classes,
                       spatial=k.startswith('relation'))
              for k in targets['fit'] if not k.startswith('mean')}
    result['classification']=obs.classification(fit_features['mean'],labels['fit'],test_features['mean'],labels['test'],classes)
    return result


def collect(run,cfg,sig):
    cells={}
    for arm in prior.ARMS:
        for tau in cfg['times']:
            for condition in serial.CONDITIONS:
                name=f'{arm}_t{tau:.1f}_{condition}'
                path=run/'cells'/(name+'.json')
                if not obs.completed(path,sig): raise ValueError('Incomplete '+name)
                cells[name]=json.loads(path.read_text())
    if not obs.completed(run/'teacher.json',sig): raise ValueError('Missing teacher diagnostics')
    comparisons={}
    for tau in cfg['times']:
        for condition in serial.CONDITIONS:
            a,b=(cells[f'{arm}_t{tau:.1f}_{condition}'] for arm in prior.ARMS)
            if a['rows']!=b['rows']: raise ValueError('Unpaired images')
            group={}
            for layer in ('8','11'):
                group[layer]={k:prior.ci(np.array(v['errors']['matched'])-b['scores'][layer][k]['errors']['matched'])
                              for k,v in a['scores'][layer].items() if k!='classification'}
            comparisons[f't{tau:.1f}_{condition}']=group
    atomic_json(run/'SUMMARY.json',dict(signature=sig,paired_baseline_minus_full_mse=comparisons,
                warning='Readability only; single training seed and noise stream; bootstrap over images, not training runs. No causal or FID conclusion.'))
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    for name in cfg['sources']: files['source/'+name.replace('\\','/')]=ROOT/name
    output=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(output,files)
    print('[download]',output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','smoke','precheck','collect'),default='all')
    args=p.parse_args()
    arrays,panel,repo,weights,checkpoints,old=prior.prepare(args.stage=='smoke')
    cfg=dict(old,workflow=RUN,scope='frozen content readability only',noise_streams=[0],
             blur_sigma_original_pixels=[0,2,4],channel_projection=32,projection_seed=9021,
             target='normalized DINO patch vectors; blur difference is not pure detail',
             probe='direct image-level ridge, fit-only class centering; labels used even for unconditional')
    cfg['sources']=dict(old['sources'])
    for name in ('content_readability.py','noise_content_readout.py','slurm_content_readability.sh','README_content_readability_zh.md'):
        rel='scripts/places365_official_sit/'+name; cfg['sources'][rel]=sha256(ROOT/rel)
    sig=signature(cfg)
    if args.stage=='precheck': print('[ready] inputs verified; no model modified'); return
    run=ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else '')); reject_links(run); run.mkdir(exist_ok=True,parents=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=run/'PROTOCOL.json'
        if protocol.exists():
            saved=json.loads(protocol.read_text())
            if saved['signature']!=sig or signature(saved['protocol'])!=sig: raise ValueError('Protocol changed; use a new output folder')
        elif any(x.name!='LOCK' for x in run.iterdir()): raise ValueError('Unowned output folder')
        atomic_json(protocol,dict(signature=sig,protocol=cfg))
        if args.stage=='collect': collect(run,cfg,sig); return
        if not torch.cuda.is_available(): raise RuntimeError('GPU required; submit Slurm wrapper')
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        device=torch.device('cuda')
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),tf32=False,
                    deterministic_algorithms=False,note='No bitwise reproducibility guarantee across hardware'))
        (run/'cells').mkdir(exist_ok=True)
        teacher=DinoTeacher(repo,weights,device)
        targets=teacher_targets(teacher,arrays,panel,device)
        del teacher; torch.cuda.empty_cache()
        labels={k:torch.as_tensor(np.array(arrays['labels'][v])).long() for k,v in panel.items()}
        teacher_scores={f'class_s{s}':obs.classification(targets['fit'][f'mean_s{s}'],labels['fit'],
                         targets['test'][f'mean_s{s}'],labels['test'],cfg['classes']) for s in (0,2,4)}
        teacher_scores['blur_relation_change']={str(s):prior.ci((targets['test']['relation_s0']-targets['test'][f'relation_s{s}']).square().mean(1).tolist()) for s in (2,4)}
        prior.write_cell(run/'teacher.json',sig,dict(rows=panel['test'].tolist(),scores=teacher_scores))
        for arm in prior.ARMS:
            model=serial.build_model(device)
            ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model'],strict=True); del ck
            model.eval().requires_grad_(False)
            for tau in cfg['times']:
                for condition in serial.CONDITIONS:
                    path=run/'cells'/f'{arm}_t{tau:.1f}_{condition}.json'
                    if obs.completed(path,sig): continue
                    print('[readout]',arm,tau,condition,flush=True)
                    hs={s:prior.features(model,arrays,r,tau,condition,device) for s,r in panel.items()}
                    scores={layer:score(hs['fit'][layer],hs['test'][layer],targets,labels,cfg['classes']) for layer in ('8','11','latent')}
                    prior.write_cell(path,sig,dict(rows=panel['test'].tolist(),scores=scores))
                    del hs,scores
            del model; torch.cuda.empty_cache()
        collect(run,cfg,sig)


if __name__=='__main__': main()
