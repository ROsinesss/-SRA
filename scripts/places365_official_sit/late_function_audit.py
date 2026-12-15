"""Offline, frozen-checkpoint layer-2/8 interventions and downstream readouts."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import core_function_test as fn
from scripts.places365_official_sit import core_content_followup as content
from scripts.places365_official_sit import observe_core_models as obs
from scripts.places365_official_sit.geometry_pilot import atomic_json, sha256, signature, load_paired, DinoTeacher
from scripts.places365_official_sit.mechanism_pilot import batch, split_rows
from scripts.places365_official_sit.restore_core_weights import reject_links, make_archive

RUN = 'places365_late_function_v1'
ARMS = ('baseline', 'early', 'late', 'dual')
LAYERS = (2, 5, 8, 11)  # Zero-based block outputs, consistent with previous experiments.
INTERVENE = (2, 8)
TIMES = (.1, .5, .9)
CONDITIONS = ('conditional', 'unconditional')
DOSES = (.05, .10)
RANDOM_SEEDS = (7001, 7002, 7003)


def prepare(smoke=False):
    """Check only required weights; never require an optimizer or unused model."""
    old = json.loads((ROOT/'results/places365_core_observation_v1/PROTOCOL.json').read_text())
    cfg = old['protocol']
    if signature(cfg) != old['signature']:
        raise ValueError('Old observation protocol changed')
    for name, digest in cfg['dependencies'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError('Prior dependency changed: '+name)
    if sha256(Path(obs.__file__)) != cfg['code']:
        raise ValueError('Prior observation implementation changed')
    arrays, meta = load_paired(ROOT/'data/places365_geometry_pilot_spc64', verify_hashes=True)
    if signature(meta) != cfg['paired']:
        raise ValueError('Paired data changed')
    repo = ROOT/'pretrained/dinov2'
    weights = ROOT/'pretrained/dinov2_vitb14_pretrain.pth'
    if sha256(weights) != cfg['teacher'] or signature({str(p.relative_to(repo)): sha256(p) for p in sorted(repo.rglob('*.py'))}) != cfg['teacher_source']:
        raise ValueError('Offline teacher changed')
    checkpoints = {}
    provenance = {}
    for arm in ARMS:
        folder = ROOT/'results'/('places365_core_weights_v1' if arm == 'baseline' else 'places365_layer_function_v1')/'train'/arm
        reject_links(folder)
        ckpt = folder/'checkpoint_final.pt'
        digest = sha256(ckpt)
        metadata = json.loads((folder/'metadata.json').read_text())
        if arm == 'baseline':
            if digest != cfg['weights']['baseline/checkpoint_final.pt'] or metadata != cfg['provenance']['baseline']['metadata']:
                raise ValueError('Baseline changed')
        else:
            done = json.loads((folder/'TRAIN_DONE.json').read_text())
            if signature(metadata['protocol']) != metadata['signature'] or done['signature'] != metadata['signature']:
                raise ValueError('Training protocol mismatch: '+arm)
            for name in ('checkpoint_final.pt', 'metadata.json'):
                if sha256(folder/name) != done['files'][name]:
                    raise ValueError('Completed training artifact changed: '+arm+'/'+name)
            if metadata['protocol']['arm'] != arm or metadata['protocol']['smoke']:
                raise ValueError('Wrong training arm or smoke checkpoint')
        checkpoints[arm] = ckpt
        provenance[arm] = dict(path=str(ckpt.relative_to(ROOT)), digest=digest, metadata=metadata)
        print('[weight]', arm, ckpt, flush=True)
    panel = content.panel_rows(arrays, split_rows(arrays, meta['variants']))
    panel['test'] = panel['test'][::4]  # Same one heldout original per class as v1.
    if smoke:
        # Fit and test still disjoint. All 365 classes present; smaller fitting panel.
        panel['fit'] = panel['fit'].reshape(365, 16)[:, :2].reshape(-1)
        panel['test'] = panel['test'][:8]
    sources = {str(p.relative_to(ROOT)): sha256(p) for p in
               [Path(__file__), Path(fn.__file__), Path(content.__file__), Path(obs.__file__)]}
    protocol = dict(schema=1, smoke=smoke, sources=sources, prior_signature=old['signature'],
                    provenance=provenance, paired=cfg['paired'], teacher=cfg['teacher'],
                    teacher_source=cfg['teacher_source'], panel={k:v.tolist() for k,v in panel.items()},
                    layers=LAYERS, intervene=INTERVENE, times=(.5,) if smoke else TIMES,
                    conditions=CONDITIONS, rank=16, doses=DOSES, random_seeds=RANDOM_SEEDS,
                    timestep='x_t=(1-t)*noise+t*clean; t=.1 high noise, t=.9 low noise',
                    centering='fit-only class-and-position means, also for null-conditioned tests',
                    estimand='class-centered ridge sensitivity subspace, not all semantic information',
                    weights='raw model, no EMA', cleanup=False)
    return arrays, panel, repo, weights, checkpoints, protocol


@torch.no_grad()
def fit_panel(model, arrays, rows, teacher, tau, condition, device, classes=365, rank=16, layers=LAYERS, intervene=INTERVENE):
    chunks = {k:[] for k in layers}
    sums = {}
    counts = torch.zeros(classes)
    for start in range(0, len(rows), 8):
        ids = rows[start:start+8]
        x,y,_ = batch(arrays, ids, device)
        noise = obs.noise_for(x, ids)
        yy = y if condition == 'conditional' else torch.full_like(y, classes)
        _,hs = obs.forward_layers(model, (1-tau)*noise+tau*x, torch.full((len(x),),tau,device=device), yy, layers)
        yc = y.cpu()
        counts.index_add_(0, yc, torch.ones(len(yc)))
        for k,h in hs.items():
            pos = obs.positions(h.shape[1]).to(device)
            chunks[k].append(h[:,pos].float().cpu())
            if k in intervene:
                h = h.float().cpu()
                if k not in sums:
                    sums[k] = torch.zeros(classes, h.shape[1], h.shape[2])
                sums[k].index_add_(0, yc, h)
    if (counts == 0).any():
        raise ValueError('Missing fitting class')
    labels = torch.as_tensor(np.array(arrays['labels'][rows])).long()
    probes = {}
    for k in layers:
        h = torch.cat(chunks.pop(k))
        fit,xm,ym,q,s = fn.fit_directions(h,teacher,labels,classes,rank)
        probes[k] = dict(fit=fit,xm=xm,ym=ym,q=q,spectrum=s)
    templates = {k:v/counts[:,None,None] for k,v in sums.items()}
    return probes, templates


@torch.no_grad()
def forward(model, x, t, y, layers, intervention=None):
    handles = []
    stats = {}
    try:
        if intervention is not None:
            layer,template,target_q,q,alpha,match = intervention
            def hook(_module, _inputs, h):
                changed, values = fn.perturb(h,template,target_q,q,alpha,match)
                stats.update({k:v.cpu().tolist() for k,v in values.items()})
                return changed
            # Register modification BEFORE observation so local probe sees altered h.
            handles.append(model.blocks[layer].register_forward_hook(hook))
        pred,hs = obs.forward_layers(model,x,t,y,layers)
        # Full hidden norm change, not only the 16 sampled positions, is observed.
        return pred,hs,stats
    finally:
        for handle in handles:
            handle.remove()


def probe_mse(h, probe, labels, target):
    z = h[:,obs.positions(h.shape[1]).to(h.device)].float().cpu()-probe['xm'][labels]
    predicted = obs.predict_ridge(probe['fit'],z.flatten(0,1)).reshape_as(target)
    return (predicted-(F.normalize(target,dim=-1)-probe['ym'][labels])).square().mean((1,2)).tolist()


@torch.no_grad()
def evaluate(model, arrays, rows, teacher, probes, templates, tau, condition, layer, device,
             classes=365, doses=DOSES, random_seeds=RANDOM_SEEDS, layers=LAYERS):
    watch = tuple(k for k in layers if k >= layer)
    q = probes[layer]['q'].to(device)
    bases = {'target':q, **{f'random_{s}':fn.random_basis(q.shape[0],q.shape[1],s).to(device) for s in random_seeds}}
    result = dict(rows=rows.tolist(), baseline_flow_mse=[], baseline_teacher_mse={str(k):[] for k in watch}, interventions={}, sham_max_abs=0.)
    for dose in doses:
        for name in bases:
            result['interventions'][f'{name}_a{dose}'] = dict(flow_mse=[],velocity_change_mse=[],
                delta_norm=[],relative_hidden_norm=[],relative_residual_norm=[],random_scale=[],
                teacher_mse={str(k):[] for k in watch}, hidden_relative_change={str(k):[] for k in watch})
    for start in range(0,len(rows),8):
        ids = rows[start:start+8]
        x,y,_ = batch(arrays,ids,device)
        noise = obs.noise_for(x,ids)
        xt = (1-tau)*noise+tau*x
        t = torch.full((len(x),),tau,device=device)
        yy = y if condition == 'conditional' else torch.full_like(y,classes)
        yc = y.cpu()
        truth = x-noise
        target = teacher[start:start+len(x)]
        pred,hs,_ = forward(model,xt,t,yy,watch)
        template = templates[layer][yc].to(device)
        sham,_,_ = forward(model,xt,t,yy,watch,(layer,template,q,q,0.,False))
        error = float((sham-pred).abs().max())
        result['sham_max_abs'] = max(result['sham_max_abs'],error)
        if error > 1e-6:
            raise ValueError('Zero-dose intervention changed output')
        result['baseline_flow_mse'].extend((pred-truth).square().mean((1,2,3)).cpu().tolist())
        for k in watch:
            result['baseline_teacher_mse'][str(k)].extend(probe_mse(hs[k],probes[k],yc,target))
        for dose in doses:
            for name,basis in bases.items():
                changed,after,stats = forward(model,xt,t,yy,watch,(layer,template,q,basis,dose,name!='target'))
                r = result['interventions'][f'{name}_a{dose}']
                r['flow_mse'].extend((changed-truth).square().mean((1,2,3)).cpu().tolist())
                r['velocity_change_mse'].extend((changed-pred).square().mean((1,2,3)).cpu().tolist())
                for key,value in stats.items():
                    r[key].extend(value)
                for k in watch:
                    r['teacher_mse'][str(k)].extend(probe_mse(after[k],probes[k],yc,target))
                    relative = (after[k]-hs[k]).flatten(1).norm(dim=1)/hs[k].flatten(1).norm(dim=1).clamp_min(1e-12)
                    r['hidden_relative_change'][str(k)].extend(relative.cpu().tolist())
    for dose in doses:
        norm = result['interventions'][f'target_a{dose}']['delta_norm']
        for seed in random_seeds:
            if not np.allclose(norm,result['interventions'][f'random_{seed}_a{dose}']['delta_norm'],rtol=1e-5,atol=1e-6):
                raise ValueError('Random perturbation norm mismatch')
    json.dumps(result,allow_nan=False)
    return result


def mean_ci(values):
    """Paired image bootstrap; conditional on these fixed trained checkpoints."""
    a = np.asarray(values,dtype=np.float64)
    if not np.isfinite(a).all() or len(a)==0:
        raise ValueError('Invalid summary input')
    rng = np.random.default_rng(817)
    means = a[rng.integers(0,len(a),(1000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),n=len(a))


def summarize(cell, doses=DOSES, random_seeds=RANDOM_SEEDS):
    out = {}
    baseline = np.asarray(cell['baseline_flow_mse'])
    for dose in doses:
        target = cell['interventions'][f'target_a{dose}']
        randoms = [cell['interventions'][f'random_{s}_a{dose}'] for s in random_seeds]
        rand = np.mean([r['flow_mse'] for r in randoms],axis=0)
        tf = np.asarray(target['flow_mse'])
        velocity = np.asarray(target['velocity_change_mse'])
        out[str(dose)] = dict(target_flow_delta=mean_ci(tf-baseline),random_flow_delta=mean_ci(rand-baseline),
            target_minus_random_flow=mean_ci(tf-rand),target_velocity_change=mean_ci(velocity),
            random_velocity_change=mean_ci(np.mean([r['velocity_change_mse'] for r in randoms],axis=0)),
            target_relative_hidden_norm=mean_ci(target['relative_hidden_norm']),
            target_relative_residual_norm=mean_ci(target['relative_residual_norm']),
            propagation={k:dict(target_teacher_delta=mean_ci(np.asarray(v)-cell['baseline_teacher_mse'][k]),
                target_minus_random_teacher=mean_ci(np.asarray(v)-np.mean([r['teacher_mse'][k] for r in randoms],axis=0)),
                target_hidden_relative_change=mean_ci(target['hidden_relative_change'][k]),
                random_hidden_relative_change=mean_ci(np.mean([r['hidden_relative_change'][k] for r in randoms],axis=0)))
                for k,v in target['teacher_mse'].items()})
    return out


def collect(run, sig, protocol):
    summaries = {}
    rows = []
    for arm in ARMS:
        for tau in protocol['times']:
            for condition in CONDITIONS:
                for layer in INTERVENE:
                    key = f'{arm}_t{tau:.1f}_{condition}_layer{layer}'
                    p = run/'cells'/f'{key}.json'
                    if not obs.completed(p,sig):
                        raise ValueError('Incomplete cell: '+key)
                    cell = json.loads(p.read_text())
                    if cell['signature'] != sig:
                        raise ValueError('Cell signature mismatch')
                    summaries[key] = summarize(cell)
                    for dose,s in summaries[key].items():
                        row = dict(arm=arm,t=tau,condition=condition,layer=layer,dose=dose)
                        for field in ('target_flow_delta','random_flow_delta','target_minus_random_flow','target_velocity_change','random_velocity_change','target_relative_hidden_norm'):
                            row[field] = s[field]['mean']
                        rows.append(row)
    atomic_json(run/'SUMMARY.json',dict(signature=sig,cells=summaries,
        uncertainty='image bootstrap conditional on one checkpoint per arm; not training-seed uncertainty',
        interpretation='velocity change is sensitivity; positive flow delta is damage; compare against equal-norm random controls within layer'))
    with (run/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    files = {str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    files['summary.csv'] = run/'summary.csv'
    for name in protocol['sources']:
        files['source/'+name] = ROOT/name
    files['README_zh.md'] = ROOT/'scripts/places365_official_sit/README_late_function_audit_zh.md'
    archive = run.parent/(run.name+'_RESULTS.tar.gz')
    make_archive(archive,files)
    print('[download]',archive,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','collect'),default='all')
    args=parser.parse_args()
    smoke=args.stage=='smoke'
    arrays,panel,repo,weights,checkpoints,protocol=prepare(smoke)
    sig=signature(protocol)
    if args.stage=='precheck':
        print('[ready] 4 retained models; no training, downloads, or cleanup');return
    run=ROOT/'results'/(RUN+('_smoke' if smoke else ''))
    reject_links(run);run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=run/'PROTOCOL.json'
        if p.exists():
            previous=json.loads(p.read_text())
            if previous['signature']!=sig or signature(previous['protocol'])!=sig:
                raise ValueError('Inputs/code changed; use a new versioned run, do not mix results')
        elif any(x.name!='LOCK' for x in run.iterdir()):
            raise ValueError('Unowned output directory')
        atomic_json(p,dict(signature=sig,protocol=protocol))
        if args.stage=='collect':collect(run,sig,protocol);return
        if not torch.cuda.is_available():raise RuntimeError('CUDA required; submit Slurm job')
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        device=torch.device('cuda')
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                    numpy=np.__version__,timm=importlib.metadata.version('timm'),
                    cpu_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
                    cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),
                    tf32=True,deterministic_algorithms=False))
        teacher=DinoTeacher(repo,weights,device)
        td=content.collect_tokens(teacher,arrays,panel,device)
        del teacher;torch.cuda.empty_cache()
        (run/'cells').mkdir(exist_ok=True)
        for arm in ARMS:
            model=obs.legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
            ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model'],strict=True);del ck
            model.eval().requires_grad_(False)
            for tau in protocol['times']:
                for condition in CONDITIONS:
                    paths={k:run/'cells'/f'{arm}_t{tau:.1f}_{condition}_layer{k}.json' for k in INTERVENE}
                    if all(obs.completed(p,sig) for p in paths.values()):continue
                    started=time.monotonic()
                    print('[fit]',arm,tau,condition,flush=True)
                    probes,templates=fit_panel(model,arrays,panel['fit'],td['fit']['teacher'],tau,condition,device)
                    for layer,path in paths.items():
                        if obs.completed(path,sig):continue
                        print('[intervene]',arm,tau,condition,'layer',layer,flush=True)
                        result=evaluate(model,arrays,panel['test'],td['test']['teacher'],probes,templates,tau,condition,layer,device)
                        atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,layer=layer,
                            basis=probes[layer]['q'].tolist(),spectrum=probes[layer]['spectrum'],**result))
                        atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))
                    del probes,templates
                    print('[done cell pair] seconds=',round(time.monotonic()-started,1),flush=True)
            del model;torch.cuda.empty_cache()
        collect(run,sig,protocol)


if __name__=='__main__':main()
