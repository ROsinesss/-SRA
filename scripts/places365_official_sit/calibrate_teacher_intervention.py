"""Frozen baseline/late layer-8 rank and attenuation calibration, offline."""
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
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import late_function_audit as audit
from scripts.places365_official_sit.geometry_pilot import atomic_json,sha256,signature,load_paired,DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive

RUN='places365_intervention_calibration_v1'
ARMS=('baseline','late')
RANKS=(16,32,64)
DOSES=(.1,.25,.5,1.)
TIMES=(.5,.9)
LAYERS=(8,11)


def prepare(smoke=False):
    previous=json.loads((ROOT/'results/places365_late_function_v1/PROTOCOL.json').read_text())
    old=previous['protocol']
    if signature(old)!=previous['signature'] or old['smoke']:
        raise ValueError('Invalid preceding formal protocol')
    for name,digest in old['sources'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Preceding source changed: '+name)
    arrays,meta=load_paired(ROOT/'data/places365_geometry_pilot_spc64',verify_hashes=True)
    if signature(meta)!=old['paired']:raise ValueError('Paired cache changed')
    repo=ROOT/'pretrained/dinov2';weights=ROOT/'pretrained/dinov2_vitb14_pretrain.pth'
    if sha256(weights)!=old['teacher'] or signature({str(p.relative_to(repo)):sha256(p) for p in sorted(repo.rglob('*.py'))})!=old['teacher_source']:
        raise ValueError('Teacher changed')
    checkpoints={}
    for arm in ARMS:
        provenance=old['provenance'][arm]
        ckpt=ROOT/provenance['path'];ckpt.resolve().relative_to((ROOT/'results').resolve())
        reject_links(ckpt.parent)
        if sha256(ckpt)!=provenance['digest'] or json.loads((ckpt.parent/'metadata.json').read_text())!=provenance['metadata']:
            raise ValueError('Checkpoint/metadata changed: '+arm)
        checkpoints[arm]=ckpt
        print('[weight]',arm,ckpt,flush=True)
    panel={k:np.asarray(v,dtype=np.int64) for k,v in old['panel'].items()}
    if set(panel['fit']//2)&set(panel['test']//2):raise ValueError('Original split leakage')
    if smoke:
        panel['fit']=panel['fit'].reshape(365,16)[:,:2].reshape(-1)
        panel['test']=panel['test'][:8]
    names=set(old['sources'])|{str(Path(__file__).relative_to(ROOT)),
        'scripts/places365_official_sit/geometry_pilot.py','scripts/places365_official_sit/mechanism_pilot.py',
        'scripts/places365_official_sit/restore_core_weights.py',
        'scripts/places365_official_sit/train_places365_finetune_cached_latents.py','models/dit.py'}
    protocol=dict(schema=1,previous=previous,smoke=smoke,arms=ARMS,ranks=RANKS,doses=DOSES,
        times=(.5,) if smoke else TIMES,conditions=audit.CONDITIONS,layer=8,watch=LAYERS,
        panel={k:v.tolist() for k,v in panel.items()},sources={n:sha256(ROOT/n) for n in sorted(names)},
        rng=0,random_seeds=audit.RANDOM_SEEDS,cleanup=False,
        rank_definition='nested leading left singular vectors of raw-coordinate ridge slopes',
        dose_definition='fraction of class-centered projection removed; 1 means only selected projection fully removed',
        warning='strong doses may be off-distribution; probe error is not information amount')
    return arrays,panel,repo,weights,checkpoints,protocol


def restrict_rank(probes,rank):
    result={k:dict(v) for k,v in probes.items()}
    q=probes[8]['q']
    if not 0<rank<=q.shape[1]:raise ValueError('Invalid nested rank')
    result[8]['q']=q[:,:rank]
    return result


def enrich(cell,teacher,ym,labels,doses=DOSES,random_seeds=audit.RANDOM_SEEDS):
    # Null and probe use identical fit-only class-position teacher centering.
    null=(F.normalize(teacher,dim=-1)-ym[labels]).square().mean((1,2)).tolist()
    cell['class_mean_null_teacher_mse']=null
    summaries=audit.summarize(cell,doses=doses,random_seeds=random_seeds)
    base=float(np.mean(cell['baseline_teacher_mse']['8']))
    gain=float(np.mean(null))-base
    for dose,s in summaries.items():
        delta=s['propagation']['8']['target_teacher_delta']['mean']
        s['teacher_calibration']=dict(baseline_mse=base,class_mean_null_mse=float(np.mean(null)),
            baseline_probe_gain=gain,relative_total_error_increase=delta/base if base>0 else None,
            fraction_probe_gain_lost=delta/gain if gain>1e-12 else None,
            note='ratio of mean errors, can be negative or >1; not semantic information fraction')
        r=cell['interventions'][f'target_a{dose}']
        norms=np.asarray(r['relative_hidden_norm'])
        s['actual_perturbation']=dict(median=float(np.median(norms)),p95=float(np.quantile(norms,.95)),
            maximum=float(norms.max()),fraction_above_5pct=float(np.mean(norms>.05)))
    cell['summary']=summaries
    json.dumps(cell,allow_nan=False)
    return cell


def cells_for(protocol):
    for arm in ARMS:
        for tau in protocol['times']:
            for condition in audit.CONDITIONS:
                for rank in RANKS:
                    yield arm,tau,condition,rank,f'{arm}_t{tau:.1f}_{condition}_rank{rank}'


def collect(run,sig,protocol):
    summaries={};rows=[]
    for arm,tau,condition,rank,key in cells_for(protocol):
        path=run/'cells'/f'{key}.json'
        if not audit.obs.completed(path,sig):raise ValueError('Incomplete cell: '+key)
        cell=json.loads(path.read_text())
        if cell['signature']!=sig:raise ValueError('Cell protocol mismatch')
        summaries[key]=cell['summary']
        for dose,s in cell['summary'].items():
            row=dict(arm=arm,t=tau,condition=condition,rank=rank,dose=dose)
            for field in ('target_flow_delta','random_flow_delta','target_minus_random_flow','target_velocity_change','random_velocity_change','target_relative_hidden_norm'):
                row[field]=s[field]['mean']
            row.update(s['teacher_calibration']);row.pop('note')
            row.update(s['actual_perturbation'])
            rows.append(row)
    atomic_json(run/'SUMMARY.json',dict(signature=sig,cells=summaries,
        uncertainty='image bootstrap conditional on fixed models/noise; not training-seed uncertainty',
        caution='large-dose damage alone is not proof of teacher-semantic necessity'))
    with (run/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    files['summary.csv']=run/'summary.csv'
    for name in protocol['sources']:files['source/'+name]=ROOT/name
    files['README_zh.md']=ROOT/'scripts/places365_official_sit/README_intervention_calibration_zh.md'
    archive=run.parent/(run.name+'_RESULTS.tar.gz');make_archive(archive,files)
    print('[download]',archive,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','precheck','smoke','collect'),default='all');a=p.parse_args()
    arrays,panel,repo,weights,checkpoints,protocol=prepare(a.stage=='smoke')
    sig=signature(protocol)
    if a.stage=='precheck':print('[ready] baseline/late only; frozen weights');return
    run=ROOT/'results'/(RUN+('_smoke' if a.stage=='smoke' else ''));reject_links(run);run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            prev=json.loads(path.read_text())
            if prev['signature']!=sig or signature(prev['protocol'])!=sig:raise ValueError('Changed inputs/code; cannot mix results')
        elif any(x.name!='LOCK' for x in run.iterdir()):raise ValueError('Unowned output directory')
        atomic_json(path,dict(signature=sig,protocol=protocol))
        if a.stage=='collect':collect(run,sig,protocol);return
        if not torch.cuda.is_available():raise RuntimeError('Submit to GPU node')
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        device=torch.device('cuda')
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            numpy=np.__version__,timm=importlib.metadata.version('timm'),cpu_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),gpu=torch.cuda.get_device_name(0),tf32=True))
        teacher=DinoTeacher(repo,weights,device)
        td=audit.content.collect_tokens(teacher,arrays,panel,device);del teacher;torch.cuda.empty_cache()
        labels=torch.as_tensor(np.array(arrays['labels'][panel['test']])).long()
        (run/'cells').mkdir(exist_ok=True)
        for arm in ARMS:
            model=audit.obs.legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
            ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True);del ck
            model.eval().requires_grad_(False)
            for tau in protocol['times']:
                for condition in audit.CONDITIONS:
                    paths={r:run/'cells'/f'{arm}_t{tau:.1f}_{condition}_rank{r}.json' for r in RANKS}
                    if all(audit.obs.completed(path,sig) for path in paths.values()):continue
                    start=time.monotonic();print('[fit]',arm,tau,condition,flush=True)
                    probes,templates=audit.fit_panel(model,arrays,panel['fit'],td['fit']['teacher'],tau,condition,device,
                        rank=max(RANKS),layers=LAYERS,intervene=(8,))
                    for rank,path in paths.items():
                        if audit.obs.completed(path,sig):continue
                        print('[calibrate]',arm,tau,condition,'rank',rank,flush=True)
                        selected=restrict_rank(probes,rank)
                        cell=audit.evaluate(model,arrays,panel['test'],td['test']['teacher'],selected,templates,
                            tau,condition,8,device,doses=DOSES,layers=LAYERS)
                        enrich(cell,td['test']['teacher'],probes[8]['ym'],labels)
                        atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,rank=rank,
                            basis=selected[8]['q'].tolist(),spectrum=probes[8]['spectrum'],**cell))
                        atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))
                    del probes,templates,selected,cell
                    print('[done group] seconds',round(time.monotonic()-start,1),flush=True)
            del model;torch.cuda.empty_cache()
        collect(run,sig,protocol)


if __name__=='__main__':main()
