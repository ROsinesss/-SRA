"""Offline single-GPU orchestration: function test, matched training, readouts, 10K eval."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import core_content_followup as content
from scripts.places365_official_sit import layer_guidance_pilot as training
from scripts.places365_official_sit import core_function_test as functional
from scripts.places365_official_sit import observe_core_models as obs
from scripts.places365_official_sit.geometry_pilot import atomic_json,signature,sha256,DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive

RUN='places365_layer_function_v1'
SOURCE_NAMES=('run_layer_function_pilot.py','layer_guidance_pilot.py','core_function_test.py','core_content_followup.py',
              'observe_core_models.py','run_mechanism_pilot.py','mechanism_pilot.py','restore_core_weights.py')

def contract(a,arm):
    value=list(content.prior_contract(a,arm))
    value[-1]['workflow_source']=sha256(Path(__file__))
    return tuple(value)

def check_training(run,arm):
    folder=run/'train'/arm;metadata=json.loads((folder/'metadata.json').read_text())
    if signature(metadata['protocol'])!=metadata['signature'] or not training.verify_done(folder,metadata['signature']):raise ValueError('Training incomplete')
    return metadata

def reference_evidence(previous):
    """Keep already-evaluated baseline/core references tied to exact old weights."""
    files={};base=ROOT/'results/places365_core_content_v1'
    for arm in obs.ARMS:
        p=base/'eval'/arm/'DONE.json';d=json.loads(p.read_text());metric=Path(d['metrics'])
        metric.resolve().relative_to((base/'eval'/arm).resolve())
        if d['protocol']!=previous['evaluation'][arm] or d['signature']!=signature(d['protocol']) or sha256(metric)!=d['metrics_sha256']:raise ValueError('Old evaluation reference changed')
        files[f'reference/{arm}/DONE.json']=p;files[f'reference/{arm}/adm_metrics.json']=metric
    return files

def analyze(arm):
    arrays,panel,repo,weights,previous,_=content.prepare();run=ROOT/'results'/RUN
    meta=check_training(run,arm)
    cfg=dict(previous=previous,training=meta,checkpoint=sha256(run/'train'/arm/'checkpoint_final.pt'),code=sha256(Path(__file__)),layers=[2,8,11],times=[.1,.5,.9])
    sig=signature(cfg);out=run/'readout'/arm;reject_links(out);out.mkdir(parents=True,exist_ok=True)
    p=out/'PROTOCOL.json'
    if p.exists():
        if json.loads(p.read_text())['signature']!=sig:raise ValueError('Readout protocol changed')
    elif any(out.iterdir()):raise ValueError('Unowned readout')
    atomic_json(p,dict(signature=sig,protocol=cfg))
    device=torch.device('cuda');torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    teacher=DinoTeacher(repo,weights,device);td=content.collect_tokens(teacher,arrays,panel,device);del teacher;torch.cuda.empty_cache()
    model=obs.legacy.build_model(SimpleNamespace(model_name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,class_dropout_prob=.1),device)
    ck=torch.load(run/'train'/arm/'checkpoint_final.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True);del ck
    model.eval().requires_grad_(False)
    fy=torch.as_tensor(np.array(arrays['labels'][panel['fit']])).long();ty=torch.as_tensor(np.array(arrays['labels'][panel['test']])).long()
    for tau in (.1,.5,.9):
        for condition in ('conditional','unconditional'):
            path=out/f't{tau:.1f}_{condition}.json'
            if obs.completed(path,sig):continue
            print('[new model readout]',arm,tau,condition,flush=True)
            hs=content.collect_tokens(model,arrays,panel,device,tau,condition,layers=(2,8,11))
            results={str(k):content.content_readout(hs['fit'][k],td['fit']['teacher'],hs['test'][k],td['test']['teacher'],fy,ty) for k in (2,8,11)}
            json.dumps(results,allow_nan=False)
            atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,layers=results));del hs
            atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))

def collect(run):
    fp=json.loads((run/'function/PROTOCOL.json').read_text());fsig=fp['signature']
    for arm in obs.ARMS:
        for tau in obs.TIMES:
            for c in ('conditional','unconditional'):
                if not obs.completed(run/'function'/f'{arm}_t{tau:.1f}_{c}.json',fsig):raise ValueError('Incomplete function test')
    for arm in training.LAYERS:
        check_training(run,arm)
        rp=json.loads((run/'readout'/arm/'PROTOCOL.json').read_text())
        for tau in (.1,.5,.9):
            for c in ('conditional','unconditional'):
                if not obs.completed(run/'readout'/arm/f't{tau:.1f}_{c}.json',rp['signature']):raise ValueError('Incomplete readout')
        d=json.loads((run/'eval'/arm/'DONE.json').read_text())
        opts=SimpleNamespace(root=ROOT,run_key=RUN,samples=10000)
        if d['signature']!=signature(contract(opts,arm)[-1]) or sha256(Path(d['metrics']))!=d['metrics_sha256']:raise ValueError('Evaluation changed')
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    files.update(reference_evidence(json.loads((run/'WORKFLOW.json').read_text())['previous']))
    # Only compact evidence, no weights or generated images in the download.
    for n in SOURCE_NAMES:files['source/'+n]=ROOT/'scripts/places365_official_sit'/n
    target=ROOT/'results'/f'{RUN}_RESULTS.tar.gz';make_archive(target,files)
    print('[download]',target,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','precheck','smoke','function','train','readout','eval','collect'),default='all')
    p.add_argument('--analyze-arm',choices=training.LAYERS)
    a=p.parse_args()
    if a.analyze_arm:analyze(a.analyze_arm);return
    run=ROOT/'results'/(RUN+('_smoke' if a.stage=='smoke' else ''));reject_links(run)
    if run.parent.is_symlink():raise ValueError('Symlink results')
    run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        arrays,_,_,_,prior,_=content.prepare();del arrays
        reference_evidence(prior)
        init=ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'
        init_hash=sha256(init)
        if init_hash!=prior['previous_protocol']['protocol']['provenance']['baseline']['metadata']['protocol']['init']:raise ValueError('Initial checkpoint differs')
        cfg=dict(previous=prior,init=init_hash,smoke=a.stage=='smoke',cleanup=False,
            sources={n:sha256(ROOT/'scripts/places365_official_sit'/n) for n in SOURCE_NAMES})
        path=run/'WORKFLOW.json'
        if path.exists():
            if json.loads(path.read_text())!=cfg:raise ValueError('Workflow inputs/code changed')
        elif any(p.name!='LOCK' for p in run.iterdir()):raise ValueError('Unowned workflow directory')
        atomic_json(path,cfg)
        content.evaluation.preflight_evaluation(ROOT)
        if a.stage=='precheck':print('[ready] all dependencies and retained weights checked');return
        call=content.evaluation.call
        if a.stage in ('all','function'):
            call([sys.executable,ROOT/'scripts/places365_official_sit/core_function_test.py'],ROOT)
            make_archive(ROOT/'results'/f'{RUN}_FUNCTION.tar.gz',{p.name:p for p in (run/'function').glob('*.json')})
            print('[function complete] partial evidence archive available',flush=True)
        if a.stage in ('all','train','smoke'):
            for arm in training.LAYERS:
                cmd=[sys.executable,ROOT/'scripts/places365_official_sit/layer_guidance_pilot.py','--arm',arm]
                if a.stage=='smoke':cmd+=['--smoke']
                call(cmd,ROOT)
        if a.stage=='smoke':print('[done] smoke training only; no FID; smoke weights retained');return
        if a.stage in ('all','readout'):
            for arm in training.LAYERS:call([sys.executable,Path(__file__),'--analyze-arm',arm],ROOT)
        if a.stage in ('all','eval'):
            for arm in training.LAYERS:check_training(run,arm)
            opts=SimpleNamespace(root=ROOT,run_key=RUN,samples=10000,sample_seed=42,eval_weights='model')
            old=content.evaluation.evaluation_contract
            try:
                content.evaluation.evaluation_contract=contract
                content.evaluation.evaluate(opts,tuple(training.LAYERS))
            finally:content.evaluation.evaluation_contract=old
        if a.stage in ('all','collect'):collect(run)

if __name__=='__main__':main()
