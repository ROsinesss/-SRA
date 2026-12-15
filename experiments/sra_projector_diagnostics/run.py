"""Offline projector/teacher diagnosis. No sampling, FID, or old-run writes."""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONHASHSEED','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

import argparse
import datetime
import gc
import json
from pathlib import Path
import re
import sys
import tarfile
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.sra_projector_diagnostics import core, metrics
from experiments.sra_official_pilot import run as original
from scripts.places365_official_sit.geometry_pilot import load_paired
from scripts.places365_official_sit.mechanism_pilot import split_rows

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_projector_diagnostics_v1'
PREFIX = 'places365_sra_projector_diagnostics_evidence'


def sources():
    manifest = json.loads((HERE/'PROJECT_SOURCES.json').read_text())
    names = list(manifest['project_sources'])
    for name,digest in manifest['project_sources'].items():
        if core.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    names += [p.relative_to(ROOT).as_posix() for p in HERE.iterdir() if p.is_file()]
    names += ['scripts/places365_official_sit/slurm_sra_projector_diagnostics.sh',
              'scripts/build_sra_projector_diagnostics_upload.py','tests/test_sra_projector_diagnostics.py']
    return {n:core.sha256(ROOT/n) for n in sorted(set(names))}


def configure(verify_data=True):
    arrays,metadata = load_paired(ROOT/'data/places365_geometry_pilot_spc64',verify_hashes=verify_data)
    split = split_rows(arrays)
    if len(split['train']) != 40880 or len(split['valid']) != 5840:
        raise ValueError('Unexpected Places365 cache split')
    rows = core.diagnostic_rows(arrays,split)
    checkpoint = ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'
    if core.sha256(checkpoint) != core.base.INIT_HASH:
        raise ValueError('Wrong initial pretrained checkpoint')
    cfg = dict(version='sra_projector_diagnostics_v1',seed=0,steps=core.STEPS,arms=list(core.ARMS),
        initial_checkpoint=checkpoint.relative_to(ROOT).as_posix(),initial_sha256=core.base.INIT_HASH,
        cache=dict(path='data/places365_geometry_pilot_spc64',manifest=metadata,split_seed=1729,
            train_rows=40880,valid_rows=5840,
            training_rows_sha256=__import__('hashlib').sha256(split['train'].tobytes()).hexdigest()),
        selection={k:dict(count=len(v),rows=v.tolist(),row_sha256=__import__('hashlib').sha256(v.tobytes()).hexdigest())
                   for k,v in rows.items()},
        prefit=dict(steps=core.PREFIT_STEPS,batch=8,lr=1e-4,clip=1.,coefficient=1.,
            train_seed=314159,valid_seed=271829,sampler_seed=31415,
            loss='Smooth-L1 beta0.05, original two-layer official head',
            gate_min_relative_valid_improvement=.01,
            selection='final head only, no best-validation selection',
            policy='freeze backbone and teacher; discard head optimizer before paired joint training'),
        joint=dict(ema=.99,global_batch=256,micro=8,accumulation=32,lr=1e-4,clip=1.,
            optimizer='fresh AdamW betas0.9/0.999 eps1e-8 wd0 foreachFalse',
            alignment='official SRALoss h2->h7, paired epsilon, sigma_T=clamp(sigma_S-.2U,0,1)',
            warmup='lambda(k)=0.2*min((k-1)/199,1), k is one-based optimizer update',
            precision='FP32 TF32-off deterministic math-SDPA',
            head_baseline='FM-only backward; unused auxiliary forwards retain RNG pairing'),
        probe=dict(images=32,noise_sigmas=[.1,.3,.5,.7,.9],teacher_delta=.1,batch=8,seed=271828,
            interval=20,extra_steps=[0,1,2,199,200,201],explicit_null_probability=.1,
            mode='eval with explicit common labels; fixed images/noise/time/mask, no hidden dropout',
            reference='all-token statistics; evenly spaced16-token feature drift references',
            scope='32 scene classes, one held-out original each; not a full validation benchmark'),
        purpose='diagnose random-projector adaptation and fixed-input teacher scale/direction drift; no teacher-content hypothesis',
        limits='observational target drift is not causal attribution; no FID, generation claim or gradient surgery',
        sources=sources(),environment=original.environment())
    return cfg,arrays,split,rows


def smoke(run,cfg,arrays,rows):
    path = run/'GPU_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['workflow'] != core.signature(cfg) or old['status'] != 'PASS':
            raise ValueError('Stale diagnostic GPU smoke')
        return
    model,teacher,receipt = core.fast.initialize(ROOT/cfg['initial_checkpoint'],'cuda')
    inputs = core.fixed_batches(arrays,rows['monitor'][:8],'cuda',sigmas=(.1,.9))
    body,teacher_before = core.backbone_digest(model),core.base.state_digest(teacher.state_dict())
    with core.base.attention_context('cuda'):
        with torch.no_grad():
            pairs = core.metrics.paired_features(model,teacher,**{k:inputs[0][k] for k in ('clean','labels','noise','sigma','delta')})
        features = dict(student=pairs['student_raw'].detach().cpu(),teacher=pairs['teacher_raw'].detach().cpu())
        core.prefit_head(model.ap_head,features,features,steps=2)
        if core.backbone_digest(model) != body or core.base.state_digest(teacher.state_dict()) != teacher_before:
            raise RuntimeError('Smoke head fit altered backbone/teacher')
        opt = core.base.optimizer(model)
        before = model.final_layer.linear.weight.detach().clone()
        train_batches = [(inputs[0]['clean'],inputs[0]['labels'].remainder(365))]
        values = [core.joint_update(model,teacher,opt,train_batches,'random',k) for k in (1,200)]
        if torch.equal(before,model.final_layer.linear.weight):
            raise RuntimeError('GPU smoke had no velocity update')
        with core.preserve_rng():
            first,reference = metrics.evaluate_probe(model,teacher,inputs)
            repeated,_ = metrics.evaluate_probe(model,teacher,inputs,previous=reference)
        if repeated['overall']['drift_from_previous']['teacher_raw']['relative_l2'] != 0.:
            raise RuntimeError('Fixed identical teacher probe has nonzero drift')
    core.atomic_json(path,dict(status='PASS',workflow=core.signature(cfg),initialization=receipt,
        updates=values,probe=first,
        scope='2 head-only updates plus2 full-model optimizer updates at schedule endpoints1/200, not200-step training'))
    del model,teacher,opt,pairs,features,inputs,before
    gc.collect()
    torch.cuda.empty_cache()


def collect(run,cfg,status,error=None):
    result = dict(status=status,error=error,workflow=core.signature(cfg),purpose=cfg['purpose'],limits=cfg['limits'],arms={},deltas={})
    gate = run/'prepare/PREFIT.json'
    if gate.exists():
        result['prefit'] = json.loads(gate.read_text())
    for arm in cfg['arms']:
        folder = run/'train'/arm
        if (folder/'DONE.json').exists():
            if not core.verified(folder,core.protocol(cfg,arm)):
                raise ValueError('Invalid completed diagnostic: '+arm)
            initial = json.loads((folder/'records/step_000000.json').read_text())
            final = json.loads((folder/f'records/step_{core.STEPS:06d}.json').read_text())
            result['arms'][arm] = dict(initial=initial['probe'],final=final['probe'])
    if 'baseline' in result['arms']:
        baseline = result['arms']['baseline']['final']
        for arm in ('random','prefit'):
            if arm in result['arms']:
                treatment = result['arms'][arm]['final']
                result['deltas'][arm+'_minus_baseline'] = dict(
                    overall_velocity_mse=treatment['overall']['velocity_mse']-baseline['overall']['velocity_mse'],
                    by_noise_bin={k:treatment['by_bin'][k]['velocity_mse']-baseline['by_bin'][k]['velocity_mse'] for k in baseline['by_bin']})
    if 'random' in result['arms'] and 'prefit' in result['arms']:
        result['deltas']['prefit_minus_random'] = dict(overall_velocity_mse=
            result['arms']['prefit']['final']['overall']['velocity_mse']-result['arms']['random']['final']['overall']['velocity_mse'])
    if status=='COMPLETE' and len(result['arms'])!=3:
        raise ValueError('Cannot mark incomplete diagnostic COMPLETE')
    core.atomic_json(run/'SUMMARY.json',result)
    target = ROOT/'results'/(PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    temporary = target.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz') as archive:
        for path in sorted(run.rglob('*.json')):
            resolved = path.resolve()
            resolved.relative_to(run.resolve())
            if path.is_symlink():
                raise ValueError('Symlink evidence is not allowed')
            archive.add(path,arcname='run/'+path.relative_to(run).as_posix())
        # Small head weights permit independent head ownership checks, not huge models/cache.
        head = run/'prepare/prefit_head.pt'
        if head.exists():
            archive.add(head,arcname='run/prepare/prefit_head.pt')
        for name,digest in cfg['sources'].items():
            if core.sha256(ROOT/name) != digest:
                raise ValueError('Source changed during diagnostic: '+name)
            archive.add(ROOT/name,arcname='source/'+name)
    temporary.replace(target)
    latest = ROOT/'results'/(PREFIX+'_LATEST.json')
    core.atomic_json(latest,dict(status=status,archive=str(target),run=str(run),
        storage='new rolling resumes/head-cache retained, old runs untouched; no samples/FID'))
    print('[status]',status,flush=True)
    print('[download]',target,flush=True)
    print('[download]',latest,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','prepare','train','collect','train-worker'),default='all')
    parser.add_argument('--run-key',default=KEY)
    parser.add_argument('--arm',choices=core.ARMS)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}',args.run_key):
        raise ValueError('Unsafe diagnostic run key')
    from experiments.sra_official_pilot.evaluate import _inside
    run = _inside(ROOT/'results'/args.run_key,ROOT/'results')
    run.mkdir(parents=True,exist_ok=True)
    worker = args.stage=='train-worker'
    if worker and (os.environ.get('SRA_DIAG_PARENT')!=str(os.getppid()) or args.arm is None):
        raise ValueError('Worker must be launched by locked parent')
    if not torch.cuda.is_available():
        raise RuntimeError('Production stages require server A100; use CPU unit tests locally')
    core.base.seed_all(0)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    with (original.null_lock() if worker else original.lock(run)):
        cfg,arrays,split,rows = configure(verify_data=not worker)
        original.check_cfg(run,cfg)
        print('[protocol]',core.signature(cfg),'steps',core.STEPS,'NO FID',flush=True)
        try:
            if worker:
                if not (run/'prepare/DONE.json').exists():
                    raise ValueError('Head prefit missing')
                head = core.prepare(ROOT,run,cfg,arrays,rows)
                if not head['gate_passed']:
                    raise ValueError('Head generalization gate failed')
                core.train(ROOT,run,cfg,args.arm,arrays,split,rows)
                if configure(verify_data=False)[0] != cfg:
                    raise ValueError('Workflow changed during worker')
                return 0
            if args.stage in ('all','smoke','prepare','train'):
                smoke(run,cfg,arrays,rows)
            if args.stage in ('all','prepare','train'):
                head = core.prepare(ROOT,run,cfg,arrays,rows)
                if not head['gate_passed']:
                    collect(run,cfg,'STOP_PREFIT_GENERALIZATION')
                    return 0
            if args.stage in ('all','train'):
                os.environ['SRA_DIAG_PARENT'] = str(os.getpid())
                for arm in core.ARMS:
                    original.call([sys.executable,HERE/'run.py','--stage','train-worker','--run-key',args.run_key,'--arm',arm])
            if configure()[0] != cfg:
                raise ValueError('Workflow changed during diagnostic')
            complete = all((run/'train'/a/'DONE.json').exists() for a in core.ARMS)
            collect(run,cfg,'COMPLETE' if complete else 'INCOMPLETE')
        except Exception:
            collect(run,cfg,'FAILED_RETAINED',traceback.format_exc())
            raise
    return 0


if __name__=='__main__':
    raise SystemExit(main())
