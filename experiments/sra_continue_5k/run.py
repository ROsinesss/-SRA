"""Offline matched baseline/SRA continuation: 1K -> 3K -> 5K."""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import argparse
import copy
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
sys.path.insert(0, str(ROOT))
from experiments.sra_official_pilot import core as base, run as original, evaluate as ev
from experiments.sra_fast_ema_pilot import core as fast, run as previous
from experiments.sra_continue_5k import core
from experiments.sra_continue_5k.reference import verify_controls

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_continue_5k_v1'
REFERENCE = 'places365_sra_fast_ema_1k_v1'
PREFIX = 'places365_sra_continue_5k_evidence'
MILESTONES = (3000, 5000)
METRICS = ('fid', 'sfid', 'inception_score')
NEW_FILES = (
    'experiments/sra_continue_5k/core.py',
    'experiments/sra_continue_5k/reference.py',
    'experiments/sra_continue_5k/run.py',
    'experiments/sra_continue_5k/README.md',
    'experiments/sra_continue_5k/requirements.txt',
    'experiments/sra_continue_5k/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_continue_5k.sh',
    'scripts/places365_official_sit/submit_sra_continue_5k.sh',
    'scripts/build_sra_continue_5k_upload.py',
    'tests/test_sra_continue_5k_core.py',
    'tests/test_sra_continue_5k_reference.py',
    'tests/test_sra_continue_5k_workflow.py',
)


def sources():
    deps = json.loads((HERE/'PROJECT_SOURCES.json').read_text())['project_sources']
    for name,digest in deps.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    return {name:base.sha256(ROOT/name) for name in sorted(set(deps)|set(NEW_FILES))}


def compose_config(old, receipt, new_sources):
    cfg = copy.deepcopy(old)
    cfg.update(version='sra_continue_5k_v1', steps=5000, milestones=list(MILESTONES),
        comparison=copy.deepcopy(receipt), reference_protocol=copy.deepcopy(old),
        sources=copy.deepcopy(new_sources),
        scope='Same fast-EMA baseline/SRA; exact full-state continuation from global1000 to3000 then5000',
        interpretation='Only extend training horizon; EMA.99, original200-update warmup and all other settings unchanged. '
            'Raw versus raw primary, EMA paired secondary; no guaranteed crossover or original ImageNet replication.')
    return cfg


def configure(reference_key=REFERENCE):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', reference_key):
        raise ValueError('Unsafe reference key')
    old,arrays,rows = previous.configure()
    receipt = verify_controls(ROOT, ROOT/'results'/reference_key, old)
    return compose_config(old, receipt, sources()),arrays,rows


def stage_config(master, target, prior_cfg=None, prior_receipt=None):
    if target not in MILESTONES:
        raise ValueError('Only global3000 and5000 are approved')
    init = master['comparison']['initialization']
    if target == 3000:
        if prior_cfg is not None or prior_receipt is not None:
            raise ValueError('3000 must branch directly from the verified1000 controls')
        resume = {arm:dict(relative=value['relative'], latest_sha256=value['sha256'],
            signature=value['signature'], initialization=copy.deepcopy(init))
            for arm,value in master['comparison']['resume_sources'].items()}
    else:
        if prior_cfg != stage_config(master, 3000) or prior_receipt is None:
            raise ValueError('5000 requires the matching completed3000 continuation')
        if set(prior_receipt) != set(master['arms']):
            raise ValueError('3000 source arms are incomplete')
        resume = copy.deepcopy(prior_receipt)
        for arm in master['arms']:
            if (resume[arm]['signature'] != base.signature(core.training_protocol(prior_cfg, arm))
                    or resume[arm]['initialization'] != init):
                raise ValueError('3000 continuation source identity changed')
    cfg = copy.deepcopy(master)
    cfg.update(steps=target, milestone=target, master_workflow=base.signature(master),
        continuation=dict(start_step=1000 if target == 3000 else 3000,
            target_step=target, sources=resume))
    return cfg


def child_dir(run, target):
    return run/('step_'+str(target))


def verified_stage(run, cfg, target, require_evaluation=True):
    child = child_dir(run, target)
    if json.loads((child/'PROTOCOL.json').read_text()) != cfg:
        raise ValueError('Milestone protocol changed')
    for arm in cfg['arms']:
        done = base.verified_training(child/'train'/arm, core.training_protocol(cfg, arm))
        if not done or done.get('step') != target:
            raise ValueError('Milestone training incomplete: '+arm)
        if require_evaluation:
            for weights in ('model','ema'):
                value = ev.contract(ROOT, child, cfg, arm, weights)[-1]
                if ev._verified_done(child/'eval'/arm/weights, value) is None:
                    raise ValueError('Milestone evaluation incomplete: '+arm+'/'+weights)
    return True


def prior_sources(run, master, require_evaluation=True):
    cfg = stage_config(master, 3000)
    verified_stage(run, cfg, 3000, require_evaluation)
    receipt = {}
    for arm in master['arms']:
        folder = child_dir(run, 3000)/'train'/arm
        done = json.loads((folder/'TRAIN_DONE.json').read_text())
        meta = json.loads((folder/'metadata.json').read_text())
        receipt[arm] = dict(relative=(folder/'latest.pt').relative_to(ROOT).as_posix(),
            latest_sha256=done['files']['latest.pt'], signature=meta['signature'],
            initialization=meta['initialization'])
    return cfg,receipt


def resolved_stage(run, master, target, require_evaluation=True):
    if target == 3000:
        return stage_config(master, target),None
    prior,receipt = prior_sources(run, master, require_evaluation)
    return stage_config(master, target, prior, receipt),prior


def source_protocol(master, stage, arm, prior=None):
    return (fast.training_protocol(master['reference_protocol'], arm) if stage['milestone'] == 3000
            else core.training_protocol(prior, arm))


def smoke(child, cfg, master, prior, arrays, rows):
    path = child/'GPU_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old.get('status') != 'PASS' or old.get('signature') != base.signature(cfg):
            raise ValueError('Stale continuation GPU smoke')
        return
    results = []
    for arm in cfg['arms']:
        model,teacher,init = core.initialize(ROOT/cfg['initial_checkpoint'], 'cuda')
        opt = core.optimizer(model)
        sampler = core.legacy.ShuffledMemmapSampler(len(rows), cfg['seed'])
        source = cfg['continuation']['sources'][arm]
        step = core.load_for_continuation(ROOT, cfg, arm, model,teacher,opt,sampler,
            ROOT/source['relative'], source_protocol(master,cfg,arm,prior), init)
        before = model.final_layer.linear.weight.detach().clone()
        ids = rows[sampler.next_indices(256)[:8]]
        batches = [(torch.from_numpy(np.array(arrays['latents'][ids],copy=True)).cuda().float(),
                    torch.from_numpy(np.array(arrays['labels'][ids],copy=True)).cuda().long())]
        with core.attention_context('cuda'):
            values = core.update(model,teacher,opt,batches,arm,step+1)
        if torch.equal(before,model.final_layer.linear.weight):
            raise ValueError('Continuation smoke did not update velocity weights')
        results.append(dict(arm=arm, restored_step=step, initialization=init, update=values))
        del model,teacher,opt,sampler,batches,before
        gc.collect()
        torch.cuda.empty_cache()
    ev.preflight(ROOT,cfg['evaluation'],decode=True)
    base.atomic_json(path,dict(status='PASS',signature=base.signature(cfg),results=results,
        scope='One full-model micro8 update per arm from real completed full-state source plus VAE decode; '
              'never saved into source or used as production training; worker restores original source RNG'))


def execute(run, master, arrays, rows, stage, milestone):
    if stage not in ('all','precheck','smoke','train','eval','collect'):
        raise ValueError('Unknown stage')
    cfg,prior = resolved_stage(run,master,milestone)
    child = child_dir(run,milestone)
    child.mkdir(exist_ok=True)
    original.check_cfg(child,cfg)
    if stage in ('all','precheck','smoke','train'):
        ev.preflight(ROOT,cfg['evaluation'])
    if stage in ('all','smoke','train'):
        smoke(child,cfg,master,prior,arrays,rows)
    if stage in ('all','train'):
        os.environ['SRA_CONTINUE_PARENT'] = str(os.getpid())
        for arm in cfg['arms']:
            original.call([sys.executable,HERE/'run.py','--stage','train-worker',
                '--run-key',run.name,'--reference-key',Path(master['comparison']['reference_relative']).name,
                '--milestone',str(milestone),'--arm',arm])
    if stage in ('all','eval','collect'):
        verified_stage(run,cfg,milestone,require_evaluation=False)
    if stage in ('all','eval'):
        for weights in ('model','ema'):
            for arm in cfg['arms']:
                ev.evaluate(ROOT,child,cfg,arm,weights)
    return cfg


def build_summary(run, cfg, status, error=None):
    metrics = {'1000':copy.deepcopy(cfg['comparison']['metrics'])}
    result = dict(status=status,error=error,workflow_signature=base.signature(cfg),
        scope=cfg['scope'],primary=cfg['primary'],interpretation=cfg['interpretation'],
        reference_verification=cfg['comparison'],metrics=metrics,deltas={},completed_milestones=[])
    for target in MILESTONES:
        child = child_dir(run,target)
        if not (child/'PROTOCOL.json').exists():
            continue
        current,_ = resolved_stage(run,cfg,target,require_evaluation=False)
        if json.loads((child/'PROTOCOL.json').read_text()) != current:
            raise ValueError('Stale milestone summary protocol')
        values = metrics[str(target)] = {}
        for weights in ('model','ema'):
            for arm in cfg['arms']:
                folder = child/'eval'/arm/weights
                if (folder/'DONE.json').exists():
                    expected = ev.contract(ROOT,child,current,arm,weights)[-1]
                    done = ev._verified_done(folder,expected)
                    values[arm+'_'+weights] = json.loads(Path(done['metrics']).read_text())
        if len(values) == 4:
            result['completed_milestones'].append(target)
    for step,values in metrics.items():
        result['deltas'][step] = {weights:{k:values['sra_'+weights][k]-values['baseline_'+weights][k]
            for k in METRICS} for weights in ('model','ema')
            if 'sra_'+weights in values and 'baseline_'+weights in values}
    if status == 'COMPLETE' and result['completed_milestones'] != list(MILESTONES):
        raise ValueError('Cannot mark missing3000/5000 raw/EMA evaluations COMPLETE')
    return result


def collect(run, cfg, status, error=None):
    result = build_summary(run,cfg,status,error)
    base.atomic_json(run/'SUMMARY.json',result)
    target = ROOT/'results'/(PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    temp = target.with_suffix('.tmp')
    included = set()
    with tarfile.open(temp,'w:gz') as archive:
        def add(path,name,digest=None):
            if name in included or digest and base.sha256(path) != digest:
                raise ValueError('Duplicate or changed evidence input: '+name)
            archive.add(path,arcname=name)
            included.add(name)
        for path in sorted(run.rglob('*.json')):
            ev._inside(path,run)
            add(path,'run/'+path.relative_to(run).as_posix())
        reference = ROOT/cfg['comparison']['reference_relative']
        for name,digest in cfg['comparison']['files'].items():
            path = ev._inside(ROOT/name,reference)
            add(path,'reference/'+path.relative_to(reference).as_posix(),digest)
        for name,digest in cfg['sources'].items():
            add(ROOT/name,'source/'+name,digest)
    temp.replace(target)
    latest = ROOT/'results'/(PREFIX+'_LATEST.json')
    base.atomic_json(latest,dict(status=status,archive=str(target),run=str(run),
        policy='All old1000/new3000/new5000 weights, rolling resumes and8 sample sets retained; no cleanup'))
    print('[status]',status,flush=True)
    print('[download]',target,flush=True)
    print('[download]',latest,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','train','eval','collect','train-worker'),default='all')
    parser.add_argument('--run-key',default=KEY)
    parser.add_argument('--reference-key',default=REFERENCE)
    parser.add_argument('--milestone',type=int,choices=MILESTONES,required=True)
    parser.add_argument('--arm',choices=('baseline','sra'))
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}',args.run_key) or args.run_key == args.reference_key:
        raise ValueError('Unsafe or colliding run key')
    worker = args.stage == 'train-worker'
    if worker and (os.environ.get('SRA_CONTINUE_PARENT') != str(os.getppid()) or args.arm is None):
        raise ValueError('Training worker requires locked parent and explicit arm')
    run = ev._inside(ROOT/'results'/args.run_key,ROOT/'results')
    run.mkdir(parents=True,exist_ok=True)
    base.seed_all(0)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production requires server GPU; CPU tests use real tiny models')
    with (original.null_lock() if worker else original.lock(run)):
        cfg,arrays,rows = configure(args.reference_key)
        original.check_cfg(run,cfg)
        if worker:
            current,prior = resolved_stage(run,cfg,args.milestone)
            child = child_dir(run,args.milestone)
            original.check_cfg(child,current)
            source = current['continuation']['sources'][args.arm]
            core.train(ROOT,child,current,args.arm,arrays,rows,ROOT/source['relative'],
                source_protocol(cfg,current,args.arm,prior))
            if configure(args.reference_key)[0] != cfg:
                raise ValueError('Control/input/source changed during training')
            return 0
        try:
            current = execute(run,cfg,arrays,rows,args.stage,args.milestone)
            if configure(args.reference_key)[0] != cfg:
                raise ValueError('Control/input/source changed during workflow')
            complete = all((child_dir(run,m)/'eval'/a/w/'DONE.json').exists()
                for m in MILESTONES for a in cfg['arms'] for w in ('model','ema'))
            if args.stage in ('all','eval'):
                verified_stage(run,current,args.milestone)
            status = 'COMPLETE' if complete else ('MILESTONE_3000_COMPLETE' if args.milestone == 3000
                and args.stage in ('all','eval') else 'INCOMPLETE')
            collect(run,cfg,status)
        except Exception:
            error = traceback.format_exc()
            try:
                collect(run,cfg,'FAILED_RETAINED',error)
            except Exception:
                base.atomic_json(run/'FAILURE.json',dict(status='FAILED_RETAINED',error=error,
                    collection_error=traceback.format_exc(),policy='all files retained; no cleanup'))
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
