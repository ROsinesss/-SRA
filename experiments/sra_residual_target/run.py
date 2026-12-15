"""One new 1K residual-target arm, compared with verified existing SRA results."""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONHASHSEED','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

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
sys.path.insert(0,str(ROOT))
from experiments.sra_official_pilot import core as base, evaluate as ev, run as original
from experiments.sra_fast_ema_pilot import core as fast, run as prior
from experiments.sra_residual_target import core
from experiments.sra_residual_target.reference import verify_reference

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_residual_target_1k_v1'
REFERENCE = 'places365_sra_fast_ema_1k_v1'
PREFIX = 'places365_sra_residual_target_evidence'


def sources():
    manifest = json.loads((HERE/'PROJECT_SOURCES.json').read_text())
    expected = manifest['project_sources']
    for name,digest in expected.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    names = list(expected)+[p.relative_to(ROOT).as_posix() for p in HERE.iterdir() if p.is_file()]
    names += ['scripts/places365_official_sit/slurm_sra_residual_target.sh',
        'scripts/build_sra_residual_target_upload.py','tests/test_sra_residual_target.py',
        'tests/test_sra_residual_reference.py']
    return {n:base.sha256(ROOT/n) for n in sorted(set(names))}


def configure(reference_key=REFERENCE):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}',reference_key):
        raise ValueError('Unsafe reference key')
    old,arrays,rows = prior.configure()
    receipt = verify_reference(ROOT,ROOT/'results'/reference_key,old)
    cfg = copy.deepcopy(old)
    cfg.update(version='sra_residual_target_1k_v1',steps=core.STEPS,arms=[core.ARM],
        method=core.METHOD,comparison=receipt)
    cfg['alignment'].update(teacher_ad=11,teacher_zero_based_h=10,
        target='spatial-centered h10 minus ridge-predicted centered h2, then symmetric soft ZCA')
    cfg['target'] = dict(deep_h=10,shallow_h=2,student_h=2,spatial_center='per image, token axis',
        moments='population ss/sd/dd over ALL global-batch teacher tokens; EMA0.95',
        refresh='first update and every50 updates; loss uses previous completed transform',
        ridge='0.01*trace(ss)/768',epsilon=.05,whitening='symmetric full-rank soft ZCA',
        token_normalization=None,patch_weights=None,top_k=None,time_gating=None,
        teacher='same online EMA0.99 as reference, NOT frozen50K teacher',
        cold_start='first update FM-only, no head gradients/Adam state; gather statistics')
    cfg['scope'] = 'One new residual-target arm on the exact fast-EMA SRA 1K substrate; reuse verified baseline/SRA JSON results'
    cfg['interpretation'] = ('Compare whole teacher-target pipeline (h7 raw versus centered h10/h2 residual+soft ZCA). '
        'Not a single-factor whitening ablation, original SRA reproduction, pure-semantic-residual claim or guaranteed benefit.')
    cfg['sources'] = sources()
    return cfg,arrays,rows


def smoke(run,cfg,arrays,rows):
    path = run/'GPU_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['status'] != 'PASS' or old['signature'] != base.signature(cfg):
            raise ValueError('Stale smoke')
        return
    model,teacher,init = fast.initialize(ROOT/cfg['initial_checkpoint'],'cuda')
    if init != cfg['comparison']['initialization']:
        raise ValueError('Smoke initialization differs from reference')
    opt = base.optimizer(model)
    stats = core.OnlineResidual(device='cuda')
    batches = [(torch.from_numpy(np.array(arrays['latents'][rows[:8]],copy=True)).cuda().float(),
        torch.from_numpy(np.array(arrays['labels'][rows[:8]],copy=True)).cuda().long())]
    before = model.final_layer.linear.weight.detach().clone()
    with base.attention_context('cuda'):
        values = [core.update(model,teacher,opt,batches,stats,k) for k in (1,2,3)]
    if torch.equal(before,model.final_layer.linear.weight) or not values[-1]['head_has_grad']:
        raise RuntimeError('Smoke did not exercise both velocity and alignment updates')
    if not stats.ready or stats.summary()['residual_trace'] <= 0.:
        raise RuntimeError('Degenerate smoke target')
    result = dict(status='PASS',signature=base.signature(cfg),initialization=init,
        updates=values,statistics=stats.summary(),
        scope='three real full-model updates on micro8; includes first refresh and nonzero auxiliary backward, not1K or FID')
    del model,teacher,opt,stats,batches,before
    gc.collect()
    torch.cuda.empty_cache()
    ev.preflight(ROOT,cfg['evaluation'],decode=True)
    base.atomic_json(path,result)


def collect(run,cfg,status,error=None):
    result = dict(status=status,error=error,workflow_signature=base.signature(cfg),
        method=core.METHOD,primary=cfg['primary'],scope=cfg['scope'],interpretation=cfg['interpretation'],
        metrics=copy.deepcopy(cfg['comparison']['metrics']),deltas={},
        reference_verification=cfg['comparison'])
    for weights in ('model','ema'):
        folder = run/'eval'/core.ARM/weights
        if (folder/'DONE.json').exists():
            value = ev.contract(ROOT,run,cfg,core.ARM,weights)[-1]
            done = ev._verified_done(folder,value)
            result['metrics']['residual_'+weights] = json.loads(Path(done['metrics']).read_text())
            new = result['metrics']['residual_'+weights]
            result['deltas'][weights] = {
                'residual_minus_'+arm:{k:new[k]-result['metrics'][arm+'_'+weights][k]
                    for k in ('fid','sfid','inception_score')} for arm in ('baseline','sra')}
    if status == 'COMPLETE' and len(result['metrics']) != 6:
        raise ValueError('Missing raw/EMA evaluation')
    base.atomic_json(run/'SUMMARY.json',result)
    target = ROOT/'results'/(PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for path in sorted(run.rglob('*.json')):
            ev._inside(path,run)
            archive.add(path,arcname='run/'+path.relative_to(run).as_posix())
        stat_path = run/'train'/core.ARM/'statistics.pt'
        if stat_path.exists():
            ev._inside(stat_path,run)
            archive.add(stat_path,arcname='run/train/'+core.ARM+'/statistics.pt')
        ref_root = ROOT/cfg['comparison']['reference_relative']
        for name,digest in cfg['comparison']['files'].items():
            path = ev._inside(ROOT/name,ref_root)
            if base.sha256(path) != digest:
                raise ValueError('Reference JSON changed: '+name)
            archive.add(path,arcname='reference/'+path.relative_to(ref_root).as_posix())
        for name,digest in cfg['sources'].items():
            if base.sha256(ROOT/name) != digest:
                raise ValueError('Source changed: '+name)
            archive.add(ROOT/name,arcname='source/'+name)
    temp.replace(target)
    latest = ROOT/'results'/(PREFIX+'_LATEST.json')
    base.atomic_json(latest,dict(status=status,archive=str(target),run=str(run),
        policy='new final/latest/stats/raw+EMA samples retained; existing baseline and SRA never written or retrained'))
    print('[status]',status,flush=True)
    print('[download]',target,flush=True)
    print('[download]',latest,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','train','eval','collect','train-worker'),default='all')
    parser.add_argument('--run-key',default=KEY)
    parser.add_argument('--reference-key',default=REFERENCE)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}',args.run_key) or args.run_key == args.reference_key:
        raise ValueError('Unsafe/colliding run key')
    run = ev._inside(ROOT/'results'/args.run_key,ROOT/'results')
    run.mkdir(parents=True,exist_ok=True)
    worker = args.stage == 'train-worker'
    if worker and os.environ.get('SRA_RESIDUAL_PARENT') != str(os.getppid()):
        raise ValueError('Worker must be launched by locked parent')
    base.seed_all(0)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production stages require server GPU; local tests use real tiny CPU models')
    with (original.null_lock() if worker else original.lock(run)):
        cfg,arrays,rows = configure(args.reference_key)
        original.check_cfg(run,cfg)
        print('[protocol]',base.signature(cfg),'one new arm, h2 student, raw+EMA10K',flush=True)
        try:
            if worker:
                core.train(ROOT,run,cfg,arrays,rows)
                if configure(args.reference_key)[0] != cfg:
                    raise ValueError('Inputs/reference/sources changed during training')
                return 0
            if args.stage in ('all','precheck','smoke','train'):
                ev.preflight(ROOT,cfg['evaluation'])
            if args.stage in ('all','smoke','train'):
                smoke(run,cfg,arrays,rows)
            if args.stage in ('all','train'):
                os.environ['SRA_RESIDUAL_PARENT'] = str(os.getpid())
                original.call([sys.executable,HERE/'run.py','--stage','train-worker',
                    '--run-key',args.run_key,'--reference-key',args.reference_key])
            if args.stage in ('all','eval','collect'):
                if not base.verified_training(run/'train'/core.ARM,core.training_protocol(cfg)):
                    raise ValueError('Residual training is incomplete')
            if args.stage in ('all','eval'):
                for weights in ('model','ema'):
                    ev.evaluate(ROOT,run,cfg,core.ARM,weights)
            complete = all((run/'eval'/core.ARM/w/'DONE.json').exists() for w in ('model','ema'))
            if configure(args.reference_key)[0] != cfg:
                raise ValueError('Workflow changed')
            collect(run,cfg,'COMPLETE' if complete else 'INCOMPLETE')
        except Exception:
            collect(run,cfg,'FAILED_RETAINED',traceback.format_exc())
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
