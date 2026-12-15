"""Offline 1K Places365 SRA adaptation: EMA0.99 and 200-update warmup."""
from __future__ import annotations
import os
# Slurm fixes the parent interpreter hash seed before launch; direct CLI calls
# also pass it to every training/sampling subprocess. RNGs use base.seed_all.
os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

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
sys.path.insert(0, str(ROOT))
from experiments.sra_official_pilot import run as original, evaluate as ev
from experiments.sra_fast_ema_pilot import core

HERE = Path(__file__).resolve().parent
DEFAULT_KEY = 'places365_sra_fast_ema_1k_v1'
EVIDENCE_PREFIX = 'places365_sra_fast_ema_pilot_evidence'


def sources():
    manifest = json.loads((HERE/'PROJECT_SOURCES.json').read_text())
    names = list(manifest['project_sources'])
    for name, digest in manifest['project_sources'].items():
        if core.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    names += [p.relative_to(ROOT).as_posix() for p in HERE.iterdir() if p.is_file()]
    names += ['scripts/places365_official_sit/slurm_sra_fast_ema_pilot.sh',
              'scripts/build_sra_fast_ema_pilot_upload.py', 'tests/test_sra_fast_ema_pilot.py']
    return {n:core.sha256(ROOT/n) for n in sorted(set(names))}


def configure():
    # Reuse audited cache/assets/precision/sampler, not its training policy.
    cfg, arrays, rows = original.configure()
    cfg['version'] = 'sra_fast_ema_1k_v1'
    cfg['alignment'] = dict(cfg['alignment'], ema_decay=core.EMA_DECAY,
        warmup=dict(updates=200, first_update_weight=0., update_200_weight=.2,
            formula='0.2*min((k-1)/199,1), k is one-based global optimizer update'))
    cfg['scope'] = ('Short-budget SRA adaptation on ImageNet-pretrained Places365 transfer; '
        'EMA0.99 plus 200-update warmup, NOT untouched official SRA or ImageNet400K reproduction')
    cfg['initialization_check'] = 'exact full student/teacher state including new Places365 class table after pretrained mapping'
    cfg['interpretation'] = ('Changes EMA and warmup together. Cannot attribute a quality change to EMA alone; '
        'high old EMA FID does not prove poor teacher features caused SRA regression. No FID target guaranteed.')
    cfg['sources'] = sources()
    return cfg, arrays, rows


def smoke(run, cfg, arrays, rows):
    path = run/'GPU_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old.get('signature') != core.signature(cfg) or old.get('status') != 'PASS':
            raise ValueError('Stale or failed GPU smoke')
        return
    results = []
    for arm in cfg['arms']:
        model, teacher, init = core.initialize(ROOT/cfg['initial_checkpoint'], 'cuda')
        opt = core.optimizer(model)
        before = model.final_layer.linear.weight.detach().clone()
        batches = [(torch.from_numpy(np.array(arrays['latents'][rows[:8]], copy=True)).cuda().float(),
                    torch.from_numpy(np.array(arrays['labels'][rows[:8]], copy=True)).cuda().long())]
        with core.attention_context('cuda'):
            values = [core.update(model, teacher, opt, batches, arm, step=k) for k in (1, 200)]
        if torch.equal(before, model.final_layer.linear.weight):
            raise ValueError('Smoke did not update velocity weights')
        results.append(dict(arm=arm, initialization=init, updates=values,
            teacher_tracking=core.tracking(model, teacher)))
        del model, teacher, opt, batches, before
        gc.collect()
        torch.cuda.empty_cache()
    if results[0]['initialization'] != results[1]['initialization']:
        raise ValueError('Arm initializations differ')
    ev.preflight(ROOT, cfg['evaluation'], decode=True)
    core.atomic_json(path, dict(status='PASS', signature=core.signature(cfg), results=results,
        scope='2 in-memory full-model updates: schedule endpoints k=1/200 plus VAE GPU decode; not 200 training steps or FID'))


def collect(run, cfg, status='INCOMPLETE', error=None):
    summary = dict(status=status, workflow_signature=core.signature(cfg), metrics={}, deltas={}, error=error,
        scope=cfg['scope'], primary=cfg['primary'], interpretation=cfg['interpretation'])
    for weights in ('model', 'ema'):
        for arm in cfg['arms']:
            done = run/'eval'/arm/weights/'DONE.json'
            if done.exists():
                value = ev.contract(ROOT, run, cfg, arm, weights)[-1]
                verified = ev._verified_done(done.parent, value)
                summary['metrics'][arm+'_'+weights] = json.loads(Path(verified['metrics']).read_text())
        base, sra = summary['metrics'].get('baseline_'+weights), summary['metrics'].get('sra_'+weights)
        if base is not None and sra is not None:
            summary['deltas'][weights] = {k:sra[k]-base[k] for k in ('fid','sfid','inception_score')}
    if status == 'COMPLETE' and len(summary['metrics']) != 4:
        raise ValueError('Cannot mark incomplete evaluation complete')
    core.atomic_json(run/'SUMMARY.json', summary)
    target = ROOT/'results'/(EVIDENCE_PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as tar:
        for path in sorted(run.rglob('*.json')):
            ev._inside(path, run)
            tar.add(path, arcname='run/'+path.relative_to(run).as_posix())
        for name, digest in cfg['sources'].items():
            if core.sha256(ROOT/name) != digest:
                raise ValueError('Source drift during experiment: '+name)
            tar.add(ROOT/name, arcname='source/'+name)
    temp.replace(target)
    latest = ROOT/'results'/(EVIDENCE_PREFIX+'_LATEST.json')
    core.atomic_json(latest, dict(status=status, archive=str(target), run=str(run),
        checkpoint_policy='All final/latest checkpoints and image samples retained; old official pilot untouched'))
    print('[status]', status, flush=True)
    print('[download]', target, flush=True)
    print('[download]', latest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all','precheck','smoke','train','eval','collect','train-worker'), default='all')
    parser.add_argument('--run-key', default=DEFAULT_KEY)
    parser.add_argument('--arm', choices=('baseline','sra'))
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', args.run_key):
        raise ValueError('Unsafe run key')
    run = ev._inside(ROOT/'results'/args.run_key, ROOT/'results')
    run.mkdir(parents=True, exist_ok=True)
    core.seed_all(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production stages require the server GPU; local tests use real tiny CPU models')
    worker = args.stage == 'train-worker'
    token = os.environ.get('SRA_FAST_EMA_PARENT')
    if worker and (token != str(os.getppid()) or args.arm is None):
        raise ValueError('train-worker must be launched by the locked master')
    with (original.null_lock() if worker else original.lock(run)):
        cfg, arrays, rows = configure()
        original.check_cfg(run, cfg)
        print('[protocol]', core.signature(cfg), 'train rows', len(rows), flush=True)
        try:
            if worker:
                core.train(ROOT, run, cfg, args.arm, arrays, rows)
                if configure()[0] != cfg:
                    raise ValueError('Training inputs/sources changed during run')
                return 0
            if args.stage in ('all','precheck','smoke','train'):
                ev.preflight(ROOT, cfg['evaluation'])
            if args.stage in ('all','smoke','train'):
                smoke(run, cfg, arrays, rows)
            if args.stage in ('all','train'):
                os.environ['SRA_FAST_EMA_PARENT'] = str(os.getpid())
                for arm in cfg['arms']:
                    original.call([sys.executable, HERE/'run.py', '--stage','train-worker', '--run-key',args.run_key, '--arm',arm])
            if args.stage in ('all','eval','collect'):
                inits = []
                for arm in cfg['arms']:
                    if not core.verified_training(run/'train'/arm, core.training_protocol(cfg, arm)):
                        raise ValueError('Training incomplete: '+arm)
                    inits.append(json.loads((run/'train'/arm/'metadata.json').read_text())['initialization'])
                if inits[0] != inits[1]:
                    raise ValueError('Comparison initializations differ')
            if args.stage in ('all','eval'):
                for weights in ('model','ema'):
                    for arm in cfg['arms']:
                        ev.evaluate(ROOT, run, cfg, arm, weights)
            complete = all((run/'eval'/arm/w/'DONE.json').exists() for arm in cfg['arms'] for w in ('model','ema'))
            if configure()[0] != cfg:
                raise ValueError('Workflow inputs/sources changed during run')
            collect(run, cfg, 'COMPLETE' if complete else 'INCOMPLETE')
        except Exception:
            collect(run, cfg, 'FAILED_RETAINED', traceback.format_exc())
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
