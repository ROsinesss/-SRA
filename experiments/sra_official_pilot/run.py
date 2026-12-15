"""Offline single-seed official SRA versus a newly trained matched baseline."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import argparse
from contextlib import contextmanager
import datetime
import gc
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sra_official_pilot import core, evaluate as ev
from scripts.places365_official_sit.geometry_pilot import load_paired
from scripts.places365_official_sit.mechanism_pilot import split_rows

HERE = Path(__file__).resolve().parent
DEFAULT_KEY = 'places365_sra_official_1k_v1'


def sources():
    manifest = json.loads((HERE/'PROJECT_SOURCES.json').read_text())
    names = list(manifest['project_sources'])
    for name, digest in manifest['project_sources'].items():
        if core.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    names += [p.relative_to(ROOT).as_posix() for p in HERE.iterdir() if p.is_file()]
    names += ['scripts/places365_official_sit/slurm_sra_official_pilot.sh']
    names += ['experiments/sra_numeric_parity/vendor/'+n
              for n in ('sit.py', 'loss.py', 'train.py', 'ORIGIN.json', 'LICENSE')]
    return {n:core.sha256(ROOT/n) for n in sorted(set(names))}


def environment():
    return dict(python=sys.version, platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in
            ('torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'PyYAML', 'diffusers', 'tensorflow', 'scipy')},
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def configure():
    arrays, meta = load_paired(ROOT/'data/places365_geometry_pilot_spc64', verify_hashes=True)
    split = split_rows(arrays)
    if len(split['train']) != 40880 or len(split['valid']) != 5840:
        raise ValueError('Unexpected paired-cache split')
    checkpoint = ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'
    if core.sha256(checkpoint) != core.INIT_HASH:
        raise ValueError('Pretrained checkpoint differs from the audited checkpoint')
    _, _, assets = ev.inputs(ROOT)
    cfg = dict(version='official_sra_1k_v1', seed=0, steps=1000,
        arms=['baseline', 'sra'], official_commit=core.COMMIT,
        initial_checkpoint=checkpoint.relative_to(ROOT).as_posix(), initial_sha256=core.INIT_HASH,
        cache=dict(path='data/places365_geometry_pilot_spc64', manifest=meta,
            split_seed=1729, train_rows=40880, valid_rows=5840,
            train_row_sha256=__import__('hashlib').sha256(split['train'].tobytes()).hexdigest()),
        optimizer=dict(name='AdamW', lr=1e-4, clip=1., betas=[.9,.999], eps=1e-8,
            weight_decay=0., foreach=False, global_batch=256, micro_batch=8, accumulation=32),
        alignment=dict(student_ad=3, teacher_ad=8, student_zero_based_h=2, teacher_zero_based_h=7,
            type='sml1', beta=.05, coefficient=.2, ema_decay=.9999,
            teacher_sigma='clamp(sigma-.2*U,0,1)', warmup=None, gating=None),
        clock='unmodified SRALoss sigma data-to-noise, wrapper r=1-sigma, v_sigma=-v_r',
        precision='FP32 TF32-off deterministic math-SDPA; no Accelerate/mixed precision',
        baseline='same official SRALoss RNG/diagnostic forwards, backward FM only, head grads None',
        evaluation=dict(ev.DEFAULTS), evaluation_inputs=assets,
        primary='model (raw) vs model; ema vs ema secondary; one 10K sampling seed42',
        scope='ImageNet-pretrained transfer on fixed Places365 VAE-latent subset, NOT ImageNet400K reproduction',
        sources=sources(), environment=environment())
    return cfg, arrays, split['train']


def check_cfg(run, cfg):
    path = run/'PROTOCOL.json'
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError('Run inputs, source or environment changed. Use a new --run-key, never overwrite.')
    else:
        unexpected = [p.name for p in run.iterdir() if p.name != '.lock']
        if unexpected:
            raise ValueError('Unowned nonempty output directory: '+str(unexpected))
        core.atomic_json(path, cfg)


@contextmanager
def lock(run):
    """One writer per run; nested worker is serialized by its parent process."""
    if sys.platform == 'win32':
        raise RuntimeError('Production stages run on the Linux server; use tests for the local CPU smoke')
    import fcntl
    with (run/'.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def call(args):
    print('[command]', subprocess.list2cmdline([str(v) for v in args]), flush=True)
    subprocess.run([str(v) for v in args], cwd=ROOT, check=True)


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
        # Match the production microbatch to expose activation OOM before 1K.
        batches = [(torch.from_numpy(np.array(arrays['latents'][rows[:8]], copy=True)).cuda().float(),
                    torch.from_numpy(np.array(arrays['labels'][rows[:8]], copy=True)).cuda().long())]
        with core.attention_context('cuda'):
            values = [core.update(model, teacher, opt, batches, arm) for _ in range(2)]
        if torch.equal(before, model.final_layer.linear.weight):
            raise ValueError('Smoke did not update velocity weights')
        results.append(dict(arm=arm, initialization=init, updates=values))
        del model, teacher, opt, batches, before
        gc.collect()
        torch.cuda.empty_cache()
    if results[0]['initialization'] != results[1]['initialization']:
        raise ValueError('Arm initializations differ')
    ev.preflight(ROOT, cfg['evaluation'], decode=True)
    core.atomic_json(path, dict(status='PASS', signature=core.signature(cfg), results=results,
        scope='2 in-memory updates per real full-size arm plus local VAE decode, not 1000-step/FID validation'))


def collect(run, cfg, status='INCOMPLETE', error=None):
    """Small, auditable evidence only. Keep all server weights and image files."""
    summary = dict(status=status, workflow_signature=core.signature(cfg), metrics={}, deltas={}, error=error,
        scope=cfg['scope'], primary=cfg['primary'])
    for weights in ('model', 'ema'):
        for arm in cfg['arms']:
            done = run/'eval'/arm/weights/'DONE.json'
            if done.exists():
                # Recompute contract, not merely a convenient JSON found at path.
                value = ev.contract(ROOT, run, cfg, arm, weights)[-1]
                verified = ev._verified_done(done.parent, value)
                summary['metrics'][arm+'_'+weights] = json.loads(Path(verified['metrics']).read_text())
        base = summary['metrics'].get('baseline_'+weights)
        treatment = summary['metrics'].get('sra_'+weights)
        if base is not None and treatment is not None:
            summary['deltas'][weights] = {k:treatment[k]-base[k] for k in ('fid', 'sfid', 'inception_score')}
    if status == 'COMPLETE' and len(summary['metrics']) != 4:
        raise ValueError('Cannot mark incomplete evaluation complete')
    core.atomic_json(run/'SUMMARY.json', summary)
    target = ROOT/'results'/('places365_sra_official_pilot_evidence_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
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
    core.atomic_json(ROOT/'results/places365_sra_official_pilot_evidence_LATEST.json',
        dict(status=status, archive=str(target), run=str(run), checkpoint_policy='all final/latest checkpoints retained on server'))
    print('[status]', status, flush=True)
    print('[download]', target, flush=True)
    print('[download]', ROOT/'results/places365_sra_official_pilot_evidence_LATEST.json', flush=True)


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
        raise RuntimeError('Production stage requires the server GPU; run local unittest smoke separately')
    # The master holds the run lock through each child lifetime. Worker token
    # is inherited only by direct subprocesses of this invocation.
    worker = args.stage == 'train-worker'
    token = os.environ.get('SRA_PILOT_PARENT')
    if worker and (token != str(os.getppid()) or args.arm is None):
        raise ValueError('train-worker must be launched by the locked master')
    with (null_lock() if worker else lock(run)):
        cfg, arrays, rows = configure()
        check_cfg(run, cfg)
        print('[protocol]', core.signature(cfg), 'train rows', len(rows), flush=True)
        try:
            if worker:
                core.train(ROOT, run, cfg, args.arm, arrays, rows)
                if configure()[0] != cfg:
                    raise ValueError('Training inputs/sources changed during the run')
                return 0
            if args.stage in ('all','precheck','smoke','train'):
                ev.preflight(ROOT, cfg['evaluation'])
            if args.stage in ('all','smoke','train'):
                smoke(run, cfg, arrays, rows)
            if args.stage in ('all','train'):
                os.environ['SRA_PILOT_PARENT'] = str(os.getpid())
                for arm in cfg['arms']:
                    call([sys.executable, HERE/'run.py', '--stage', 'train-worker', '--run-key', args.run_key, '--arm', arm])
            if args.stage in ('all','eval','collect'):
                inits = []
                for arm in cfg['arms']:
                    protocol = dict(workflow=core.signature(cfg), arm=arm, steps=1000,
                        auxiliary_weight=.2 if arm == 'sra' else 0.)
                    if not core.verified_training(run/'train'/arm, protocol):
                        raise ValueError('Training incomplete: '+arm)
                    inits.append(json.loads((run/'train'/arm/'metadata.json').read_text())['initialization'])
                if inits[0] != inits[1]:
                    raise ValueError('Final comparison initializations differ')
            if args.stage in ('all','eval'):
                # Raw primary evaluated first; four separate paired evaluations.
                for weights in ('model','ema'):
                    for arm in cfg['arms']:
                        ev.evaluate(ROOT, run, cfg, arm, weights)
            complete = all((run/'eval'/arm/w/'DONE.json').exists() for arm in cfg['arms'] for w in ('model','ema'))
            if configure()[0] != cfg:
                raise ValueError('Workflow inputs/sources changed during the run')
            collect(run, cfg, 'COMPLETE' if complete else 'INCOMPLETE')
        except Exception:
            collect(run, cfg, 'FAILED_RETAINED', traceback.format_exc())
            raise
    return 0


@contextmanager
def null_lock():
    yield


if __name__ == '__main__':
    raise SystemExit(main())
