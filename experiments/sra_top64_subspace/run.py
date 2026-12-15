"""One new Top64 alignment run without penalizing student nullspace output."""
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
from experiments.sra_official_pilot import core as base, evaluate as ev, run as original
from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_residual_ablation import run as previous
from experiments.sra_top64_subspace import core
from experiments.sra_top64_subspace.reference import verify_top64_reference

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_top64_subspace_1k_v1'
REFERENCE = 'places365_sra_residual_ablation_1k_v1'
PREFIX = 'places365_sra_top64_subspace_evidence'
METRICS = ('fid', 'sfid', 'inception_score')
NEW_FILES = (
    'experiments/sra_top64_subspace/core.py',
    'experiments/sra_top64_subspace/moments.py',
    'experiments/sra_top64_subspace/reference.py',
    'experiments/sra_top64_subspace/run.py',
    'experiments/sra_top64_subspace/README.md',
    'experiments/sra_top64_subspace/requirements.txt',
    'experiments/sra_top64_subspace/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_top64_subspace.sh',
    'scripts/build_sra_top64_subspace_upload.py',
    'tests/test_sra_top64_subspace_core.py',
    'tests/test_sra_top64_subspace_reference.py',
    'tests/test_sra_top64_subspace_workflow.py',
)


def sources():
    deps = json.loads((HERE / 'PROJECT_SOURCES.json').read_text())['project_sources']
    for name, digest in deps.items():
        if base.sha256(ROOT / name) != digest:
            raise ValueError('Existing dependency changed: ' + name)
    return {name: base.sha256(ROOT / name) for name in sorted(set(deps) | set(NEW_FILES))}


def compose_config(master, receipt, new_sources):
    cfg = previous.arm_config(master, 'top64')
    cfg.update(version='sra_top64_subspace_1k_v1', method='top64_subspace_only_h2',
        comparison=copy.deepcopy(receipt), sources=copy.deepcopy(new_sources),
        context_references=dict(full768=copy.deepcopy(master['comparison']),
                                base=copy.deepcopy(master['base_reference'])))
    cfg['student_projection'] = dict(
        type='orthogonal retained Top64 subspace in original768 coordinates',
        formula='SmoothL1(P(h) Q, T768)', loss='smooth_l1', beta=.05,
        reduction='mean over B*N*768', dimension=768, scale_multiplier=1.,
        nullspace_penalty=False,
        refresh='same previous completed transform as teacher target')
    cfg['scope'] = 'ONE new independently initialized1K arm; primary matched comparison to the verified existing Top64 run'
    cfg['interpretation'] = ('Project ONLY student auxiliary prediction onto retained Top64 subspace before '
        'the unchanged ambient768 Smooth-L1. Head, teacher target, beta, mean denominator and lambda remain unchanged. '
        'No compact PCA coordinates, head compression, extra normalization or12x rescaling. '
        'Tests nullspace penalty, not a guarantee of useful semantic content or improved FID.')
    return cfg


def configure(reference_key=REFERENCE):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', reference_key):
        raise ValueError('Unsafe reference key')
    old, arrays, rows = previous.configure()
    receipt = verify_top64_reference(ROOT, ROOT / 'results' / reference_key, old)
    return compose_config(old, receipt, sources()), arrays, rows


def projection_summary(state):
    """Check stored Q without changing teacher transforms or loading models."""
    Q, W = state['Q'], state['W']
    dim = state['config']['dim']
    if any(not isinstance(x, torch.Tensor) or x.shape != (dim, dim)
           or x.dtype != torch.float64 or not bool(torch.isfinite(x).all()) for x in (Q, W)):
        raise ValueError('Invalid saved subspace projector')
    symmetry = float((Q-Q.T).abs().max())
    idempotence = float((Q@Q-Q).abs().max())
    support = float((Q@W-W).abs().max())
    rank = int((torch.linalg.eigvalsh((Q+Q.T)/2) > .5).sum())
    expected = min(64, dim) if state['ready'] else 0
    if max(symmetry, idempotence, support) > 1e-7 or rank != expected:
        raise ValueError('Q is not the retained teacher subspace projector')
    return dict(rank=rank, symmetry_max_abs=symmetry, idempotence_max_abs=idempotence,
                teacher_support_max_abs=support,
                scope='Stored FP64 projector geometry; real FP32 training has ordinary rounding')


def smoke(run, cfg, arrays, rows):
    path = run / 'GPU_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['status'] != 'PASS' or old['signature'] != base.signature(cfg):
            raise ValueError('Stale smoke')
        return
    model, teacher, init = fast.initialize(ROOT / cfg['initial_checkpoint'], 'cuda')
    if init != cfg['comparison']['initialization']:
        raise ValueError('Smoke initialization differs from fixed Top64 control')
    opt, stats = base.optimizer(model), core.make_statistics(cfg, 'cuda')
    batches = [(torch.from_numpy(np.array(arrays['latents'][rows[:8]], copy=True)).cuda().float(),
                torch.from_numpy(np.array(arrays['labels'][rows[:8]], copy=True)).cuda().long())]
    before = model.final_layer.linear.weight.detach().clone()
    with base.attention_context('cuda'):
        values = [core.update(model, teacher, opt, batches, stats, k) for k in (1, 2, 3)]
    if torch.equal(before, model.final_layer.linear.weight) or not values[-1]['head_has_grad']:
        raise RuntimeError('Smoke did not exercise both backbone and subspace alignment')
    projection = projection_summary(stats.state_dict())
    if projection['rank'] != 64:
        raise RuntimeError('Production smoke must retain exactly64 directions')
    result = dict(status='PASS', signature=base.signature(cfg), initialization=init,
        updates=values, statistics=stats.summary(), projection=projection,
        scope='Three real full-model micro8 updates plus VAE decode, not1K or FID')
    del model, teacher, opt, stats, batches, before
    gc.collect()
    torch.cuda.empty_cache()
    ev.preflight(ROOT, cfg['evaluation'], decode=True)
    base.atomic_json(path, result)


def execute(run, cfg, arrays, rows, stage):
    if stage not in ('all', 'precheck', 'smoke', 'train', 'eval', 'collect'):
        raise ValueError('Unknown stage')
    if stage in ('all', 'precheck', 'smoke', 'train'):
        ev.preflight(ROOT, cfg['evaluation'])
    if stage in ('all', 'smoke', 'train'):
        base.seed_all(cfg['seed'])
        smoke(run, cfg, arrays, rows)
    if stage in ('all', 'train'):
        os.environ['SRA_SUBSPACE_PARENT'] = str(os.getpid())
        original.call([sys.executable, HERE / 'run.py', '--stage', 'train-worker',
            '--run-key', run.name, '--reference-key', Path(cfg['comparison']['reference_relative']).name])
    if stage in ('all', 'eval', 'collect'):
        if not base.verified_training(run / 'train' / core.ARM, core.training_protocol(cfg)):
            raise ValueError('New subspace-only training is incomplete')
    if stage in ('all', 'eval'):
        for weights in ('model', 'ema'):
            ev.evaluate(ROOT, run, cfg, core.ARM, weights)


def build_summary(run, cfg, status, error=None):
    metrics = copy.deepcopy(cfg['comparison']['metrics'])
    result = dict(status=status, error=error, workflow_signature=base.signature(cfg),
        primary='subspace_model versus top64_model; paired EMA secondary; baseline/full768 contextual controls',
        scope=cfg['scope'], interpretation=cfg['interpretation'], metrics=metrics, deltas={},
        reference_verification=cfg['comparison'], context_references=cfg['context_references'])
    for weights in ('model', 'ema'):
        folder = run / 'eval' / core.ARM / weights
        if (folder / 'DONE.json').exists():
            expected = ev.contract(ROOT, run, cfg, core.ARM, weights)[-1]
            done = ev._verified_done(folder, expected)
            metrics['subspace_' + weights] = json.loads(Path(done['metrics']).read_text())
            result['deltas'][weights] = {
                'subspace_minus_' + arm: {key: metrics['subspace_' + weights][key] - metrics[arm + '_' + weights][key]
                                        for key in METRICS}
                for arm in ('top64', 'baseline', 'residual', 'sra')}
    stat_path = run / 'train' / core.ARM / 'statistics.pt'
    result['statistics'] = {}
    if stat_path.exists() and (stat_path.parent / 'TRAIN_DONE.json').exists():
        done = json.loads((stat_path.parent / 'TRAIN_DONE.json').read_text())
        sig = base.signature(core.training_protocol(cfg))
        if done['signature'] != sig or done['step'] != core.STEPS or base.sha256(stat_path) != done['files']['statistics.pt']:
            raise ValueError('Stale/changed subspace statistics')
        saved = torch.load(stat_path, map_location='cpu', weights_only=True)
        if saved['signature'] != sig:
            raise ValueError('Subspace statistics identity differs')
        result['projection'] = projection_summary(saved['statistics'])
        result['statistics']['subspace'] = previous.statistics_summary(stat_path)
    old_top = ROOT / cfg['comparison']['reference_relative'] / 'top64' / 'train' / core.ARM / 'statistics.pt'
    old_full = ROOT / cfg['context_references']['full768']['reference_relative'] / 'train' / core.ARM / 'statistics.pt'
    result['statistics']['top64'] = previous.statistics_summary(old_top)
    result['statistics']['full768'] = previous.statistics_summary(old_full)
    if status == 'COMPLETE' and (len(metrics) != 10 or 'projection' not in result or
                                 set(result['statistics']) != {'subspace', 'top64', 'full768'}):
        raise ValueError('Missing subspace raw/EMA metrics or final projector statistics')
    return result


def collect(run, cfg, status, error=None):
    result = build_summary(run, cfg, status, error)
    base.atomic_json(run / 'SUMMARY.json', result)
    target = ROOT / 'results' / (PREFIX + '_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.tar.gz')
    temp = target.with_suffix('.tmp')
    included = set()
    with tarfile.open(temp, 'w:gz') as archive:
        def add(path, name, digest=None):
            if name in included:
                raise ValueError('Duplicate archive name: ' + name)
            if digest and base.sha256(path) != digest:
                raise ValueError('Changed archive input: ' + str(path))
            archive.add(path, arcname=name)
            included.add(name)
        for path in sorted(run.rglob('*.json')):
            ev._inside(path, run)
            add(path, 'run/' + path.relative_to(run).as_posix())
        path = run / 'train' / core.ARM / 'statistics.pt'
        if path.exists():
            ev._inside(path, run)
            add(path, 'run/train/' + core.ARM + '/statistics.pt')
        receipts = dict(top64=cfg['comparison'], **cfg['context_references'])
        for tag, receipt in receipts.items():
            root = ROOT / receipt['reference_relative']
            for name, digest in receipt['files'].items():
                path = ev._inside(ROOT / name, root)
                add(path, 'reference/' + tag + '/' + path.relative_to(root).as_posix(), digest)
        for name, digest in cfg['sources'].items():
            add(ROOT / name, 'source/' + name, digest)
    temp.replace(target)
    latest = ROOT / 'results' / (PREFIX + '_LATEST.json')
    base.atomic_json(latest, dict(status=status, archive=str(target), run=str(run),
        policy='One new1K arm; final/latest/statistics(Q included)/raw+EMA samples retained; all old files read-only'))
    print('[status]', status, flush=True)
    print('[download]', target, flush=True)
    print('[download]', latest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'precheck', 'smoke', 'train', 'eval', 'collect', 'train-worker'), default='all')
    parser.add_argument('--run-key', default=KEY)
    parser.add_argument('--reference-key', default=REFERENCE)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', args.run_key):
        raise ValueError('Unsafe run key')
    if args.run_key in (args.reference_key, 'places365_sra_residual_target_1k_v1', 'places365_sra_fast_ema_1k_v1'):
        raise ValueError('Run key collides with immutable controls')
    worker = args.stage == 'train-worker'
    if worker and os.environ.get('SRA_SUBSPACE_PARENT') != str(os.getppid()):
        raise ValueError('Worker must be launched by the locked parent')
    run = ev._inside(ROOT / 'results' / args.run_key, ROOT / 'results')
    run.mkdir(parents=True, exist_ok=True)
    base.seed_all(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production requires the offline server GPU; CPU paths are covered by tests')
    with (original.null_lock() if worker else original.lock(run)):
        cfg, arrays, rows = configure(args.reference_key)
        original.check_cfg(run, cfg)
        print('[protocol]', base.signature(cfg), 'one new1K arm, projected student, unchanged768 mean/head/target', flush=True)
        if worker:
            core.train(ROOT, run, cfg, arrays, rows)
            if configure(args.reference_key)[0] != cfg:
                raise ValueError('Inputs/reference/source changed during training')
            return 0
        try:
            execute(run, cfg, arrays, rows, args.stage)
            if configure(args.reference_key)[0] != cfg:
                raise ValueError('Inputs/reference/source changed')
            complete = all((run / 'eval' / core.ARM / weights / 'DONE.json').exists() for weights in ('model', 'ema'))
            collect(run, cfg, 'COMPLETE' if complete else 'INCOMPLETE')
        except Exception:
            error = traceback.format_exc()
            try:
                collect(run, cfg, 'FAILED_RETAINED', error)
            except Exception:
                base.atomic_json(run / 'FAILURE.json', dict(status='FAILED_RETAINED', error=error,
                    collection_error=traceback.format_exc(), policy='all files retained; no deletion'))
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
