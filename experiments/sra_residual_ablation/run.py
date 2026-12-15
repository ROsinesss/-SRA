"""Two additive 1K residual-target ablations on the immutable SRA substrate."""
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
from experiments.sra_residual_target import run as previous
from experiments.sra_residual_ablation import core
from experiments.sra_residual_ablation.reference import verify_full_reference

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_residual_ablation_1k_v1'
REFERENCE = 'places365_sra_residual_target_1k_v1'
PREFIX = 'places365_sra_residual_ablation_evidence'
METRICS = ('fid', 'sfid', 'inception_score')
NEW_FILES = (
    'experiments/sra_residual_ablation/core.py',
    'experiments/sra_residual_ablation/moments.py',
    'experiments/sra_residual_ablation/reference.py',
    'experiments/sra_residual_ablation/run.py',
    'experiments/sra_residual_ablation/README.md',
    'experiments/sra_residual_ablation/requirements.txt',
    'experiments/sra_residual_ablation/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_residual_ablation.sh',
    'scripts/build_sra_residual_ablation_upload.py',
    'tests/test_sra_residual_ablation_core.py',
    'tests/test_sra_residual_ablation_reference.py',
    'tests/test_sra_residual_ablation_workflow.py',
)


def sources():
    deps = json.loads((HERE / 'PROJECT_SOURCES.json').read_text())['project_sources']
    for name, digest in deps.items():
        if base.sha256(ROOT / name) != digest:
            raise ValueError('Existing dependency changed: ' + name)
    return {name: base.sha256(ROOT / name) for name in sorted(set(deps) | set(NEW_FILES))}


def configure(reference_key=REFERENCE):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', reference_key):
        raise ValueError('Unsafe reference key')
    full, arrays, rows = previous.configure()
    receipt = verify_full_reference(ROOT, ROOT / 'results' / reference_key, full)
    cfg = copy.deepcopy(full)
    cfg.update(version='sra_residual_ablation_1k_v1', method='residual_target_ablation',
               steps=core.STEPS, arms=list(core.MODES), comparison=receipt,
               base_reference=full['comparison'], sources=sources())
    cfg['scope'] = 'Two NEW independently initialized 1K arms; reuse verified full768, baseline and SRA controls'
    cfg['interpretation'] = ('Top64 changes only residual spectral truncation with epsilon0.05 retained; '
        'residual_only changes only the post-residual transform to identity. Equal lambda is not '
        'equal target scale or gradient strength. No noise-purification or causal content claim.')
    cfg['serial_order'] = list(core.MODES)
    cfg['target_variants'] = {
        'top64': dict(top_k=64, whitening='symmetric Top64 soft ZCA; tail gain zero; epsilon0.05'),
        'residual_only': dict(top_k=None, whitening='none; identity after the same ridge residual'),
    }
    return cfg, arrays, rows


def arm_config(master, mode):
    if mode not in core.MODES:
        raise ValueError('Unknown ablation mode: ' + str(mode))
    cfg = copy.deepcopy(master)
    cfg.update(arms=[core.ARM], ablation_mode=mode, method='residual_' + mode + '_h2',
               master_workflow=base.signature(master))
    cfg['target'].update(ablation_mode=mode, **cfg['target_variants'][mode])
    return cfg


def statistics_summary(path):
    """Describe saved target covariance; not a teacher-content/causal test."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    stat = saved['statistics']
    ss, sd, dd, A, W = (stat[k].double() for k in ('ss', 'sd', 'dd', 'A', 'W'))
    dim = A.shape[0]
    if any(v.shape != (dim, dim) or not bool(torch.isfinite(v).all()) for v in (ss, sd, dd, A, W)):
        raise ValueError('Invalid final target statistics')
    residual = dd - sd.T @ A - A.T @ sd + A.T @ ss @ A
    residual = (residual + residual.T) / 2
    target = W.T @ residual @ W
    target = (target + target.T) / 2
    residual_values = torch.linalg.eigvalsh(residual)
    values = torch.linalg.eigvalsh(target)
    deep_trace = float(torch.trace(dd))
    residual_trace = float(residual_values.clamp_min(0).sum())
    if deep_trace <= 0 or residual_trace <= 0:
        raise ValueError('Degenerate final deep or residual covariance')
    tolerance = 1e-8 * max(float(residual_values.abs().max()), float(torch.trace(dd)) / dim, 1e-12)
    if float(residual_values.min()) < -tolerance or float(values.min()) < -tolerance:
        raise ValueError('Significantly negative final covariance eigenvalue')
    positive = values.clamp_min(0)
    total = float(positive.sum())
    p = positive / total if total > 0 else positive
    nonzero = p[p > 0]
    return dict(signature=saved['signature'], updates=stat['updates'],
        refresh_step=stat['refresh_step'], total_tokens=stat['total_tokens'], config=stat['config'],
        residual_cov_trace=float(torch.trace(residual)), deep_cov_trace=deep_trace,
        residual_trace_ratio=float(torch.trace(residual)) / deep_trace,
        transformed_cov_trace=total, transformed_per_channel_rms=(total / dim) ** .5,
        transformed_cov_effective_rank=float(torch.exp(-(nonzero * nonzero.log()).sum())) if total else 0.,
        transformed_numerical_rank=int((positive > max(float(positive.max()) * 1e-8, 1e-12)).sum()),
        transformed_eigen_min=float(values.min()), transformed_eigen_max=float(values.max()),
        residual_top64_variance_fraction=float(residual_values.clamp_min(0)[-min(64, dim):].sum()) / residual_trace,
        scope='Saved EMA-moment covariance for each separately trained teacher, not matched-input feature usage or generation causation')


def smoke(run, cfg, arrays, rows):
    path = run / 'GPU_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['status'] != 'PASS' or old['signature'] != base.signature(cfg):
            raise ValueError('Stale smoke')
        return
    model, teacher, init = fast.initialize(ROOT / cfg['initial_checkpoint'], 'cuda')
    if init != cfg['comparison']['initialization']:
        raise ValueError('Smoke initialization differs from fixed controls')
    opt = base.optimizer(model)
    stats = core.make_statistics(cfg, 'cuda')
    batches = [(torch.from_numpy(np.array(arrays['latents'][rows[:8]], copy=True)).cuda().float(),
                torch.from_numpy(np.array(arrays['labels'][rows[:8]], copy=True)).cuda().long())]
    before = model.final_layer.linear.weight.detach().clone()
    with base.attention_context('cuda'):
        values = [core.update(model, teacher, opt, batches, stats, k) for k in (1, 2, 3)]
    if torch.equal(before, model.final_layer.linear.weight) or not values[-1]['head_has_grad']:
        raise RuntimeError('Smoke did not update both backbone output and auxiliary head')
    if not stats.ready or stats.summary()['residual_trace'] <= 0.:
        raise RuntimeError('Degenerate smoke residual')
    result = dict(status='PASS', signature=base.signature(cfg), mode=cfg['ablation_mode'],
                  initialization=init, updates=values, statistics=stats.summary(),
                  scope='Three real full-model micro8 updates, not a 1K/FID reproduction')
    del model, teacher, opt, stats, batches, before
    gc.collect()
    torch.cuda.empty_cache()
    ev.preflight(ROOT, cfg['evaluation'], decode=True)
    base.atomic_json(path, result)


def execute(run, cfg, arrays, rows, stage):
    """One GPU, ordered arms; training workers isolate RNG/optimizer starts."""
    if stage not in ('all', 'precheck', 'smoke', 'train', 'eval', 'collect'):
        raise ValueError('Invalid stage')
    if stage in ('all', 'precheck', 'smoke', 'train'):
        ev.preflight(ROOT, cfg['evaluation'])
    for mode in core.MODES:
        child = ev._inside(run / mode, run)
        child.mkdir(exist_ok=True)
        child_cfg = arm_config(cfg, mode)
        original.check_cfg(child, child_cfg)
        print('[arm]', mode, 'stage=' + stage, flush=True)
        if stage in ('all', 'smoke', 'train'):
            # Smoke must not depend on work consumed by the preceding arm.
            base.seed_all(cfg['seed'])
            smoke(child, child_cfg, arrays, rows)
        if stage in ('all', 'train'):
            os.environ['SRA_ABLATION_PARENT'] = str(os.getpid())
            original.call([sys.executable, HERE / 'run.py', '--stage', 'train-worker',
                '--run-key', run.name, '--reference-key', Path(cfg['comparison']['reference_relative']).name,
                '--mode', mode])
        if stage in ('all', 'eval', 'collect'):
            if not base.verified_training(child / 'train' / core.ARM, core.training_protocol(child_cfg)):
                raise ValueError('Training incomplete: ' + mode)
        if stage in ('all', 'eval'):
            for weights in ('model', 'ema'):
                ev.evaluate(ROOT, child, child_cfg, core.ARM, weights)


def build_summary(run, cfg, status, error=None):
    metrics = copy.deepcopy(cfg['comparison']['metrics'])
    result = dict(status=status, error=error, workflow_signature=base.signature(cfg),
        primary=cfg['primary'], scope=cfg['scope'], interpretation=cfg['interpretation'],
        metrics=metrics, deltas={}, statistics={}, reference_verification=cfg['comparison'],
        base_reference=cfg['base_reference'])
    # Reference helper already verified this file against its training receipt.
    full_stat = ROOT / cfg['comparison']['reference_relative'] / 'train' / core.ARM / 'statistics.pt'
    result['statistics']['full768'] = statistics_summary(full_stat)
    for mode in core.MODES:
        child = run / mode
        child_cfg = arm_config(cfg, mode)
        for weights in ('model', 'ema'):
            folder = child / 'eval' / core.ARM / weights
            if (folder / 'DONE.json').exists():
                value = ev.contract(ROOT, child, child_cfg, core.ARM, weights)[-1]
                done = ev._verified_done(folder, value)
                metric = json.loads(Path(done['metrics']).read_text())
                metrics[mode + '_' + weights] = metric
        path = child / 'train' / core.ARM / 'statistics.pt'
        if path.exists():
            # Only summarize a completed, receipt-linked training statistics file.
            done_path = path.parent / 'TRAIN_DONE.json'
            if done_path.exists():
                done = json.loads(done_path.read_text())
                expected = base.signature(core.training_protocol(child_cfg))
                if done['signature'] != expected or done['step'] != core.STEPS:
                    raise ValueError('Stale target statistics identity: ' + mode)
                if base.sha256(path) != done['files']['statistics.pt']:
                    raise ValueError('Target statistics changed: ' + mode)
                result['statistics'][mode] = statistics_summary(path)
                if result['statistics'][mode]['signature'] != expected:
                    raise ValueError('Target statistics signature differs: ' + mode)
    for weights in ('model', 'ema'):
        pairs = {}
        # residual is the existing full768 condition; never re-label it as a new run.
        for new in core.MODES:
            if new + '_' + weights in metrics:
                for control in ('baseline', 'sra', 'residual'):
                    pairs[new + '_minus_' + control] = {
                        k: metrics[new + '_' + weights][k] - metrics[control + '_' + weights][k] for k in METRICS}
        if all(mode + '_' + weights in metrics for mode in core.MODES):
            pairs['top64_minus_residual_only'] = {
                k: metrics['top64_' + weights][k] - metrics['residual_only_' + weights][k] for k in METRICS}
        result['deltas'][weights] = pairs
    if status == 'COMPLETE' and (len(metrics) != 10 or set(result['statistics']) != {'full768', *core.MODES}):
        raise ValueError('Missing raw/EMA metrics or final target statistics')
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
                raise ValueError('Duplicate archive member: ' + name)
            if digest and base.sha256(path) != digest:
                raise ValueError('Changed archive input: ' + str(path))
            archive.add(path, arcname=name)
            included.add(name)
        for path in sorted(run.rglob('*.json')):
            ev._inside(path, run)
            add(path, 'run/' + path.relative_to(run).as_posix())
        for mode in core.MODES:
            path = run / mode / 'train' / core.ARM / 'statistics.pt'
            if path.exists():
                ev._inside(path, run)
                add(path, 'run/' + path.relative_to(run).as_posix())
        for tag, receipt in (('full768', cfg['comparison']), ('base', cfg['base_reference'])):
            ref_root = ROOT / receipt['reference_relative']
            for name, digest in receipt['files'].items():
                path = ev._inside(ROOT / name, ref_root)
                add(path, 'reference/' + tag + '/' + path.relative_to(ref_root).as_posix(), digest)
        for name, digest in cfg['sources'].items():
            add(ROOT / name, 'source/' + name, digest)
    temp.replace(target)
    latest = ROOT / 'results' / (PREFIX + '_LATEST.json')
    base.atomic_json(latest, dict(status=status, archive=str(target), run=str(run),
        policy='Two new independent1K arms; final/latest/statistics/raw+EMA samples retained; no old writes or cleanup'))
    print('[status]', status, flush=True)
    print('[download]', target, flush=True)
    print('[download]', latest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'precheck', 'smoke', 'train', 'eval', 'collect', 'train-worker'), default='all')
    parser.add_argument('--run-key', default=KEY)
    parser.add_argument('--reference-key', default=REFERENCE)
    parser.add_argument('--mode', choices=core.MODES)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', args.run_key):
        raise ValueError('Unsafe run key')
    if args.run_key in (args.reference_key, 'places365_sra_fast_ema_1k_v1'):
        raise ValueError('Run key collides with immutable reference')
    worker = args.stage == 'train-worker'
    if worker and (not args.mode or os.environ.get('SRA_ABLATION_PARENT') != str(os.getppid())):
        raise ValueError('Worker must be launched by the locked parent')
    if not worker and args.mode is not None:
        raise ValueError('--mode is reserved for the serialized training worker')
    run = ev._inside(ROOT / 'results' / args.run_key, ROOT / 'results')
    run.mkdir(parents=True, exist_ok=True)
    base.seed_all(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production stages require the offline server GPU; use tests for CPU smoke')
    with (original.null_lock() if worker else original.lock(run)):
        cfg, arrays, rows = configure(args.reference_key)
        original.check_cfg(run, cfg)
        print('[protocol]', base.signature(cfg), 'Top64 -> residual-only; old full768/control metrics reused', flush=True)
        if worker:
            child = ev._inside(run / args.mode, run)
            child.mkdir(exist_ok=True)
            child_cfg = arm_config(cfg, args.mode)
            original.check_cfg(child, child_cfg)
            core.train(ROOT, child, child_cfg, arrays, rows)
            if configure(args.reference_key)[0] != cfg:
                raise ValueError('Inputs/reference/source changed during training')
            return 0
        try:
            execute(run, cfg, arrays, rows, args.stage)
            if configure(args.reference_key)[0] != cfg:
                raise ValueError('Inputs/reference/source changed during experiment')
            complete = all((run / mode / 'eval' / core.ARM / w / 'DONE.json').exists()
                           for mode in core.MODES for w in ('model', 'ema'))
            collect(run, cfg, 'COMPLETE' if complete else 'INCOMPLETE')
        except Exception:
            error = traceback.format_exc()
            # Preserve the original diagnostic even if changed inputs prevent collection.
            try:
                collect(run, cfg, 'FAILED_RETAINED', error)
            except Exception:
                base.atomic_json(run / 'FAILURE.json', dict(status='FAILED_RETAINED', error=error,
                    collection_error=traceback.format_exc(), policy='all files retained; no deletion'))
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
