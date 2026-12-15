"""Offline Top64 residual soft-ZCA: exact1K ->3K ->5K with cosine alignment decay."""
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
from experiments.sra_residual_ablation import core as oldcore, run as previous
from experiments.sra_top64_cosine_5k import core
from experiments.sra_top64_cosine_5k.reference import verify_controls

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_top64_cosine_5k_v1'
PREFIX = 'places365_sra_top64_cosine_5k_evidence'
MILESTONES = (3000, 5000)
METRICS = ('fid', 'sfid', 'inception_score')
NEW_FILES = (
    'experiments/sra_top64_cosine_5k/core.py',
    'experiments/sra_top64_cosine_5k/reference.py',
    'experiments/sra_top64_cosine_5k/run.py',
    'experiments/sra_top64_cosine_5k/README.md',
    'experiments/sra_top64_cosine_5k/requirements.txt',
    'experiments/sra_top64_cosine_5k/ACCEPTED_REFERENCES.json',
    'experiments/sra_top64_cosine_5k/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_top64_cosine_5k.sh',
    'scripts/places365_official_sit/submit_sra_top64_cosine_5k.sh',
    'scripts/build_sra_top64_cosine_5k_upload.py',
    'tests/test_sra_top64_cosine_5k_core.py',
    'tests/test_sra_top64_cosine_5k_reference.py',
    'tests/test_sra_top64_cosine_5k_workflow.py',
)


def sources():
    deps = json.loads((HERE/'PROJECT_SOURCES.json').read_text())['project_sources']
    for name, digest in deps.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    return {name: base.sha256(ROOT/name) for name in sorted(set(deps)|set(NEW_FILES))}


def compose_config(receipt, new_sources):
    cfg = copy.deepcopy(receipt['top64_config'])
    cfg.update(version='sra_top64_cosine_5k_v1', steps=5000, milestones=list(MILESTONES),
        arms=['sra'], comparison=copy.deepcopy(receipt),
        reference_protocol=copy.deepcopy(receipt['top64_config']),
        sources=copy.deepcopy(new_sources),
        alignment_schedule=dict(kind='cosine', start_step=1000, end_step=5000,
                                max_weight=.2, min_weight=0.),
        scope='Original Top64 residual soft-ZCA full-state continuation; reuse matched baseline/SRA3K5K evidence',
        interpretation='Only the future alignment coefficient changes: .2 at1000, .1 at3000,0 at5000. '
            'Raw versus raw primary, paired EMA secondary. No non-decaying Top643K5K control exists; '
            'this pilot cannot isolate the contribution of cosine decay or prove late-stage locking.')
    return cfg


def configure():
    old, arrays, rows = previous.configure()
    receipt = verify_controls(ROOT, old)
    return compose_config(receipt, sources()), arrays, rows


def stage_config(master, target, prior_cfg=None, prior_receipt=None):
    if target not in MILESTONES:
        raise ValueError('Only global3000 and5000 are approved')
    init = master['comparison']['top64']['initialization']
    if target == 3000:
        if prior_cfg is not None or prior_receipt is not None:
            raise ValueError('3000 must branch directly from the verified1000 Top64 source')
        old = master['comparison']['top64']['resume_sources']['sra']
        resume = {'sra': dict(relative=old['relative'], latest_sha256=old['sha256'],
            signature=old['signature'], initialization=copy.deepcopy(init))}
    else:
        if prior_cfg != stage_config(master, 3000) or prior_receipt is None:
            raise ValueError('5000 requires the matching completed3000 continuation')
        if set(prior_receipt) != {'sra'}:
            raise ValueError('3000 source arms are incomplete')
        resume = copy.deepcopy(prior_receipt)
        if (resume['sra']['signature'] != base.signature(core.training_protocol(prior_cfg, 'sra'))
                or resume['sra']['initialization'] != init):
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
    done = base.verified_training(child/'train'/'sra', core.training_protocol(cfg, 'sra'))
    if not done or done.get('step') != target:
        raise ValueError('Milestone training incomplete: sra')
    if require_evaluation:
        for weights in ('model', 'ema'):
            value = ev.contract(ROOT, child, cfg, 'sra', weights)[-1]
            if ev._verified_done(child/'eval'/'sra'/weights, value) is None:
                raise ValueError('Milestone evaluation incomplete: sra/'+weights)
    return True


def prior_sources(run, master, require_evaluation=True):
    cfg = stage_config(master, 3000)
    verified_stage(run, cfg, 3000, require_evaluation)
    folder = child_dir(run, 3000)/'train'/'sra'
    done = json.loads((folder/'TRAIN_DONE.json').read_text())
    meta = json.loads((folder/'metadata.json').read_text())
    receipt = {'sra': dict(relative=(folder/'latest.pt').relative_to(ROOT).as_posix(),
        latest_sha256=done['files']['latest.pt'], signature=meta['signature'],
        initialization=meta['initialization'])}
    return cfg, receipt


def resolved_stage(run, master, target, require_evaluation=True):
    if target == 3000:
        return stage_config(master, target), None
    prior, receipt = prior_sources(run, master, require_evaluation)
    return stage_config(master, target, prior, receipt), prior


def source_protocol(master, stage, arm='sra', prior=None):
    if arm != 'sra':
        raise ValueError('Only Top64 uses the legacy sra evaluator slot')
    return (oldcore.training_protocol(master['reference_protocol'])
            if stage['milestone'] == 3000 else core.training_protocol(prior, arm))


def smoke(child, cfg, master, prior, arrays, rows):
    path = child/'GPU_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old.get('status') != 'PASS' or old.get('signature') != base.signature(cfg):
            raise ValueError('Stale Top64 continuation GPU smoke')
        return
    model, teacher, init = core.initialize(ROOT/cfg['initial_checkpoint'], 'cuda')
    opt = core.optimizer(model)
    sampler = core.legacy.ShuffledMemmapSampler(len(rows), cfg['seed'])
    stats = core.make_statistics(cfg, 'cuda')
    source = cfg['continuation']['sources']['sra']
    step = core.load_for_continuation(ROOT, cfg, 'sra', model, teacher, opt, sampler,
        ROOT/source['relative'], source_protocol(master, cfg, 'sra', prior), init, stats)
    before = model.final_layer.linear.weight.detach().clone()
    ids = rows[sampler.next_indices(256)[:8]]
    batches = [(torch.from_numpy(np.array(arrays['latents'][ids], copy=True)).cuda().float(),
                torch.from_numpy(np.array(arrays['labels'][ids], copy=True)).cuda().long())]
    with core.attention_context('cuda'):
        values = core.update(model, teacher, opt, batches, stats, step+1)
    if torch.equal(before, model.final_layer.linear.weight) or not values['head_has_grad']:
        raise ValueError('Top64 continuation smoke did not update velocity/head weights')
    result = dict(status='PASS', signature=base.signature(cfg), restored_step=step,
        initialization=init, update=values, statistics=stats.summary(),
        scope='One micro8 update after complete source restore, including online A/W/moments; '
              'not persisted into source or production; production worker restores source RNG again')
    del model, teacher, opt, sampler, stats, batches, before
    gc.collect()
    torch.cuda.empty_cache()
    ev.preflight(ROOT, cfg['evaluation'], decode=True)
    base.atomic_json(path, result)


def execute(run, master, arrays, rows, stage, milestone):
    if stage not in ('all', 'precheck', 'smoke', 'train', 'eval', 'collect'):
        raise ValueError('Unknown stage')
    cfg, prior = resolved_stage(run, master, milestone)
    child = child_dir(run, milestone)
    child.mkdir(exist_ok=True)
    original.check_cfg(child, cfg)
    if stage in ('all', 'precheck', 'smoke', 'train'):
        ev.preflight(ROOT, cfg['evaluation'])
    if stage in ('all', 'smoke', 'train'):
        smoke(child, cfg, master, prior, arrays, rows)
    if stage in ('all', 'train'):
        os.environ['SRA_TOP64_COSINE_PARENT'] = str(os.getpid())
        original.call([sys.executable, HERE/'run.py', '--stage', 'train-worker',
            '--run-key', run.name, '--milestone', str(milestone)])
    if stage in ('all', 'eval', 'collect'):
        verified_stage(run, cfg, milestone, require_evaluation=False)
    if stage in ('all', 'eval'):
        for weights in ('model', 'ema'):
            ev.evaluate(ROOT, child, cfg, 'sra', weights)
    return cfg


def build_summary(run, cfg, status, error=None):
    metrics = copy.deepcopy(cfg['comparison']['baseline']['metrics'])
    for weights in ('model', 'ema'):
        metrics['1000']['top64_'+weights] = copy.deepcopy(
            cfg['comparison']['top64']['metrics']['top64_'+weights])
    result = dict(status=status, error=error, workflow_signature=base.signature(cfg),
        scope=cfg['scope'], primary=cfg['primary'], interpretation=cfg['interpretation'],
        reference_verification=cfg['comparison'], metrics=metrics, deltas={},
        statistics={}, completed_milestones=[])
    for target in MILESTONES:
        child = child_dir(run, target)
        if not (child/'PROTOCOL.json').exists():
            continue
        current, _ = resolved_stage(run, cfg, target, require_evaluation=False)
        if json.loads((child/'PROTOCOL.json').read_text()) != current:
            raise ValueError('Stale milestone summary protocol')
        count = 0
        for weights in ('model', 'ema'):
            folder = child/'eval'/'sra'/weights
            if (folder/'DONE.json').exists():
                expected = ev.contract(ROOT, child, current, 'sra', weights)[-1]
                done = ev._verified_done(folder, expected)
                metrics[str(target)]['top64_'+weights] = json.loads(Path(done['metrics']).read_text())
                count += 1
        stat = child/'train'/'sra'/'statistics.pt'
        if stat.exists() and (stat.parent/'TRAIN_DONE.json').exists():
            verified_stage(run, current, target, require_evaluation=False)
            value = previous.statistics_summary(stat)
            if value['signature'] != base.signature(core.training_protocol(current, 'sra')):
                raise ValueError('Milestone statistics signature differs')
            result['statistics'][str(target)] = value
        if count == 2:
            result['completed_milestones'].append(target)
    for step, values in metrics.items():
        result['deltas'][step] = {}
        for weights in ('model', 'ema'):
            if 'top64_'+weights in values:
                result['deltas'][step][weights] = {
                    'top64_minus_'+control: {k: values['top64_'+weights][k]-values[control+'_'+weights][k]
                        for k in METRICS} for control in ('baseline', 'sra')}
    if status == 'COMPLETE' and (result['completed_milestones'] != list(MILESTONES)
            or set(result['statistics']) != {'3000', '5000'}):
        raise ValueError('Cannot mark missing3000/5000 raw/EMA evaluations/statistics COMPLETE')
    return result


def collect(run, cfg, status, error=None):
    result = build_summary(run, cfg, status, error)
    base.atomic_json(run/'SUMMARY.json', result)
    target = ROOT/'results'/(PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    temp = target.with_suffix('.tmp')
    included = set()
    with tarfile.open(temp, 'w:gz') as archive:
        def add(path, name, digest=None):
            if name in included or digest and base.sha256(path) != digest:
                raise ValueError('Duplicate or changed evidence input: '+name)
            archive.add(path, arcname=name)
            included.add(name)
        for path in sorted(run.rglob('*.json')):
            ev._inside(path, run)
            add(path, 'run/'+path.relative_to(run).as_posix())
        for milestone in MILESTONES:
            path = child_dir(run, milestone)/'train'/'sra'/'statistics.pt'
            if path.exists():
                ev._inside(path, run)
                add(path, 'run/'+path.relative_to(run).as_posix())
        for name, digest in cfg['comparison']['files'].items():
            path = ev._inside(ROOT/name, ROOT/'results')
            add(path, 'reference/'+name, digest)
        for name, digest in cfg['sources'].items():
            add(ROOT/name, 'source/'+name, digest)
    temp.replace(target)
    latest = ROOT/'results'/(PREFIX+'_LATEST.json')
    base.atomic_json(latest, dict(status=status, archive=str(target), run=str(run),
        policy='Old1K and new3K/5K final/latest/statistics plus4 sample sets retained; no cleanup'))
    print('[status]', status, flush=True)
    print('[download]', target, flush=True)
    print('[download]', latest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'precheck', 'smoke', 'train', 'eval', 'collect', 'train-worker'), default='all')
    parser.add_argument('--run-key', default=KEY)
    parser.add_argument('--milestone', type=int, choices=MILESTONES, required=True)
    args = parser.parse_args()
    immutable = ('places365_sra_residual_ablation_1k_v1', 'places365_sra_continue_5k_v1',
                 'places365_sra_fast_ema_1k_v1', 'places365_sra_residual_target_1k_v1')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', args.run_key) or args.run_key in immutable:
        raise ValueError('Unsafe or colliding run key')
    worker = args.stage == 'train-worker'
    if worker and os.environ.get('SRA_TOP64_COSINE_PARENT') != str(os.getppid()):
        raise ValueError('Training worker requires locked parent')
    run = ev._inside(ROOT/'results'/args.run_key, ROOT/'results')
    run.mkdir(parents=True, exist_ok=True)
    base.seed_all(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production requires server GPU; CPU tests use real tiny models')
    with (original.null_lock() if worker else original.lock(run)):
        cfg, arrays, rows = configure()
        original.check_cfg(run, cfg)
        if worker:
            current, prior = resolved_stage(run, cfg, args.milestone)
            child = child_dir(run, args.milestone)
            original.check_cfg(child, current)
            source = current['continuation']['sources']['sra']
            core.train(ROOT, child, current, 'sra', arrays, rows, ROOT/source['relative'],
                       source_protocol(cfg, current, 'sra', prior))
            if configure()[0] != cfg:
                raise ValueError('Control/input/source changed during training')
            return 0
        try:
            current = execute(run, cfg, arrays, rows, args.stage, args.milestone)
            if configure()[0] != cfg:
                raise ValueError('Control/input/source changed during workflow')
            complete = all((child_dir(run, m)/'eval'/'sra'/w/'DONE.json').exists()
                           for m in MILESTONES for w in ('model', 'ema'))
            if args.stage in ('all', 'eval'):
                verified_stage(run, current, args.milestone)
            status = 'COMPLETE' if complete else ('MILESTONE_3000_COMPLETE' if args.milestone == 3000
                and args.stage in ('all', 'eval') else 'INCOMPLETE')
            collect(run, cfg, status)
        except Exception:
            error = traceback.format_exc()
            try:
                collect(run, cfg, 'FAILED_RETAINED', error)
            except Exception:
                base.atomic_json(run/'FAILURE.json', dict(status='FAILED_RETAINED', error=error,
                    collection_error=traceback.format_exc(), policy='all files retained; no cleanup'))
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
