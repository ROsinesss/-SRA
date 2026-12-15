"""Offline matched 50K Places365 baseline forks: baseline, original SRA, Top64."""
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
from experiments.sra_residual_ablation import run as old_ablation
from experiments.sra_warm50k_1k import core, source50k

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_warm50k_1k_v1'
PREFIX = 'places365_sra_warm50k_1k_evidence'
CONDITIONS = ('baseline', 'sra', 'top64')
METRICS = ('fid', 'sfid', 'inception_score')
NEW_FILES = (
    'experiments/sra_warm50k_1k/source50k.py',
    'experiments/sra_warm50k_1k/core.py',
    'experiments/sra_warm50k_1k/run.py',
    'experiments/sra_warm50k_1k/README.md',
    'experiments/sra_warm50k_1k/requirements.txt',
    'experiments/sra_warm50k_1k/SOURCE_EXPECTED.json',
    'experiments/sra_warm50k_1k/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_warm50k_1k.sh',
    'scripts/places365_official_sit/submit_sra_warm50k_1k.sh',
    'scripts/build_sra_warm50k_1k_upload.py',
    'tests/test_sra_warm50k_1k_source.py',
    'tests/test_sra_warm50k_1k_core.py',
    'tests/test_sra_warm50k_1k_workflow.py',
)


def sources():
    deps = json.loads((HERE/'PROJECT_SOURCES.json').read_text())['project_sources']
    for name, digest in deps.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    return {name:base.sha256(ROOT/name) for name in sorted(set(deps)|set(NEW_FILES))}


def compose_config(receipt, assets, new_sources, environment):
    return dict(version='sra_warm50k_1k_v1', seed=0, steps=1000,
        origin_step=50000, end_step=51000, conditions=list(CONDITIONS), arms=['sra'],
        initial_checkpoint=receipt['source_relative'], source_receipt=copy.deepcopy(receipt),
        cache=copy.deepcopy(receipt.get('cache', {})), official_commit=base.COMMIT,
        optimizer=dict(name='AdamW', lr=2e-5, clip=1., weight_decay=0.,
            global_batch=256, micro_batch=8, accumulation=32,
            state='source backbone Adam moments mapped by parameter names; new identical head group'),
        alignment=dict(student_ad=3, original_teacher_ad=8, student_h=2,
            original_teacher_h=7, type='sml1', beta=.05, coefficient=.2,
            ema_decay=.99, warmup_updates=200,
            schedule='lambda(k)=0.2*min((k-1)/199,1), local fork update1..1000; baseline=0',
            teacher_sigma='clamp(sigma-.2*U,0,1)', time_gating=None, patch_weights=None),
        ablation_mode='top64', target=dict(ablation_mode='top64', top_k=64, epsilon=.05,
            deep_h=10, shallow_h=2, student_h=2,
            spatial_center='per image, token axis',
            ridge='0.01*trace(ss)/768', moments='all global-batch teacher tokens, EMA.95',
            refresh='first completed local update and every50; previous completed A/W used by loss',
            whitening='symmetric Top64 soft ZCA, tail gain zero, original768 coordinates',
            token_normalization=None, patch_weights=None, time_gating=None,
            head='official768->1536->768; ambient768 Smooth-L1 beta.05',
            teacher='same online EMA.99; not frozen50K teacher'),
        clock='unchanged official SRALoss sigma clock, wrapper r=1-sigma, v_sigma=-v_r',
        precision='FP32 TF32-off deterministic math-SDPA; sample bf16/VAEfp16 as before',
        evaluation=dict(ev.DEFAULTS), evaluation_inputs=copy.deepcopy(assets),
        primary='raw model versus raw model primary, paired EMA secondary;10K/sample_seed42',
        scope='NEW matched full-data 50K->51K forks, not exact reconstruction of the old50K RNG trajectory',
        interpretation='Original SRA target versus Top64 residual target with shared head/loss/schedule. '
            'EMA.99/warmup and pretrained warm start are this pilot adaptations, not original paper full-budget reproduction. '
            'No old52K/subset metrics reused and no cosine decay.',
        sources=copy.deepcopy(new_sources), environment=copy.deepcopy(environment))


def configure():
    receipt, arrays, rows = source50k.inspect(ROOT)
    _, _, assets = ev.inputs(ROOT)
    return compose_config(receipt, assets, sources(), original.environment()), arrays, rows


def child_dir(run, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown condition: '+str(condition))
    return run/condition


def condition_config(master, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown condition: '+str(condition))
    cfg = copy.deepcopy(master)
    cfg.update(condition=condition, master_workflow=base.signature(master))
    return cfg


def verified_training(run, master, condition):
    child = child_dir(run, condition)
    cfg = condition_config(master, condition)
    if json.loads((child/'PROTOCOL.json').read_text()) != cfg:
        raise ValueError('Condition protocol changed: '+condition)
    folder = child/'train'/'sra'
    done = core.verified_training(folder, core.training_protocol(cfg, condition))
    if not done or done.get('step') != 1000 or done.get('global_step') != 51000:
        raise ValueError('Incomplete50K->51K training: '+condition)
    return json.loads((folder/'metadata.json').read_text())['initialization']


def verify_all_training(run, master):
    inits = [verified_training(run, master, condition) for condition in CONDITIONS]
    if any(value != inits[0] for value in inits[1:]):
        raise ValueError('Matched forks do not share identical initialization')
    return inits[0]


def mapping_gate(run, cfg, arrays, rows):
    path = run/'MAPPING_GATE.json'
    if path.exists():
        value = json.loads(path.read_text())
        if value.get('status') != 'PASS' or value.get('signature') != base.signature(cfg):
            raise ValueError('Stale50K native conversion gate')
        return value
    value = source50k.gpu_mapping_gate(ROOT, cfg, arrays, rows)
    if value.get('status') != 'PASS' or value.get('signature') != base.signature(cfg):
        raise ValueError('50K native conversion gate failed')
    base.atomic_json(path, value)
    return value


def smoke(child, cfg, arrays, rows, condition):
    path = child/'GPU_SMOKE.json'
    if path.exists():
        value = json.loads(path.read_text())
        if (value.get('status') != 'PASS' or value.get('signature') != base.signature(cfg)
                or value.get('condition') != condition):
            raise ValueError('Stale warm-start GPU smoke')
        return value
    model, teacher, opt, init = core.initialize(ROOT/cfg['initial_checkpoint'], 'cuda')
    base.seed_all(cfg['seed'])
    stats = core.make_statistics(condition, cfg, 'cuda')
    ids = rows[:8]
    batches = [(torch.from_numpy(np.array(arrays['latents'][ids], copy=True)).cuda().float(),
                torch.from_numpy(np.array(arrays['labels'][ids], copy=True)).cuda().long())]
    before = model.final_layer.linear.weight.detach().clone()
    with base.attention_context('cuda'):
        values = [core.update(model, teacher, opt, batches, condition, stats, k) for k in (1, 2)]
    if torch.equal(before, model.final_layer.linear.weight):
        raise RuntimeError('Warm-start smoke did not update velocity weights')
    if values[0]['head_has_grad'] or values[1]['head_has_grad'] is not (condition != 'baseline'):
        raise RuntimeError('Warm-start smoke auxiliary gradient path differs')
    result = dict(status='PASS', signature=base.signature(cfg), condition=condition,
        initialization=init, updates=values, statistics=None if stats is None else stats.summary(),
        scope='Two full-model micro8 updates from mapped mature50K weights/Adam; not saved; '
              'production worker rebuilds the same source and fork RNG')
    del model, teacher, opt, stats, batches, before
    gc.collect()
    torch.cuda.empty_cache()
    base.atomic_json(path, result)
    return result


def execute(run, cfg, arrays, rows, phase):
    if phase not in ('all', 'precheck', 'smoke', 'train', 'eval', 'collect'):
        raise ValueError('Unknown phase')
    if phase in ('all', 'precheck', 'smoke', 'train'):
        ev.preflight(ROOT, cfg['evaluation'])
    if phase in ('all', 'smoke', 'train'):
        mapping_gate(run, cfg, arrays, rows)
        inits = []
        for condition in CONDITIONS:
            child = child_dir(run, condition)
            child.mkdir(exist_ok=True)
            current = condition_config(cfg, condition)
            original.check_cfg(child, current)
            inits.append(smoke(child, current, arrays, rows, condition)['initialization'])
        if any(value != inits[0] for value in inits[1:]):
            raise ValueError('GPU smoke forks start from different source states')
        ev.preflight(ROOT, cfg['evaluation'], decode=True)
    if phase in ('all', 'train'):
        os.environ['SRA_WARM50K_PARENT'] = str(os.getpid())
        for condition in CONDITIONS:
            original.call([sys.executable, HERE/'run.py', '--phase', 'train-worker',
                           '--run-key', run.name, '--condition', condition])
    if phase in ('all', 'train', 'eval', 'collect'):
        verify_all_training(run, cfg)
    if phase in ('all', 'eval'):
        # Six serialized evaluations, with independent receipts for restart.
        for weights in ('model', 'ema'):
            for condition in CONDITIONS:
                child = child_dir(run, condition)
                ev.evaluate(ROOT, child, condition_config(cfg, condition), 'sra', weights)


def build_summary(run, cfg, status, error=None):
    result = dict(status=status, error=error, workflow_signature=base.signature(cfg),
        source_receipt=cfg['source_receipt'], origin_step=50000, end_step=51000,
        scope=cfg['scope'], interpretation=cfg['interpretation'], primary=cfg['primary'],
        metrics={}, deltas={}, statistics={}, initialization={})
    for condition in CONDITIONS:
        child = child_dir(run, condition)
        current = condition_config(cfg, condition)
        if (child/'PROTOCOL.json').exists() and json.loads((child/'PROTOCOL.json').read_text()) != current:
            raise ValueError('Stale condition protocol in summary')
        meta = child/'train/sra/metadata.json'
        if meta.exists() and (meta.parent/'TRAIN_DONE.json').exists():
            result['initialization'][condition] = verified_training(run, cfg, condition)
        for weights in ('model', 'ema'):
            folder = child/'eval/sra'/weights
            if (folder/'DONE.json').exists():
                expected = ev.contract(ROOT, child, current, 'sra', weights)[-1]
                done = ev._verified_done(folder, expected)
                result['metrics'][condition+'_'+weights] = json.loads(Path(done['metrics']).read_text())
        path = child/'train/sra/statistics.pt'
        if condition == 'top64' and path.exists() and (path.parent/'TRAIN_DONE.json').exists():
            verified_training(run, cfg, condition)
            value = old_ablation.statistics_summary(path)
            if value['signature'] != base.signature(core.training_protocol(current, condition)):
                raise ValueError('Warm-start target statistics identity differs')
            result['statistics']['top64'] = value
    for weights in ('model', 'ema'):
        if 'baseline_'+weights in result['metrics']:
            result['deltas'][weights] = {}
            for condition in ('sra', 'top64'):
                key = condition+'_'+weights
                if key in result['metrics']:
                    result['deltas'][weights][condition+'_minus_baseline'] = {
                        k:result['metrics'][key][k]-result['metrics']['baseline_'+weights][k]
                        for k in METRICS}
            if all(c+'_'+weights in result['metrics'] for c in ('sra', 'top64')):
                result['deltas'][weights]['top64_minus_sra'] = {
                    k:result['metrics']['top64_'+weights][k]-result['metrics']['sra_'+weights][k]
                    for k in METRICS}
    if status in ('TRAINING_COMPLETE', 'COMPLETE'):
        verify_all_training(run, cfg)
        if set(result['statistics']) != {'top64'}:
            raise ValueError('Cannot mark training complete without Top64 statistics')
    if status == 'COMPLETE' and len(result['metrics']) != 6:
        raise ValueError('Cannot mark fewer than six matched raw/EMA evaluations COMPLETE')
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
                raise ValueError('Duplicate or changed evidence artifact: '+name)
            archive.add(path, arcname=name)
            included.add(name)
        for path in sorted(run.rglob('*.json')):
            ev._inside(path, run)
            add(path, 'run/'+path.relative_to(run).as_posix())
        stats = child_dir(run, 'top64')/'train/sra/statistics.pt'
        if stats.exists():
            ev._inside(stats, run)
            add(stats, 'run/'+stats.relative_to(run).as_posix())
        # Small original metadata is useful; never include the2GB source model.
        source_metadata = ROOT/cfg['source_receipt']['metadata_relative']
        if source_metadata.is_file():
            ev._inside(source_metadata, ROOT/'results')
            add(source_metadata, 'source_metadata/run_metadata.json', cfg['source_receipt']['metadata_sha256'])
        for name, digest in cfg['sources'].items():
            add(ROOT/name, 'source/'+name, digest)
    temp.replace(target)
    latest = ROOT/'results'/(PREFIX+'_LATEST.json')
    base.atomic_json(latest, dict(status=status, archive=str(target), run=str(run),
        policy='All source and new final/latest/statistics/6 sample sets retained; no cleanup; '
               'TRAINING_COMPLETE is not final evaluation COMPLETE'))
    print('[status]', status, flush=True)
    print('[download]', target, flush=True)
    print('[download]', latest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all','precheck','smoke','train','eval','collect','train-worker'), default='all')
    parser.add_argument('--run-key', default=KEY)
    parser.add_argument('--condition', choices=CONDITIONS)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', args.run_key):
        raise ValueError('Unsafe run key')
    if args.run_key == Path(source50k.SOURCE).parts[1]:
        raise ValueError('New output cannot overwrite the50K baseline source')
    worker = args.phase == 'train-worker'
    if worker and (args.condition is None or os.environ.get('SRA_WARM50K_PARENT') != str(os.getppid())):
        raise ValueError('Training worker requires its locked parent and condition')
    if not worker and args.condition is not None:
        raise ValueError('--condition is reserved for serialized worker')
    run = ev._inside(ROOT/'results'/args.run_key, ROOT/'results')
    run.mkdir(parents=True, exist_ok=True)
    base.seed_all(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production phases require server GPU; use CPU unit smoke locally')
    with (original.null_lock() if worker else original.lock(run)):
        cfg, arrays, rows = configure()
        original.check_cfg(run, cfg)
        if worker:
            child = child_dir(run, args.condition)
            child.mkdir(exist_ok=True)
            current = condition_config(cfg, args.condition)
            original.check_cfg(child, current)
            core.train(ROOT, child, current, args.condition, arrays, rows)
            if configure()[0] != cfg:
                raise ValueError('Source/cache/code changed during warm-start training')
            return 0
        try:
            execute(run, cfg, arrays, rows, args.phase)
            if configure()[0] != cfg:
                raise ValueError('Source/cache/code changed during workflow')
            complete = all((child_dir(run,c)/'eval/sra'/w/'DONE.json').exists()
                           for c in CONDITIONS for w in ('model','ema'))
            status = 'COMPLETE' if complete else ('TRAINING_COMPLETE' if args.phase == 'train' else 'INCOMPLETE')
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
