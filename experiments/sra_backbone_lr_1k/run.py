"""Three matched50K-to51K forks with runtime backbone LR1e-4 and preserved Adam."""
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
from experiments.sra_warm50k_1k import source50k
from experiments.sra_warm50k_1k_v2 import gate
from experiments.sra_backbone_lr_1k import core, reference

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_backbone_lr_1k_sl1_v1'
PREFIX = 'places365_sra_backbone_lr_1k_sl1_evidence'
CONDITIONS = core.CONDITIONS
METRICS = ('fid', 'sfid', 'inception_score')
NEW_FILES = (
    'experiments/sra_backbone_lr_1k/core.py',
    'experiments/sra_backbone_lr_1k/reference.py',
    'experiments/sra_backbone_lr_1k/run.py',
    'experiments/sra_backbone_lr_1k/README.md',
    'experiments/sra_backbone_lr_1k/requirements.txt',
    'experiments/sra_backbone_lr_1k/REFERENCE_EXPECTED.json',
    'experiments/sra_backbone_lr_1k/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_backbone_lr_1k.sh',
    'scripts/places365_official_sit/submit_sra_backbone_lr_1k.sh',
    'scripts/build_sra_backbone_lr_1k_upload.py',
    'tests/test_sra_backbone_lr_core.py',
    'tests/test_sra_backbone_lr_workflow.py',
)


def sources():
    deps = json.loads((HERE/'PROJECT_SOURCES.json').read_bytes())['project_sources']
    for name, digest in deps.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Immutable existing source changed: '+name)
    return {name:base.sha256(ROOT/name) for name in sorted(set(deps)|set(NEW_FILES))}


def compose_config(receipt, assets, new_sources, environment, controls, old_cfg):
    cfg = {name:copy.deepcopy(old_cfg[name]) for name in reference.COMMON}
    if cfg['optimizer'].get('lr') != core.SOURCE_LR:
        raise ValueError('Historical source runtime LR is not the required2e-5 reference')
    cfg['optimizer']['lr'] = core.BACKBONE_LR
    alignment = copy.deepcopy(old_cfg['alignment'])
    alignment.pop('coefficient', None)
    alignment.update(type='per_condition',loss_types=dict(core.LOSS_TYPES),smooth_l1_beta=.05,
        coefficients=dict(core.MAX_ALIGNMENTS), teacher_decays=dict(core.TEACHER_DECAYS),
        reduction='cosine dim1 on[B,N,D] then mean for SRA; ambient Smooth-L1 beta.05 mean for residual',
        schedule='lambda(k)=lambda_max[condition]*min((k-1)/199,1), LOCAL one-based update; baseline always0',
        target='condition-specific teacher target; see target_by_condition and residual_target',
        teacher_h_by_condition=dict(baseline=7,sra=7,residual_top64=10),
        target_by_condition=dict(baseline='FM-only; matched rawh7 diagnostic forward consumes same RNG',
            sra='raw online teacher h7; no residual or whitening',
            residual_top64='h10 minus h2 ridge prediction, Top64 symmetric soft ZCA'))
    cfg.update(version='sra_backbone_lr_1k_sl1_v1', conditions=list(CONDITIONS), arms=['sra'],
        alignment=alignment, head_learning_rates=dict(core.HEAD_LRS),
        source_optimizer_lr=core.SOURCE_LR, runtime_backbone_lr=core.BACKBONE_LR,
        low_lr_caveats=dict(baseline='Old head LR differs but unused, with no head gradient or Adam state',
            sra='Matched rawh7 cosine.2/head1e-4; only backboneLR changes',
            residual_top64='Matched Top64 Smooth-L1 beta.05/lambda.2; backbone AND head LR change2e-5->1e-4, not pure backboneLR'),
        residual_target=copy.deepcopy(core.TARGET_CONFIG),
        mapping_compatibility=copy.deepcopy(gate.COMPATIBILITY), reference=copy.deepcopy(controls),
        primary='raw auxiliary vs NEW same-progress same-LR raw baseline primary; paired generation EMA .99',
        scope='Three new single-seed full-data50K->51K forks at backboneLR1e-4; lowLR reference outputs read-only',
        interpretation='All three reload the same mature50K raw backbone and mapped Adam at sourceLR2e-5, '
            'then change only runtime backbone/head param-group LRs to1e-4 without resetting moments or counters. '
            'Baseline is newly trained at the SAME highLR, with no auxiliary backward or head Adam. '
            'Both auxiliary arms use lambda.2, LOCAL200 warmup; sra rawh7 uses cosine, residual h10/h2 Top64 uses Smooth-L1 beta.05. '
            'The two auxiliary arms differ in target pipeline AND criterion, not target-only. '
            'Headline gains compare within this highLR run. Matched lowLR changes use baseline, combo, original Top64 Smooth-L1 respectively; '
            'for residual, both backbone and head LR change from2e-5 to1e-4, so this is not a pure backboneLR ablation. '
            'a highLR auxiliary vs old lowLR baseline is not an auxiliary benefit. No assumed benefit or full-paper replication.',
        sources=copy.deepcopy(new_sources), environment=copy.deepcopy(environment))
    if cfg['source_receipt'] != receipt or cfg['evaluation_inputs'] != assets:
        raise ValueError('Common mature source or evaluation assets changed')
    reference.assert_common(cfg, old_cfg)
    return cfg

def configure():
    receipt, arrays, rows = source50k.inspect(ROOT)
    _, _, assets = ev.inputs(ROOT)
    controls, old_cfg = reference.load(ROOT, receipt, assets)
    return compose_config(receipt, assets, sources(), original.environment(), controls, old_cfg), arrays, rows


def validate_run_key(key):
    if (not isinstance(key, str) or len(key)>96
            or not re.fullmatch(re.escape(KEY)+r'(?:_[A-Za-z0-9_-]+)?', key)):
        raise ValueError('Use the new backbone-LR run key or a safe _suffix; old experiments are protected')


def child_dir(run, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown cosine condition')
    return ev._inside(Path(run)/condition, run)


def condition_config(master, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown cosine condition')
    cfg = copy.deepcopy(master)
    cfg.update(condition=condition, master_workflow=base.signature(master))
    return cfg


def verified_training(run, master, condition):
    child = child_dir(run, condition)
    cfg = condition_config(master, condition)
    if json.loads((child/'PROTOCOL.json').read_bytes()) != cfg:
        raise ValueError('HighLR child protocol changed')
    folder = child/'train/sra'
    done = core.verified_training(folder, core.training_protocol(cfg, condition))
    if not done or done.get('step') != 1000 or done.get('global_step') != 51000:
        raise ValueError('Incomplete50K->51K cosine training')
    init = json.loads((folder/'metadata.json').read_bytes())['initialization']
    if init != master['source_receipt']:
        raise ValueError('New cosine branch initialization differs from controls')
    return init


def verify_all_training(run, cfg):
    for condition in CONDITIONS:
        verified_training(run, cfg, condition)


def mapping_gate(run, cfg, arrays, rows):
    path = run/'MAPPING_GATE.json'
    if path.exists():
        value = json.loads(path.read_bytes())
    else:
        print('[mapping] mandatory real-source forward and next-Adam conversion gate', flush=True)
        value = gate.gpu_mapping_gate(ROOT, cfg, arrays, rows)
        gate.validate_gate_receipt(value, cfg)
        base.atomic_json(path, value)
    return gate.validate_gate_receipt(value, cfg)


def require_gate(run, cfg):
    path = run/'MAPPING_GATE.json'
    if not path.is_file():
        raise ValueError('Missing highLR experiment production mapping gate')
    return gate.validate_gate_receipt(json.loads(path.read_bytes()), cfg)


def smoke(child, cfg, arrays, rows, condition):
    path = child/'GPU_SMOKE.json'
    if path.exists():
        value = json.loads(path.read_bytes())
        if (value.get('status') != 'PASS' or value.get('signature') != base.signature(cfg)
                or value.get('condition') != condition):
            raise ValueError('Stale cosine GPU smoke')
        return value
    model, teacher, evaluation, opt, init = core.initialize(ROOT/cfg['initial_checkpoint'], condition, 'cuda')
    stats = core.make_statistics(condition,cfg,'cuda',
        dim=model.y_embedder.embedding_table.weight.shape[1])
    base.seed_all(cfg['seed'])
    ids = rows[:8]
    batches = [(torch.from_numpy(np.array(arrays['latents'][ids], copy=True)).cuda().float(),
                torch.from_numpy(np.array(arrays['labels'][ids], copy=True)).cuda().long())]
    before = model.final_layer.linear.weight.detach().clone()
    with base.attention_context('cuda'):
        values = [core.update(model,teacher,evaluation,opt,batches,condition,k,stats=stats) for k in (1,2)]
    if torch.equal(before, model.final_layer.linear.weight):
        raise RuntimeError('HighLR smoke did not update velocity weights')
    if values[0]['head_has_grad'] or values[1]['head_has_grad'] is not (condition != 'baseline'):
        raise RuntimeError('HighLR smoke warmup/head gradient path differs')
    result = dict(status='PASS', signature=base.signature(cfg), condition=condition,
        initialization=init, updates=values, effective_learning_rates=core.effective_lrs(model,opt,condition),
        scope='Two in-memory full-size micro8 updates at runtimeLR1e-4; source-mapping gate separately validates sourceLR2e-5; production restarts source/RNG')
    del model,teacher,evaluation,opt,batches,before,stats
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
        for condition in CONDITIONS:
            child = child_dir(run, condition)
            child.mkdir(exist_ok=True)
            current = condition_config(cfg, condition)
            original.check_cfg(child, current)
            if smoke(child, current, arrays, rows, condition)['initialization'] != cfg['source_receipt']:
                raise ValueError('HighLR GPU smoke initialization differs')
        ev.preflight(ROOT, cfg['evaluation'], decode=True)
    if phase in ('all', 'train'):
        os.environ['SRA_BACKBONE_LR_PARENT'] = str(os.getpid())
        for condition in CONDITIONS:
            original.call([sys.executable, HERE/'run.py', '--phase', 'train-worker',
                '--run-key', run.name, '--condition', condition])
    if phase in ('all', 'train', 'eval', 'collect'):
        require_gate(run, cfg)
        verify_all_training(run, cfg)
    if phase in ('all', 'eval'):
        for weights in ('model', 'ema'):
            for condition in CONDITIONS:
                child = child_dir(run, condition)
                ev.evaluate(ROOT, child, condition_config(cfg, condition), 'sra', weights)


def build_summary(run, cfg, status, error=None):
    result = dict(status=status, error=error, workflow_signature=base.signature(cfg),
        source_receipt=cfg['source_receipt'], origin_step=50000, end_step=51000,
        scope=cfg['scope'], interpretation=cfg['interpretation'], primary=cfg['primary'],
        source_optimizer_lr=core.SOURCE_LR, runtime_backbone_lr=core.BACKBONE_LR,
        low_lr_map=dict(reference.LOW_LR_MAP),
        low_lr_caveats=copy.deepcopy(cfg['low_lr_caveats']),
        reference=cfg['reference'], metrics={}, deltas={}, matched_lr_changes={}, gain_change={}, initialization={})
    for condition in CONDITIONS:
        child = child_dir(run, condition)
        current = condition_config(cfg, condition)
        if (child/'PROTOCOL.json').exists() and json.loads((child/'PROTOCOL.json').read_bytes()) != current:
            raise ValueError('Stale highLR condition protocol')
        if (child/'train/sra/TRAIN_DONE.json').exists():
            result['initialization'][condition] = verified_training(run, cfg, condition)
        for weights in ('model', 'ema'):
            folder = child/'eval/sra'/weights
            if (folder/'DONE.json').exists():
                require_gate(run, cfg)
                expected = ev.contract(ROOT, child, current, 'sra', weights)[-1]
                done = ev._verified_done(folder, expected)
                result['metrics'][condition+'_'+weights] = json.loads(Path(done['metrics']).read_bytes())
    for weights in ('model', 'ema'):
        result['deltas'][weights] = {}
        result['matched_lr_changes'][weights] = {}
        result['gain_change'][weights] = {}
        baseline = result['metrics'].get('baseline_'+weights)
        low_base = cfg['reference']['metrics']['baseline_'+weights]
        for condition in CONDITIONS:
            key = condition+'_'+weights
            if key not in result['metrics']:
                continue
            value = result['metrics'][key]
            low = cfg['reference']['metrics'][reference.LOW_LR_MAP[condition]+'_'+weights]
            result['matched_lr_changes'][weights][condition+'_minus_low_lr'] = {
                k:value[k]-low[k] for k in METRICS}
            if condition != 'baseline' and baseline is not None:
                change = {k:value[k]-baseline[k] for k in METRICS}
                result['deltas'][weights][condition+'_minus_baseline'] = change
                result['gain_change'][weights][condition] = {
                    k:change[k]-(low[k]-low_base[k]) for k in METRICS}
    if status in ('TRAINING_COMPLETE', 'COMPLETE'):
        require_gate(run, cfg)
        verify_all_training(run, cfg)
    if status == 'COMPLETE' and len(result['metrics']) != 6:
        raise ValueError('Six verified paired raw/evaluation-EMA metrics are required for COMPLETE')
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
                raise ValueError('Duplicate or changed evidence file: '+name)
            archive.add(path, arcname=name)
            included.add(name)
        for path in sorted(run.rglob('*.json')):
            ev._inside(path, run)
            add(path, 'run/'+path.relative_to(run).as_posix())
        for label, bundle in cfg['reference']['bundles'].items():
            reference_root = ev._inside(ROOT/bundle['run_relative'], ROOT/'results')
            for name, digest in bundle['files'].items():
                path = ev._inside(reference_root/name, reference_root)
                add(path, 'reference/'+label+'/'+name, digest)
        for name, digest in cfg['sources'].items():
            add(ROOT/name, 'source/'+name, digest)
    temp.replace(target)
    latest = ROOT/'results'/(PREFIX+'_LATEST.json')
    base.atomic_json(latest, dict(status=status, archive=str(target), run=str(run),
        policy='All source, final/latest student/teacher/evaluationEMA/statistics and samples retained; no cleanup; download evidence not weights'))
    print('[status]', status, flush=True)
    print('[download]', target, flush=True)
    print('[download]', latest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all','precheck','smoke','train','eval','collect','train-worker'), default='all')
    parser.add_argument('--run-key', default=KEY)
    parser.add_argument('--condition', choices=CONDITIONS)
    args = parser.parse_args()
    validate_run_key(args.run_key)
    worker = args.phase == 'train-worker'
    if worker and (args.condition is None or os.environ.get('SRA_BACKBONE_LR_PARENT') != str(os.getppid())):
        raise ValueError('Training worker requires its locked parent and condition')
    if not worker and args.condition is not None:
        raise ValueError('--condition is reserved for the serialized worker')
    run = ev._inside(ROOT/'results'/args.run_key, ROOT/'results')
    run.mkdir(parents=True, exist_ok=True)
    base.seed_all(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('Production phases require server GPU; use CPU tests locally')
    with (original.null_lock() if worker else original.lock(run)):
        cfg, arrays, rows = configure()
        original.check_cfg(run, cfg)
        if worker:
            require_gate(run, cfg)
            child = child_dir(run, args.condition)
            child.mkdir(exist_ok=True)
            current = condition_config(cfg, args.condition)
            original.check_cfg(child, current)
            core.train(ROOT, child, current, args.condition, arrays, rows)
            if configure()[0] != cfg:
                raise ValueError('Inputs/code/control evidence changed during training')
            return 0
        try:
            execute(run, cfg, arrays, rows, args.phase)
            if configure()[0] != cfg:
                raise ValueError('Inputs/code/control evidence changed during workflow')
            complete = all((child_dir(run,c)/'eval/sra'/w/'DONE.json').exists()
                           for c in CONDITIONS for w in ('model','ema'))
            trained = all((child_dir(run,c)/'train/sra/TRAIN_DONE.json').exists() for c in CONDITIONS)
            status = 'COMPLETE' if complete else 'TRAINING_COMPLETE' if trained else 'INCOMPLETE'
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




