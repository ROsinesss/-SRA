"""Bind actual completed lowLR outputs; allow only the declared backbone LR change."""
from __future__ import annotations
import copy
import json
from pathlib import Path, PurePosixPath

from experiments.sra_cosine_targets_1k import run as previous
from experiments.sra_warm50k_1k import run as legacy

base, ev, gate = previous.base, previous.ev, previous.gate
HERE = Path(__file__).resolve().parent
RUN = 'results/places365_sra_cosine_targets_1k_v1'
COMMON = previous.reference.COMMON
CONTROLS = tuple(previous.reference.CONTROLS)+('residual_top64','strong_cosine','residual_top64_sml1')
LOW_LR_MAP = dict(baseline='baseline',sra='combo',residual_top64='residual_top64_sml1')
LEGACY_RUN = 'results/places365_sra_warm50k_1k_v2'


def assert_common(current, original):
    """Only runtime optimizer.lr may move from2e-5 to1e-4; every other field stays fixed."""
    if (current.get('optimizer',{}).get('lr') != 1e-4
            or original.get('optimizer',{}).get('lr') != 2e-5):
        raise ValueError('optimizer.lr must be the declared2e-5-to1e-4 comparison')
    normalized = copy.deepcopy(current)
    normalized['optimizer']['lr'] = 2e-5
    return previous.reference.assert_common(normalized, original)


def load_legacy_smooth_l1(root, source_receipt, assets, expected, old_cfg):
    """Read the actually completed Top64 Smooth-L1 arm, never the cosine arm."""
    root = Path(root).resolve()
    if expected.get('legacy_run_relative') != LEGACY_RUN:
        raise ValueError('Unexpected Smooth-L1 reference run')
    files = expected.get('legacy_top64_files')
    if not isinstance(files,dict) or len(files) != 118:
        raise ValueError('Expected118 original Top64 Smooth-L1 JSON bindings')
    folder = ev._inside(root/LEGACY_RUN,root/'results')
    for name,digest in files.items():
        pure = PurePosixPath(name)
        if (not name.startswith('top64/') or not name.endswith('.json')
                or pure.is_absolute() or '..' in pure.parts or '\\' in name or ':' in name):
            raise ValueError('Unsafe Smooth-L1 reference path')
        path = ev._inside(folder/name,folder)
        if not path.is_file() or base.sha256(path) != digest:
            raise ValueError('Missing/changed Smooth-L1 Top64 reference: '+name)
    cfg = json.loads((folder/'PROTOCOL.json').read_bytes())
    summary = json.loads((folder/'SUMMARY.json').read_bytes())
    if (cfg.get('version') != 'sra_warm50k_1k_v2' or summary.get('status') != 'COMPLETE'
            or summary.get('workflow_signature') != base.signature(cfg)
            or cfg.get('source_receipt') != source_receipt or cfg.get('evaluation_inputs') != assets
            or cfg.get('alignment',{}).get('type') != 'sml1'
            or cfg.get('alignment',{}).get('beta') != .05
            or cfg.get('alignment',{}).get('coefficient') != .2):
        raise ValueError('Historical Top64 Smooth-L1 protocol/source/evaluation differs')
    previous.reference.assert_common(cfg,old_cfg)
    for name,digest in cfg['sources'].items():
        if base.sha256(ev._inside(root/name,root)) != digest:
            raise ValueError('Historical Smooth-L1 source changed: '+name)
    gate.validate_gate_receipt(json.loads((folder/'MAPPING_GATE.json').read_bytes()),cfg)
    if legacy.verified_training(folder,cfg,'top64') != source_receipt:
        raise ValueError('Historical Top64 Smooth-L1 initialization differs')
    child = legacy.child_dir(folder,'top64')
    current = legacy.condition_config(cfg,'top64')
    metrics = {}
    for weights in ('model','ema'):
        contract = ev.contract(root,child,current,'sra',weights)[-1]
        done = ev._verified_done(child/'eval/sra'/weights,contract)
        if done is None:
            raise ValueError('Historical Top64 Smooth-L1 evaluation incomplete')
        value = json.loads(Path(done['metrics']).read_bytes())
        if value != summary['metrics']['top64_'+weights]:
            raise ValueError('Historical Top64 Smooth-L1 metric and summary differ')
        metrics['residual_top64_sml1_'+weights] = value
    return metrics,dict(run_relative=LEGACY_RUN,files=files)


def load(root, source_receipt, assets):
    root = Path(root).resolve()
    expected = json.loads((HERE/'REFERENCE_EXPECTED.json').read_bytes())
    if expected.get('version') != 1 or expected.get('run_relative') != RUN:
        raise ValueError('Unexpected completed lowLR target reference identity')
    prior, _ = previous.reference.load(root, source_receipt, assets)
    if prior['bundles'] != expected.get('prior_bundles'):
        raise ValueError('Original lowLR reference bindings differ')
    folder = ev._inside(root/RUN, root/'results')
    for name,digest in expected['files'].items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe lowLR reference path')
        path = ev._inside(folder/name,folder)
        if not path.is_file() or base.sha256(path) != digest:
            raise ValueError('Missing/changed lowLR target reference: '+name)
    cfg = json.loads((folder/'PROTOCOL.json').read_bytes())
    summary = json.loads((folder/'SUMMARY.json').read_bytes())
    if (cfg.get('version') != 'sra_cosine_targets_1k_v1' or summary.get('status') != 'COMPLETE'
            or summary.get('workflow_signature') != base.signature(cfg)
            or cfg.get('source_receipt') != source_receipt
            or cfg.get('evaluation_inputs') != assets or cfg.get('reference') != prior
            or cfg.get('optimizer',{}).get('lr') != 2e-5):
        raise ValueError('Historical lowLR target protocol/source/evaluation/reference differs')
    for name,digest in cfg['sources'].items():
        if base.sha256(ev._inside(root/name,root)) != digest:
            raise ValueError('Historical lowLR target source changed: '+name)
    gate.validate_gate_receipt(json.loads((folder/'MAPPING_GATE.json').read_bytes()),cfg)
    metrics = dict(prior['metrics'])
    for condition in ('residual_top64','strong_cosine'):
        if previous.verified_training(folder,cfg,condition) != source_receipt:
            raise ValueError('LowLR target control initialization differs')
        child = previous.child_dir(folder,condition)
        current = previous.condition_config(cfg,condition)
        for weights in ('model','ema'):
            contract = ev.contract(root,child,current,'sra',weights)[-1]
            done = ev._verified_done(child/'eval/sra'/weights,contract)
            if done is None:
                raise ValueError('Historical lowLR target evaluation incomplete')
            value = json.loads(Path(done['metrics']).read_bytes())
            key = condition+'_'+weights
            if value != summary['metrics'][key]:
                raise ValueError('Historical lowLR target metric and summary differ')
            metrics[key] = value
    bundles = dict(prior['bundles'])
    bundles['targets'] = dict(run_relative=RUN,files=expected['files'])
    legacy_metrics,legacy_bundle = load_legacy_smooth_l1(root,source_receipt,assets,expected,cfg)
    metrics.update(legacy_metrics)
    bundles['warm_top64_sml1'] = legacy_bundle
    receipt = dict(version=1,bundles=bundles,
        targets_workflow_signature=base.signature(cfg),
        targets_protocol_sha256=expected['files']['PROTOCOL.json'],
        targets_summary_sha256=expected['files']['SUMMARY.json'],metrics=metrics,
        low_lr_map=dict(LOW_LR_MAP),
        policy='Verified lowLR controls read-only; primary gains use NEW same-highLR baseline')
    return receipt,cfg
