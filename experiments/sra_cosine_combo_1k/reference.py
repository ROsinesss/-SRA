"""Verify completed baseline/cosine/A/B controls; never retrain or copy scores."""
from __future__ import annotations
import json
from pathlib import Path, PurePosixPath

from experiments.sra_cosine_ablation_1k import run as previous

base, ev, gate = previous.base, previous.ev, previous.gate
HERE = Path(__file__).resolve().parent
RUN = 'results/places365_sra_cosine_ablation_1k_v1'
COMMON = previous.reference.COMMON
CONTROLS = ('baseline', 'cos_ema099', 'lambda02', 'headlr1e4')


def assert_common(current, original):
    return previous.reference.assert_common(current, original)


def load(root, source_receipt, assets):
    root = Path(root).resolve()
    expected = json.loads((HERE/'REFERENCE_EXPECTED.json').read_bytes())
    if expected.get('version') != 1 or expected.get('run_relative') != RUN:
        raise ValueError('Unexpected completed A/B reference identity')
    prior, _ = previous.reference.load(root, source_receipt, assets)
    if prior['bundles'] != expected.get('prior_bundles'):
        raise ValueError('Original warm/cosine reference bindings differ')
    folder = ev._inside(root/RUN,root/'results')
    for name,digest in expected['files'].items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe A/B reference path')
        path = ev._inside(folder/name,folder)
        if not path.is_file() or base.sha256(path) != digest:
            raise ValueError('Missing/changed A/B reference: '+name)
    cfg = json.loads((folder/'PROTOCOL.json').read_bytes())
    summary = json.loads((folder/'SUMMARY.json').read_bytes())
    if (cfg.get('version') != 'sra_cosine_ablation_1k_v1' or summary.get('status') != 'COMPLETE'
            or summary.get('workflow_signature') != base.signature(cfg)
            or cfg.get('source_receipt') != source_receipt
            or cfg.get('evaluation_inputs') != assets or cfg.get('reference') != prior):
        raise ValueError('Historical A/B protocol/source/evaluation/reference differs')
    for name,digest in cfg['sources'].items():
        if base.sha256(ev._inside(root/name,root)) != digest:
            raise ValueError('Historical A/B source changed: '+name)
    gate.validate_gate_receipt(json.loads((folder/'MAPPING_GATE.json').read_bytes()),cfg)
    metrics = {key:value for key,value in prior['metrics'].items()
               if key.startswith(('baseline_', 'cos_ema099_'))}
    for condition in ('lambda02','headlr1e4'):
        if previous.verified_training(folder,cfg,condition) != source_receipt:
            raise ValueError('A/B control initialization differs')
        child = previous.child_dir(folder,condition)
        current = previous.condition_config(cfg,condition)
        for weights in ('model','ema'):
            contract = ev.contract(root,child,current,'sra',weights)[-1]
            done = ev._verified_done(child/'eval/sra'/weights,contract)
            if done is None:
                raise ValueError('Historical A/B evaluation incomplete')
            value = json.loads(Path(done['metrics']).read_bytes())
            key = condition+'_'+weights
            if value != summary['metrics'][key]:
                raise ValueError('Historical A/B metric and summary differ')
            metrics[key] = value
    bundles = dict(prior['bundles'])
    bundles['ablation'] = dict(run_relative=RUN,files=expected['files'])
    receipt = dict(version=1,bundles=bundles,
        ablation_workflow_signature=base.signature(cfg),
        ablation_protocol_sha256=expected['files']['PROTOCOL.json'],
        ablation_summary_sha256=expected['files']['SUMMARY.json'],metrics=metrics,
        policy='Read-only same-progress baseline/original cosine/A/B controls; no historical retraining')
    return receipt,cfg
