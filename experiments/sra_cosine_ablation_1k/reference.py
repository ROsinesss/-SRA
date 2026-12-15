"""Verify original warm50K controls and the completed cosine-.5/.99 control."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from experiments.sra_cosine_teacher_1k import run as previous

base, ev, gate = previous.base, previous.ev, previous.gate
HERE = Path(__file__).resolve().parent
RUN = 'results/places365_sra_cosine_teacher_1k_v1'
COMMON = previous.reference.COMMON
CONTROLS = ('baseline', 'sra', 'cos_ema099')


def assert_common(current, original):
    """Backbone optimizer stays unchanged; new head rates live in a separate field."""
    return previous.reference.assert_common(current, original)


def load(root, source_receipt, assets):
    root = Path(root).resolve()
    expected = json.loads((HERE/'REFERENCE_EXPECTED.json').read_bytes())
    if expected.get('version') != 1 or expected.get('run_relative') != RUN:
        raise ValueError('Unexpected cosine-control identity')
    warm, warm_cfg = previous.reference.load(root, source_receipt, assets)
    if warm['files'] != expected.get('warm_files'):
        raise ValueError('Historical baseline/Smooth-L1 bindings differ')
    run = ev._inside(root/RUN, root/'results')
    for name, digest in expected['files'].items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe cosine-control artifact path')
        path = ev._inside(run/name, run)
        if not path.is_file() or base.sha256(path) != digest:
            raise ValueError('Missing/changed cosine-control artifact: '+name)
    cfg = json.loads((run/'PROTOCOL.json').read_bytes())
    summary = json.loads((run/'SUMMARY.json').read_bytes())
    if (cfg.get('version') != 'sra_cosine_teacher_1k_v1'
            or summary.get('status') != 'COMPLETE'
            or summary.get('workflow_signature') != base.signature(cfg)
            or cfg.get('source_receipt') != source_receipt
            or cfg.get('evaluation_inputs') != assets
            or cfg.get('reference') != warm):
        raise ValueError('Historical cosine protocol/source/evaluation/reference differs')
    assert_common(cfg, warm_cfg)
    for name, digest in cfg['sources'].items():
        if base.sha256(ev._inside(root/name, root)) != digest:
            raise ValueError('Historical cosine source changed: '+name)
    gate.validate_gate_receipt(json.loads((run/'MAPPING_GATE.json').read_bytes()), cfg)
    initialization = previous.verified_training(run, cfg, 'cos_ema099')
    if initialization != source_receipt:
        raise ValueError('Cosine control initialization differs')
    child = previous.child_dir(run, 'cos_ema099')
    current = previous.condition_config(cfg, 'cos_ema099')
    metrics = dict(warm['metrics'])
    for weights in ('model', 'ema'):
        contract = ev.contract(root, child, current, 'sra', weights)[-1]
        done = ev._verified_done(child/'eval/sra'/weights, contract)
        if done is None:
            raise ValueError('Cosine control evaluation incomplete')
        value = json.loads(Path(done['metrics']).read_bytes())
        key = 'cos_ema099_'+weights
        if value != summary['metrics'][key]:
            raise ValueError('Original cosine metrics and summary differ')
        metrics[key] = value
    receipt = dict(version=1, bundles=dict(
        warm=dict(run_relative=warm['run_relative'], files=warm['files']),
        cosine=dict(run_relative=RUN, files=expected['files'])),
        cosine_workflow_signature=base.signature(cfg),
        cosine_protocol_sha256=expected['files']['PROTOCOL.json'],
        cosine_summary_sha256=expected['files']['SUMMARY.json'], metrics=metrics,
        policy='Read-only baseline, Smooth-L1 and official cosine .5/head2e-5/teacher .99 controls; no retraining')
    return receipt, cfg
