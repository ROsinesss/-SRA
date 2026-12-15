"""Read-only, byte-bound reuse of the completed mature50K control experiment."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from experiments.sra_official_pilot import core as base, evaluate as ev
from experiments.sra_warm50k_1k import core as old_core, run as old_run
from experiments.sra_warm50k_1k_v2 import gate

HERE = Path(__file__).resolve().parent
RUN = 'results/places365_sra_warm50k_1k_v2'
CONDITIONS = ('baseline', 'sra')
COMMON = ('seed', 'steps', 'origin_step', 'end_step', 'initial_checkpoint',
          'source_receipt', 'cache', 'official_commit', 'optimizer', 'clock',
          'precision', 'evaluation', 'evaluation_inputs')


def load(root, source_receipt, assets):
    """Verify original receipts, actual model/evaluation assets, not copied scores."""
    root = Path(root).resolve()
    expected = json.loads((HERE/'REFERENCE_EXPECTED.json').read_bytes())
    if expected.get('run_relative') != RUN or expected.get('version') != 1:
        raise ValueError('Unexpected historical control identity')
    run = ev._inside(root/RUN, root/'results')
    for name, digest in expected['files'].items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe historical control path')
        path = ev._inside(run/name, run)
        if not path.is_file() or base.sha256(path) != digest:
            raise ValueError('Missing/changed historical control artifact: '+name)
    cfg = json.loads((run/'PROTOCOL.json').read_bytes())
    summary = json.loads((run/'SUMMARY.json').read_bytes())
    if (cfg.get('version') != 'sra_warm50k_1k_v2'
            or summary.get('status') != 'COMPLETE'
            or summary.get('workflow_signature') != base.signature(cfg)
            or cfg.get('source_receipt') != source_receipt
            or cfg.get('evaluation_inputs') != assets
            or cfg.get('evaluation') != ev.DEFAULTS
            or cfg.get('seed') != 0 or cfg.get('steps') != 1000
            or cfg.get('origin_step') != 50000 or cfg.get('end_step') != 51000):
        raise ValueError('Historical control/source/data/evaluation protocol differs')
    for name, digest in cfg['sources'].items():
        if base.sha256(ev._inside(root/name, root)) != digest:
            raise ValueError('Historical experiment source changed: '+name)
    gate.validate_gate_receipt(json.loads((run/'MAPPING_GATE.json').read_bytes()), cfg)
    metrics, initialization = {}, None
    for condition in CONDITIONS:
        child = ev._inside(run/condition, run)
        current = old_run.condition_config(cfg, condition)
        if json.loads((child/'PROTOCOL.json').read_bytes()) != current:
            raise ValueError('Historical child protocol differs')
        folder = child/'train/sra'
        done = old_core.verified_training(folder, old_core.training_protocol(current, condition))
        if not done or done.get('step') != 1000 or done.get('global_step') != 51000:
            raise ValueError('Historical control training is incomplete')
        init = json.loads((folder/'metadata.json').read_bytes())['initialization']
        if init != source_receipt or initialization is not None and init != initialization:
            raise ValueError('Historical controls have a different initialization')
        initialization = init
        for weights in ('model', 'ema'):
            contract = ev.contract(root, child, current, 'sra', weights)[-1]
            verified = ev._verified_done(child/'eval/sra'/weights, contract)
            if verified is None:
                raise ValueError('Historical evaluation is incomplete')
            value = json.loads(Path(verified['metrics']).read_bytes())
            key = condition+'_'+weights
            if value != summary['metrics'][key]:
                raise ValueError('Historical summary does not match original metrics')
            metrics[key] = value
    receipt = dict(version=1, run_relative=RUN,
        protocol_sha256=expected['files']['PROTOCOL.json'],
        summary_sha256=expected['files']['SUMMARY.json'],
        workflow_signature=base.signature(cfg), files=expected['files'], metrics=metrics,
        policy='Read-only completed50K->51K baseline and Smooth-L1 .2/teacher .99; no retraining')
    return receipt, cfg


def assert_common(current, original):
    for name in COMMON:
        if current.get(name) != original.get(name):
            raise ValueError('New and historical common protocol field differs: '+name)

