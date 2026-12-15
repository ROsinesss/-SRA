"""Read-only verified controls for the missing low-backbone/high-head SL1 cell."""
from __future__ import annotations
import copy
import json
from pathlib import Path, PurePosixPath

from experiments.sra_backbone_lr_1k import run as previous
from experiments.sra_cosine_targets_1k import run as low

base, ev, gate = previous.base, previous.ev, previous.gate
HERE = Path(__file__).resolve().parent
RUN = 'results/places365_sra_backbone_lr_1k_sl1_v1'
COMMON = previous.reference.COMMON
CONTROLS = ('baseline', 'combo', 'residual_top64_sml1', 'high_residual_top64')


def assert_common(current, original):
    """Keep the current2e-5 recipe; normalize only a verified highLR reference."""
    if current.get('optimizer', {}).get('lr') != 2e-5:
        raise ValueError('Current backboneLR must remain2e-5')
    original_lr = original.get('optimizer', {}).get('lr')
    if original_lr not in (2e-5, 1e-4):
        raise ValueError('Unsupported reference backboneLR')
    normalized = copy.deepcopy(original)
    normalized['optimizer']['lr'] = 2e-5
    return low.reference.assert_common(current, normalized)


def load(root, source_receipt, assets):
    root = Path(root).resolve()
    expected = json.loads((HERE/'REFERENCE_EXPECTED.json').read_bytes())
    if expected.get('version') != 1 or expected.get('run_relative') != RUN:
        raise ValueError('Unexpected completed highLR reference identity')
    # This validates the actual1078 baseline/SRA/legacySL1/prior JSON bindings,
    # including their existing checkpoints, evaluation inputs and DONE files.
    prior, old_cfg = previous.reference.load(root, source_receipt, assets)
    if prior['bundles'] != expected.get('prior_bundles'):
        raise ValueError('Original historical reference bindings changed')
    folder = ev._inside(root/RUN, root/'results')
    files = expected.get('files')
    if not isinstance(files, dict) or len(files) != 358:
        raise ValueError('Expected358 completed highLR reference JSON files')
    for name, digest in files.items():
        pure = PurePosixPath(name)
        if (not name.endswith('.json') or pure.is_absolute() or '..' in pure.parts
                or '\\' in name or ':' in name):
            raise ValueError('Unsafe highLR reference path')
        path = ev._inside(folder/name, folder)
        if not path.is_file() or base.sha256(path) != digest:
            raise ValueError('Missing/changed highLR reference: '+name)
    cfg = json.loads((folder/'PROTOCOL.json').read_bytes())
    summary = json.loads((folder/'SUMMARY.json').read_bytes())
    if (cfg.get('version') != 'sra_backbone_lr_1k_sl1_v1'
            or summary.get('status') != 'COMPLETE' or summary.get('error') is not None
            or summary.get('workflow_signature') != base.signature(cfg)
            or cfg.get('source_receipt') != source_receipt
            or cfg.get('evaluation_inputs') != assets or cfg.get('reference') != prior
            or cfg.get('optimizer', {}).get('lr') != 1e-4):
        raise ValueError('Historical highLR protocol/source/evaluation/reference differs')
    if cfg != previous.compose_config(source_receipt, assets, cfg['sources'],
            cfg['environment'], prior, old_cfg):
        raise ValueError('Historical highLR recipe differs from its completed contract')
    for name, digest in cfg['sources'].items():
        if base.sha256(ev._inside(root/name, root)) != digest:
            raise ValueError('Historical highLR source changed: '+name)
    assert_common(old_cfg, cfg)
    gate.validate_gate_receipt(json.loads((folder/'MAPPING_GATE.json').read_bytes()), cfg)
    metrics = copy.deepcopy(prior['metrics'])
    for condition in previous.CONDITIONS:
        if previous.verified_training(folder, cfg, condition) != source_receipt:
            raise ValueError('Historical highLR initialization differs')
        child = previous.child_dir(folder, condition)
        current = previous.condition_config(cfg, condition)
        for weights in ('model', 'ema'):
            contract = ev.contract(root, child, current, 'sra', weights)[-1]
            done = ev._verified_done(child/'eval/sra'/weights, contract)
            if done is None:
                raise ValueError('Historical highLR evaluation incomplete')
            value = json.loads(Path(done['metrics']).read_bytes())
            if value != summary['metrics'][condition+'_'+weights]:
                raise ValueError('Historical highLR metric and summary differ')
            metrics['high_'+condition+'_'+weights] = value
    for control in CONTROLS:
        for weights in ('model','ema'):
            if control+'_'+weights not in metrics:
                raise ValueError('Required baseline/SRA/SL1 reference missing')
    bundles = copy.deepcopy(prior['bundles'])
    bundles['backbone_lr'] = dict(run_relative=RUN, files=files)
    receipt = dict(version=1, bundles=bundles, metrics=metrics,
        high_workflow_signature=base.signature(cfg),
        high_protocol_sha256=files['PROTOCOL.json'],
        high_summary_sha256=files['SUMMARY.json'],
        controls=list(CONTROLS),
        policy='Verified controls read-only; primary baseline/SRA comparisons use backbone2e-5; no retraining')
    return receipt, old_cfg
