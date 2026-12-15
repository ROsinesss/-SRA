"""Read-only original Top64 full-state source and accepted 3K/5K controls.

The original Top64 gate is reused without changing it. Historical baseline/SRA
results are pinned to the bytes already accepted on 25 October, so no large
historical evaluation checkpoint or image archive is needed for this reuse.
Only the actual Top64 latest.pt is streamed and later restored by the trainer.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from experiments.sra_residual_target import reference as historical
from experiments.sra_top64_subspace.reference import verify_top64_reference

HERE = Path(__file__).resolve().parent
TOP64_REFERENCE = 'results/places365_sra_residual_ablation_1k_v1'
BASELINE_REFERENCE = 'results/places365_sra_continue_5k_v1'
METRICS = ('fid', 'sfid', 'inception_score')


def _read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=historical._object,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))


def _verify_baseline(root, expected_cfg, manifest):
    """Verify pinned small receipts, not model/NPZ payloads or FID recomputation."""
    root = Path(root).resolve()
    historical._require(manifest.get('reference_relative') == BASELINE_REFERENCE,
                        'Unexpected accepted baseline reference')
    files = manifest['files']
    historical._require(isinstance(files, dict) and bool(files), 'Empty accepted baseline receipt set')
    allowed = (BASELINE_REFERENCE+'/', 'results/places365_sra_fast_ema_1k_v1/')
    for name, digest in files.items():
        relative = historical._relative(name)
        historical._require(name.endswith('.json') and name.startswith(allowed),
                            'Unexpected accepted baseline receipt path')
        path = historical._inside(root/relative, root/'results')
        historical._require(path.is_file() and historical._sha(path) == historical._digest(digest),
                            'Accepted baseline JSON changed or missing: '+name)
    for name, digest in manifest['sources'].items():
        path = historical._inside(root/historical._relative(name), root)
        historical._require(path.is_file() and historical._sha(path) == historical._digest(digest),
                            'Accepted baseline source changed: '+name)
    ref = historical._inside(root/BASELINE_REFERENCE, root/'results')
    cfg, summary = _read(ref/'PROTOCOL.json'), _read(ref/'SUMMARY.json')
    historical._require(historical._signature(cfg) == manifest['workflow_signature']
        == summary.get('workflow_signature') and summary.get('status') == 'COMPLETE'
        and summary.get('error') is None and summary.get('completed_milestones') == [3000, 5000],
        'Accepted baseline workflow is not the completed 1K-to-5K continuation')
    historical._require(cfg['sources'] == manifest['sources'] and cfg['steps'] == 5000
        and cfg['arms'] == ['baseline', 'sra'], 'Accepted baseline protocol differs')
    # These are the shared data, initialization, optimizer, clock, arithmetic
    # and evaluation substrate. The target and auxiliary schedule are NOT equal.
    for name in ('seed', 'initial_checkpoint', 'initial_sha256', 'cache', 'optimizer',
                 'clock', 'precision', 'baseline', 'evaluation', 'evaluation_inputs',
                 'environment', 'initialization_check', 'primary'):
        historical._require(cfg[name] == expected_cfg[name],
                            'Top64/baseline common setting differs: '+name)
    historical._require(cfg['comparison']['initialization'] == expected_cfg['comparison']['initialization'],
                        'Top64/baseline initialization differs')
    metrics = summary['metrics']
    historical._require(set(metrics) == {'1000', '3000', '5000'}, 'Missing accepted baseline milestones')
    for step, rows in metrics.items():
        historical._require(set(rows) == {a+'_'+w for a in ('baseline', 'sra') for w in ('model', 'ema')},
                            'Missing accepted raw/EMA baseline/SRA metrics: '+step)
        for value in rows.values():
            historical._require(value['num_samples'] == 10000
                and all(historical._finite(value.get(name)) for name in METRICS),
                'Nonfinite or wrong-size accepted metric')
    return dict(reference_relative=BASELINE_REFERENCE,
        workflow_signature=manifest['workflow_signature'], metrics=copy.deepcopy(metrics),
        files=copy.deepcopy(files), accepted_evidence=manifest['accepted_evidence'],
        verification='Previously audited baseline/SRA JSON exact-byte reuse; no historical model/NPZ payload read')


def verify_controls(root, expected_master):
    from experiments.sra_residual_ablation import run as oldrun

    root = Path(root).resolve()
    accepted = _read(HERE/'ACCEPTED_REFERENCES.json')
    historical._require(accepted.get('version') == 1, 'Unknown accepted-reference manifest version')
    top64 = verify_top64_reference(root, TOP64_REFERENCE, expected_master)
    child_cfg = oldrun.arm_config(expected_master, 'top64')
    baseline = _verify_baseline(root, child_cfg, accepted['baseline'])
    # Enforce actual complete resume bytes, not the final-only model export.
    folder = historical._inside(root/TOP64_REFERENCE/'top64/train/sra', root/'results')
    done, meta = _read(folder/'TRAIN_DONE.json'), _read(folder/'metadata.json')
    latest = historical._inside(folder/'latest.pt', folder)
    historical._require(latest.is_file(), 'Missing original Top64 latest.pt; final weights cannot replace full resume state')
    before = latest.stat()
    actual = historical._sha(latest)
    after = latest.stat()
    historical._require(before.st_size > 0
        and (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        and actual == historical._digest(done['files']['latest.pt']),
        'Original Top64 latest.pt changed or differs from completion receipt')
    historical._require(done['step'] == 1000 and done['signature'] == meta['signature'],
                        'Original Top64 source is not the accepted 1K completion')
    top64 = copy.deepcopy(top64)
    top64['resume_sources'] = {'sra': dict(relative=latest.relative_to(root).as_posix(),
        sha256=actual, bytes=after.st_size, signature=done['signature'], step=1000)}
    files = dict(top64['files'])
    for receipt in (baseline, expected_master['comparison'], expected_master['base_reference']):
        for name, digest in receipt['files'].items():
            if name in files and files[name] != digest:
                raise ValueError('Conflicting reference receipt: '+name)
            path = historical._inside(root/historical._relative(name), root/'results')
            historical._require(path.is_file() and historical._sha(path) == digest,
                                'Reference changed during verification: '+name)
            files[name] = digest
    return dict(top64_config=child_cfg, top64=top64, baseline=baseline,
        files=dict(sorted(files.items())), initialization=top64['initialization'],
        verification='Accepted historical controls plus actual complete original Top64 resume hash; trainer validates all states',
        limitations=['Historical baseline/SRA and Top64 FID values are reused from audited JSON, not independently recomputed.',
            'Only Top64 latest.pt and small target-statistics payloads are required; historical final/NPZ payloads are not read.',
            'No constant-weight Top64 3K/5K control exists; this run cannot isolate cosine-decay benefit from longer training.'])
