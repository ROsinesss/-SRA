"""Read-only reuse gate for the completed full-768 residual soft-ZCA run.

Large model/image/cache payloads are neither required nor opened.  The small
final statistics tensor file is required and hashed, without deserialization.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.sra_residual_target.reference import (
    _METRICS, _EVAL_SOURCES, _require, _signature, _sha, _digest,
    _relative, _inside, _finite, _object,
)


def verify_full_reference(root, reference, expected_cfg):
    """Check exact old configuration and return portable evidence receipts.

    ``expected_cfg`` comes from the unchanged full residual run.configure()
    on the server; that call has already validated its nested baseline/SRA
    controls against their current configuration.  No fallback is accepted.
    """
    from experiments.sra_residual_target import core as full
    from experiments.sra_fast_ema_pilot import core as fast

    root = Path(root).resolve()
    supplied = Path(reference)
    reference = _inside(supplied if supplied.is_absolute() else root/supplied, root/'results')
    _require(reference != (root/'results').resolve() and reference.is_dir(),
             'full reference must be an existing run below results')
    files = {}

    def read(path):
        path = _inside(path, reference)
        _require(path.suffix == '.json' and path.is_file(), 'missing full-reference JSON: '+str(path))
        payload = path.read_bytes()
        value = json.loads(payload, object_pairs_hook=_object,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))
        _require(isinstance(value, dict), 'full-reference JSON must be an object')
        files[path.relative_to(root).as_posix()] = hashlib.sha256(payload).hexdigest()
        return value

    def recorded_path(value, parent):
        _require(isinstance(value, str) and value and Path(value).is_absolute(),
                 'full-reference artifact path is not absolute')
        return _inside(Path(value), parent)

    cfg = read(reference/'PROTOCOL.json')
    _require(cfg == expected_cfg, 'full PROTOCOL differs from current unchanged residual configuration')
    _require(cfg.get('method') == 'residual_whitened_h2' and cfg.get('arms') == ['sra']
             and cfg.get('steps') == 1000 and cfg.get('evaluation', {}).get('samples') == 10000,
             'unexpected full residual control protocol')
    workflow = _signature(cfg)
    summary = read(reference/'SUMMARY.json')
    _require(summary.get('status') == 'COMPLETE' and summary.get('error') is None
             and summary.get('workflow_signature') == workflow, 'incomplete or stale full summary')
    _require(summary.get('reference_verification') == cfg['comparison'], 'nested control verification differs')
    for name, digest in cfg['sources'].items():
        path = _inside(root/str(_relative(name)), root)
        _require(path.is_file() and _sha(path) == _digest(digest), 'full reference source changed: '+name)

    smoke = read(reference/'GPU_SMOKE.json')
    _require(smoke.get('status') == 'PASS' and smoke.get('signature') == workflow,
             'full GPU smoke does not match workflow')
    _require(len(smoke.get('updates', [])) == 3, 'full GPU smoke update count differs')
    folder = reference/'train'/'sra'
    meta, done = read(folder/'metadata.json'), read(folder/'TRAIN_DONE.json')
    protocol = full.training_protocol(cfg)
    sig = _signature(protocol)
    _require(meta.get('protocol') == protocol and meta.get('signature') == sig
             and done.get('signature') == sig and done.get('step') == 1000,
             'full training signature/protocol/step differs')
    expected_steps = sorted(set([1, 2, 199, 200, 201]+list(range(10, 1001, 10))))
    expected_json = {'metadata.json'} | {f'records/step_{step:06d}.json' for step in expected_steps}
    receipts = done['files']
    _require(set(receipts) == expected_json | {'latest.pt', 'checkpoint_final.pt', 'statistics.pt'},
             'full training receipt set differs')
    for name, digest in receipts.items():
        _relative(name)
        _digest(digest)
        path = _inside(folder/name, folder)
        if name.endswith('.json'):
            read(path)
            _require(files[path.relative_to(root).as_posix()] == digest,
                     'full training JSON hash differs: '+name)
    statistics = _inside(folder/'statistics.pt', folder)
    _require(statistics.is_file(), 'missing full statistics.pt')
    _require(_sha(statistics) == receipts['statistics.pt'], 'full statistics.pt hash differs')
    files[statistics.relative_to(root).as_posix()] = receipts['statistics.pt']
    _require({p.name for p in (folder/'records').glob('*.json')} ==
             {f'step_{step:06d}.json' for step in expected_steps}, 'missing or unexpected full training log')
    stats_config = dict(dim=768, decay=.95, refresh=50, ridge=.01, epsilon=.05)
    for step in expected_steps:
        row = read(folder/'records'/f'step_{step:06d}.json')
        coefficient = fast.alignment_weight('sra', step)
        _require(row.get('step') == step and row.get('signature') == sig
                 and row.get('ema_decay') == .99 and row.get('alignment_weight') == coefficient,
                 'full training log identity/schedule differs: '+str(step))
        _require(all(_finite(row.get(key)) for key in
                     ('fm', 'alignment', 'objective', 'preclip_grad_norm', 'weighted_alignment')),
                 'nonfinite full training metric')
        _require(row['weighted_alignment'] == coefficient*row['alignment']
                 and row['objective'] == row['fm']+row['weighted_alignment']
                 and row.get('head_has_grad') is (coefficient > 0.)
                 and row.get('teacher_gradients_absent') is True
                 and row.get('target_cold_start') is (step == 1),
                 'full training log arithmetic/gradient receipt differs')
        for name, completed in (('statistics_used', step-1), ('statistics_after', step)):
            stat = row[name]
            _require(stat.get('config') == stats_config and stat.get('updates') == completed
                     and stat.get('ready') is (completed > 0)
                     and stat.get('total_tokens') == completed*65536
                     and stat.get('last_tokens') == (65536 if completed else 0)
                     and stat.get('refresh_step') == (max(1, completed//50*50) if completed else 0),
                     'full statistics counters/configuration differ: '+str(step)+'/'+name)
    init = meta['initialization']
    sync = init['initial_teacher_sync']
    _require(init == cfg['comparison']['initialization'] == smoke.get('initialization'),
             'full initialization differs from nested controls/smoke')
    _require(init.get('backbone_source_sha256') == cfg['initial_sha256']
             and init.get('head_seed') == 12345 and init.get('reset_class_seed') == cfg['seed']
             and init.get('channels') == 'per-patch first four of eight', 'full pretrained/head initialization differs')
    _require(sync.get('status') == 'EXACT_ALL_STATE' and sync.get('tensors') == 136
             and sync.get('class_embedding_shape') == [366, 768]
             and sync.get('student_state_sha256') == sync.get('teacher_state_sha256')
             == init.get('initial_state_sha256'), 'full initial teacher synchronization differs')
    _digest(init['initial_state_sha256'])

    metrics = dict(cfg['comparison']['metrics'])
    _require(set(metrics) == {'baseline_model', 'baseline_ema', 'sra_model', 'sra_ema'},
             'nested control metric set differs')
    for key, value in metrics.items():
        _require(value == summary['metrics'].get(key), 'full summary changed nested control metric: '+key)
    for weights in ('model', 'ema'):
        eval_folder = reference/'eval'/'sra'/weights
        receipt = read(eval_folder/'DONE.json')
        evaluation = receipt['protocol']
        checkpoint = evaluation['checkpoint']
        cp_path = recorded_path(checkpoint['path'], folder)
        _require(cp_path == (folder/'checkpoint_final.pt').resolve()
                 and checkpoint['sha256'] == receipts['checkpoint_final.pt']
                 and isinstance(checkpoint['bytes'], int) and not isinstance(checkpoint['bytes'], bool)
                 and checkpoint['bytes'] > 0, 'full evaluation checkpoint receipt differs')
        expected = dict(workflow_signature=workflow, train_signature=sig, arm='sra', weights=weights,
            checkpoint=checkpoint, evaluation=cfg['evaluation'], input_receipts=cfg['evaluation_inputs'],
            sources={name:cfg['sources'][name] for name in _EVAL_SOURCES},
            time='r noise_to_data, unit unclamped; native official output4',
            sampler='legacy Heun; official native model; first3channel CFG',
            precision='legacy sampler bf16 autocast; VAE '+cfg['evaluation']['vae_dtype'])
        _require(evaluation == expected and receipt.get('signature') == _signature(expected),
                 'full evaluation protocol/signature differs: '+weights)
        metric_path = recorded_path(receipt['metrics'], eval_folder)
        value = read(metric_path)
        _require(files[metric_path.relative_to(root).as_posix()] == _digest(receipt['metrics_sha256']),
                 'full evaluation metric hash differs: '+weights)
        _require(read(metric_path.parent/'evaluation_protocol.json') == expected,
                 'full evaluation attempt protocol differs')
        key = 'residual_'+weights
        _require(value == summary['metrics'].get(key) and value.get('num_samples') == 10000
                 and all(_finite(value.get(name)) for name in _METRICS),
                 'full summary/metric value or sample count differs: '+weights)
        sample = recorded_path(receipt['sample_npz'], eval_folder)
        selected = recorded_path(receipt['sampling_checkpoint'], eval_folder)
        _require(sample.parent == selected.parent == metric_path.parent
                 and value.get('sample_npz') == str(sample), 'full evaluation artifact paths differ')
        _digest(receipt['sampling_checkpoint_sha256'])
        info = receipt['sample_info']
        _require(info.get('shape') == [10000, 256, 256, 3] and info.get('dtype') == 'uint8'
                 and info.get('npy_bytes') == 10000*256*256*3+128
                 and info.get('archive_bytes', 0) > info['npy_bytes'], 'full sample metadata receipt differs')
        metrics[key] = value
        expected_delta = {'residual_minus_'+arm: {
            name:value[name]-metrics[arm+'_'+weights][name] for name in _METRICS}
            for arm in ('baseline', 'sra')}
        _require(summary['deltas'][weights] == expected_delta, 'full summary metric deltas differ: '+weights)
    _require(set(summary['metrics']) == set(metrics), 'unexpected/missing full summary metric arms')
    # Include all small JSON evidence, even optional sampler summaries, without
    # pretending those auxiliary files replace the stricter contracts above.
    for path in sorted(reference.rglob('*.json')):
        read(path)
    return dict(reference_relative=reference.relative_to(root).as_posix(),
        workflow_signature=workflow, initialization=init, metrics=metrics,
        files=dict(sorted(files.items())), verified_training_logs=len(expected_steps),
        verification='Full residual JSON provenance/metrics and statistics bytes; not independent FID reproduction',
        limitations=[
            'No final/latest model checkpoint, selected sampling weight, image NPZ, or cache payload is read or required.',
            'Their hashes/sample headers are linked historical JSON receipts only.',
            'statistics.pt is required and hashed as bytes, not deserialized or interpreted by this verifier.',
            'The nested baseline/SRA provenance is validated by the caller before this exact full-configuration comparison.',
        ])
