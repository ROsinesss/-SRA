"""Read-only JSON receipt verification for the immutable fast-EMA SRA controls.

No checkpoint, sample NPZ, or cached feature payload is opened by this module.
This verifies a recorded provenance chain, not an independent FID reproduction.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


_METRICS = ('fid', 'sfid', 'inception_score')
_EVAL_SOURCES = (
    'experiments/sra_official_pilot/sample.py',
    'experiments/sra_official_pilot/evaluate.py',
    'experiments/sra_official_pilot/core.py',
    'experiments/sra_numeric_parity/vendor/sit.py',
    'experiments/sra_numeric_parity/vendor/loss.py',
    'experiments/sra_numeric_parity/vendor/train.py',
    'scripts/disploss_paper_repro/sample_adm_npz.py',
    'scripts/disploss_official_sit/eval_adm_fid_official.py',
    'vae_utils.py', 'sitecustomize.py', 'models/__init__.py', 'models/dit.py',
    'utils/__init__.py', 'utils/setup.py', 'utils/metrics.py', 'utils/logger.py',
)


def _require(condition, message):
    if not condition:
        raise ValueError('Reference verification failed: '+message)


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value),
             'invalid SHA256 receipt')
    return value


def _relative(value):
    _require(isinstance(value, str) and value and '\\' not in value,
             'invalid relative receipt path')
    path = PurePosixPath(value)
    _require(not path.is_absolute() and '..' not in path.parts
             and ':' not in value and path.as_posix() == value,
             'unsafe relative receipt path: '+value)
    return path


def _inside(path, parent):
    """Containment and symlink check, including paths whose payload is absent."""
    path, parent = Path(path), Path(parent).resolve()
    try:
        resolved = path.resolve()
        resolved.relative_to(parent)
    except (ValueError, OSError, RuntimeError) as error:
        raise ValueError('Reference path escapes its allowed directory: '+str(path)) from error
    current = path.absolute()
    while True:
        _require(not current.is_symlink(), 'symlink receipt path: '+str(current))
        if current == parent or current == current.parent:
            break
        current = current.parent
    return resolved


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'duplicate JSON key: '+key)
        result[key] = value
    return result


def verify_reference(root, reference, expected_cfg):
    """Verify the exact old workflow and return JSON-only reusable evidence.

    ``expected_cfg`` must be freshly produced by the unchanged fast-EMA
    ``run.configure()`` on this server. Equality includes sources, environment,
    cache and evaluation input receipts. No relaxed/fallback comparison exists.
    ``files`` contains root-relative POSIX paths of verified JSON files only.
    """
    from experiments.sra_fast_ema_pilot import core as fast

    root = Path(root).resolve()
    supplied = Path(reference)
    reference = _inside(supplied if supplied.is_absolute() else root/supplied, root/'results')
    _require(reference != (root/'results').resolve() and reference.is_dir(),
             'reference must be an existing run directory below results')
    files = {}

    def read(path):
        path = _inside(path, reference)
        _require(path.suffix == '.json' and path.is_file(), 'missing JSON receipt: '+str(path))
        payload = path.read_bytes()
        result = json.loads(payload, object_pairs_hook=_object,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+value)))
        _require(isinstance(result, dict), 'JSON receipt must be an object: '+str(path))
        files[path.relative_to(root).as_posix()] = hashlib.sha256(payload).hexdigest()
        return result

    def path_receipt(value, parent):
        _require(isinstance(value, str) and value, 'missing recorded artifact path')
        # Production evaluator emits absolute paths. Relative aliases are not accepted.
        path = Path(value)
        _require(path.is_absolute(), 'recorded artifact path is not absolute')
        return _inside(path, parent)

    cfg = read(reference/'PROTOCOL.json')
    _require(cfg == expected_cfg, 'old PROTOCOL differs from current unchanged fast-EMA configuration')
    _require(cfg.get('steps') == 1000 and cfg.get('arms') == ['baseline', 'sra']
             and cfg.get('evaluation', {}).get('samples') == 10000, 'unexpected control protocol')
    workflow = _signature(cfg)
    summary = read(reference/'SUMMARY.json')
    _require(summary.get('status') == 'COMPLETE' and summary.get('error') is None
             and summary.get('workflow_signature') == workflow, 'incomplete or stale summary')
    for name, digest in cfg['sources'].items():
        path = _inside(root/str(_relative(name)), root)
        _require(path.is_file() and _sha(path) == _digest(digest), 'old source changed: '+name)

    smoke = read(reference/'GPU_SMOKE.json')
    _require(smoke.get('status') == 'PASS' and smoke.get('signature') == workflow,
             'GPU smoke receipt does not match workflow')
    _require([row.get('arm') for row in smoke['results']] == cfg['arms'], 'GPU smoke arms differ')
    inits, training = [], {}
    expected_steps = sorted(set([1, 2, 199, 200, 201]+list(range(10, 1001, 10))))
    for index, arm in enumerate(cfg['arms']):
        folder = reference/'train'/arm
        meta = read(folder/'metadata.json')
        done = read(folder/'TRAIN_DONE.json')
        protocol = fast.training_protocol(cfg, arm)
        sig = _signature(protocol)
        _require(meta.get('protocol') == protocol and meta.get('signature') == sig
                 and done.get('signature') == sig and done.get('step') == 1000,
                 'training signature/protocol/step differs: '+arm)
        expected_json = {'metadata.json'} | {f'records/step_{step:06d}.json' for step in expected_steps}
        receipts = done['files']
        _require(expected_json == {name for name in receipts if name.endswith('.json')},
                 'training JSON receipt set differs: '+arm)
        for name, digest in receipts.items():
            _relative(name)
            _digest(digest)
            _inside(folder/name, folder)
            if name.endswith('.json'):
                read(folder/name)
                _require(files[(folder/name).relative_to(root).as_posix()] == digest,
                         'training JSON hash differs: '+arm+'/'+name)
        _require({'latest.pt', 'checkpoint_final.pt'} <= set(receipts), 'missing checkpoint hash receipts')
        actual_logs = {p.name for p in (folder/'records').glob('*.json')}
        _require(actual_logs == {f'step_{step:06d}.json' for step in expected_steps},
                 'unexpected or missing training log: '+arm)
        for step in expected_steps:
            row = read(folder/'records'/f'step_{step:06d}.json')
            coefficient = fast.alignment_weight(arm, step)
            _require(row.get('step') == step and row.get('signature') == sig
                     and row.get('ema_decay') == .99 and row.get('alignment_weight') == coefficient,
                     'training log identity/schedule differs: '+arm+'/'+str(step))
            _require(all(_finite(row.get(key)) for key in
                         ('fm', 'alignment', 'objective', 'preclip_grad_norm', 'weighted_alignment')),
                     'nonfinite training metric: '+arm+'/'+str(step))
            _require(row['weighted_alignment'] == coefficient*row['alignment']
                     and row['objective'] == row['fm']+row['weighted_alignment']
                     and row.get('head_has_grad') is (coefficient > 0.)
                     and row.get('teacher_gradients_absent') is True,
                     'training log arithmetic/gradient receipt differs: '+arm+'/'+str(step))
        init = meta['initialization']
        sync = init['initial_teacher_sync']
        _require(init.get('backbone_source_sha256') == cfg['initial_sha256']
                 and init.get('head_seed') == 12345 and init.get('reset_class_seed') == cfg['seed']
                 and init.get('channels') == 'per-patch first four of eight',
                 'pretrained/class-reset/head initialization receipt differs')
        _require(sync.get('status') == 'EXACT_ALL_STATE' and sync.get('tensors') == 136
                 and sync.get('class_embedding_shape') == [366, 768]
                 and sync.get('student_state_sha256') == sync.get('teacher_state_sha256')
                 == init.get('initial_state_sha256'), 'initial teacher synchronization differs')
        _digest(init['initial_state_sha256'])
        _require(init == smoke['results'][index]['initialization'], 'smoke/train initialization differs')
        inits.append(init)
        training[arm] = dict(signature=sig, done=done)
    _require(inits[0] == inits[1], 'control arms have different initializations')

    metrics = {}
    for weights in ('model', 'ema'):
        for arm in cfg['arms']:
            folder = reference/'eval'/arm/weights
            done = read(folder/'DONE.json')
            protocol = done['protocol']
            checkpoint = protocol['checkpoint']
            checkpoint_path = path_receipt(checkpoint['path'], reference/'train'/arm)
            _require(checkpoint_path == (reference/'train'/arm/'checkpoint_final.pt').resolve()
                     and checkpoint['sha256'] == training[arm]['done']['files']['checkpoint_final.pt']
                     and isinstance(checkpoint['bytes'], int) and checkpoint['bytes'] > 0,
                     'evaluation checkpoint receipt differs: '+arm+'/'+weights)
            expected = dict(workflow_signature=workflow, train_signature=training[arm]['signature'],
                arm=arm, weights=weights, checkpoint=checkpoint,
                evaluation=cfg['evaluation'], input_receipts=cfg['evaluation_inputs'],
                sources={name:cfg['sources'][name] for name in _EVAL_SOURCES},
                time='r noise_to_data, unit unclamped; native official output4',
                sampler='legacy Heun; official native model; first3channel CFG',
                precision='legacy sampler bf16 autocast; VAE '+cfg['evaluation']['vae_dtype'])
            _require(protocol == expected and done.get('signature') == _signature(expected),
                     'evaluation protocol/signature differs: '+arm+'/'+weights)
            metric_path = path_receipt(done['metrics'], folder)
            metric = read(metric_path)
            _require(files[metric_path.relative_to(root).as_posix()] == _digest(done['metrics_sha256']),
                     'evaluation metric hash differs: '+arm+'/'+weights)
            _require(read(metric_path.parent/'evaluation_protocol.json') == expected,
                     'attempt protocol differs: '+arm+'/'+weights)
            key = arm+'_'+weights
            _require(metric == summary['metrics'][key] and metric.get('num_samples') == 10000
                     and all(_finite(metric.get(name)) for name in _METRICS),
                     'summary/metric values or sample count differ: '+key)
            sample = path_receipt(done['sample_npz'], folder)
            sampling = path_receipt(done['sampling_checkpoint'], folder)
            _require(sample.parent == sampling.parent == metric_path.parent,
                     'evaluation attempt artifact paths differ')
            _digest(done['sampling_checkpoint_sha256'])
            info = done['sample_info']
            _require(info.get('shape') == [10000, 256, 256, 3] and info.get('dtype') == 'uint8'
                     and info.get('npy_bytes') == 10000*256*256*3+128
                     and info.get('archive_bytes', 0) > info['npy_bytes'], 'invalid sample metadata receipt')
            metrics[key] = metric
        _require(summary['deltas'][weights] == {
            name:metrics['sra_'+weights][name]-metrics['baseline_'+weights][name]
            for name in _METRICS}, 'summary metric deltas differ: '+weights)
    _require(set(summary['metrics']) == set(metrics), 'unexpected/missing summary metric arms')
    return dict(reference_relative=reference.relative_to(root).as_posix(),
        workflow_signature=workflow, initialization=inits[0], metrics=metrics, files=dict(sorted(files.items())),
        verified_training_logs=2*len(expected_steps),
        verification='JSON provenance/metric consistency; not independent training or FID reproduction',
        limitations=[
            'No final/latest checkpoint, selected sampling weight, NPZ image payload, or feature cache is read or required.',
            'Historical large-payload hashes and sample headers are checked as linked JSON receipts only, not rehashed.',
            'Current source code, workflow/environment/input receipts, training JSON, and evaluation JSON are verified exactly.',
        ])
