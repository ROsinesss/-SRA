"""Read-only reuse gate for the completed original Top-64 target condition.

Only historical JSON receipts and the small statistics payload are read. The
caller validates the nested full-768 and baseline/SRA contexts beforehand.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.sra_residual_target.reference import (
    _METRICS, _EVAL_SOURCES, _require, _signature, _sha, _digest,
    _relative, _inside, _finite, _object,
)


def verify_top64_reference(root, reference, expected_cfg):
    """Verify the exact old Top-64 condition without loading model/image data.

    ``expected_cfg`` must come from the unchanged residual-ablation
    ``run.configure()`` now, not from the reference itself. That call verifies
    its nested full-768 and baseline/SRA controls. This gate deliberately does
    not verify or reuse the master's separate residual-only condition.
    """
    from experiments.sra_residual_ablation import core as oldcore, run as oldrun
    from experiments.sra_fast_ema_pilot import core as fast

    root = Path(root).resolve()
    supplied = Path(reference)
    reference = _inside(supplied if supplied.is_absolute() else root/supplied, root/'results')
    _require(reference != (root/'results').resolve() and reference.is_dir(),
             'Top64 reference must be an existing run below results')
    files = {}

    def read(path):
        path = _inside(path, reference)
        _require(path.suffix == '.json' and path.is_file(), 'missing Top64-reference JSON: '+str(path))
        payload = path.read_bytes()
        value = json.loads(payload, object_pairs_hook=_object,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))
        _require(isinstance(value, dict), 'Top64-reference JSON must be an object')
        files[path.relative_to(root).as_posix()] = hashlib.sha256(payload).hexdigest()
        return value

    def recorded_path(value, parent):
        _require(isinstance(value, str) and value and Path(value).is_absolute(),
                 'Top64 artifact path is not absolute')
        return _inside(Path(value), parent)

    cfg = read(reference/'PROTOCOL.json')
    _require(cfg == expected_cfg, 'Top64 master PROTOCOL differs from current unchanged ablation configuration')
    _require(cfg.get('version') == 'sra_residual_ablation_1k_v1'
             and cfg.get('method') == 'residual_target_ablation'
             and cfg.get('arms') == ['top64', 'residual_only']
             and cfg.get('steps') == 1000 and cfg.get('evaluation', {}).get('samples') == 10000,
             'unexpected Top64 master control protocol')
    workflow = _signature(cfg)
    summary = read(reference/'SUMMARY.json')
    _require(summary.get('status') == 'COMPLETE' and summary.get('error') is None
             and summary.get('workflow_signature') == workflow, 'incomplete or stale Top64 master summary')
    _require(summary.get('reference_verification') == cfg['comparison']
             and summary.get('base_reference') == cfg['base_reference'], 'Top64 nested context verification differs')
    _require(isinstance(cfg.get('sources'), dict) and len(cfg['sources']) == 63,
             'unexpected Top64 pinned source set')
    for name, digest in cfg['sources'].items():
        path = _inside(root/str(_relative(name)), root)
        _require(path.is_file() and _sha(path) == _digest(digest), 'Top64 reference source changed: '+name)

    child = reference/'top64'
    child_cfg = oldrun.arm_config(cfg, 'top64')
    _require(read(child/'PROTOCOL.json') == child_cfg, 'Top64 child PROTOCOL differs')
    child_workflow = _signature(child_cfg)
    smoke = read(child/'GPU_SMOKE.json')
    _require(smoke.get('status') == 'PASS' and smoke.get('signature') == child_workflow
             and smoke.get('mode') == 'top64' and len(smoke.get('updates', [])) == 3,
             'Top64 GPU smoke does not match child workflow')

    folder = child/'train'/'sra'
    meta, done = read(folder/'metadata.json'), read(folder/'TRAIN_DONE.json')
    protocol = oldcore.training_protocol(child_cfg)
    sig = _signature(protocol)
    _require(meta.get('protocol') == protocol and meta.get('signature') == sig
             and done.get('signature') == sig and done.get('step') == 1000,
             'Top64 training signature/protocol/step differs')
    expected_steps = sorted(set([1, 2, 199, 200, 201]+list(range(10, 1001, 10))))
    expected_json = {'metadata.json'} | {f'records/step_{step:06d}.json' for step in expected_steps}
    receipts = done['files']
    _require(set(receipts) == expected_json | {'latest.pt', 'checkpoint_final.pt', 'statistics.pt'},
             'Top64 training receipt set differs')
    for name, digest in receipts.items():
        _relative(name)
        _digest(digest)
        path = _inside(folder/name, folder)
        if name.endswith('.json'):
            read(path)
            _require(files[path.relative_to(root).as_posix()] == digest,
                     'Top64 training JSON hash differs: '+name)
    statistics = _inside(folder/'statistics.pt', folder)
    _require(statistics.is_file(), 'missing Top64 statistics.pt')
    _require(_sha(statistics) == receipts['statistics.pt'], 'Top64 statistics.pt hash differs')
    files[statistics.relative_to(root).as_posix()] = receipts['statistics.pt']
    _require({p.name for p in (folder/'records').glob('*.json')} ==
             {f'step_{step:06d}.json' for step in expected_steps}, 'missing or unexpected Top64 training log')
    stats_config = dict(dim=768, decay=.95, refresh=50, ridge=.01, epsilon=.05,
                        mode='top64', top_k=64)
    for step in expected_steps:
        row = read(folder/'records'/f'step_{step:06d}.json')
        coefficient = fast.alignment_weight('sra', step)
        _require(row.get('step') == step and row.get('signature') == sig
                 and row.get('ema_decay') == .99 and row.get('alignment_weight') == coefficient,
                 'Top64 training log identity/schedule differs: '+str(step))
        _require(all(_finite(row.get(key)) for key in
                     ('fm', 'alignment', 'objective', 'preclip_grad_norm', 'weighted_alignment')),
                 'nonfinite Top64 training metric')
        _require(row['weighted_alignment'] == coefficient*row['alignment']
                 and row['objective'] == row['fm']+row['weighted_alignment']
                 and row.get('head_has_grad') is (coefficient > 0.)
                 and row.get('teacher_gradients_absent') is True
                 and row.get('target_cold_start') is (step == 1),
                 'Top64 training log arithmetic/gradient receipt differs')
        for name, completed in (('statistics_used', step-1), ('statistics_after', step)):
            stat = row[name]
            _require(stat.get('config') == stats_config and stat.get('updates') == completed
                     and stat.get('ready') is (completed > 0)
                     and stat.get('total_tokens') == completed*65536
                     and stat.get('last_tokens') == (65536 if completed else 0)
                     and stat.get('refresh_step') == (max(1, completed//50*50) if completed else 0),
                     'Top64 statistics counters/configuration differ: '+str(step)+'/'+name)
    init = meta['initialization']
    sync = init['initial_teacher_sync']
    _require(init == cfg['comparison']['initialization'] == smoke.get('initialization'),
             'Top64 initialization differs from nested controls/smoke')
    _require(init.get('backbone_source_sha256') == cfg['initial_sha256']
             and init.get('head_seed') == 12345 and init.get('reset_class_seed') == cfg['seed']
             and init.get('channels') == 'per-patch first four of eight', 'Top64 pretrained/head initialization differs')
    _require(sync.get('status') == 'EXACT_ALL_STATE' and sync.get('tensors') == 136
             and sync.get('class_embedding_shape') == [366, 768]
             and sync.get('student_state_sha256') == sync.get('teacher_state_sha256')
             == init.get('initial_state_sha256'), 'Top64 initial teacher synchronization differs')
    _digest(init['initial_state_sha256'])

    # A byte hash links the saved statistics to training. The JSON description
    # is checked for identity/counters only, not independently re-derived here.
    final_stats = summary['statistics']['top64']
    _require(final_stats.get('signature') == sig and final_stats.get('updates') == 1000
             and final_stats.get('refresh_step') == 1000 and final_stats.get('total_tokens') == 65536000
             and final_stats.get('config') == stats_config, 'Top64 summary statistics identity differs')

    metrics = dict(cfg['comparison']['metrics'])
    controls = {arm+'_'+weight for arm in ('baseline', 'sra', 'residual') for weight in ('model', 'ema')}
    _require(set(metrics) == controls, 'Top64 nested control metric set differs')
    for key, value in metrics.items():
        _require(value == summary['metrics'].get(key), 'Top64 summary changed nested control metric: '+key)
    for weights in ('model', 'ema'):
        eval_folder = child/'eval'/'sra'/weights
        receipt = read(eval_folder/'DONE.json')
        evaluation = receipt['protocol']
        checkpoint = evaluation['checkpoint']
        cp_path = recorded_path(checkpoint['path'], folder)
        _require(cp_path == (folder/'checkpoint_final.pt').resolve()
                 and checkpoint['sha256'] == receipts['checkpoint_final.pt']
                 and isinstance(checkpoint['bytes'], int) and not isinstance(checkpoint['bytes'], bool)
                 and checkpoint['bytes'] > 0, 'Top64 evaluation checkpoint receipt differs')
        expected = dict(workflow_signature=child_workflow, train_signature=sig, arm='sra', weights=weights,
            checkpoint=checkpoint, evaluation=cfg['evaluation'], input_receipts=cfg['evaluation_inputs'],
            sources={name:cfg['sources'][name] for name in _EVAL_SOURCES},
            time='r noise_to_data, unit unclamped; native official output4',
            sampler='legacy Heun; official native model; first3channel CFG',
            precision='legacy sampler bf16 autocast; VAE '+cfg['evaluation']['vae_dtype'])
        _require(evaluation == expected and receipt.get('signature') == _signature(expected),
                 'Top64 evaluation protocol/signature differs: '+weights)
        metric_path = recorded_path(receipt['metrics'], eval_folder)
        value = read(metric_path)
        _require(files[metric_path.relative_to(root).as_posix()] == _digest(receipt['metrics_sha256']),
                 'Top64 evaluation metric hash differs: '+weights)
        _require(read(metric_path.parent/'evaluation_protocol.json') == expected,
                 'Top64 evaluation attempt protocol differs')
        key = 'top64_'+weights
        _require(value == summary['metrics'].get(key) and value.get('num_samples') == 10000
                 and all(_finite(value.get(name)) for name in _METRICS)
                 and value.get('ref_npz') == cfg['evaluation_inputs']['reference']['path']
                 and value.get('inception_graph') == cfg['evaluation_inputs']['graph']['path'],
                 'Top64 summary/metric value or evaluation input differs: '+weights)
        sample = recorded_path(receipt['sample_npz'], eval_folder)
        selected = recorded_path(receipt['sampling_checkpoint'], eval_folder)
        _require(sample.parent == selected.parent == metric_path.parent
                 and sample.name == f'samples_sra_{weights}_n10000_s42.npz'
                 and selected.name == f'sampling_{weights}.pt'
                 and value.get('sample_npz') == str(sample), 'Top64 evaluation artifact paths differ')
        _digest(receipt['sampling_checkpoint_sha256'])
        info = receipt['sample_info']
        _require(info.get('shape') == [10000, 256, 256, 3] and info.get('dtype') == 'uint8'
                 and info.get('npy_bytes') == 10000*256*256*3+128
                 and isinstance(info.get('archive_bytes'), int) and not isinstance(info['archive_bytes'], bool)
                 and info['archive_bytes'] > info['npy_bytes'], 'Top64 sample metadata receipt differs')
        tag = f'sra_{weights}_n10000_s42'
        sampling = read(metric_path.parent/'results.json')
        sampling_summary = read(metric_path.parent/f'summary_{tag}.json')
        _require(sampling == {tag:sampling_summary}, 'Top64 sampler summary/results differ')
        _require(sampling_summary.get('tag') == tag and sampling_summary.get('num_samples') == 10000
                 and sampling_summary.get('batch_size') == cfg['evaluation']['batch']
                 and sampling_summary.get('num_steps') == cfg['evaluation']['steps']
                 and sampling_summary.get('cfg_scale') == cfg['evaluation']['cfg']
                 and sampling_summary.get('sampler') == 'heun'
                 and sampling_summary.get('label_mode') == cfg['evaluation']['label_mode']
                 and sampling_summary.get('time_scale') == 1.0 and sampling_summary.get('time_max') is None
                 and sampling_summary.get('ckpt') == str(selected)
                 and sampling_summary.get('npz') == str(sample)
                 and sampling_summary.get('summary') == str(metric_path.parent/f'summary_{tag}.json'),
                 'Top64 sampler options or artifact receipts differ')
        metrics[key] = value
        for arm in ('baseline', 'sra', 'residual'):
            expected_delta = {name:value[name]-metrics[arm+'_'+weights][name] for name in _METRICS}
            _require(summary['deltas'][weights].get('top64_minus_'+arm) == expected_delta,
                     'Top64 summary metric deltas differ: '+weights+'/'+arm)
    expected_master = set(metrics) | {'residual_only_model', 'residual_only_ema'}
    _require(set(summary['metrics']) == expected_master, 'unexpected/missing Top64 master metric arms')
    # Archive all small Top64 JSON, not the unverified residual-only condition.
    for path in sorted(child.rglob('*.json')):
        read(path)
    return dict(reference_relative=reference.relative_to(root).as_posix(),
        workflow_signature=workflow, initialization=init, metrics=metrics,
        files=dict(sorted(files.items())), verified_training_logs=len(expected_steps),
        verification='Top64 JSON provenance/metrics and statistics bytes; not independent FID reproduction',
        limitations=[
            'No final/latest model checkpoint, selected sampling weight, image NPZ, or cache payload is read or required.',
            'Their hashes/sample headers are linked historical JSON receipts only.',
            'statistics.pt is required and hashed as bytes, not deserialized or independently interpreted.',
            'The caller first validates the nested full-768 and baseline/SRA provenance; their files are not recopied here.',
            'The separate residual-only condition in the old master summary is not verified or reused by this gate.',
        ])
