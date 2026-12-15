"""Read-only consistency audit of the fixed50K-teacher/1K-student evidence."""
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tarfile
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit.anchored_self_distill import tensor_digest

ARMS = ('baseline', 'raw_h10', 'top64_h10')
KEYS = ('fid', 'sfid', 'inception_score')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(value):
    return digest(json.dumps(value, sort_keys=True).encode())


def common(contract):
    return {k:v for k,v in contract.items() if k not in ('checkpoint', 'train_signature')}


def read_archive(path):
    with tarfile.open(path) as tar:
        members = tar.getmembers()
        assert len(set(m.name for m in members)) == len(members), 'Duplicate members'
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute()
            and '..' not in PurePosixPath(m.name).parts for m in members), 'Unsafe archive'
        return {m.name:tar.extractfile(m).read() for m in members}


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10), (a,b)


def main():
    torch.set_num_threads(1)
    data = read_archive(ROOT/'results/places365_fixed50k_teacher_1k_v1_RESULTS.tar.gz')
    js = lambda name:json.loads(data[name])
    receipt = js('shared/PROTOCOL.json')
    cfg = receipt['protocol']
    assert signature(cfg) == receipt['signature']
    expected = dict(workflow='places365_fixed50k_teacher_1k_v1', smoke=False, steps=1000,
        micro_batch=8, accum=32, seed=0, lr=2e-5, coefficient=.5, student_layer=6, teacher_layer=10,
        init='pretrained/disploss_checkpoints/sit_b2_disploss.pt',
        teacher='results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt',
        data='data/places365_geometry_pilot_spc64', training_rows=40880,
        rank=64, calibration_seed=9001, calibration_batches=100, calibration_batch=32,
        gate=False, warmup=0, patch_weights=False, cleanup=False)
    for key,value in expected.items():
        assert cfg[key] == value, key
    for name,value in cfg['sources'].items():
        assert digest(data['source/'+name]) == value, name
        assert digest((ROOT/name).read_bytes()) == value, ('Local source differs',name)
    done = js('shared/targets.DONE.json')
    assert done['signature'] == receipt['signature']
    for name,value in done['files'].items():
        assert digest(data['shared/'+name]) == value, name
    payload = torch.load(io.BytesIO(data['shared/targets.pt']), map_location='cpu', weights_only=True)
    assert payload['signature'] == receipt['signature'] and payload['teacher_digest'] == cfg['teacher_model_digest']
    stats = payload['stats']
    assert stats['rank'] == 64 and stats['count'] == 819200
    assert all(torch.isfinite(value).all() for value in stats.values() if isinstance(value,torch.Tensor))
    cov = stats['covariance']
    torch.testing.assert_close(cov, cov.T, rtol=1e-10, atol=1e-10)
    eigenvalues,vectors = torch.linalg.eigh(cov)
    assert eigenvalues.min() > 0
    eigenvalues,vectors = eigenvalues.flip(0),vectors.flip(1)
    basis = vectors[:,:64]
    matrix = (basis*eigenvalues[:64].rsqrt()[None,:])@basis.T
    torch.testing.assert_close(eigenvalues, stats['eigenvalues'], rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(matrix, stats['matrix'], rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(stats['matrix'], stats['matrix'].T, rtol=1e-10, atol=1e-10)
    projection = stats['basis']@stats['basis'].T
    torch.testing.assert_close(projection, basis@basis.T, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(stats['basis'].T@stats['basis'],torch.eye(64,dtype=cov.dtype),rtol=1e-9,atol=1e-9)
    torch.testing.assert_close(stats['matrix']@cov@stats['matrix'],projection,rtol=1e-7,atol=1e-8)
    tail_leakage = float((stats['matrix']@vectors[:,64:]).abs().max())
    assert tail_leakage < 1e-9
    close(float(stats['raw_scale']),float((cov.trace()/768).sqrt()))
    operator_digest = tensor_digest({k:stats[k] for k in ('matrix','raw_scale')})
    cal = js('shared/calibration.json')
    diag = cal['diagnostics']
    assert cal['signature'] == receipt['signature']
    assert cal['images'] == len(cal['rows']) == len(set(cal['rows'])) == 3200
    assert 0 <= min(cal['rows']) < max(cal['rows']) < 46720
    assert cal['unique_original_images'] == len(set(i//2 for i in cal['rows']))
    assert cal['teacher_code_interval'] == [.9,1.]
    assert cal['teacher_before'] == cal['teacher_after'] == cfg['teacher_model_digest']
    assert diag['tokens'] == 819200 and diag['dimension'] == 768 and diag['rank'] == 64
    torch.testing.assert_close(torch.tensor(diag['eigenvalues_descending'],dtype=torch.float64),eigenvalues,rtol=1e-7,atol=1e-8)
    close(diag['raw_scalar_std'],float(stats['raw_scale']))
    close(diag['retained_variance_fraction'],float(eigenvalues[:64].sum()/eigenvalues.sum()))
    close(diag['boundary_gap_relative_to_largest'],float((eigenvalues[63]-eigenvalues[64])/eigenvalues[0]))
    close(diag['largest_gain'],float(eigenvalues[:64].rsqrt().max()))
    summary = js('SUMMARY.json')
    logs_by_arm,metrics,contracts,initial = {},{},[],[]
    checked = 0
    for arm in ARMS:
        branch = js(arm+'/PROTOCOL.json')
        assert signature(branch['protocol']) == branch['signature'] == signature(dict(shared=receipt['signature'],arm=arm))
        prefix = arm+'/train/full/'
        meta,trained = js(prefix+'metadata.json'),js(prefix+'TRAIN_DONE.json')
        expected_protocol = dict(workflow=receipt['signature'],arm='full',condition=arm,steps=1000,fork_step=None,
            student_start='pretrained step0, fresh optimizer',target_signature=digest(data['shared/targets.pt']))
        assert meta['protocol'] == expected_protocol
        assert signature(meta['protocol']) == meta['signature'] == trained['signature']
        initial.append(meta['initial_model_digest'])
        assert meta['teacher_optimizer_loaded'] is False
        assert meta['init_info']['missing_keys'] == ['y_embedder.embedding_table.weight']
        assert meta['init_info']['unexpected_keys'] == []
        assert meta['init_info']['copied_uncond_embedding']
        for name,value in trained['files'].items():
            if prefix+name in data:
                assert digest(data[prefix+name]) == value, prefix+name
                checked += 1
        freeze = js(prefix+'freeze_verification.json')
        if arm == 'baseline':
            assert freeze['baseline_has_no_teacher'] and all(freeze[k] is None for k in
                ('teacher_before','teacher_after','targets_before','targets_after'))
        else:
            assert freeze['baseline_has_no_teacher'] is False
            assert freeze['teacher_before'] == freeze['teacher_after'] == cfg['teacher_model_digest']
            assert freeze['targets_before'] == freeze['targets_after'] == operator_digest
        logs = sorted((js(n) for n in data if n.startswith(prefix+'log_')),key=lambda r:r['step'])
        assert [r['step'] for r in logs] == [1]+list(range(100,1001,100))
        for row in logs:
            assert all(math.isfinite(v) for v in row.values())
            assert row['active_fraction'] == 1.
            assert row['coefficient'] == (0. if arm == 'baseline' else .5)
            assert row['near_zero_target_fraction'] == 0.
            if arm == 'baseline':
                assert row['weighted_aux'] == row['target_norm_mean'] == 0.
            else:
                assert abs(row['weighted_aux']) <= .500001 and row['target_norm_mean'] > 0.
        logs_by_arm[arm] = logs
        ev = js(arm+'/eval/full/DONE.json')
        c = ev['protocol']
        assert signature(c) == ev['signature']
        assert c['train_signature'] == meta['signature'] and c['checkpoint'] == trained['files']['checkpoint_final.pt']
        name = arm+'/eval/'+ev['metrics'].split('/eval/',1)[1]
        assert digest(data[name]) == ev['metrics_sha256']
        metrics[arm] = js(name)
        assert metrics[arm] == summary['metrics'][arm] and metrics[arm]['num_samples'] == 10000
        assert all(math.isfinite(metrics[arm][k]) for k in KEYS)
        attempt = name.rsplit('/',1)[0]
        assert js(attempt+'/evaluation_protocol.json') == c
        sample = js(attempt+'/summary_full_pilot_n10000_s42.json')
        assert js(attempt+'/results.json')['full_pilot_n10000_s42'] == sample
        for k,v in dict(num_samples=10000,batch_size=8,sampler='heun',num_steps=250,cfg_scale=1.5,label_mode='cycle',time_scale=1.).items():
            assert sample[k] == v, k
        assert sample['npz'] == ev['sample_npz'] == metrics[arm]['sample_npz']
        for n,h in c['code'].items():
            assert digest((ROOT/n).read_bytes()) == h, n
        assert digest((ROOT/'models/dit.py').read_bytes()) == c['model_code']
        assert digest((ROOT/'scripts/places365_official_sit/teacher_mechanism_serial.py').read_bytes()) == c['serial_source']
        contracts.append(common(c))
        if arm != 'baseline':
            for k in KEYS:
                close(summary['deltas_vs_same_round_baseline'][arm][k],metrics[arm][k]-metrics['baseline'][k])
    assert len(set(initial)) == 1 and all(c == contracts[0] for c in contracts)
    assert (contracts[0]['samples'],contracts[0]['sample_seed'],contracts[0]['weights'],contracts[0]['sampler'],
            contracts[0]['steps'],contracts[0]['cfg'],contracts[0]['cfg_channels'],contracts[0]['time']) == (10000,42,'model','heun',250,1.5,3,'noise_to_data')
    assert len({logs_by_arm[a][0]['flow'] for a in ARMS}) == 1
    history = read_archive(ROOT/'results/places365_whiten_full_v1_RESULTS.tar.gz')
    old_summary = json.loads(history['SUMMARY.json'])
    old_baseline = json.loads(history['reference/baseline/metrics.json'])
    old_meta = json.loads(history['reference/baseline/metadata.json'])
    old_eval = json.loads(history['reference/baseline/eval_DONE.json'])
    assert old_summary['metrics']['baseline'] == old_baseline
    assert old_meta['protocol']['workflow'] == cfg['old_1k_protocol_signature']
    assert common(old_eval['protocol']) == contracts[0]
    old_anchor_data = read_archive(ROOT/'results/places365_anchored_mid50k_v1_2k_RESULTS.tar.gz')
    old_anchor = json.loads(old_anchor_data['shared/PROTOCOL.json'])['protocol']
    assert old_anchor['source_sha256'] == cfg['teacher_sha256']
    assert old_anchor['source_model_digest'] == cfg['teacher_model_digest']
    selected = {}
    for arm in ARMS:
        selected[arm] = []
        for row in logs_by_arm[arm]:
            if row['step'] in (1,100,500,1000):
                result = dict(row)
                if arm != 'baseline':
                    result['training_mean_cosine'] = -row['weighted_aux']/.5
                selected[arm].append(result)
    output = dict(status='CONSISTENT',members=len(data),sources=len(cfg['sources']),included_training_records_verified=checked,
        metrics={a:{k:metrics[a][k] for k in KEYS} for a in ARMS},deltas=summary['deltas_vs_same_round_baseline'],
        top64_minus_raw={k:metrics['top64_h10'][k]-metrics['raw_h10'][k] for k in KEYS},
        baseline_minus_old_baseline={k:metrics['baseline'][k]-old_baseline[k] for k in KEYS},
        calibration=dict(rows=3200,unique_originals=cal['unique_original_images'],tokens=stats['count'],
            retained_fraction=diag['retained_variance_fraction'],eigenvalue64=float(eigenvalues[63]),
            eigenvalue65=float(eigenvalues[64]),boundary_relative_drop=float(1-eigenvalues[64]/eigenvalues[63]),
            largest_gain=diag['largest_gain'],tail_leakage_abs_max=tail_leakage,operators='Top64 ZCA independently reconstructed; saved operator digest matches both frozen branches'),
        training=selected,
        limitations='No local retraining or sampling, no independent Inception metric recomputation, no large teacher/student tensors included; teacher freeze is a server receipt.')
    print(json.dumps(output,indent=2))


if __name__ == '__main__':
    main()
