"""Read-only audit of downloaded SRA evidence; no extraction or model execution."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('fid', 'sfid', 'inception_score')


def digest(value):
    return hashlib.sha256(value).hexdigest()


def signature(value):
    return digest(json.dumps(value, sort_keys=True).encode())


def common(contract):
    return {k: v for k, v in contract.items() if k not in ('train_signature', 'checkpoint')}


def main():
    archive = ROOT/'results/places365_sra_pilot_v1_RESULTS.tar.gz'
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert len({m.name for m in members}) == len(members), 'duplicate member'
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                   and '..' not in PurePosixPath(m.name).parts for m in members)
        data = {m.name: tar.extractfile(m).read() for m in members}
    js = lambda name: json.loads(data[name])
    receipt = js('PROTOCOL.json'); cfg = receipt['protocol']
    assert signature(cfg) == receipt['signature']
    expected = dict(workflow='places365_sra_pilot_v1', smoke=False, steps=1000,
                    accum=32, micro_batch=8, seed=0, lr=2e-5, coefficient=.2,
                    teacher_layer=7, student_layer=2, teacher_decay=.9999)
    for k, value in expected.items():
        assert cfg[k] == value, k
    for name, value in cfg['sources'].items():
        assert digest(data['source/'+name]) == value, name
        assert digest((ROOT/name).read_bytes()) == value, ('local source changed', name)
    checked = 0
    for prefix in ('train/full/', 'reference/baseline/', 'reference/full/'):
        meta = js(prefix+'metadata.json'); done = js(prefix+'TRAIN_DONE.json')
        assert signature(meta['protocol']) == meta['signature'] == done['signature']
        for name, value in done['files'].items():
            if prefix+name in data:
                assert digest(data[prefix+name]) == value, prefix+name
                checked += 1
    assert js('train/full/metadata.json')['protocol']['workflow'] == receipt['signature']
    summary = js('SUMMARY.json'); contracts = {}; records = {}
    for arm in ('sra', 'baseline', 'full'):
        prefix = 'train/full/' if arm == 'sra' else f'reference/{arm}/'
        done = js('eval/full/DONE.json' if arm == 'sra' else prefix+'eval_DONE.json')
        contract = done['protocol']; contracts[arm] = contract
        assert signature(contract) == done['signature']
        assert contract['train_signature'] == js(prefix+'metadata.json')['signature']
        assert contract['checkpoint'] == js(prefix+'TRAIN_DONE.json')['files']['checkpoint_final.pt']
        name = 'eval/'+done['metrics'].split('/eval/',1)[1] if arm == 'sra' else prefix+'metrics.json'
        assert digest(data[name]) == done['metrics_sha256']
        value = js(name)
        assert value == summary['metrics'][arm] and value['num_samples'] == 10000
        assert all(math.isfinite(value[k]) for k in METRICS)
        records[arm] = value
    assert common(contracts['sra']) == common(contracts['baseline']) == common(contracts['full'])
    assert (contracts['sra']['samples'], contracts['sra']['sample_seed'],
            contracts['sra']['steps'], contracts['sra']['cfg'], contracts['sra']['weights']) == (10000,42,250,1.5,'model')
    ep = next(n for n in data if n.endswith('/evaluation_protocol.json'))
    assert js(ep) == contracts['sra']
    for arm in ('baseline','full'):
        for k in METRICS:
            assert math.isclose(records['sra'][k]-records[arm][k], summary['deltas'][arm][k], abs_tol=1e-12)
    logs = sorted((js(n) for n in data if n.startswith('train/full/log_')), key=lambda r:r['step'])
    assert [r['step'] for r in logs] == [1]+list(range(100,1001,100))
    assert all(r['coefficient'] == .2 and r['batch_images'] == 256
               and all(math.isfinite(r[k]) for k in ('flow','weighted_aux','elapsed_seconds')) for r in logs)
    comparisons = {'baseline': records['baseline'], 'DINO_full': records['full'], 'SRA': records['sra']}
    for name, run, key in (
        ('DINO_whitened','places365_whiten_full_v1','whiten_full'),
        ('self_residual_h8','places365_self_residual_v1','self_residual'),
        ('self_residual_h6_cap','places365_self_residual_h6_cap_v1','self_residual_h6_cap')):
        with tarfile.open(ROOT/'results'/f'{run}_RESULTS.tar.gz') as tar:
            prior = json.load(tar.extractfile('SUMMARY.json'))
            assert prior['metrics']['baseline'] == records['baseline']
            assert prior['metrics']['full'] == records['full']
            comparisons[name] = prior['metrics'][key]
            done = json.load(tar.extractfile('eval/full/DONE.json'))
            assert common(done['protocol']) == common(contracts['sra'])
    with tarfile.open(ROOT/'results/places365_teacher_mechanism_serial_v1_RESULTS.tar.gz') as tar:
        parent = json.load(tar.extractfile('PROTOCOL.json'))
        assert parent['signature'] == cfg['reference_signature'] == signature(parent['protocol'])
        assert cfg['init'] == parent['protocol']['init']
        assert cfg['paired'] == parent['protocol']['previous']['previous_protocol']['protocol']['paired']
        last_flow = {arm:json.load(tar.extractfile(f'train/{arm}/log_1000.json'))['flow'] for arm in ('baseline','full')}
    print(json.dumps(dict(status='CONSISTENT', members=len(data), source_files=len(cfg['sources']),
        included_training_files_verified=checked, metrics={n:{k:v[k] for k in METRICS} for n,v in comparisons.items()},
        deltas=summary['deltas'], training_logs=logs, reference_last_step_flow=last_flow,
        aux_relative_drop=1-logs[-1]['weighted_aux']/logs[0]['weighted_aux'],
        training_seconds=logs[-1]['elapsed_seconds'], teacher_initial_weight=.9999**1000,
        limits='No local training, sampling, checkpoint inspection or independent metric recomputation.'),indent=2))


if __name__ == '__main__':
    main()
