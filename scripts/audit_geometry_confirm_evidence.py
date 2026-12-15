"""Read-only archive audit; writes derived audit JSON, never extracts payloads."""
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile


def sig(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def read_tar(source):
    with tarfile.open(fileobj=source, mode='r:gz') as t:
        ms = t.getmembers()
        assert len({m.name for m in ms}) == len(ms)
        assert all(m.isfile() and m.size < 2*1024**2 for m in ms)
        return {m.name: t.extractfile(m).read() for m in ms}


def main():
    archive = Path('results/places365_geometry_confirm_v1_ALL_RESULTS.tar.gz')
    outer = read_tar(io.BytesIO(archive.read_bytes()))
    assert len(outer) == 5
    summary = json.loads(outer['places365_geometry_confirm_v1_summary.json'])
    assert {(r['seed'], r['method']) for r in summary} == {(s,m) for s in (1,2) for m in ('baseline','repa')}
    assert len(summary) == 4
    old = next(Path('results/places365_geometry_pilot_v2_evidence').glob('*.tar.gz'))
    packs = [read_tar(io.BytesIO(old.read_bytes()))]
    packs += [read_tar(io.BytesIO(v)) for k,v in outer.items() if k.endswith('.tar.gz')]
    assert all(len(p) == 5 for p in packs[1:])
    records, configs, protocols, caches = {}, {}, [], []
    for payload in packs:
        cache = json.loads(payload['data/paired_cache_manifest.json'])
        caches.append(cache)
        for name, raw in payload.items():
            if not name.endswith('/run_metadata.json'):
                continue
            meta = json.loads(raw)
            cfg = meta['configuration']
            method, seed = cfg['method'], cfg['seed']
            if method not in ('baseline','repa'):
                continue
            train = name.rsplit('/',1)[0]
            done = json.loads(payload[train.replace('/train/', '/eval/')+'/DONE.json'])
            proto = done['protocol']
            metric_name = 'results/'+done['metrics'].split('/results/',1)[1]
            metric = json.loads(payload[metric_name])
            log = [json.loads(x) for x in payload[train+'/train.jsonl'].splitlines()]
            assert sig(cfg) == meta['config_signature'] == proto['train_signature']
            assert sig(proto) == done['signature'] and sig(cache) == cfg['paired_manifest']
            assert hashlib.sha256(payload[metric_name]).hexdigest() == done['metrics_sha256']
            assert metric['num_samples'] == proto['samples'] == 10000
            assert proto['weights'] == 'model' and proto['sample_seed'] == 42
            assert metric['sample_npz'] == done['sample_npz']
            assert cfg['max_steps'] == 1000 and cfg['ckpt_every'] == (250 if seed == 0 else 1000)
            assert [r['step'] for r in log] == [1]+list(range(100,1001,100))
            assert all(r['segment_start_step'] == 0 for r in log)
            assert all(math.isfinite(v) for r in log for v in r.values())
            assert all(math.isfinite(metric[k]) for k in ('fid','sfid','inception_score'))
            coeff = 0 if method == 'baseline' else cfg['coeff']
            assert all(abs(r['total']-r['fm']-coeff*r['auxiliary']) < 1e-6 for r in log)
            assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p,h in cfg['code_hashes'].items())
            if seed:
                assert next(r['metrics'] for r in summary if r['seed']==seed and r['method']==method) == metric
            key = (seed,method)
            assert key not in records
            configs[key] = cfg
            records[key] = dict(seed=seed, method=method, metrics={k:metric[k] for k in ('fid','sfid','inception_score')},
                                first_flow_loss=log[0]['fm'], training_minutes=log[-1]['elapsed_seconds']/60,
                                environment=meta['environment'])
            protocols.append({k:v for k,v in proto.items() if k not in ('checkpoint_sha256','train_signature')})
    assert set(records) == {(s,m) for s in range(3) for m in ('baseline','repa')}
    assert all(c == caches[0] for c in caches)
    assert all(p == protocols[0] for p in protocols)
    for method in ('baseline','repa'):
        normalized = [{k:v for k,v in configs[s,method].items() if k not in ('seed','ckpt_every')} for s in range(3)]
        assert normalized[0] == normalized[1] == normalized[2]
    for seed in range(3):
        omit = ('method','coeff','teacher_sha256','teacher_source_sha256')
        assert {k:v for k,v in configs[seed,'baseline'].items() if k not in omit} == {k:v for k,v in configs[seed,'repa'].items() if k not in omit}
        assert records[seed,'baseline']['first_flow_loss'] == records[seed,'repa']['first_flow_loss']
    aggregate, differences = {}, {}
    for metric in ('fid','sfid','inception_score'):
        aggregate[metric] = {m:dict(mean=statistics.mean(records[s,m]['metrics'][metric] for s in range(3)),
            sd=statistics.stdev(records[s,m]['metrics'][metric] for s in range(3))) for m in ('baseline','repa')}
        ds = [records[s,'repa']['metrics'][metric]-records[s,'baseline']['metrics'][metric] for s in range(3)]
        differences[metric] = dict(paired_deltas=ds, mean=statistics.mean(ds), sd=statistics.stdev(ds))
    out = dict(status='CONSISTENT_NOT_INDEPENDENT_REPRODUCTION', records=list(records.values()),
               aggregate=aggregate, differences=differences,
               cleanup='No cleanup receipts/server inventory included; deletion not independently verified',
               limits=['3 training seeds, one fixed sampling seed', '1000-step subset pilot, raw model, 10K samples',
                       'No checkpoint or sample arrays available for recomputation'])
    target = Path('paper-workspace/review/geometry-confirm-results-audit-2026-10-07.json')
    target.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=out['status'],aggregate=aggregate,differences=differences),indent=2))


if __name__ == '__main__':
    main()
