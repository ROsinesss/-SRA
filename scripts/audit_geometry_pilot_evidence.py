"""Audit the downloaded pilot's small evidence bundle, without loading models."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile


def sig(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def main():
    folder = Path('results/places365_geometry_pilot_v2_evidence')
    latest = json.loads((folder/'places365_geometry_pilot_v2_evidence_LATEST.json').read_text())
    archive = folder/Path(latest['archive']).name
    assert archive.stat().st_size == latest['bytes']
    with tarfile.open(archive, 'r:gz') as t:
        members = t.getmembers()
        assert len(members) == 13 and len({m.name for m in members}) == 13
        assert all(m.isfile() and m.size < 2*1024**2 for m in members)
        payload = {m.name:t.extractfile(m).read() for m in members}
    cache = json.loads(payload['data/paired_cache_manifest.json'])
    assert cache['num_originals'] == 23360 and cache['num_rows'] == 46720
    assert cache['selection']['samples_per_class'] == 64 and cache['variants'] == 2
    groups = {}
    configs, protocols = [], []
    for method in ('baseline', 'repa', 'relation'):
        train = 'results/places365_geometry_pilot_v2/train/'+method+'_layer2_seed0/'
        ev = 'results/places365_geometry_pilot_v2/eval/'+method+'_layer2_seed0/'
        metadata = json.loads(payload[train+'run_metadata.json'])
        cfg = metadata['configuration']
        done = json.loads(payload[ev+'DONE.json'])
        protocol = done['protocol']
        log = [json.loads(line) for line in payload[train+'train.jsonl'].splitlines()]
        metric_path = 'results/'+done['metrics'].split('/results/', 1)[1]
        metric = json.loads(payload[metric_path])
        assert cfg['method'] == method and cfg['max_steps'] == 1000 and cfg['seed'] == 0
        assert cfg['micro_batch_size'] * cfg['grad_accum_steps'] == 256
        assert sig(cfg) == metadata['config_signature'] == protocol['train_signature']
        assert sig(protocol) == done['signature'] and sig(cache) == cfg['paired_manifest']
        assert hashlib.sha256(payload[metric_path]).hexdigest() == done['metrics_sha256']
        assert metric['num_samples'] == protocol['samples'] == 10000
        assert metric['sample_npz'] == done['sample_npz']
        assert protocol['weights'] == 'model' and protocol['sample_seed'] == 42
        assert [r['step'] for r in log] == [1]+list(range(100,1001,100))
        assert all(r['segment_start_step'] == 0 for r in log)
        assert all(math.isfinite(v) for r in log for v in r.values())
        effective_coeff = 0 if method == 'baseline' else cfg['coeff']
        assert all(abs(r['total']-r['fm']-effective_coeff*r['auxiliary']) < 1e-6 for r in log)
        assert all(math.isfinite(metric[k]) for k in ('fid','sfid','inception_score'))
        # Current local sources match the training implementation recorded remotely.
        code_matches = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in cfg['code_hashes'].items()}
        assert all(code_matches.values())
        configs.append({k:v for k,v in cfg.items() if k not in ('method','coeff','teacher_sha256','teacher_source_sha256')})
        protocols.append({k:v for k,v in protocol.items() if k not in ('checkpoint_sha256','train_signature')})
        groups[method] = dict(metrics={k:metric[k] for k in ('fid','sfid','inception_score')},
            first=log[0], last=log[-1], logged_training_minutes=log[-1]['elapsed_seconds']/60,
            mean_logged_fm_after_step1=statistics.mean(r['fm'] for r in log[1:]),
            feature_gradient_ratio_range=([min(r['feature_gradient_ratio'] for r in log),
                                          max(r['feature_gradient_ratio'] for r in log)] if method!='baseline' else None),
            feature_gradient_cosine_range=([min(r['feature_gradient_cosine'] for r in log),
                                           max(r['feature_gradient_cosine'] for r in log)] if method!='baseline' else None),
            code_matches=code_matches)
    assert configs[0] == configs[1] == configs[2]
    assert protocols[0] == protocols[1] == protocols[2]
    base = groups['baseline']['metrics']
    for method, row in groups.items():
        row['delta_vs_baseline'] = {k:v-base[k] for k,v in row['metrics'].items()}
        row['relative_delta_percent'] = {k:100*(v/base[k]-1) for k,v in row['metrics'].items()}
    result = dict(status='EVIDENCE_CONSISTENT_NOT_INDEPENDENT_REPRODUCTION', archive=str(archive),
                  member_count=len(payload), groups=groups,
                  limits=['one training seed', 'one sampling seed', '1000-step subset pilot',
                          'raw model weights', 'no local checkpoint or sample NPZ',
                          'logged training gradients are feature-level, not validation or causal evidence'])
    out = Path('paper-workspace/review/geometry-pilot-v2-audit-2026-10-07.json')
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
