"""Fixed seed-1/2 confirmation; archive evidence before deleting owned bulky outputs."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def contained(root, path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Refusing symlink: ' + str(path))
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def verify_archive(root, archive, run):
    """Require the exact evidence closure, byte-identical to current live records."""
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        done_files = list((run / 'eval').glob('*/DONE.json'))
        if len(done_files) != 1:
            raise ValueError('Expected exactly one completed arm')
        done_path = done_files[0]
        done = json.loads(done_path.read_text())
        metric = contained(run / 'eval', Path(done['metrics']))
        arm = done_path.parent.name
        expected = {str(p.relative_to(root)).replace('\\', '/') for p in
                    (run/'train'/arm/'run_metadata.json', run/'train'/arm/'train.jsonl', done_path, metric)}
        expected.add('data/paired_cache_manifest.json')
        if len(members) != 5 or {m.name for m in members} != expected:
            raise ValueError('Expected one-arm five-file evidence archive')
        for m in members:
            if not m.isfile():
                raise ValueError('Nonregular evidence member')
            source = ('data/places365_geometry_pilot_spc64/DONE.json'
                      if m.name == 'data/paired_cache_manifest.json' else m.name)
            path = contained(root, root / source)
            if tar.extractfile(m).read() != path.read_bytes():
                raise ValueError('Archive/live evidence mismatch: ' + m.name)


def cleanup(root, run, receipt):
    """Idempotent deletion of enumerated files only, never entire directories."""
    archive = contained(root / 'results', root / receipt['archive'])
    if digest(archive) != receipt['archive_digest']:
        raise ValueError('Evidence archive changed; retaining all remaining payloads')
    verify_archive(root, archive, run)
    targets = []
    for item in receipt['cleanup']:
        path = contained(run, root / item['path'])
        rel = path.relative_to(run)
        if not ((rel.parts[0] == 'eval' and path.suffix in ('.pt', '.npz', '.png'))
                or (rel.parts[0] == 'train' and path.name == 'checkpoint_final.pt')):
            raise ValueError('Not an allowed disposable output: ' + str(path))
        if path.exists() and (not path.is_file() or path.stat().st_size != item['bytes']
                              or path.stat().st_mtime_ns != item['mtime_ns']):
            raise ValueError('Output changed after evidence collection: ' + str(path))
        targets.append(path)
    for path in targets:
        if path.exists():
            path.unlink()
    receipt['status'] = 'COMPLETE_RESULTS_ONLY'
    write_json(run / 'RESULTS_ONLY.json', receipt)


def execute(root, seed, method):
    key = f'places365_geometry_confirm_v1_seed{seed}_{method}'
    run = root / 'results' / key
    marker = run / 'RESULTS_ONLY.json'
    if marker.exists():
        receipt = json.loads(marker.read_text())
        if receipt['seed'] != seed or receipt['method'] != method:
            raise ValueError('Receipt identity mismatch')
        cleanup(root, run, receipt)
        print('[skip] verified completed results:', key, flush=True)
        return receipt
    entry = root / 'scripts/places365_official_sit/run_places365_geometry_pilot.py'
    training = run / 'train' / f'{method}_layer2_seed{seed}'
    if training.exists() and not (training / 'checkpoint_final.pt').exists():
        contained(run, training)
        archived = run / ('interrupted_training_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        contained(run, archived)
        training.rename(archived)
        print('[restart] preserved incomplete training:', archived, flush=True)
    common = [sys.executable, '-u', str(entry), '--root', str(root), '--run-key', key,
              '--methods', method, '--seed', str(seed), '--layer', '2', '--steps', '1000',
              '--micro-batch', '8', '--accum', '32', '--amp', 'none', '--ckpt-every', '1000',
              '--repa-coeff', '0.5', '--relation-coeff', '1.0', '--eval-weights', 'model',
              '--samples', '10000', '--sample-seed', '42']
    env = os.environ.copy()
    # Same hash seed as original pilot; training seed is separately passed above.
    env['PYTHONHASHSEED'] = '0'
    for stage in ('train', 'eval', 'collect'):
        print('[stage]', key, stage, flush=True)
        subprocess.run(common + ['--stage', stage], cwd=root, env=env, check=True)
    latest = json.loads((root / 'results' / f'{key}_evidence_LATEST.json').read_text())
    archive = contained(root / 'results', Path(latest['archive']))
    verify_archive(root, archive, run)
    done_path = run / 'eval' / f'{method}_layer2_seed{seed}' / 'DONE.json'
    done = json.loads(done_path.read_text())
    metric_path = contained(run / 'eval', Path(done['metrics']))
    if digest(metric_path) != done['metrics_sha256']:
        raise ValueError('Metric digest mismatch')
    metrics = json.loads(metric_path.read_text())
    if metrics['num_samples'] != 10000 or not all(math.isfinite(metrics[k]) for k in ('fid','sfid','inception_score')):
        raise ValueError('Invalid metrics')
    candidates = sorted((run / 'eval').rglob('*'))
    candidates += [run / 'train' / f'{method}_layer2_seed{seed}' / 'checkpoint_final.pt']
    planned = []
    for path in candidates:
        if path.is_file() and path.suffix in ('.pt', '.npz', '.png'):
            path = contained(run, path)
            stat = path.stat()
            planned.append(dict(path=str(path.relative_to(root)), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
    receipt = dict(status='EVIDENCE_VERIFIED_CLEANUP_PENDING', seed=seed, method=method,
                   archive=str(archive.relative_to(root)), archive_digest=digest(archive),
                   metrics=metrics, cleanup=planned)
    write_json(marker, receipt)
    cleanup(root, run, receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    # Fail rather than overlap two copies of this deletion-capable workflow.
    lock = root / 'results/geometry_confirm_v1.lock'
    import fcntl  # Linux server; imported here so fixtures can run on Windows.
    with lock.open('a') as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another confirmation job holds the lock')
        receipts = [execute(root, seed, method) for seed in (1, 2) for method in ('baseline', 'repa')]
        target = root / 'results/places365_geometry_confirm_v1_ALL_RESULTS.tar.gz'
        tmp = target.with_suffix('.tmp')
        with tarfile.open(tmp, 'w:gz') as tar:
            for r in receipts:
                path = root / r['archive']
                tar.add(path, arcname=path.name, recursive=False)
            summary = root / 'results/places365_geometry_confirm_v1_summary.json'
            write_json(summary, [dict(seed=r['seed'], method=r['method'], metrics=r['metrics']) for r in receipts])
            tar.add(summary, arcname=summary.name, recursive=False)
        tmp.replace(target)
        print('[download]', target, flush=True)


if __name__ == '__main__':
    main()
