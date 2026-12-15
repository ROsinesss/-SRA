#!/usr/bin/env python3
"""Narrow, two-phase cleanup of completed short-run evaluation artifacts.

Standard library only. No recursive deletion, model loading, array loading,
network access or full-tree inventory. All training/data/core50K/CIFAR files
are protected, except independently proven disposable smoke-test weights.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack, contextmanager
import datetime as dt
import getpass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import subprocess
import sys
import zipfile

VERSION = 1
CONFIRM = 'CLEAN_COMPLETED_EVAL_ARTIFACTS'
REPORT_ROOT = 'storage_cleanup_reports'
LATEST = 'targeted_eval_LATEST.json'
SMOKE_NAMES = {
    'places365_self_dynamics_v2_residual_h6_smoke',
    'places365_self_dynamics_v2_residual_h8_smoke',
    'places365_self_dynamics_v2_sra_h2_smoke',
    'places365_self_residual_h6_cap_v1_smoke',
    'places365_self_residual_v1_smoke',
    'places365_sra_pilot_v1_smoke',
}
CRITICAL = (
    'results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt',
    'results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt',
    'data/cifar10_sra_scratch20k/DATA.json',
    'data/cifar10_sra_scratch20k/images.npy',
    'data/cifar10_sra_scratch20k/labels.npy',
    'data/cifar10_sra_scratch20k/reference_train_50k.npz',
    'results/cifar10_sra_scratch20k_v1/PROTOCOL.json',
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(65536), b''):
            h.update(part)
    return h.hexdigest()


def safe(root, value, parent=None):
    root = Path(root).resolve()
    value = Path(value)
    path = value if value.is_absolute() else root / value
    if '..' in path.parts:
        raise ValueError('Parent traversal refused: ' + str(path))
    rel = path.relative_to(root)
    cursor = root
    for name in rel.parts:
        cursor = cursor / name
        if cursor.is_symlink():
            raise ValueError('Symlink refused: ' + str(cursor))
    path.resolve().relative_to(root)
    if parent is not None:
        path.resolve().relative_to(Path(parent).resolve())
    return path


def identity(path, target=False):
    s = path.stat()
    if not stat.S_ISREG(s.st_mode) or (target and s.st_nlink != 1):
        raise ValueError('Expected single-linked regular file: ' + str(path))
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns, device=s.st_dev,
                inode=s.st_ino, nlink=s.st_nlink)


def load(root, path):
    path = safe(root, path)
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError('Unexpectedly large metadata: ' + str(path))
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Metadata must be an object: ' + str(path))
    return value


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def binding(root, paths):
    result = {}
    for item in paths:
        path = safe(root, item)
        value = identity(path)
        if path.suffix == '.json':
            value['sha256'] = sha(path)
        result[path.relative_to(root).as_posix()] = value
    return result


def is_protected_run(run):
    name = run.name.lower()
    return ('cifar' in name or not name.startswith('places365_')
            or name.startswith('places365_main_') or name.startswith('places365_sitb2_'))


def subdirs(path):
    if not path.is_dir() or path.is_symlink():
        return []
    return sorted(p for p in path.iterdir() if not p.is_symlink() and p.is_dir())


def completions(root, run):
    # Exactly zero or one condition/milestone layer before literal eval. Never
    # enter image, latent or attempts trees looking for arbitrary files.
    scopes = [run] + [p for p in subdirs(run) if p.name not in
        ('eval', 'train', 'images', 'samples', 'readout', 'records', 'smoke', 'reference')]
    for scope in scopes:
        base = safe(root, scope / 'eval')
        for arm in subdirs(base):
            for selected in [arm] + subdirs(arm):
                done = safe(root, selected / 'DONE.json')
                if done.is_file():
                    yield scope, done


def npz_shape(path):
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ['arr_0.npy']:
            raise ValueError('Not a single-array generated-image NPZ')
        member = archive.getinfo('arr_0.npy')
        with archive.open(member) as stream:
            if stream.read(6) != b'\x93NUMPY':
                raise ValueError('Invalid NPY magic')
            version = tuple(stream.read(2))
            if version == (1, 0):
                length = struct.unpack('<H', stream.read(2))[0]
                overhead = 10
            elif version in ((2, 0), (3, 0)):
                length = struct.unpack('<I', stream.read(4))[0]
                overhead = 12
            else:
                raise ValueError('Unsupported NPY header')
            if not 1 <= length <= 4096:
                raise ValueError('Unexpected NPY header length')
            header = ast.literal_eval(stream.read(length).decode('latin1'))
        shape = header.get('shape')
        if (header.get('descr') not in ('|u1', '<u1', '>u1')
                or header.get('fortran_order') is not False
                or not isinstance(shape, tuple) or len(shape) != 4
                or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in shape)):
            raise ValueError('Not uint8 NHWC generated images')
        if member.file_size != overhead + length + math.prod(shape):
            raise ValueError('NPY payload length differs from shape')
        return shape


def source_checkpoint(root, scope, done_path, protocol):
    entry = protocol.get('checkpoint')
    if isinstance(entry, dict) and 'path' in entry:
        path = safe(root, entry['path'], scope)
        if 'bytes' in entry and path.stat().st_size != entry['bytes']:
            raise ValueError('Retained source checkpoint size changed')
    elif isinstance(entry, str) or 'checkpoint_sha256' in protocol:
        arm = done_path.relative_to(scope / 'eval').parts[0]
        path = safe(root, scope / 'train' / arm / 'checkpoint_final.pt', scope)
    else:
        raise ValueError('Unknown source-checkpoint schema')
    relative = path.relative_to(scope)
    if ('train' not in relative.parts or 'eval' in relative.parts
            or path.suffix != '.pt' or path.name == 'latest.pt'):
        raise ValueError('Original final/milestone training source required')
    identity(path)
    meta = path.parent / 'metadata.json'
    alternate = path.parent / 'run_metadata.json'
    if not meta.is_file():
        meta = alternate
    info = load(root, meta)
    wanted = protocol.get('train_signature')
    actual = info.get('signature', info.get('config_signature'))
    if wanted is None or actual != wanted:
        raise ValueError('Retained training metadata signature differs')
    if 'signature' in info and 'protocol' in info and digest(info['protocol']) != info['signature']:
        raise ValueError('Retained training metadata signature invalid')
    files = [path, meta]
    marker = path.parent / 'TRAIN_DONE.json'
    if marker.is_file():
        receipt = load(root, marker)
        if receipt.get('signature') != wanted:
            raise ValueError('Training completion differs')
        declared = entry.get('sha256') if isinstance(entry, dict) else entry
        if declared is None:
            declared = protocol.get('checkpoint_sha256')
        recorded = receipt.get('files', {}).get(path.name)
        if (not isinstance(declared, str) or not re.fullmatch(r'[0-9a-f]{64}', declared)
                or recorded != declared):
            raise ValueError('Retained checkpoint digest is not cross-bound in training receipt')
        files.append(marker)
    else:
        raise ValueError('Missing training completion receipt')
    return files


def eval_candidates(root, run, scope, done_path):
    done = load(root, done_path)
    protocol = done.get('protocol')
    if not isinstance(protocol, dict) or done.get('signature') != digest(protocol):
        raise ValueError('Evaluation completion signature invalid')
    options = protocol.get('evaluation', protocol)
    count = options.get('samples')
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 10000:
        raise ValueError('Only completed short-run <=10K evaluations are in scope')
    source = source_checkpoint(root, scope, done_path, protocol)
    metrics = safe(root, done['metrics'], done_path.parent)
    if metrics.suffix != '.json':
        raise ValueError('Metrics must be retained JSON metadata')
    measured = load(root, metrics)  # Bound metadata size before hashing any bytes.
    if done.get('metrics_sha256') != sha(metrics):
        raise ValueError('Metrics checksum changed')
    if (measured.get('num_samples') != count or any(
            isinstance(measured.get(k), bool) or not isinstance(measured.get(k), (int, float))
            or not math.isfinite(measured[k]) for k in ('fid', 'sfid', 'inception_score'))):
        raise ValueError('Missing/nonfinite or mismatched measured metrics')
    sample = safe(root, done['sample_npz'], done_path.parent)
    if (sample.suffix != '.npz' or not sample.name.startswith('samples')
            or not sample.parent.name.startswith('attempt_')):
        raise ValueError('Generated attempt sample NPZ required')
    if 'sample_npz' in measured and safe(root, measured['sample_npz']) != sample:
        raise ValueError('Metrics belong to a different sample')
    if npz_shape(sample) != (count, 256, 256, 3):
        raise ValueError('Generated sample shape/count mismatch')
    info = done.get('sample_info')
    if info is not None and (not isinstance(info, dict)
            or info.get('archive_bytes') != sample.stat().st_size
            or info.get('shape') != [count, 256, 256, 3] or info.get('dtype') != 'uint8'):
        raise ValueError('Generated sample metadata differs from signed completion')
    evidence = source + [done_path, metrics]
    attempt_protocol = sample.parent / 'evaluation_protocol.json'
    if attempt_protocol.is_file():
        if load(root, attempt_protocol) != protocol:
            raise ValueError('Sample-attempt protocol changed')
        evidence.append(attempt_protocol)
    keep = binding(root, evidence)
    selected = [(sample, 'completed_short_eval_samples')]
    copy = done.get('sampling_checkpoint')
    if copy is not None:
        path = safe(root, copy, sample.parent)
        if path.parent != sample.parent or path.name not in ('sampling_model.pt', 'sampling_ema.pt'):
            raise ValueError('Unexpected sampling-copy path')
        selected.append((path, 'completed_eval_exported_weight_copy'))
    else:
        # Old completed producers did not record the export path. Only their
        # declared weight variant's exact standard filename is eligible.
        weights = protocol.get('weights')
        if weights in ('model', 'ema'):
            path = safe(root, sample.parent / ('sampling_' + weights + '.pt'))
            if path.is_file():
                selected.append((path, 'completed_eval_exported_weight_copy'))
    result = []
    for path, role in selected:
        rel = path.relative_to(root).as_posix()
        if rel in keep:
            raise ValueError('Cleanup target also appears as retained evidence')
        result.append(dict(path=rel, role=role, run=run.name,
            completion=done_path.relative_to(root).as_posix(),
            identity=identity(path, target=True), preserved=keep))
    return result


def smoke_candidates(root, run):
    if run.name not in SMOKE_NAMES:
        return []
    record = run / 'PROTOCOL.json'
    outer = load(root, record)
    protocol = outer.get('protocol')
    if (not isinstance(protocol, dict) or outer.get('signature') != digest(protocol)
            or protocol.get('smoke') is not True or not 1 <= protocol.get('steps', 0) <= 10):
        raise ValueError('Smoke identity is not explicit and signed')
    result = []
    for train in subdirs(run / 'train'):
        metadata = train / 'metadata.json'
        marker = train / 'TRAIN_DONE.json'
        meta, done = load(root, metadata), load(root, marker)
        if (not isinstance(meta.get('protocol'), dict) or meta.get('signature') != digest(meta['protocol'])
                or done.get('signature') != meta['signature']
                or meta['protocol'].get('workflow') != outer['signature']
                or meta['protocol'].get('steps') != protocol['steps']):
            raise ValueError('Smoke training proof invalid')
        keep = binding(root, [record, metadata, marker])
        for name in done.get('files', {}):
            if not (name in ('latest.pt', 'checkpoint_final.pt', 'teacher_final.pt', 'projector_final.pt')
                    or re.fullmatch(r'checkpoint_\d+\.pt', name)):
                continue
            if not re.fullmatch(r'[0-9a-f]{64}', str(done['files'][name])):
                raise ValueError('Smoke weight receipt has no valid digest binding')
            path = safe(root, train / name, train)
            result.append(dict(path=path.relative_to(root).as_posix(), role='proven_disposable_smoke_weight',
                run=run.name, completion=marker.relative_to(root).as_posix(),
                identity=identity(path, target=True), preserved=keep))
    return result


def discover(root):
    root = Path(root).resolve()
    results = safe(root, 'results')
    candidates, skipped = {}, []
    for run in subdirs(results):
        if run.name in SMOKE_NAMES:
            try:
                values = smoke_candidates(root, run)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skipped.append(dict(path=run.relative_to(root).as_posix(), reason=str(exc)))
                values = []
        elif is_protected_run(run) or run.name.endswith('_smoke'):
            continue
        else:
            values = []
            for scope, done in completions(root, run):
                try:
                    values.extend(eval_candidates(root, run, scope, done))
                except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, SyntaxError) as exc:
                    skipped.append(dict(path=done.relative_to(root).as_posix(), reason=str(exc)))
        for row in values:
            if row['path'] in candidates and candidates[row['path']] != row:
                raise ValueError('Conflicting artifact references; nothing may be deleted')
            candidates[row['path']] = row
    preserved = {path for row in candidates.values() for path in row['preserved']}
    for name in list(candidates):
        if name in preserved:
            skipped.append(dict(path=name, reason='Also referenced as retained evidence; protected'))
            del candidates[name]
    return sorted(candidates.values(), key=lambda row: row['path']), skipped


def critical_files(root):
    names = list(CRITICAL)
    for condition in ('baseline', 'sra', 'residual_top64'):
        for name in ('latest.pt', 'metadata.json', 'checkpoint_0005000.pt',
                     'checkpoint_0010000.pt', 'checkpoint_0020000.pt'):
            names.append('results/cifar10_sra_scratch20k_v1/' + condition + '/train/' + name)
    existing = [safe(root, name) for name in names if safe(root, name).is_file()]
    return binding(root, existing)


def create_plan(root):
    root = Path(root).resolve()
    rows, skipped = discover(root)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = safe(root, Path(REPORT_ROOT) / ('targeted_eval_' + stamp + '_' + str(os.getpid())))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / 'plan.json'
    body = dict(version=VERSION, root=str(root), created_utc=stamp, candidates=rows,
        critical_preserved=critical_files(root),
        logical_bytes=sum(row['identity']['bytes'] for row in rows), skipped=skipped,
        policy='Only proven smoke weights/completed<=10K eval samples/exported copies; no training/data/core50K/CIFAR cleanup')
    body['plan_id'] = digest(body)
    atomic(path, body)
    value = dict(plan=str(path), plan_path=str(path), report_dir=str(folder), count=len(rows),
        logical_bytes=body['logical_bytes'], skipped=len(skipped), plan_id=body['plan_id'])
    atomic(safe(root, Path(REPORT_ROOT) / LATEST), value)
    groups = {}
    for row in rows:
        groups[row['run']] = groups.get(row['run'], 0) + row['identity']['bytes']
    print('[plan]', path, flush=True)
    print('[scope] %d explicit files, %.3f GiB logical; quota release may differ' %
          (len(rows), body['logical_bytes'] / 1024**3), flush=True)
    for name, size in sorted(groups.items(), key=lambda pair: -pair[1]):
        print('%9.3f GiB  %s' % (size / 1024**3, name), flush=True)
    print('[skipped]', len(skipped), 'unsupported/incomplete artifacts retained; see plan.json', flush=True)
    print('[policy] PLAN ONLY. No files deleted; current CIFAR and original non-smoke training states retained.', flush=True)
    return value


def read_plan(root, value):
    root = Path(root).resolve()
    path = safe(root, value, safe(root, REPORT_ROOT))
    if path.name != 'plan.json' or not path.parent.name.startswith('targeted_eval_'):
        raise ValueError('Use the exact generated targeted cleanup plan')
    plan = load(root, path)
    supplied = plan.get('plan_id')
    if (plan.get('version') != VERSION or plan.get('root') != str(root)
            or supplied != digest({k: v for k, v in plan.items() if k != 'plan_id'})):
        raise ValueError('Changed or foreign cleanup plan')
    return path, plan


def idle():
    try:
        result = subprocess.run(['squeue', '-u', os.environ.get('USER') or getpass.getuser(), '-h', '-o', '%i'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
    except OSError as exc:
        raise RuntimeError('Cannot verify Slurm idle; cleanup refused: ' + str(exc))
    if result.returncode:
        raise RuntimeError('Cannot verify Slurm idle; cleanup refused: ' + result.stderr)
    own = os.environ.get('SLURM_JOB_ID', '')
    jobs = [line.strip() for line in result.stdout.splitlines() if line.strip() and line.strip() != own]
    if jobs:
        raise RuntimeError('Other Slurm jobs exist; cleanup refused: ' + ','.join(jobs))


@contextmanager
def run_lock(root, run):
    # Do not truncate or rewrite the original writer's lock file.
    try:
        import fcntl
    except ImportError:
        # Programmatic synthetic fixture tests run on Windows; production CLI
        # still fails closed at the mandatory Slurm-idle check there.
        yield
        return
    scope = safe(root, run if str(run).startswith('results/') else Path('results') / run,
                 safe(root, 'results'))
    with ExitStack() as stack:
        streams = []
        for name in ('.lock', 'LOCK'):
            path = safe(root, scope / name)
            stream = stack.enter_context(path.open('a'))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            streams.append(stream)
        try:
            yield
        finally:
            for stream in streams:
                fcntl.flock(stream, fcntl.LOCK_UN)


def preserved_unchanged(root, plan):
    references = dict(plan.get('critical_preserved', {}))
    for row in plan['candidates']:
        for name, before in row['preserved'].items():
            if name in references and references[name] != before:
                raise ValueError('Conflicting preserved-file binding')
            references[name] = before
    for name, before in references.items():
        path = safe(root, name)
        got = identity(path)
        if 'sha256' in before:
            got['sha256'] = sha(path)
        if got != before:
            raise ValueError('Preserved source/evidence changed: ' + name)
    return references


def verify_plan(root, value):
    root = Path(root).resolve()
    path, plan = read_plan(root, value)
    preserved = preserved_unchanged(root, plan)
    remaining = []
    for row in plan['candidates']:
        item = safe(root, row['path'])
        if item.exists():
            remaining.append(row['path'])
    report = dict(status='CLEANUP_VERIFIED' if not remaining else 'NOT_ALL_TARGETS_REMOVED',
        plan_id=plan['plan_id'], planned_files=len(plan['candidates']), remaining=remaining,
        preserved_files_checked=len(preserved), critical_preserved_checked=len(plan.get('critical_preserved',{})),
        logical_bytes=plan['logical_bytes'],
        note='Quota not inferred from file sizes; query mmlsquota separately. No automatic training restart.')
    atomic(path.parent / 'verification.json', report)
    print('[verify]', report['status'], 'remaining=', len(remaining), flush=True)
    return report


def apply_plan(root, value, confirm, check_idle=True):
    if confirm != CONFIRM:
        raise ValueError('Explicit confirmation token required: ' + CONFIRM)
    root = Path(root).resolve()
    path, plan = read_plan(root, value)
    if check_idle:
        idle()
    with ExitStack() as stack:
        scopes = {str(PurePosixPath('results') / row['run']) for row in plan['candidates']}
        for row in plan['candidates']:
            parts = PurePosixPath(row['completion']).parts
            if 'eval' in parts:
                scopes.add(str(PurePosixPath(*parts[:parts.index('eval')])))
        for run in sorted(scopes):
            stack.enter_context(run_lock(root, run))
        fresh, _ = discover(root)
        eligible = {row['path']: row for row in fresh}
        # Validate the ENTIRE signed plan before the first destructive action.
        for row in plan['candidates']:
            if eligible.get(row['path']) != row:
                raise ValueError('Planned target is no longer eligible or changed: ' + row['path'])
        preserved_unchanged(root, plan)
        report = dict(status='APPLYING', plan_id=plan['plan_id'], deleted_count=0,
            deleted_logical_bytes=0, originals_and_evidence_retained=True,
            journal=str(path.parent / 'deleted.jsonl'))
        journal = safe(root, path.parent / 'deleted.jsonl')
        if journal.exists():
            raise ValueError('Deletion journal already exists; inspect report rather than reapply blindly')
        atomic(path.parent / 'report.json', report)
        try:
            with journal.open('x', encoding='utf-8') as log:
                for row in plan['candidates']:
                    target = safe(root, row['path'])
                    if identity(target, target=True) != row['identity']:
                        raise ValueError('Target changed just before removal: ' + row['path'])
                    # Persist intention before unlinking a single explicit file.
                    log.write(json.dumps(dict(event='DELETE_INTENT', path=row['path'], identity=row['identity'])) + '\n')
                    log.flush(); os.fsync(log.fileno())
                    target.unlink()
                    report['deleted_count'] += 1
                    report['deleted_logical_bytes'] += row['identity']['bytes']
                    log.write(json.dumps(dict(event='DELETED', path=row['path'])) + '\n')
                    log.flush(); os.fsync(log.fileno())
                    print('[removed]', row['path'], flush=True)
            outcome = verify_plan(root, path)
            report['status'] = outcome['status']
            atomic(path.parent / 'report.json', report)
        except BaseException as exc:
            report['status'] = 'FAILED_PARTIAL' if report['deleted_count'] else 'FAILED_NO_DELETIONS'
            report['last_error'] = repr(exc)
            try:
                atomic(path.parent / 'report.json', report)
            except OSError:
                pass
            raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'apply', 'verify'), nargs='?', default='plan')
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--plan')
    parser.add_argument('--confirm')
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if args.phase == 'plan':
        create_plan(root)
    elif not args.plan:
        parser.error('--plan is required for apply/verify')
    elif args.phase == 'apply':
        apply_plan(root, args.plan, args.confirm)
    else:
        if verify_plan(root, args.plan)['status'] != 'CLEANUP_VERIFIED':
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
