#!/usr/bin/env python3
"""Streaming, fail-closed filesystem machinery for policy-approved cleanup.

This module supplies no scientific eligibility policy. Callers must rediscover
eligible groups and retained evidence independently before apply. No recursive
delete, weight loading, network access, or automatic training submission.
"""
from __future__ import annotations

import collections
from contextlib import ExitStack, contextmanager
import datetime as dt
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import subprocess
import tarfile
import time
import zlib

CONFIRM = 'CLEAN_VERIFIED_PROJECT_CANDIDATES'
REPORT_ROOT = 'storage_cleanup_reports'
PREFIX = 'verified_candidates_'
VERSION = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(',', ':')).encode()).hexdigest()


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 1024)


def project_root(value):
    path = Path(value).absolute()
    if path == Path(path.anchor):
        raise ValueError('Filesystem root is not a project')
    for item in reversed((path,) + tuple(path.parents)):
        info = item.lstat()
        if linked(info):
            raise ValueError('Project ancestor is a link/reparse point: ' + str(item))
    if not path.is_dir() or path.resolve() != path:
        raise ValueError('Project must be an ordinary canonical directory')
    return path


def safe(root, value):
    """Resolve only ordinary project-local relative paths, checking ancestors."""
    root = Path(root)
    text = str(value)
    rel = PurePosixPath(text)
    if (not text or '\\' in text or ':' in text or rel.is_absolute()
            or '..' in rel.parts or rel.as_posix() != text or not rel.parts):
        raise ValueError('Unsafe relative path: ' + text)
    cursor = root
    if linked(cursor.lstat()):
        raise ValueError('Project root became a link')
    for part in rel.parts:
        cursor = cursor / part
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            continue
        if linked(info):
            raise ValueError('Linked path refused: ' + str(cursor))
    cursor.resolve().relative_to(root)
    return cursor


def identity(path, target=False):
    info = path.lstat()
    if (linked(info) or not stat.S_ISREG(info.st_mode)
            or target and info.st_nlink != 1):
        raise ValueError('Expected ordinary single-linked target: ' + str(path))
    return dict(bytes=info.st_size, mtime_ns=info.st_mtime_ns, device=info.st_dev,
                inode=info.st_ino, nlink=info.st_nlink)


def load_json(root, value, limit=64 * 1024**2):
    path = safe(root, value)
    identity(path)
    with path.open('rb') as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('Metadata exceeds bounded read limit: ' + str(value))
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError('Expected JSON object: ' + str(value))
    return result


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for piece in iter(lambda: stream.read(1024**2), b''):
            result.update(piece)
    return result.hexdigest()


def binding(root, paths):
    result = {}
    for value in sorted(set(paths)):
        path = safe(root, value)
        before = identity(path)
        if path.suffix.lower() in ('.json', '.csv', '.py', '.sh', '.md', '.yaml', '.yml'):
            if before['bytes'] > 64 * 1024**2:
                raise ValueError('Retained metadata too large: ' + value)
            before['sha256'] = sha(path)
        if identity(path) != {k: v for k, v in before.items() if k != 'sha256'}:
            raise ValueError('Retained file changed during binding: ' + value)
        result[value] = before
    return result


def unchanged(root, expected):
    for value, before in expected.items():
        path = safe(root, value)
        got = identity(path)
        if 'sha256' in before:
            got['sha256'] = sha(path)
        if got != before:
            raise ValueError('Retained source/evidence changed: ' + value)


def atomic(root, value, data):
    path = safe(root, value)
    if path.exists():
        identity(path, target=True)
    temporary = safe(root, value + '.tmp_' + str(os.getpid()) + '_' + str(time.time_ns()))
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        safe(root, value)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def idle():
    try:
        result = subprocess.run(['squeue', '-u', os.environ.get('USER', ''), '-h', '-o', '%i'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError('Cannot verify Slurm idle: ' + str(exc)) from exc
    if result.returncode:
        raise RuntimeError('Cannot verify Slurm idle: ' + result.stderr)
    own = os.environ.get('SLURM_JOB_ID', '')
    other = [line.strip() for line in result.stdout.splitlines()
             if line.strip() and line.strip() != own]
    if other:
        raise RuntimeError('Other Slurm jobs exist; cleanup refused: ' + ', '.join(other))


@contextmanager
def locks(root, scopes, runtime=True):
    if not runtime:
        yield
        return
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError('Production cleanup requires Linux fcntl locks') from exc
    with ExitStack() as stack:
        names = [REPORT_ROOT + '/.verified_candidates.lock']
        for scope in scopes:
            names.extend((scope + '/.lock', scope + '/LOCK'))
        for name in sorted(set(names)):
            path = safe(root, name)
            if path.exists():
                identity(path, target=True)
            stream = stack.enter_context(path.open('a'))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def png_header(path, width=256, height=256):
    with path.open('rb') as stream:
        raw = stream.read(33)
    if len(raw) != 33 or raw[:8] != b'\x89PNG\r\n\x1a\n' or raw[8:16] != b'\x00\x00\x00\x0dIHDR':
        raise ValueError('Not a generated PNG header: ' + str(path))
    w, h, depth, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', raw[16:29])
    if ((w, h, depth, color, compression, filtering, interlace)
            != (width, height, 8, 2, 0, 0, 0)
            or zlib.crc32(raw[12:29]) & 0xffffffff != struct.unpack('>I', raw[29:33])[0]):
        raise ValueError('Generated RGB PNG dimensions/header differ: ' + str(path))


def normalize_discovery(value):
    groups = sorted(value.get('groups', []), key=lambda group: group['id'])
    ids = [group['id'] for group in groups]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate cleanup group id')
    fixed = []
    for group in groups:
        group = dict(group)
        if group.get('kind') == 'exact_files':
            paths = group.get('paths')
            if not isinstance(paths, list) or not paths or len(paths) != len(set(paths)):
                raise ValueError('Explicit file group requires distinct nonempty paths')
            group['paths'] = sorted(paths)
        elif group.get('kind') == 'png_directory':
            count = group.get('count')
            if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 10000:
                raise ValueError('Only short <=10K PNG directories are eligible')
            group.setdefault('width', 256)
            group.setdefault('height', 256)
        else:
            raise ValueError('Unsupported cleanup group kind')
        if not isinstance(group.get('role'), str):
            raise ValueError('Cleanup group needs an explicit policy role')
        fixed.append(group)
    return dict(groups=fixed, skipped=value.get('skipped', []),
                protected_paths=sorted(set(value.get('protected_paths', []))),
                lock_scopes=sorted(set(value.get('lock_scopes', []))))


def _target_allowed(value):
    parts = PurePosixPath(value).parts
    if (len(parts) < 3 or parts[0] != 'results' or 'cifar' in parts[1].lower()
            or parts[1].startswith(('places365_main_', 'eval_places365_main_'))):
        raise ValueError('Core/current/non-results target refused: ' + value)


def group_paths(root, group):
    if group['kind'] == 'exact_files':
        values = group['paths']
    else:
        folder = safe(root, group['path'])
        if not folder.is_dir():
            raise ValueError('Expected flat generated PNG directory')
        expected = {('%06d.png' % i) for i in range(group['count'])}
        actual = set()
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name not in expected or not entry.is_file(follow_symlinks=False):
                    raise ValueError('Unexpected file/directory in PNG target: ' + entry.path)
                actual.add(entry.name)
        if actual != expected:
            raise ValueError('PNG target count/names differ: ' + group['path'])
        values = [group['path'] + '/' + name for name in sorted(expected)]
    for value in values:
        _target_allowed(value)
        path = safe(root, value)
        before = identity(path, target=True)
        if group['kind'] == 'png_directory':
            png_header(path, group['width'], group['height'])
            if identity(path, target=True) != before:
                raise ValueError('PNG changed while inspecting header: ' + value)
        yield dict(path=value, identity=before, group=group['id'], role=group['role'])


def iter_targets(root, groups):
    # Reject group overlap structurally without holding 770K rows in memory.
    directories, exact = [], set()
    for group in groups:
        if group['kind'] == 'png_directory':
            value = group['path']
            safe(root, value)
            for other in directories:
                if value == other or value.startswith(other + '/') or other.startswith(value + '/'):
                    raise ValueError('Overlapping PNG groups')
            if any(path.startswith(value + '/') for path in exact):
                raise ValueError('Overlapping explicit/PNG groups')
            directories.append(value)
        else:
            for value in group['paths']:
                if value in exact or any(value.startswith(item + '/') for item in directories):
                    raise ValueError('Overlapping cleanup target groups')
                exact.add(value)
    for group in groups:
        yield from group_paths(root, group)


def _plan_dir(root):
    reports = safe(root, REPORT_ROOT)
    if reports.exists() and not reports.is_dir():
        raise ValueError('Report root is not a directory')
    reports.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = reports / (PREFIX + stamp + '_' + str(os.getpid()))
    folder.mkdir(exist_ok=False)
    return folder


def relative(root, path):
    return path.relative_to(root).as_posix()


def create_plan(root, discover):
    root = project_root(root)
    found = normalize_discovery(discover(root))
    protected = binding(root, found['protected_paths'])
    folder = _plan_dir(root)
    manifest = folder / 'targets.jsonl.gz'
    count, total, last = 0, 0, time.monotonic()
    group_counts = collections.Counter()
    group_bytes = collections.Counter()
    with gzip.open(manifest, 'xt', encoding='utf-8', newline='\n') as output:
        for row in iter_targets(root, found['groups']):
            if row['path'] in protected:
                raise ValueError('Target is retained evidence: ' + row['path'])
            output.write(json.dumps(row, separators=(',', ':')) + '\n')
            count += 1
            total += row['identity']['bytes']
            group_counts[row['group']] += 1
            group_bytes[row['group']] += row['identity']['bytes']
            if time.monotonic() - last >= 10:
                print('[plan] checked=%d logical_GiB=%.3f' % (count, total / 2**30), flush=True)
                last = time.monotonic()
    unchanged(root, protected)
    plan = dict(version=VERSION, root=str(root), discovery=found, protected=protected,
                target_count=count, logical_bytes=total, group_counts=dict(group_counts),
                group_bytes=dict(group_bytes), manifest_sha256=sha(manifest),
                note='Permanent unlink of freshly revalidated explicit targets only; no backup or quota guarantee')
    plan['plan_id'] = digest(plan)
    plan_path = relative(root, folder / 'plan.json')
    atomic(root, plan_path, plan)
    info = dict(plan=str(folder / 'plan.json'), report_dir=str(folder), count=count,
                logical_bytes=total, skipped=len(found['skipped']), plan_id=plan['plan_id'])
    atomic(root, REPORT_ROOT + '/verified_candidates_LATEST.json', info)
    print('[plan]', folder / 'plan.json', flush=True)
    print('[scope] files=%d logical_GiB=%.3f skipped=%d' % (count, total / 2**30, len(found['skipped'])), flush=True)
    return info


def read_plan(root, value):
    root = project_root(root)
    path = Path(value)
    if path.is_absolute():
        value = relative(root, path)
    path = safe(root, str(value))
    if (path.name != 'plan.json' or path.parent.parent != root / REPORT_ROOT
            or not path.parent.name.startswith(PREFIX)):
        raise ValueError('Expected exact generated candidate plan')
    plan = load_json(root, relative(root, path))
    if (plan.get('version') != VERSION or plan.get('root') != str(root)
            or plan.get('plan_id') != digest({k: v for k, v in plan.items() if k != 'plan_id'})):
        raise ValueError('Foreign or changed cleanup plan')
    manifest = safe(root, relative(root, path.parent / 'targets.jsonl.gz'))
    identity(manifest, target=True)
    if sha(manifest) != plan['manifest_sha256']:
        raise ValueError('Cleanup target manifest changed')
    return path, plan


def manifest_rows(folder):
    with gzip.open(folder / 'targets.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            if len(line) > 16384:
                raise ValueError('Manifest row exceeds limit')
            yield json.loads(line)


def quota_snapshot():
    command = '/usr/lpp/mmfs/bin/mmlsquota'
    if not Path(command).is_file():
        return dict(status='UNAVAILABLE', note='Query actual user quota separately')
    try:
        result = subprocess.run([command, '-u', os.environ.get('USER', ''), 'c1ess35kfs'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return dict(status='OK' if result.returncode == 0 else 'ERROR',
                    returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(status='ERROR', error=str(exc))


def verify_plan(root, value):
    root = project_root(root)
    path, plan = read_plan(root, value)
    unchanged(root, plan['protected'])
    remaining = 0
    examples = []
    for row in manifest_rows(path.parent):
        item = safe(root, row['path'])
        if item.exists():
            remaining += 1
            if len(examples) < 20:
                examples.append(row['path'])
    report = dict(status='CLEANUP_VERIFIED' if remaining == 0 else 'NOT_ALL_TARGETS_REMOVED',
                  plan_id=plan['plan_id'], remaining=remaining, remaining_examples=examples,
                  preserved_files_checked=len(plan['protected']), planned_files=plan['target_count'])
    atomic(root, relative(root, path.parent / 'verification.json'), report)
    print('[verify]', report['status'], 'remaining=', remaining, flush=True)
    return report


def _sync(stream, raw):
    stream.flush()
    raw.flush()
    os.fsync(raw.fileno())


def apply_plan(root, value, discover, confirm, check_runtime=True):
    if confirm != CONFIRM:
        raise ValueError('Explicit confirmation token required: ' + CONFIRM)
    root = project_root(root)
    path, plan = read_plan(root, value)
    folder = path.parent
    journal = safe(root, relative(root, folder / 'deleted.jsonl.gz'))
    if journal.exists() or (folder / 'report.json').exists():
        raise ValueError('Apply already attempted; inspect report rather than rerun blindly')
    report = dict(status='VALIDATING', plan_id=plan['plan_id'], deleted_count=0,
                  deleted_logical_bytes=0, quota_before=quota_snapshot(),
                  note='No rollback claim; exact removed paths recorded in compressed journal')
    report_rel = relative(root, folder / 'report.json')
    atomic(root, report_rel, report)
    try:
        if check_runtime:
            idle()
        scopes = set(plan['discovery']['lock_scopes'])
        for group in plan['discovery']['groups']:
            values = group['paths'] if group['kind'] == 'exact_files' else [group['path']]
            for value in values:
                parts = PurePosixPath(value).parts
                scopes.add('/'.join(parts[:2]))
        with locks(root, sorted(scopes), runtime=check_runtime):
            fresh = normalize_discovery(discover(root))
            if fresh != plan['discovery']:
                raise ValueError('Policy eligibility/protected source set changed; replan before cleanup')
            unchanged(root, plan['protected'])
            count, total, last = 0, 0, time.monotonic()
            for expected, actual in itertools.zip_longest(
                    manifest_rows(folder), iter_targets(root, fresh['groups'])):
                if expected != actual:
                    raise ValueError('Target identity/group/header changed; nothing deleted')
                count += 1
                total += actual['identity']['bytes']
                if time.monotonic() - last >= 10:
                    print('[revalidate] checked=%d/%d' % (count, plan['target_count']), flush=True)
                    last = time.monotonic()
            if count != plan['target_count'] or total != plan['logical_bytes']:
                raise ValueError('Target manifest totals changed')
            unchanged(root, plan['protected'])
            if check_runtime:
                idle()
            report['status'] = 'APPLYING'
            atomic(root, report_rel, report)
            last = time.monotonic()
            with journal.open('xb') as raw:
                with gzip.GzipFile(fileobj=raw, mode='wb') as compressed:
                    with io.TextIOWrapper(compressed, encoding='utf-8', newline='\n') as log:
                        rows = iter(manifest_rows(folder))
                        while True:
                            chunk = list(itertools.islice(rows, 128))
                            if not chunk:
                                break
                            log.write(json.dumps(dict(event='DELETE_INTENT',
                                paths=[row['path'] for row in chunk])) + '\n')
                            _sync(log, raw)
                            removed = []
                            try:
                                for row in chunk:
                                    target = safe(root, row['path'])
                                    if identity(target, target=True) != row['identity']:
                                        raise ValueError('Target changed immediately before unlink: ' + row['path'])
                                    target.unlink()
                                    removed.append(row['path'])
                                    report['deleted_count'] += 1
                                    report['deleted_logical_bytes'] += row['identity']['bytes']
                            finally:
                                log.write(json.dumps(dict(event='DELETED', paths=removed)) + '\n')
                                _sync(log, raw)
                            if time.monotonic() - last >= 10:
                                atomic(root, report_rel, report)
                                print('[delete] files=%d/%d logical_GiB=%.3f' % (
                                    report['deleted_count'], plan['target_count'],
                                    report['deleted_logical_bytes'] / 2**30), flush=True)
                                if check_runtime:
                                    idle()
                                last = time.monotonic()
            verified = verify_plan(root, path)
            if verified['status'] != 'CLEANUP_VERIFIED':
                raise ValueError('Post-cleanup verification did not complete')
            report.update(status='CLEANUP_VERIFIED', verification=verified)
    except Exception as exc:
        report.update(status='FAILED_PARTIAL' if report['deleted_count'] else 'FAILED_RETAINED',
                      error=type(exc).__name__ + ': ' + str(exc))
    report['quota_after'] = quota_snapshot()
    atomic(root, report_rel, report)
    print('[report]', folder / 'report.json', flush=True)
    print('[summary] status=%s deleted_files=%d logical_GiB=%.3f' % (
        report['status'], report['deleted_count'], report['deleted_logical_bytes'] / 2**30), flush=True)
    return report


def archive_report(root, value):
    root = project_root(root)
    path, plan = read_plan(root, value)
    archive = safe(root, REPORT_ROOT + '/' + path.parent.name + '.tar.gz')
    names = ['plan.json', 'targets.jsonl.gz', 'report.json', 'verification.json', 'deleted.jsonl.gz']
    with tarfile.open(archive, 'x:gz') as output:
        for name in names:
            source = safe(root, relative(root, path.parent / name))
            if source.exists():
                identity(source, target=True)
                output.add(source, arcname=path.parent.name + '/' + name, recursive=False)
    print('[download]', archive, flush=True)
    return archive
