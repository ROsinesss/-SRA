#!/usr/bin/env python3
"""Audited, explicit-path cleanup. No hashes, recursive deletion, or model loading.

Python 3.8+. Pillow required for exact RGB pixel comparison/reconstruction.
Run with no concurrent writers. Split backup is retained unless separately retired.
"""
import argparse
import collections
import datetime as dt
import getpass
import gzip
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tarfile
import zipfile
import ast
import struct


def save(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(temp), str(path))


def safe(root, rel):
    p = PurePosixPath(rel)
    if (not rel or p.is_absolute() or '..' in p.parts or '\\' in rel or
            ':' in rel or str(p) != rel or rel == '.'):
        raise ValueError('Unsafe relative path: ' + rel)
    cur = root
    for part in p.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError('Symlink refused: ' + str(cur))
    cur.resolve().relative_to(root)
    return cur


def fingerprint(path):
    s = path.stat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError('Not a regular file: ' + str(path))
    return [s.st_size, s.st_mtime_ns]


def unchanged(root, row):
    path = safe(root, row['path'])
    s = path.stat()
    if (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or
            s.st_size != row['logical_bytes'] or
            abs(s.st_mtime - dt.datetime.fromisoformat(row['mtime_utc']).timestamp()) > 1e-5):
        raise ValueError('Audited cleanup source changed: ' + row['path'])
    return path


def idle():
    out = subprocess.run(['squeue', '-u', getpass.getuser(), '-h', '-o', '%i'],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, timeout=30)
    if out.returncode:
        raise RuntimeError('Cannot check Slurm queue: ' + out.stderr)
    own = os.environ.get('SLURM_JOB_ID', '')
    others = [s.strip() for s in out.stdout.splitlines() if s.strip() != own and s.strip()]
    if others:
        raise RuntimeError('Other Slurm jobs present; wait before cleanup: ' + ', '.join(others))


class Volumes(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self.current is None:
                p = next(self.paths, None)
                if p is None:
                    return 0
                self.current = p.open('rb')
            n = self.current.readinto(b)
            if n:
                return n
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def backup_parts(root, directory):
    directory = safe(root, directory)
    marker = json.loads((directory / 'BACKUP_COMPLETE.json').read_text(encoding='utf-8'))
    rows = marker['volumes']
    if not rows or len(rows) != marker['volume_count']:
        raise ValueError('Invalid completion marker')
    paths = []
    for i, row in enumerate(rows):
        name = 'project_backup.tar.gz.part-%04d' % i
        if row['name'] != name or not 0 < row['bytes'] <= marker['max_volume_bytes']:
            raise ValueError('Invalid volume sequence or size')
        if i < len(rows)-1 and row['bytes'] != marker['max_volume_bytes']:
            raise ValueError('Short interior volume')
        p = safe(root, directory.relative_to(root).as_posix() + '/' + name)
        if fingerprint(p)[0] != row['bytes']:
            raise ValueError('Missing/incomplete volume: ' + name)
        paths.append(p)
    if set(directory.glob('project_backup.tar.gz.part-*')) != set(paths):
        raise ValueError('Unexpected extra volumes')
    return paths


def archive_pass(paths, expected, restore_root=None, restore_paths=None):
    """Fully consume gzip including its CRC trailer, with explicit member checks."""
    seen = set()
    total = 0
    restored = []
    with Volumes(paths) as raw, io.BufferedReader(raw) as stream, gzip.GzipFile(fileobj=stream) as gz:
        with tarfile.open(fileobj=gz, mode='r|') as tf:
            for member in tf:
                row = expected.get(member.name)
                if not member.isfile() or row is None or member.name in seen or member.size != row['logical_bytes']:
                    raise ValueError('Unexpected/duplicate/invalid archive member: ' + member.name)
                seen.add(member.name)
                target = None
                temp = None
                output = None
                if restore_paths is not None and member.name in restore_paths:
                    target = safe(restore_root, member.name)
                    if target.exists():
                        raise ValueError('Restore refuses to overwrite: ' + member.name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temp = target.with_name(target.name + '.cleanup-restore-partial')
                    output = temp.open('xb')
                count = 0
                try:
                    with tf.extractfile(member) as src:
                        while True:
                            chunk = src.read(8 * 1024**2)
                            if not chunk:
                                break
                            count += len(chunk)
                            if output:
                                output.write(chunk)
                    if count != member.size:
                        raise ValueError('Truncated member: ' + member.name)
                    if output:
                        output.flush()
                        os.fsync(output.fileno())
                        output.close()
                        output = None
                        # No overwrite: hard-link complete temporary file into empty target.
                        os.link(str(temp), str(target))
                        temp.unlink()
                        stamp = dt.datetime.fromisoformat(row['mtime_utc']).timestamp()
                        os.utime(str(target), (stamp, stamp))
                        restored.append(member.name)
                finally:
                    if output:
                        output.close()
                total += count
                if len(seen) % 100 == 0 or count > 1024**3:
                    print('[archive] files=%d read=%.2f GiB' % (len(seen), total/1024**3), flush=True)
        # tar stops at its end marker; explicitly drain gzip to validate its trailer.
        while gz.read(8 * 1024**2):
            pass
    if seen != set(expected):
        raise ValueError('Archive missing planned files')
    if restore_paths is not None and set(restored) != set(restore_paths):
        raise ValueError('Restore incomplete')
    return dict(files=len(seen), bytes=total, restored=restored)


def frames(npz):
    with zipfile.ZipFile(npz) as z, z.open('arr_0.npy') as f:
        if f.read(6) != b'\x93NUMPY':
            raise ValueError('Invalid NPY magic')
        version = tuple(f.read(2))
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise ValueError('Unsupported NPY version')
        fmt = '<H' if version == (1, 0) else '<I'
        size = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if size > 65536:
            raise ValueError('NPY header too large')
        h = ast.literal_eval(f.read(size).decode('utf-8' if version[0] == 3 else 'latin1'))
        shape = h['shape']
        if (h['fortran_order'] or h['descr'] not in ('|u1', '<u1', 'uint8') or
                len(shape) != 4 or shape[-1] != 3 or
                not all(type(n) is int and n > 0 for n in shape)):
            raise ValueError('Expected C-contiguous NHWC uint8 samples')
        n, height, width, channels = shape
        for i in range(n):
            payload = f.read(height * width * channels)
            if len(payload) != height * width * channels:
                raise ValueError('Short sample payload')
            yield i, (width, height), payload
        if f.read(1):
            raise ValueError('Trailing NPY data')


def group_pngs(rows):
    groups = collections.defaultdict(dict)
    for row in rows:
        if row['path'].endswith('.png'):
            index = int(PurePosixPath(row['path']).stem)
            group = groups[row['evidence']]
            if index in group:
                raise ValueError('Duplicate PNG index')
            group[index] = row
    return groups


def verify_pixels(root, rows):
    from PIL import Image
    count = 0
    for npz, indexed in group_pngs(rows).items():
        matched = 0
        for i, dimensions, payload in frames(safe(root, npz)):
            if i not in indexed:
                continue
            path = unchanged(root, indexed[i])
            with Image.open(path) as image:
                if image.mode != 'RGB' or image.size != dimensions or image.tobytes() != payload:
                    raise ValueError('PNG is not an exact RGB duplicate: ' + str(path))
            matched += 1
            count += 1
            if count % 10000 == 0:
                print('[pixels] matched=%d' % count, flush=True)
        if matched != len(indexed):
            raise ValueError('PNG index outside NPZ: ' + npz)
    return count


def check_preserved(root, rows, snapshot=None):
    result = {}
    failures = []
    for row in rows:
        try:
            p = safe(root, row['path'])
            fp = fingerprint(p)
            if snapshot is not None:
                if fp != snapshot[row['path']]:
                    raise ValueError('Changed during cleanup')
            elif row['strict_size'] and fp[0] != row['logical_bytes']:
                raise ValueError('Size differs from audit')
            result[row['path']] = fp
        except (OSError, ValueError) as exc:
            failures.append([row['path'], str(exc)])
    if failures:
        raise ValueError('Protected files missing/changed (%d): %s' % (len(failures), failures[:12]))
    return result


def load_context(root, plan_path, backup):
    with gzip.open(plan_path, 'rt', encoding='utf-8') as f:
        plan = json.load(f)
    if str(root) != plan['server_root']:
        raise ValueError('Project root differs from audited root')
    if backup is None:
        options = [p for p in root.glob('storage_backup_all_*') if (p/'BACKUP_COMPLETE.json').is_file()]
        if len(options) != 1:
            raise ValueError('Expected exactly one completed backup; set BACKUP_DIR to its directory name')
        backup = options[0].name
    paths = backup_parts(root, backup)
    manifest = json.loads((safe(root, backup)/'backup_manifest.json').read_text(encoding='utf-8'))
    if manifest['server_root'] != str(root) or manifest['source_audit'] != plan['source_audit']:
        raise ValueError('Backup provenance mismatch')
    expected = {r['path']: r for r in manifest['files']}
    if len(expected) != len(manifest['files']):
        raise ValueError('Duplicate backup paths')
    if expected != {r['path']: r for r in plan['backup_files']}:
        raise ValueError('Backup manifest differs from approved backup plan')
    for row in plan['delete']:
        p = PurePosixPath(row['path'])
        if row['path'].endswith('.pt'):
            if (not re.fullmatch(r'results/places365_main_[^/]+_seed[12]/checkpoints/\d{7}\.pt', row['path']) or
                    row['path'] not in expected or
                    row['evidence'] != str(p.parent.parent/'checkpoint_final.pt')):
                raise ValueError('Checkpoint outside approved scope')
        elif row['path'].endswith('.png'):
            if (not row['path'].startswith('results/') or not re.fullmatch(r'\d{6,}\.png', p.name) or
                    not p.parent.name.startswith('samples_') or
                    row['evidence'] != str(p.parent)+'.npz' or row['evidence'] not in expected):
                raise ValueError('PNG outside approved scope')
        else:
            raise ValueError('Deletion suffix not allowed')
    names = [r['path'] for r in plan['delete']]
    if len(names) != len(set(names)) or set(names) & {r['path'] for r in plan['preserve']}:
        raise ValueError('Duplicate or overlapping cleanup plan')
    return plan, backup, paths, expected


def run_cleanup(root, plan_path, backup):
    from PIL import Image  # Fail before any deletion if dependency is missing.
    idle()
    plan, backup, paths, expected = load_context(root, plan_path, backup)
    report_dir = safe(root, 'storage_cleanup_reports')
    report_dir.mkdir(exist_ok=True)
    out = report_dir/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir()
    state = dict(status='PRECHECK', backup=backup, plan=str(plan_path), deleted_count=0,
                 source_audit=plan['source_audit'], backup_volumes_retained=True)
    report = out/'report.json'
    save(report, state)
    print('[report] ' + str(out), flush=True)
    try:
        print('[precheck] protected=%d candidates=%d' % (len(plan['preserve']), len(plan['delete'])), flush=True)
        snapshot = check_preserved(root, plan['preserve'])
        save(out/'preserved_snapshot.json', snapshot)
        for row in plan['delete']:
            unchanged(root, row)
        # The cleanup upload includes this read-only audit tool. Re-uploading it
        # can change its size/mtime. It is NOT a cleanup target; preserve and
        # monitor the current version instead of requiring the historical one.
        # Keep this exception narrow: model/data/NPZ checks remain unchanged.
        state['refreshed_preserved_files'] = []
        for row in expected.values():
            if row['path'] == 'scripts/audit_server_storage.py' and row['path'] in snapshot:
                fp = snapshot[row['path']]
                old_time = dt.datetime.fromisoformat(row['mtime_utc']).timestamp()
                if fp[0] != row['logical_bytes'] or abs(fp[1]/1e9-old_time) > 1e-5:
                    state['refreshed_preserved_files'].append(row['path'])
                    print('[preserve-current] ' + row['path'], flush=True)
                continue
            unchanged(root, row)
        state['archive'] = archive_pass(paths, expected)
        state['backup_volume_snapshot'] = {p.name: fingerprint(p) for p in paths}
        state['pixel_matches'] = verify_pixels(root, plan['delete'])
        print('[precheck] backup and exact PNG/NPZ pixels verified', flush=True)
        check_preserved(root, plan['preserve'], snapshot)
        idle()
        state['status'] = 'DELETING'
        save(report, state)
        # Intent is durably recorded BEFORE deleting each small batch. Recovery only
        # recreates missing paths in these intents, never overwrites surviving files.
        with (out/'delete_intents.jsonl').open('x', encoding='utf-8') as journal:
            rows = plan['delete']
            for start in range(0, len(rows), 500):
                batch = rows[start:start+500]
                targets = [unchanged(root, r) for r in batch]
                journal.write(json.dumps([r['path'] for r in batch])+'\n')
                journal.flush()
                os.fsync(journal.fileno())
                for target in targets:
                    target.unlink()
                    state['deleted_count'] += 1
                if state['deleted_count'] % 10000 == 0:
                    print('[delete] %d/%d' % (state['deleted_count'], len(rows)), flush=True)
        check_preserved(root, plan['preserve'], snapshot)
        remaining = [r['path'] for r in plan['delete'] if safe(root, r['path']).exists()]
        if remaining:
            raise ValueError('Cleanup incomplete: '+str(remaining[:10]))
        state.update(status='CLEANUP_VERIFIED_BACKUP_RETAINED',
                     protected_files=len(snapshot), remaining_candidates=0,
                     removed_logical_bytes=sum(r['logical_bytes'] for r in plan['delete']))
        save(report, state)
        print('[done] CLEANUP_VERIFIED_BACKUP_RETAINED; download report.json', flush=True)
    except BaseException as exc:
        state.update(status='FAILED_BACKUP_RETAINED', error=str(exc))
        save(report, state)
        print('[STOP] No backup volumes deleted. Recovery command uses --report ' + str(report), flush=True)
        raise


def recover(root, plan_path, report):
    from PIL import Image
    idle()
    state = json.loads(report.read_text(encoding='utf-8'))
    plan, backup, paths, expected = load_context(root, plan_path, state['backup'])
    # Full verification before writing recovered files, even after an interrupted run.
    archive_pass(paths, expected)
    indexed = {r['path']: r for r in plan['delete']}
    intents = set()
    with (report.parent/'delete_intents.jsonl').open(encoding='utf-8') as f:
        for line in f:
            intents.update(json.loads(line))
    if not intents <= set(indexed):
        raise ValueError('Journal contains paths outside plan')
    missing = [indexed[p] for p in sorted(intents) if not safe(root, p).exists()]
    models = {r['path'] for r in missing if r['path'].endswith('.pt')}
    protected_missing = {r['path'] for r in plan['preserve'] if not safe(root, r['path']).exists()}
    if protected_missing & set(state.get('refreshed_preserved_files', [])):
        raise ValueError('Updated audit script missing; re-upload current tool, do not restore historical version')
    if protected_missing - set(expected):
        raise ValueError('Missing protected files NOT covered by this backup: ' + str(sorted(protected_missing-set(expected))[:12]))
    if models or protected_missing:
        archive_pass(paths, expected, root, models | protected_missing)
    png_count = 0
    for npz, rows in group_pngs(missing).items():
        unchanged(root, expected[npz])
        seen = set()
        for i, dimensions, payload in frames(safe(root, npz)):
            if i not in rows:
                continue
            path = safe(root, rows[i]['path'])
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + '.cleanup-restore-partial')
            with temp.open('xb') as f:
                Image.frombytes('RGB', dimensions, payload).save(f, format='PNG')
                f.flush()
                os.fsync(f.fileno())
            os.link(str(temp), str(path))
            temp.unlink()
            seen.add(i)
            png_count += 1
        if seen != set(rows):
            raise ValueError('PNG recovery incomplete')
    save(report.parent/'recovery.json', dict(status='RECOVERED_CLEANUP_TARGETS',
        checkpoints=len(models), pngs=png_count, protected_restored=len(protected_missing),
        note='PNG pixels reconstructed exactly; compression/metadata/file size may differ. Backup retained.'))
    print('[recovery] targets recovered; backup retained')


def retire(root, plan_path, report, confirm):
    if confirm != 'DELETE_LAST_INTERMEDIATE_CHECKPOINT_BACKUP':
        raise ValueError('Explicit last-backup deletion confirmation required')
    idle()
    state = json.loads(report.read_text(encoding='utf-8'))
    if state['status'] != 'CLEANUP_VERIFIED_BACKUP_RETAINED':
        raise ValueError('Cleanup has not passed; backup cannot be retired')
    plan, backup, paths, expected = load_context(root, plan_path, state['backup'])
    snapshot = json.loads((report.parent/'preserved_snapshot.json').read_text(encoding='utf-8'))
    check_preserved(root, plan['preserve'], snapshot)
    if any(safe(root, r['path']).exists() for r in plan['delete']):
        raise ValueError('Cleanup targets reappeared; investigate before retiring backup')
    if {p.name: fingerprint(p) for p in paths} != state['backup_volume_snapshot']:
        raise ValueError('Backup volumes changed since verification')
    # Remove only the exact successfully-verified backup volumes, not directories,
    # partial/older backups, manifests, or any scientific source files.
    for p in paths:
        p.unlink()
    state.update(status='COMPLETE_BACKUP_VOLUMES_REMOVED', backup_volumes_retained=False,
                 note='Deleted intermediate checkpoints no longer recoverable from this backup.')
    save(report, state)
    directory = safe(root, backup)
    (directory/'BACKUP_COMPLETE.json').rename(directory/'BACKUP_RETIRED.json')
    print('[done] selected backup volumes removed; metadata/report retained')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['clean', 'recover', 'retire-backup'])
    p.add_argument('--root', type=Path, default=Path('/path/to/mcr2diff_project'))
    p.add_argument('--plan', type=Path, default=Path('storage_plans/2026-10-05/cleanup_plan.json.gz'))
    p.add_argument('--backup', help='Relative directory name of complete split backup')
    p.add_argument('--report', type=Path)
    p.add_argument('--confirm')
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    if a.action == 'clean':
        run_cleanup(root, a.plan.resolve(strict=True), a.backup)
    else:
        if a.report is None:
            p.error('--report is required')
        report = a.report.resolve(strict=True)
        report.relative_to(root/'storage_cleanup_reports')
        if a.action == 'recover':
            recover(root, a.plan, report)
        else:
            retire(root, a.plan, report, a.confirm)


if __name__ == '__main__':
    main()
