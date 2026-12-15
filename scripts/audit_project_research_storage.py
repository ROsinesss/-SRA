#!/usr/bin/env python3
"""Read-only whole-project inventory and provisional experiment-usefulness map.

Python standard library only. This program has no deletion option. It never
loads models/arrays, hashes large payloads, reads archive contents, or follows
links. All source-tree writes are confined to a new storage_research_audits
report folder. A full inventory necessarily visits the project's file entries.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import getpass
import gzip
import hashlib
import heapq
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tarfile
import threading
import time

REPORT_ROOT = 'storage_research_audits'
PREFIX = 'project_research_storage_audit'
MODEL_EXTS = {'.pt', '.pth', '.ckpt', '.safetensors'}
SOURCE_EXTS = {'.py', '.sh', '.ps1', '.md', '.txt', '.log', '.out', '.err', '.json',
               '.jsonl', '.yaml', '.yml', '.csv', '.tsv', '.tex', '.bib', '.pdf', '.svg'}
SOURCE_TOPS = {'scripts', 'models', 'losses', 'configs', 'tests', 'experiments',
              'paper-workspace', 'reports', '.git', '.agents', '.codex', '.paper-memory'}
ORIGINALS = {
    'places365_sitB2_ft_from_disploss_10ep_cached_hflip',
    'places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip',
    'places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip',
    'places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip',
}
FIELDS = ['path', 'kind', 'logical_bytes', 'allocated_unique_bytes', 'mtime_ns',
          'device', 'inode', 'hardlinks', 'review_class', 'reason', 'payload_role_hint']
META_NAMES = {'PROTOCOL.json', 'SUMMARY.json', 'metadata.json', 'run_metadata.json',
              'DONE.json', 'TRAIN_DONE.json', 'evaluation_protocol.json',
              'adm_metrics.json', 'metrics.json'}
HINT_KEYS = {'steps','total_steps','num_steps','epochs','seed','train_seed','sample_seed',
    'lr','head_lr','learning_rate','backbone_lr','layer','layers','target_layer','student_h',
    'teacher_h','teacher_layer','student_layer','shallow_layer','deep_layer','coefficient',
    'coeff','lambda','lam','lambda_align','lambda_max','alignment_max','loss_type','method',
    'arm','smoke','init','init_checkpoint','initial_checkpoint','checkpoint','teacher_decay',
    'teacher_ema_decay','ema_decay','eval_ema_decay','warmup','warmup_steps','cold_steps',
    'ramp_steps','global_batch','micro_batch','batch_size','prediction','path_type','weighting'}


def protocol_hints(value, prefix='', depth=0):
    """Curated scalar settings only, never bulk splits/tensors or arbitrary keys."""
    if depth > 32:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key,str):
                continue
            field = prefix+'.'+key if prefix else key
            scalar = lambda v:isinstance(v,(str,int,float,bool)) or v is None
            small = scalar(item) or isinstance(item,list) and len(item)<=16 and all(scalar(v) for v in item)
            finite = lambda v:not isinstance(v,float) or math.isfinite(v)
            values = item if isinstance(item,list) else [item]
            if key.lower() in HINT_KEYS and small and all(finite(v) for v in values):
                clean = [v[:512] if isinstance(v,str) else v for v in values]
                yield field, clean if isinstance(item,list) else clean[0]
            yield from protocol_hints(item,field,depth+1)
    elif isinstance(value,list) and len(value)<=16:
        for index,item in enumerate(value):
            yield from protocol_hints(item,prefix+'[%d]'%index,depth+1)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def archive_name(name):
    return name.lower().endswith(('.tar.gz', '.tgz', '.zip', '.tar', '.gz', '.part'))


def linked(path, info=None):
    info = info if info is not None else path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 1024)


def safe_report_root(root):
    root = Path(root).resolve(strict=True)
    if root == Path(root.anchor) or not root.is_dir():
        raise ValueError('Specify the project directory, not a filesystem root')
    report_root = root / REPORT_ROOT
    if report_root.is_symlink() or (report_root.exists() and (linked(report_root) or not report_root.is_dir())):
        raise ValueError('Report root must be a real project-local directory')
    report_root.resolve().relative_to(root)
    return root, report_root


def check_unlinked_path(root, path):
    """Reject links in a project-local path immediately before opening it."""
    relative = path.relative_to(root)
    cursor = root
    if linked(root):
        raise ValueError('Project root changed to a link/reparse point')
    for part in relative.parts:
        cursor = cursor/part
        if linked(cursor):
            raise ValueError('Path ancestor is a link/reparse point')
    path.resolve().relative_to(root)


def write_latest(root, report_root, value, stamp):
    safe_report_root(root)
    latest = report_root/'LATEST.json'
    if latest.is_symlink() or (latest.exists() and (linked(latest)
            or not stat.S_ISREG(latest.lstat().st_mode) or latest.lstat().st_nlink != 1)):
        raise ValueError('LATEST must be an ordinary single-linked report pointer')
    temporary = report_root/('LATEST_'+stamp+'.tmp')
    with temporary.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2)
        stream.write('\n')
    os.replace(temporary,latest)


def classify(rel, kind):
    """Conservative review labels, never deletion or scientific-quality claims."""
    p, name, suffix = rel.parts, rel.name, rel.suffix.lower()
    if kind != 'file':
        return 'REVIEW_LINK_OR_SPECIAL', 'Not followed or opened'
    if p[0] == 'results' and len(p) > 1:
        run = p[1]
        if run.startswith('cifar10_sra_scratch20k_v1'):
            return 'KEEP_CURRENT_EXPERIMENT', 'Current CIFAR training, evaluation and resume assets'
        if run == 'places365_sitB2_ft_from_disploss_10ep_cached_hflip':
            return 'KEEP_SHARED_BASELINE', 'Includes the shared Places36550K starting checkpoint'
        if (run.startswith(('places365_main_', 'eval_places365_main_')) or run in ORIGINALS
                or run.startswith('eval_places365_sitB2_ft_')):
            return 'KEEP_CORE_RESEARCH_EVIDENCE', 'Core historical Places365 model/sample evidence'
        if suffix == '.npz' and re.search(r'(^|_)50k(?:_|\.|$)', name.lower()):
            return 'KEEP_POTENTIAL_50K_EVIDENCE', '50K-named sample; requires human provenance review'
    if p[0] in ('data', 'datasets', 'pretrained'):
        return 'KEEP_DATA_OR_PRETRAINED', 'Data/cache/reference/teacher assets; not disposable by name'
    if p[0] in SOURCE_TOPS or suffix in SOURCE_EXTS:
        return 'KEEP_SOURCE_OR_METADATA', 'Code, documentation, provenance, metrics or research evidence'
    if p[0] in ('storage_audits', 'storage_cleanup_reports', 'storage_plans'):
        return 'KEEP_AUDIT_EVIDENCE', 'Historical inventory, cleanup or backup provenance'
    if suffix in MODEL_EXTS:
        return 'RESEARCH_MODEL_REVIEW', 'Preserve until scientific role and dependencies are reviewed'
    if p[0] == 'results' and suffix in ('.png', '.jpg', '.jpeg', '.npz', '.npy'):
        if (name.startswith('samples') and 'eval' in p) or any(part.startswith('samples_') for part in p[:-1]):
            return 'REVIEW_GENERATED_OUTPUT', 'Potential generated samples; no deletion inferred'
        if suffix in ('.npz', '.npy'):
            return 'REVIEW_RESEARCH_ARRAY', 'Could contain features/covariances/diagnostics, not necessarily generated images'
        return 'KEEP_DIAGNOSTIC_IMAGE', 'Could be scientific visualization or examples; preserve pending interpretation'
    if archive_name(name) or 'storage_backup' in p[0]:
        return 'REVIEW_ARCHIVE_OR_BACKUP', 'May contain the only retained copy; contents not inspected'
    if suffix in ('.pyc', '.pyo') and '__pycache__' in p:
        return 'REVIEW_REGENERABLE_CACHE', 'Bytecode only; not an authorization to delete'
    return 'REVIEW_PURPOSE_UNKNOWN', 'Unknown scientific or operational role; preserve pending review'


def project_reference(root, text):
    if not isinstance(text, str) or len(text) > 4096 or '://' in text or '\n' in text:
        return None
    raw = text.replace('\\', '/')
    absolute = root.as_posix().rstrip('/') + '/'
    if raw.startswith(absolute):
        raw = raw[len(absolute):]
    elif raw.startswith('/') or re.match(r'^[A-Za-z]:/', raw):
        return None
    p = PurePosixPath(raw)
    if not p.parts or p.parts[0] not in ('results', 'data', 'datasets', 'pretrained') or '..' in p.parts:
        return None
    if len(p.parts) < 2:
        return None
    return p.as_posix()


def leaves(value, depth=0):
    if depth > 32:
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                yield key
            yield from leaves(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item, depth + 1)


def run_for(rel):
    return rel.parts[1] if len(rel.parts) >= 3 and rel.parts[0] == 'results' else None


def command_snapshot(command, timeout=20):
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=timeout)
        return dict(status='ok' if done.returncode == 0 else 'error', command=command,
                    returncode=done.returncode, stdout=done.stdout[:65536], stderr=done.stderr[:8192])
    except (OSError, subprocess.SubprocessError) as exc:
        return dict(status='unavailable', command=command, error=str(exc))


def environment_snapshot(root):
    user = os.environ.get('USER') or getpass.getuser()
    quota = Path('/usr/lpp/mmfs/bin/mmlsquota')
    return dict(
        slurm=command_snapshot(['squeue', '-u', user, '-h', '-o', '%i|%j|%T|%Z']),
        filesystem=command_snapshot(['df', '-PT', str(root)]),
        gpfs_quota=command_snapshot([str(quota), '-u', user]) if quota.is_file()
            else dict(status='unavailable', note='Use platform/admin quota tools; df free is not user quota'),
        note='Read-only snapshots; not proof of absence of manual jobs or a consistent point-in-time filesystem')


class Progress:
    def __init__(self, seconds):
        self.seconds = seconds
        self.state = dict(files=0, directories=0, logical_bytes=0, current='starting')
        self.started = time.monotonic()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)

    def emit(self):
        snapshot = self.state.copy()
        try:
            print('[scan] files=%d dirs=%d logical=%.3fGiB elapsed=%.0fs current=%s' %
                  (snapshot['files'], snapshot['directories'], snapshot['logical_bytes'] / 1024**3,
                   time.monotonic() - self.started, snapshot['current']), flush=True)
        except (OSError, ValueError):
            pass

    def _worker(self):
        while not self.stop.wait(self.seconds):
            self.emit()

    def __enter__(self):
        self.thread.start()
        self.emit()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=1)
        self.emit()


def new_run():
    return dict(files=0, links_or_special=0, logical_bytes=0, allocated_unique_bytes=0, png_files=0, png_bytes=0,
        npz_files=0, npz_bytes=0, model_files=0, model_bytes=0, archive_files=0, archive_bytes=0,
        latest_files=0, final_files=0, protocol_files=0, summary_files=0,
        train_done_files=0, eval_done_files=0, metric_records=0, max_observed_record_step=None,
        metadata_files=[], reported_statuses=set(), references=set(), referenced_by=set(),
        protocol_hints=[], protocol_hints_truncated=False, hint_keys_seen=set(),
        intentionally_retired_files=0, intentionally_retired_logical_bytes=0)


def read_json(path, maximum, root=None):
    if root is not None:
        check_unlinked_path(root,path)
    info = path.lstat()
    if linked(path,info) or not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
        raise ValueError('Metadata is linked, special, or exceeds bounded read limit')
    with path.open('rb') as stream:
        payload = stream.read(maximum+1)
    if len(payload)>maximum:
        raise ValueError('Metadata grew past bounded read limit')
    value = json.loads(payload.decode('utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError('Expected JSON object')
    return value


def retired_records(root, plan_files, warn):
    by_run = collections.defaultdict(lambda: [0, 0])
    seen = set()
    for plan in plan_files:
        try:
            value = read_json(plan, 8 * 1024**2, root)
            report_path = plan.parent / 'report.json'
            report = read_json(report_path, 8 * 1024**2, root)
            expected = digest({k: v for k, v in value.items() if k != 'plan_id'})
            rows = value.get('candidates')
            if (value.get('root') != str(root) or value.get('plan_id') != expected
                    or report.get('plan_id') != expected or report.get('status') != 'CLEANUP_VERIFIED'
                    or not isinstance(rows, list) or report.get('deleted_count') != len(rows)):
                raise ValueError('Cleanup completion/plan binding is not verified')
            for row in rows:
                name = project_reference(root, row.get('path'))
                if name is None or name in seen:
                    continue
                rel = PurePosixPath(name)
                if len(rel.parts) < 3 or rel.parts[0] != 'results':
                    continue
                size = row.get('identity', {}).get('bytes')
                if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                    raise ValueError('Invalid retired-file size')
                seen.add(name)
                by_run[rel.parts[1]][0] += 1
                by_run[rel.parts[1]][1] += size
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warn(plan.relative_to(root).as_posix(), 'Cleanup provenance: ' + str(exc))
    return by_run


def audit(root, progress_seconds=10, top=100, metadata_max_bytes=2 * 1024**2):
    root, report_root = safe_report_root(root)
    if not 0 < progress_seconds <= 3600 or not 1 <= top <= 1000 or not 1024 <= metadata_max_bytes <= 8*1024**2:
        raise ValueError('Invalid progress/top/metadata bound')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + str(os.getpid())
    output = report_root / stamp
    output.mkdir(parents=True, exist_ok=False)
    errors, warnings, warning_counts = [], [], collections.Counter()
    error_count = 0
    def error(path, exc):
        nonlocal error_count
        error_count += 1
        if len(errors) < 500:
            errors.append(dict(path=str(path), error=str(exc)))
    def warn(path, text):
        warning_counts[text] += 1
        if len(warnings) < 500:
            warnings.append(dict(path=str(path), warning=text))
    dirs, categories, runs = {}, {}, {}
    references, metrics, cleanup_plans = [], [], []
    largest, seen_hardlinks = [], set()
    allocated_available = True
    totals = dict(files=0, directories=0, logical_bytes=0, allocated_unique_bytes=0)
    started = time.monotonic()
    with gzip.open(output/'inventory.csv.gz', 'wt', encoding='utf-8', newline='') as inventory, \
            (output/'model_index.csv').open('w', encoding='utf-8', newline='') as models, \
            Progress(progress_seconds) as progress:
        iw, mw = csv.DictWriter(inventory, FIELDS), csv.DictWriter(models, FIELDS)
        iw.writeheader(); mw.writeheader()
        stack = [root]
        while stack:
            directory = stack.pop()
            progress.state['current'] = str(directory.relative_to(root))
            try:
                check_unlinked_path(root,directory)
                if not stat.S_ISDIR(directory.lstat().st_mode):
                    raise ValueError('Queued directory is no longer a real directory')
            except (OSError,ValueError) as exc:
                error(directory.relative_to(root).as_posix(),exc)
                continue
            totals['directories'] += 1
            progress.state['directories'] = totals['directories']
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        path = directory / entry.name
                        rel = path.relative_to(root)
                        if rel.parts[0] == REPORT_ROOT:
                            continue
                        try:
                            info = entry.stat(follow_symlinks=False)
                            link = linked(path, info)
                            if stat.S_ISDIR(info.st_mode) and not link:
                                stack.append(path)
                                continue
                            kind = 'link' if link else 'file' if stat.S_ISREG(info.st_mode) else 'special'
                            review, reason = classify(rel, kind)
                            size = info.st_size
                            blocks = getattr(info, 'st_blocks', None)
                            unique = True
                            if info.st_nlink > 1:
                                key = (info.st_dev, info.st_ino)
                                unique = key not in seen_hardlinks
                                seen_hardlinks.add(key)
                            allocated = blocks*512 if blocks is not None and unique else 0 if blocks is not None else None
                            if blocks is None:
                                allocated_available = False
                            role = ('MATRIX_OR_AUXILIARY_STATE_HINT' if re.search(
                                r'(statistics|covariance|features|readout|transform|projector|optimizer|rng|sampler)',path.name.lower())
                                else 'MODEL_OR_CHECKPOINT_UNVERIFIED') if path.suffix.lower() in MODEL_EXTS else 'NOT_WEIGHT_EXTENSION'
                            row = dict(path=rel.as_posix(), kind=kind, logical_bytes=size,
                                allocated_unique_bytes='' if allocated is None else allocated,
                                mtime_ns=info.st_mtime_ns, device=info.st_dev, inode=info.st_ino,
                                hardlinks=info.st_nlink, review_class=review, reason=reason, payload_role_hint=role)
                            iw.writerow(row)
                            totals['files'] += 1
                            totals['logical_bytes'] += size
                            totals['allocated_unique_bytes'] += allocated or 0
                            progress.state.update(files=totals['files'], logical_bytes=totals['logical_bytes'])
                            bucket = categories.setdefault(review, dict(files=0, logical_bytes=0))
                            bucket['files'] += 1; bucket['logical_bytes'] += size
                            for depth in range(1, min(4, len(rel.parts)-1)+1):
                                group = '/'.join(rel.parts[:depth])
                                bucket = dirs.setdefault(group, dict(files=0, logical_bytes=0, allocated_unique_bytes=0))
                                bucket['files'] += 1; bucket['logical_bytes'] += size
                                bucket['allocated_unique_bytes'] += allocated or 0
                            item = (size, rel.as_posix(), review)
                            if len(largest) < top:
                                heapq.heappush(largest, item)
                            elif item > largest[0]:
                                heapq.heapreplace(largest, item)
                            suffix = path.suffix.lower()
                            if kind == 'file' and suffix in MODEL_EXTS:
                                mw.writerow(row)
                            run = run_for(rel)
                            record = runs.setdefault(run, new_run()) if run is not None else None
                            if record is not None:
                                record['files'] += 1; record['logical_bytes'] += size
                                record['allocated_unique_bytes'] += allocated or 0
                                record['links_or_special'] += int(kind!='file')
                                if kind=='file' and suffix == '.png':
                                    record['png_files'] += 1; record['png_bytes'] += size
                                if kind=='file' and suffix == '.npz':
                                    record['npz_files'] += 1; record['npz_bytes'] += size
                                if kind=='file' and suffix in MODEL_EXTS:
                                    record['model_files'] += 1; record['model_bytes'] += size
                                if kind=='file' and archive_name(path.name):
                                    record['archive_files'] += 1; record['archive_bytes'] += size
                                record['latest_files'] += int(kind=='file' and path.name == 'latest.pt')
                                record['final_files'] += int(kind=='file' and path.name == 'checkpoint_final.pt')
                                for key, name in (('protocol_files','PROTOCOL.json'), ('summary_files','SUMMARY.json'),
                                                  ('train_done_files','TRAIN_DONE.json'), ('eval_done_files','DONE.json')):
                                    record[key] += int(kind=='file' and path.name == name)
                                matched = re.fullmatch(r'(?:step_|log_)(\d+)\.json', path.name)
                                if kind=='file' and matched:
                                    value = int(matched.group(1))
                                    record['max_observed_record_step'] = max(record['max_observed_record_step'] or 0, value)
                            if (kind == 'file' and rel.parts[0] == 'storage_cleanup_reports'
                                    and len(rel.parts) == 3 and rel.parts[1].startswith('targeted_eval_')
                                    and path.name == 'plan.json'):
                                cleanup_plans.append(path)
                            eligible_meta = record is not None and kind == 'file' and (
                                path.name in META_NAMES or re.fullmatch(r'STEP_\d+_DONE\.json', path.name))
                            if eligible_meta:
                                try:
                                    value = read_json(path, metadata_max_bytes, root)
                                    record['metadata_files'].append(rel.as_posix())
                                    for field,hint in protocol_hints(value):
                                        key = (field,json.dumps(hint,sort_keys=True))
                                        if key in record['hint_keys_seen']:
                                            continue
                                        if len(record['protocol_hints'])>=200:
                                            record['protocol_hints_truncated']=True
                                            continue
                                        record['hint_keys_seen'].add(key)
                                        record['protocol_hints'].append(dict(metadata=rel.as_posix(),field=field,value=hint))
                                    status = value.get('status')
                                    if isinstance(status, str): record['reported_statuses'].add(status)
                                    targets = {ref for text in leaves(value) if (ref := project_reference(root, text)) is not None}
                                    record['references'].update(targets)
                                    for target in sorted(targets):
                                        references.append(dict(metadata=rel.as_posix(), from_run=run, target=target))
                                    measured = {k:value.get(k) for k in ('fid','sfid','inception_score')}
                                    if all(not isinstance(v, bool) and isinstance(v,(int,float)) and math.isfinite(v) for v in measured.values()):
                                        record['metric_records'] += 1
                                        metrics.append(dict(run=run, path=rel.as_posix(), num_samples=value.get('num_samples'), **measured))
                                except (OSError, ValueError, TypeError, RecursionError) as exc:
                                    warn(rel.as_posix(), 'Metadata not interpreted: ' + str(exc))
                        except OSError as exc:
                            error(rel.as_posix(), exc)
            except OSError as exc:
                error(directory.relative_to(root).as_posix(), exc)
    retired = retired_records(root, cleanup_plans, warn)
    for name, (count, size) in retired.items():
        record = runs.setdefault(name, new_run())
        record['intentionally_retired_files'] = count
        record['intentionally_retired_logical_bytes'] = size
    for name, record in runs.items():
        for target in record['references']:
            parts = PurePosixPath(target).parts
            if parts[0] == 'results' and len(parts)>1 and parts[1] != name and parts[1] in runs:
                runs[parts[1]]['referenced_by'].add(name)
    registry = []
    for name, record in sorted(runs.items()):
        record = dict(record)
        record.pop('hint_keys_seen')
        for key in ('references','referenced_by','reported_statuses'):
            record[key] = sorted(record[key])
        if name.startswith('cifar10_sra_scratch20k_v1'):
            priority = 'KEEP_CURRENT_EXPERIMENT'
        elif name == 'places365_sitB2_ft_from_disploss_10ep_cached_hflip':
            priority = 'KEEP_SHARED_BASELINE'
        elif name.startswith(('places365_main_', 'eval_places365_main_')) or name in ORIGINALS:
            priority = 'KEEP_CORE_RESEARCH_EVIDENCE'
        elif record['referenced_by']:
            priority = 'KEEP_REFERENCED_RESEARCH'
        elif record['model_files']:
            priority = 'RESEARCH_MODEL_REVIEW'
        else:
            priority = 'REVIEW_PURPOSE_FROM_EVIDENCE'
        registry.append(dict(run=name, research_priority=priority,
            artifact_observation='INTENTIONAL_RETIREMENT_RECORDED' if record['intentionally_retired_files'] else 'AVAILABILITY_NOT_FULLY_REVALIDATED',
            scientific_value='AUTHOR_REVIEW_REQUIRED_NOT_INFERRED_FROM_AGE_OR_FID', **record))
    summary = dict(schema=1, root=str(root), created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        scan_status='PARTIAL_INVENTORY' if error_count else 'COMPLETE_INVENTORY',
        **totals, allocated_unique_bytes_available=allocated_available,
        categories=categories, experiment_runs=len(registry), model_index='model_index.csv',
        scan_error_count=error_count, scan_errors=errors, metadata_warning_count=sum(warning_counts.values()),
        metadata_warnings=warnings, metadata_warning_counts=dict(warning_counts),
        retired_runs=len(retired), elapsed_seconds=time.monotonic()-started,
        environment=environment_snapshot(root),
        exclusions=[REPORT_ROOT+'/', 'symlink/junction targets'],
        limitations=['Read-only inventory, not deletion authorization or backup verification',
            'Full scan is live, not an atomic snapshot; files can change during scanning',
            'Only selected bounded results/cleanup JSON content read; credentials and other source configs not read',
            'No model/array load, archive-content inspection, large-payload hash or duplicate-content proof',
            'Model index is extension-based and can include matrices, projectors or optimizer states; role hints are provisional',
            'Directories excluded from byte totals; nested directory totals overlap and must not be added',
            'Hardlinks counted logically by name; allocation globally deduplicated and attributed to first encountered name',
            'Logical/allocated file bytes are not equivalent to GPFS quota accounting',
            'DONE presence, references, record step and producer status are observations, not independent completion validation',
            'Protocol hints are curated scalars/small lists, capped at 200 per run, not a complete configuration dump',
            'Intentional cleanup does not imply failed scientific results; negative FID changes/old age do not imply low value'])
    def write_json(name, value):
        (output/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    write_json('summary.json', summary); write_json('experiment_registry.json', registry)
    def table(name, rows, fields):
        with (output/name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fields); writer.writeheader(); writer.writerows(rows)
    table('directory_sizes.csv', [dict(directory=name, **value) for name,value in sorted(dirs.items(),key=lambda x:-x[1]['logical_bytes'])],
          ['directory','files','logical_bytes','allocated_unique_bytes'])
    table('references.csv', references, ['metadata','from_run','target'])
    table('metrics_index.csv', metrics, ['run','path','num_samples','fid','sfid','inception_score'])
    fields = ['run','research_priority','artifact_observation','files','logical_bytes','png_files','png_bytes',
              'npz_files','npz_bytes','model_files','model_bytes','latest_files','final_files','metric_records',
              'train_done_files','eval_done_files','max_observed_record_step','intentionally_retired_files','referenced_by']
    compact = [{k:json.dumps(row[k],ensure_ascii=False) if isinstance(row[k],list) else row[k] for k in fields} for row in registry]
    table('experiment_registry.csv', compact, fields)
    lines = ['# 全项目科研用途与存储审计', '', '**只读报告，无文件被删除或迁移。分类不是删除清单。**', '',
        '项目：`%s`' % root, '扫描状态：%s；文件/链接%d；逻辑大小%.3fGiB；实验目录%d。' %
        (summary['scan_status'], totals['files'],totals['logical_bytes']/1024**3,len(registry)), '',
        '## 如何判断利用价值', '',
        '优先保护当前CIFAR、共享50K baseline、核心Places365证据、数据/预训练模型及源码。',
        '历史权重、负结果和旧实验并不因日期/FID自动失去价值；结合配置、指标、被引用关系与研究主线人工判断。',
        'experiment_registry.json/CSV整理每轮实验用途证据和依赖；model_index.csv列出原始权重位置。',
        'experiment_registry.json另有带字段路径/来源的协议参数提示，每轮最多200条，不复制完整split或张量数组。',
        '清理成功记录会标记为有意退役产物，不因NPZ缺失将实验判作失败。', '',
        '## 最大文件', '', '| 文件 | GiB | 审查类别 |', '|---|---:|---|']
    lines += ['| `%s` | %.3f | %s |' % (name.replace('|','\\|'), size/1024**3, review) for size,name,review in sorted(largest,reverse=True)]
    lines += ['', '## 重要边界', '', *['- '+s for s in summary['limitations']], '',
        '源文件扫描错误%d；元数据解释警告%d。实际配额及Slurm快照见summary.json。' % (error_count, summary['metadata_warning_count']),
        '只把本报告包下载回本地，再决定科研价值、备份/迁出和清理范围。不要据此自动删除目录。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    archive = report_root/(PREFIX+'_'+stamp+'.tar.gz')
    with tarfile.open(archive,'w:gz') as packed:
        for path in sorted(output.iterdir()):
            if not path.is_file() or linked(path): raise ValueError('Unexpected report member')
            packed.add(path, arcname=output.name+'/'+path.name, recursive=False)
    write_latest(root,report_root,dict(status=summary['scan_status'],archive=str(archive),report_dir=str(output)),stamp)
    print('[done]',summary['scan_status'],'files=',totals['files'],'errors=',error_count,'metadata_warnings=',summary['metadata_warning_count'],flush=True)
    print('[download]',archive,flush=True)
    return summary, archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--progress-seconds',type=float,default=10)
    parser.add_argument('--top',type=int,default=100)
    parser.add_argument('--metadata-max-bytes',type=int,default=2*1024**2)
    args = parser.parse_args(argv)
    summary,_ = audit(args.root,args.progress_seconds,args.top,args.metadata_max_bytes)
    return 0 if summary['scan_status']=='COMPLETE_INVENTORY' else 1


if __name__ == '__main__':
    raise SystemExit(main())
