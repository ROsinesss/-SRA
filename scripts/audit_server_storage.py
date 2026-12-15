#!/usr/bin/env python3
"""Read-only project storage inventory. Python 3.8+, standard library only.

Never deletes/moves experiment files, hashes payloads, loads .pt objects, or
extracts archives. Writes only a timestamped report under storage_audits/.
Recommendations are proposals for human review, not a deletion manifest.
"""
import argparse
import ast
import collections
import csv
import datetime as dt
import getpass
import gzip
import heapq
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tarfile
import time
import zipfile


MAIN_RUNS = ['places365_main_%s_seed%d' % (m, s)
             for m in ('baseline', 'mcrr_lam001', 'mcrr_lam003', 'disperse_lam025')
             for s in (1, 2)]
ORIGINAL_RUNS = [
    'places365_sitB2_ft_from_disploss_10ep_cached_hflip',
    'places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip',
    'places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip',
    'places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip',
]
SOURCE_TOP = {'scripts', 'models', 'losses', 'configs', 'tests', 'paper-workspace',
              'reports', 'experiments', '.git', '.agents', '.codex', '.paper-memory'}
SMALL_EVIDENCE = {'.json', '.jsonl', '.csv', '.tsv', '.md', '.txt', '.yaml', '.yml',
                  '.log', '.out', '.err', '.tex', '.bib', '.sh', '.py', '.pdf', '.svg'}
FIELDS = ['path', 'kind', 'logical_bytes', 'allocated_bytes', 'mtime_utc',
          'hardlinks', 'decision', 'backup_priority', 'reason', 'evidence']


def human(n):
    if n is None:
        return 'unknown'
    return '%.2f GiB' % (n / (1024 ** 3))


def read_small_json(path):
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError('JSON too large for bounded metadata inspection')
    with path.open('r', encoding='utf-8-sig') as f:
        return json.load(f)


def npz_header(path):
    """Read only ZIP directory + arr_0 NPY header, not multi-GB image payload."""
    with zipfile.ZipFile(path) as z:
        if 'arr_0.npy' not in z.namelist():
            raise ValueError('No arr_0.npy')
        member = z.getinfo('arr_0.npy')
        with z.open(member) as f:
            if f.read(6) != b'\x93NUMPY':
                raise ValueError('Bad NPY magic')
            version = tuple(f.read(2))
            fmt = '<H' if version == (1, 0) else '<I'
            if version not in ((1, 0), (2, 0), (3, 0)):
                raise ValueError('Unsupported NPY version')
            raw = f.read(struct.calcsize(fmt))
            n = struct.unpack(fmt, raw)[0]
            if n > 65536:
                raise ValueError('Oversized NPY header')
            header = ast.literal_eval(f.read(n).decode('utf-8' if version[0] == 3 else 'latin1'))
        shape = header['shape']
        if (not isinstance(shape, tuple) or len(shape) != 4 or
                not all(type(x) is int and x > 0 for x in shape) or
                shape[-1] != 3 or header['descr'] not in ('|u1', '<u1', 'uint8')):
            raise ValueError('Not an NHWC uint8 image archive')
        expected = math.prod(shape) + 8 + struct.calcsize(fmt) + n
        if member.file_size != expected:
            raise ValueError('NPY member size does not match header')
        return dict(shape=list(shape), dtype=header['descr'], samples=shape[0],
                    validation='header/member size only; payload/CRC not read')


class Advisor:
    def __init__(self, root):
        self.root = root
        self.sample_groups = {}
        self.finals = {}

    def contained_file(self, path):
        try:
            path.resolve().relative_to(self.root)
            return path.is_file() and not path.is_symlink()
        except (OSError, ValueError):
            return False

    def final_exists(self, run):
        if run not in self.finals:
            p = self.root / 'results' / run / 'checkpoint_final.pt'
            self.finals[run] = self.contained_file(p) and p.stat().st_size > 0
        return self.finals[run]

    def sample_group(self, directory):
        rel = directory.relative_to(self.root).as_posix()
        if rel in self.sample_groups:
            return self.sample_groups[rel]
        npz = directory.with_name(directory.name + '.npz')
        metric = directory.with_name(directory.name + '.places365_val_adm_metrics.json')
        record = dict(directory=rel, npz=npz.relative_to(self.root).as_posix(),
                      metric=metric.relative_to(self.root).as_posix(), paired_metadata_ok=False,
                      png_files=0, png_bytes=0, reason='Missing exact sibling NPZ or ADM metric')
        if self.contained_file(npz) and self.contained_file(metric):
            try:
                head = npz_header(npz)
                value = read_small_json(metric)
                if value.get('num_samples') != head['samples']:
                    raise ValueError('Metric/header sample counts differ')
                for key in ('fid', 'sfid', 'inception_score'):
                    v = value.get(key)
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                        raise ValueError('Incomplete metric: ' + key)
                source = value.get('sample_npz', '')
                if Path(source).name != npz.name:
                    raise ValueError('Metric does not name matching sample NPZ')
                record.update(paired_metadata_ok=True, npz_header=head,
                              reason='Matching sibling NPZ header and completed metric; image equality not verified')
            except Exception as exc:
                record['reason'] = str(exc)
        self.sample_groups[rel] = record
        return record

    def classify(self, rel, size):
        parts, name = rel.parts, rel.name
        top = parts[0]
        suffix = rel.suffix.lower()
        text = rel.as_posix()
        # High-value source/data protection precedes all filename heuristics.
        if top in ('data', 'pretrained'):
            return 'KEEP_REQUIRED', 'P0_OR_EXISTING_COPY', 'Dataset/cache/reference/pretrained dependency; no cleanup by name', ''
        if top in SOURCE_TOP:
            return 'KEEP_SOURCE_EVIDENCE', 'P1', 'Code, paper, provenance or research evidence', ''
        if top == 'results' and len(parts) >= 3:
            run = parts[1]
            smoke = bool(re.search(r'(^|_)smoke($|_)', run))
            if name == 'checkpoint_final.pt' and not smoke:
                return 'KEEP_FINAL_MODEL', 'P0', 'Final trained model; evidence archives do not contain weights', ''
            if suffix in ('.pt', '.pth', '.ckpt'):
                numbered = len(parts) == 4 and parts[2] == 'checkpoints' and re.fullmatch(r'\d{7}\.pt', name)
                if numbered and run in MAIN_RUNS:
                    if self.final_exists(run):
                        return 'CANDIDATE_AFTER_BACKUP', 'P0_BEFORE_DELETE', 'Numbered repeated-run checkpoint with final present; loses intermediate reanalysis', 'results/' + run + '/checkpoint_final.pt'
                    return 'KEEP_RECOVERY', 'P0', 'Final missing/empty; may be only recoverable training state', ''
                if numbered and run in ORIGINAL_RUNS:
                    return 'KEEP_TRAJECTORY', 'P0', 'Original-run checkpoints support published trajectory analyses', ''
                if smoke:
                    return 'REVIEW_SMOKE', 'REVIEW_BACKUP', 'Smoke model; verify obsolete and not an initialization dependency', ''
                return 'REVIEW_MODEL', 'P0', 'Other/unknown checkpoint; do not infer disposable from filename', ''
            if suffix == '.npz':
                if smoke or '_smoke_' in name or name.endswith('_smoke.npz'):
                    return 'REVIEW_SMOKE', 'REVIEW_BACKUP', 'Smoke sample archive; verify experiment complete', ''
                if 'fid_curve' in run or 'fidcurve' in name:
                    return 'REVIEW_TRAJECTORY_SAMPLES', 'P0_BEFORE_DELETE', 'Trajectory sample payload; backup first if retiring raw samples', ''
                return 'KEEP_SAMPLES', 'P0', 'Generated sample payload; useful for classifier/evaluation; not in evidence pack', ''
            if (suffix == '.png' and re.fullmatch(r'\d{6,}\.png', name)
                    and parts[-2].startswith('samples_')
                    and (run.startswith('eval_') or 'fid_curve' in run)):
                group = self.sample_group(self.root / rel.parent)
                group['png_files'] += 1
                group['png_bytes'] += size
                if group['paired_metadata_ok'] and int(rel.stem) < group['npz_header']['samples']:
                    return 'CANDIDATE_AFTER_BACKUP', 'BACKUP_NPZ_INSTEAD', 'Potential duplicate PNG; retain/backup matching NPZ and verify before deletion', group['npz']
                return 'REVIEW_SAMPLES', 'REVIEW_BACKUP', 'No complete verified-by-metadata sibling NPZ/metric pair', group['reason']
            if suffix in SMALL_EVIDENCE or name in ('DONE', 'DONE.txt', 'MANIFEST.txt'):
                return 'KEEP_SOURCE_EVIDENCE', 'P1', 'Small experiment output, metadata or log', ''
        if suffix in ('.pt', '.pth', '.ckpt', '.npz', '.npy', '.parquet'):
            return 'REVIEW_UNKNOWN_PAYLOAD', 'REVIEW_BACKUP', 'Large scientific payload outside recognized layout', ''
        if '__pycache__' in parts and suffix in ('.pyc', '.pyo'):
            return 'CANDIDATE_REGENERABLE', 'NONE', 'Python bytecode; regenerable when no job needs this checkout', ''
        if suffix in SMALL_EVIDENCE:
            return 'KEEP_SOURCE_EVIDENCE', 'P1', 'Code/config/log/report; preserve', ''
        if name.endswith(('.tar.gz', '.tgz', '.zip', '.tar', '.sha256')):
            return 'REVIEW_ARCHIVE', 'REVIEW_BACKUP', 'Archive may be the only backup; contents/duplicates not inspected', ''
        return 'REVIEW_UNKNOWN', 'REVIEW_BACKUP', 'Unknown role; manual review required', ''


def csv_open(path, fields):
    stream = gzip.open(path, 'wt', encoding='utf-8', newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return stream, writer


def job_snapshot():
    if not shutil.which('squeue'):
        return dict(status='unavailable', note='No Slurm query; manual/non-Slurm jobs not assessed')
    try:
        p = subprocess.run(['squeue', '-u', getpass.getuser(), '-h', '-o', '%i|%j|%T|%Z'],
                           capture_output=True, text=True, timeout=15)
        return dict(status='ok' if p.returncode == 0 else 'error', output=p.stdout[:20000], error=p.stderr[:2000],
                    note='Snapshot only; no automatic decision that files are unused')
    except Exception as exc:
        return dict(status='error', error=str(exc))


def audit(root, top_n=80):
    root = root.resolve(strict=True)
    if root == Path(root.anchor) or not root.is_dir():
        raise ValueError('Specify the project folder, not filesystem root')
    stamp = dt.datetime.now().strftime('%Y-%m-%d_%H%M%S_%f')
    reports_root = root / 'storage_audits'
    if reports_root.is_symlink() or (hasattr(reports_root, 'is_junction') and reports_root.is_junction()):
        raise ValueError('storage_audits must not be a symlink/junction')
    output = root / 'storage_audits' / stamp
    output.mkdir(parents=True, exist_ok=False)
    advisor = Advisor(root)
    categories, directories = {}, {}
    errors, largest, model_rows = [], [], []
    count = total = allocated_total = 0
    allocated_available = True
    seen_hardlinks = set()
    started = time.monotonic()
    handles = []
    for file, fields in [('inventory.csv.gz', FIELDS), ('cleanup_proposals.csv.gz', FIELDS), ('backup_inventory.csv.gz', FIELDS)]:
        handles.append(csv_open(output / file, fields))
    inventory, cleanup, backup = [x[1] for x in handles]
    def scan_error(exc):
        errors.append(dict(path=str(getattr(exc, 'filename', '')), error=str(exc)))
    try:
        for current, dirs, files in os.walk(root, topdown=True, followlinks=False, onerror=scan_error):
            current = Path(current)
            # Exclude all current/prior reports; do not recurse through symlinks/junctions.
            retained = []
            for d in sorted(dirs):
                p = current / d
                if p == root / 'storage_audits':
                    continue
                if p.is_symlink() or (hasattr(p, 'is_junction') and p.is_junction()):
                    files.append(d)  # Record link, but never follow it.
                else:
                    retained.append(d)
            dirs[:] = retained
            for name in sorted(files):
                path = current / name
                rel = path.relative_to(root)
                try:
                    st = path.lstat()
                    linked = stat.S_ISLNK(st.st_mode) or (hasattr(path, 'is_junction') and path.is_junction())
                    if linked:
                        kind, decision, priority, reason, evidence = 'link', 'REVIEW_LINK', 'REVIEW_BACKUP', 'Symlink/junction not followed; target may be outside project', ''
                    elif not stat.S_ISREG(st.st_mode):
                        kind, decision, priority, reason, evidence = 'special', 'REVIEW_SPECIAL', 'REVIEW_BACKUP', 'Non-regular file not read', ''
                    else:
                        kind = 'file'
                        decision, priority, reason, evidence = advisor.classify(rel, st.st_size)
                        if st.st_nlink > 1 and decision.startswith('CANDIDATE'):
                            decision, priority, reason = 'REVIEW_HARDLINK', 'REVIEW_BACKUP', 'Hardlinked file; removing one name may not release space'
                    allocation = getattr(st, 'st_blocks', None)
                    if allocation is None:
                        allocated_available = False
                    else:
                        allocation *= 512
                    row = dict(path=rel.as_posix(), kind=kind, logical_bytes=st.st_size,
                               allocated_bytes='' if allocation is None else allocation,
                               mtime_utc=dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(),
                               hardlinks=st.st_nlink, decision=decision, backup_priority=priority,
                               reason=reason, evidence=evidence)
                    inventory.writerow(row)
                    if decision.startswith(('CANDIDATE', 'REVIEW')):
                        cleanup.writerow(row)
                    if priority != 'NONE':
                        backup.writerow(row)
                    if rel.suffix.lower() in ('.pt', '.pth', '.ckpt'):
                        model_rows.append(row)
                    count += 1
                    total += st.st_size
                    cat = categories.setdefault(decision, dict(files=0, logical_bytes=0))
                    cat['files'] += 1
                    cat['logical_bytes'] += st.st_size
                    unique = True
                    if st.st_nlink > 1:
                        key = (st.st_dev, st.st_ino)
                        unique = key not in seen_hardlinks
                        seen_hardlinks.add(key)
                    if allocation is not None and unique:
                        allocated_total += allocation
                    for depth in (1, 2, 3):
                        if len(rel.parts) > depth:
                            group = '/'.join(rel.parts[:depth])
                            value = directories.setdefault(group, dict(files=0, logical_bytes=0))
                            value['files'] += 1
                            value['logical_bytes'] += st.st_size
                    item = (st.st_size, rel.as_posix(), decision)
                    if len(largest) < top_n:
                        heapq.heappush(largest, item)
                    elif item > largest[0]:
                        heapq.heapreplace(largest, item)
                    if count % 50000 == 0:
                        print('[scan] files=%d logical=%s elapsed=%.0fs' % (count, human(total), time.monotonic()-started), flush=True)
                except Exception as exc:
                    errors.append(dict(path=rel.as_posix(), error=str(exc)))
    finally:
        for stream, _ in handles:
            stream.close()
    dependencies = [
        'data/places365_train_latents_official_hflip/latents.npy',
        'data/places365_train_latents_official_hflip/labels.npy',
        'data/places365_train_latents_official_hflip/metadata.json',
        'data/adm/places365_val256_adm_reference.npz', 'data/adm/classify_image_graph_def.pb',
        'pretrained/disploss_checkpoints/sit_b2_disploss.pt', 'pretrained/sd-vae-ft-ema',
        'scripts/places365_official_sit/train_places365_finetune_cached_latents.py',
    ]
    expected = {p: (root / p).exists() for p in dependencies}
    source_meta = root / dependencies[2]
    raw_source = dict(status='unknown')
    try:
        m = read_small_json(source_meta)
        raw_source = dict(path=m.get('source'), split=m.get('split'), variants=m.get('variants'),
                          note='Keep this raw RGB source for teacher pairing; no recursive external scan')
        if m.get('source'):
            src = Path(m['source'])
            raw_source['exists'] = (src if src.is_absolute() else root / src).exists()
    except Exception as exc:
        raw_source['error'] = str(exc)
    finals = {r: advisor.final_exists(r) for r in MAIN_RUNS + ORIGINAL_RUNS}
    disk = shutil.disk_usage(root)
    summary = dict(schema=1, created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        root=str(root), scan_status='COMPLETE_INVENTORY' if not errors else 'PARTIAL_INVENTORY',
        classification_status='HEURISTIC_PROPOSALS_NOT_DELETE_AUTHORIZATION',
        files=count, logical_bytes=total, allocated_unique_bytes=allocated_total if allocated_available else None,
        categories=categories, expected_main_finals=finals, required_paths=expected,
        raw_rgb_source=raw_source, scan_errors=errors, slurm=job_snapshot(),
        filesystem_space=dict(total=disk.total, free=disk.free, note='Filesystem free space, NOT user quota'),
        exclusions=['storage_audits/', 'symlink/junction targets'],
        limitations=['No remote/local backup existence asserted', 'No payload hashes or NPZ CRC scan',
                    'Equal names/sizes do not prove identical content', 'Live files can change during scan',
                    'No automatic deletion; no directory is deemed wholly disposable',
                    'Byte totals exclude directory metadata; sparse/hardlinked data may differ from du/quota'],
        elapsed_seconds=time.monotonic()-started)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'sample_groups.json').write_text(json.dumps(advisor.sample_groups, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output / 'checkpoints.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(model_rows)
    with (output / 'directory_sizes.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(['directory', 'files', 'logical_bytes'])
        w.writerows((p, v['files'], v['logical_bytes']) for p, v in sorted(directories.items(), key=lambda x: -x[1]['logical_bytes']))
    report = ['# 服务器项目存储盘点', '', '扫描目录：`%s`' % root,
              '状态：%s；文件/链接 %d；逻辑大小 %s。' % (summary['scan_status'], count, human(total)),
              '', '**本报告没有删除任何文件，也没有确认任何本地备份已存在。**',
              '只读扫描源文件，输出写入 storage_audits。文件分类是待讨论建议，不是删除授权。',
              '', '## 分类汇总', '', '| 分类 | 数量 | 逻辑大小 |', '|---|---:|---:|']
    for key, val in sorted(categories.items(), key=lambda x: -x[1]['logical_bytes']):
        report.append('| %s | %d | %s |' % (key, val['files'], human(val['logical_bytes'])))
    report += ['', 'KEEP：保留；CANDIDATE：满足部分条件的候选，仍需备份/验收；REVIEW：用途或完成状态需人工核对。',
               '候选大小不等于可释放空间，PNG/NPZ 只核对头部和指标，未逐像素比对。',
               '', '## 十二个主实验 final checkpoint', '']
    report += ['- %s `%s/checkpoint_final.pt`' % ('存在' if ok else '缺失/空/外部链接', r) for r, ok in finals.items()]
    report += ['', '## 最大文件', '', '| 文件 | 逻辑大小 | 分类 |', '|---|---:|---|']
    report += ['| `%s` | %s | %s |' % (p.replace('|', '\\|'), human(n), dec) for n, p, dec in sorted(largest, reverse=True)]
    report += ['', '## 下一步', '',
               '1. 将本报告包下载回本地，确定具体保留、备份和清理范围。',
               '2. 按确认清单备份模型/样本/元数据，核对相对路径、文件数、字节数和可读取性。',
               '3. 备份验收后再生成单独的明确路径清理脚本；当前脚本不提供删除选项。',
               '4. 清理后重新运行本脚本，对比清理前后清单与关键依赖，确认没有误删。',
               '', '扫描异常：%d。详细异常、Slurm快照、原RGB来源在 summary.json。' % len(errors),
               '没有读取权重张量、NPZ图像内容或任何密码配置内容；报告包含项目文件名/路径，请只作私人审查。']
    (output / 'REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    archive = output.parent / ('server_storage_audit_' + stamp + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as t:
        for p in sorted(output.iterdir()):
            t.add(p, arcname=output.name+'/'+p.name, recursive=False)
    print('[done] report:', output / 'REPORT.md')
    print('[download] only this report archive:', archive)
    print('[status]', summary['scan_status'], 'errors=', len(errors))
    return summary, archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='Project folder only, not entire server')
    p.add_argument('--top', type=int, default=80)
    args = p.parse_args()
    if not 1 <= args.top <= 1000:
        p.error('--top must be between 1 and 1000')
    audit(args.root, args.top)


if __name__ == '__main__':
    main()
