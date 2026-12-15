#!/usr/bin/env python3
"""Build the additive, audit-derived cleanup packet, with no payload backups.

Generated policy is private provenance, not a user-editable deletion glob. No
large payload hashes, original data writes, network access or manual SHA files.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

try:
    import project_cleanup_safety as safety
except ImportError:
    from scripts import project_cleanup_safety as safety

ROOT = Path(__file__).resolve().parents[1]
AUDIT = 'results/project_research_storage_audit_20261102T144251_419155Z_30918.tar.gz'
RETIREMENT = 'results/completed_eval_cleanup_report_20261102.tar.gz'
CURVE_EVIDENCE = 'results/places365_evidence_pack_hashall_2026-07-14.tar.gz'
OUT = 'paper-workspace/submission/verified-project-cleanup-upload-2026-11-02.tar.gz'
POLICY_NAME = 'scripts/project_cleanup_candidates_20261102.json'
FILES = (
    'scripts/project_cleanup_safety.py',
    'scripts/project_cleanup_curve_policy.py',
    'scripts/project_cleanup_smoke_policy.py',
    'scripts/cleanup_project_candidates.py',
    'scripts/slurm_cleanup_verified_project_candidates.sh',
    'scripts/README_verified_project_cleanup.md',
    'scripts/build_verified_project_cleanup_upload.py',
    'tests/test_project_cleanup_safety.py',
    'tests/test_project_cleanup_curve_policy.py',
    'tests/test_project_cleanup_smoke_policy.py',
    'tests/test_cleanup_project_candidates.py',
)
CURVE_ROOTS = {'places365_fid_curve_adm', 'places365_fid_curve_mcrr_lam003_adm',
               'places365_fid_curve_budget_mcrr_adm', 'places365_fid_curve_budget_mcrr_smallrho_adm'}


def item_by_tail(archive, tail):
    found = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('/' + tail)]
    if len(found) != 1:
        raise ValueError('Expected exactly one provenance member: ' + tail)
    return found[0]


def normalized(row):
    return dict(bytes=int(row['logical_bytes']), mtime_ns=int(row['mtime_ns']),
                device=int(row['device']), inode=int(row['inode']), nlink=int(row['hardlinks']))


def make_policy():
    with tarfile.open(ROOT / RETIREMENT) as archive:
        member = item_by_tail(archive, 'plan.json')
        old_plan = json.load(archive.extractfile(member))
        old_report = json.load(archive.extractfile(item_by_tail(archive, 'report.json')))
    if old_report['status'] != 'CLEANUP_VERIFIED' or old_report['plan_id'] != old_plan['plan_id']:
        raise ValueError('Use the verified original retirement report')
    retirement_dir = str(PurePosixPath(old_report['journal']).parent).split(old_plan['root'] + '/', 1)[1]
    png_specs = [dict(path=x['path'][:-4], sample=x['path'], completion=x['completion'], run=x['run'])
                 for x in old_plan['candidates'] if x['role'] == 'completed_short_eval_samples']
    metadata, models, curve_files, extra_assets = {}, {}, {}, {}
    parent_images, parent_count = {}, {}
    with tarfile.open(ROOT / AUDIT) as archive:
        summary = json.load(archive.extractfile(item_by_tail(archive, 'summary.json')))
        if summary['scan_status'] != 'COMPLETE_INVENTORY' or summary['scan_error_count']:
            raise ValueError('A complete source inventory is required')
        print('[build] streaming audited inventory', flush=True)
        with gzip.GzipFile(fileobj=archive.extractfile(item_by_tail(archive, 'inventory.csv.gz'))) as raw:
            with io.TextIOWrapper(raw, encoding='utf-8', newline='') as text:
                for row in csv.DictReader(text):
                    if row['kind'] != 'file':
                        raise ValueError('Unexpected linked source entry')
                    path = row['path']
                    p = PurePosixPath(path)
                    identity = normalized(row)
                    if path.startswith('results/'):
                        parent = p.parent.as_posix()
                        parent_images[parent] = parent_images.get(parent, True) and p.suffix.lower() in ('.png', '.jpg', '.jpeg')
                        parent_count[parent] = parent_count.get(parent, 0) + 1
                        if p.suffix.lower() == '.json':
                            metadata[path] = identity
                        if len(p.parts) > 2 and p.parts[1] in CURVE_ROOTS and p.suffix == '.npz':
                            curve_files[path] = identity
                    if p.suffix.lower() in ('.pt', '.pth', '.ckpt', '.safetensors'):
                        models[path] = identity
                    if (path.startswith('results/') and p.suffix == '.npz' and '_50k' in p.name
                            or path in ('data/adm/classify_image_graph_def.pb',
                                'data/adm/places365_val256_adm_reference.npz',
                                'data/cifar10_sra_scratch20k/images.npy',
                                'data/cifar10_sra_scratch20k/labels.npy',
                                'data/cifar10_sra_scratch20k/reference_train_50k.npz',
                                'data/cifar10_sra_scratch20k/DATA.json')):
                        extra_assets[path] = identity
        references = list(csv.DictReader(io.TextIOWrapper(archive.extractfile(item_by_tail(archive, 'references.csv')),
                                                        encoding='utf-8', newline='')))
    if len(png_specs) != 77 or any(parent_count.get(x['path']) != 10000 or not parent_images.get(x['path']) for x in png_specs):
        raise ValueError('Expected all 77 retired, flat 10K PNG batches in the reviewed inventory')
    curve_specs = []
    with tarfile.open(ROOT / CURVE_EVIDENCE) as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith('/point_summary.json') or '/metrics_geometry/' not in member.name:
                continue
            point = json.load(archive.extractfile(member))
            path = point.get('sample_npz', '').removeprefix(old_plan['root'] + '/')
            if path in curve_files:
                curve_specs.append(dict(path=path, point=point, audit_identity=curve_files[path]))
    if len(curve_specs) != 35 or len({x['path'] for x in curve_specs}) != 35:
        raise ValueError('Expected exactly the 35 reviewed curve sample records')
    smoke_specs = []
    def smoke(mode, scope, formal, **more):
        files = {p: b for p, b in models.items() if p.startswith(scope + '/')}
        smoke_specs.append(dict(mode=mode, scope=scope, formal=formal, audit_files=files, **more))
    for arm in ('baseline', 'repa', 'relation'):
        name = arm + '_layer2_seed0'
        smoke('geometry', 'results/places365_geometry_pilot_v2/smoke/' + name,
              'results/places365_geometry_pilot_v2/train/' + name)
    for base, mode, arms in (
            ('places365_anchored_mid50k_v1_2k', 'anchored', ('baseline', 'sra_residual_h2', 'residual_h6')),
            ('places365_fixed50k_teacher_1k_v1', 'fixed', ('baseline', 'raw_h10', 'top64_h10'))):
        for arm in arms:
            smoke(mode, 'results/' + base + '_' + arm + '_smoke/train/full',
                  'results/' + base + '_' + arm + '/train/full',
                  parent='results/' + base + '_smoke', formal_parent='results/' + base)
    for base in ('places365_whiten_full_v1', 'places365_self_residual_teacher_v1'):
        smoke('signed', 'results/' + base + '_smoke/train/full', 'results/' + base + '/train/full')
    for old, formal in (
            ('places365_sitB2_ft_from_disploss_smoke', 'places365_sitB2_ft_from_disploss_10ep_cached_hflip'),
            ('places365_sitB2_ft_mcrr_lam0003_layer2_smoke', 'places365_sitB2_ft_mcrr_lam0003_layer2_10ep_cached_hflip'),
            ('places365_sitB2_ft_disperse_lam025_layer2_smoke', 'places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip')):
        smoke('legacy', 'results/' + old, 'results/' + formal)
    policy = dict(schema=1, source_audit=AUDIT, retirement_plan_id=old_plan['plan_id'],
                  retirement_dir=retirement_dir, png_specs=sorted(png_specs, key=lambda x:x['path']),
                  curve_specs=sorted(curve_specs, key=lambda x:x['path']), smoke_specs=smoke_specs,
                  audit_metadata=metadata, retained_assets=dict(models, **extra_assets),
                  image_only_dirs=sorted(k for k, v in parent_images.items() if v),
                  references=references, critical_paths=sorted(extra_assets),
                  limitations='Not a backup or complete program dependency graph; preserve unsupported candidates')
    policy['policy_id'] = safety.digest(policy)
    print('[build] policy: %d JSON guards, %d model guards, 77 PNG batches, 35 curve points, %d smoke scopes' %
          (len(metadata), len(models), len(smoke_specs)), flush=True)
    return policy


def build():
    contents = {name:(ROOT / name).read_bytes() for name in FILES}
    contents[POLICY_NAME] = (json.dumps(make_policy(), sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    for name, raw in contents.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name:
            raise ValueError('Unsafe package member')
        if name.endswith('.py'):
            compile(raw, name, 'exec')
        if name.endswith('.sh') and (b'\r' in raw or b'local -n' in raw or not raw.startswith(b'#!/bin/bash\n')):
            raise ValueError('Portable LF Bash required')
    out = ROOT / OUT
    temporary = out.with_suffix('.tmp')
    with tarfile.open(temporary, 'w:gz') as archive:
        for name, raw in contents.items():
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(raw), 0o644
            archive.addfile(entry, io.BytesIO(raw))
    with tarfile.open(temporary) as archive:
        if archive.getnames() != list(contents) or any(archive.extractfile(n).read() != b for n,b in contents.items()):
            raise ValueError('Built package differs from its explicit inputs')
    temporary.replace(out)
    print(out, '\n%d bytes; %d additive members; no manual checksum needed' % (out.stat().st_size, len(contents)))
    return out


if __name__ == '__main__':
    build()
