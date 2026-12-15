#!/usr/bin/env python3
"""Fail-closed eligibility checks for the 35 audited legacy 10K curve samples.

This module only discovers candidates; it never deletes files. Old metric
receipts are cross-checked rather than upgraded or silently rewritten. Source
checkpoints, metadata and all samples whose original sources are missing stay.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import zipfile

try:
    from project_cleanup_safety import safe, identity, load_json, digest
except ModuleNotFoundError:
    from scripts.project_cleanup_safety import safe, identity, load_json, digest


SERVER_ROOT = '/path/to/mcr2diff_project'
METADATA_LIMIT = 8 * 1024**2
CONFIG = 'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml'
REFERENCE = 'data/adm/places365_val256_adm_reference.npz'
INCEPTION = 'data/adm/classify_image_graph_def.pb'
METHOD_RUNS = {
    'baseline': 'places365_sitB2_ft_from_disploss_10ep_cached_hflip',
    'disperse': 'places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip',
    'mcrr': 'places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip',
    'mcrr_lam003': 'places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip',
    'mcrr_budget_rho005': 'places365_sitB2_ft_mcrr_budget_rho005_lmax003_layer2_10k_cached_hflip',
    'mcrr_budget_rho010': 'places365_sitB2_ft_mcrr_budget_rho010_lmax003_layer2_10k_cached_hflip',
    'mcrr_budget_rho025': 'places365_sitB2_ft_mcrr_budget_rho025_lmax003_layer2_10k_cached_hflip',
}
ROOT_METHODS = {
    'places365_fid_curve_adm': {'baseline', 'disperse', 'mcrr'},
    'places365_fid_curve_mcrr_lam003_adm': {'mcrr_lam003'},
    'places365_fid_curve_budget_mcrr_smallrho_adm': {'mcrr_budget_rho005', 'mcrr_budget_rho010'},
    'places365_fid_curve_budget_mcrr_adm': {'mcrr_budget_rho025'},
}
POINT_PATH_FIELDS = {'ckpt', 'sample_npz', 'metric_json'}


def relative(root, value):
    """Accept only this project's exact absolute prefix or canonical relatives."""
    if not isinstance(value, str):
        raise ValueError('Expected project-local path string')
    for prefix in (Path(root).as_posix().rstrip('/'), SERVER_ROOT):
        if value.startswith(prefix + '/'):
            value = value[len(prefix) + 1:]
            break
    return safe(root, value).relative_to(root).as_posix()


def _retained(root, value, protected):
    value = relative(root, value)
    path = safe(root, value)
    info = identity(path)
    if info['bytes'] <= 0:
        raise ValueError('Retained source/evidence is empty: ' + value)
    protected.add(value)
    return path


def _read(root, value, protected):
    path = _retained(root, value, protected)
    return load_json(root, path.relative_to(root).as_posix(), limit=METADATA_LIMIT)


def _bounded_text(root, value, protected):
    path = _retained(root, value, protected)
    before = identity(path)
    with path.open('rb') as stream:
        raw = stream.read(METADATA_LIMIT + 1)
    if len(raw) > METADATA_LIMIT or identity(path) != before:
        raise ValueError('Metadata is oversized or changed during read: ' + value)
    return raw.decode('utf-8')


def _normalized_point(root, value):
    if not isinstance(value, dict):
        raise ValueError('Curve point must be an object')
    value = dict(value)
    for key in POINT_PATH_FIELDS:
        value[key] = relative(root, value.get(key))
    return value


def npz_shape(path):
    """Read only ZIP directory plus bounded NPY header, never image payloads."""
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ['arr_0.npy']:
            raise ValueError('Curve sample is not a single generated-image array')
        member = archive.getinfo('arr_0.npy')
        if member.flag_bits & 1:
            raise ValueError('Encrypted generated sample refused')
        with archive.open(member) as stream:
            if stream.read(6) != b'\x93NUMPY':
                raise ValueError('Invalid generated-array magic')
            version = tuple(stream.read(2))
            if version == (1, 0):
                raw = stream.read(2)
                length = struct.unpack('<H', raw)[0]
                overhead = 10
            elif version in ((2, 0), (3, 0)):
                raw = stream.read(4)
                length = struct.unpack('<I', raw)[0]
                overhead = 12
            else:
                raise ValueError('Unsupported generated-array header')
            if not 1 <= length <= 4096:
                raise ValueError('Unexpected generated-array header length')
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError('Truncated generated-array header')
            header = ast.literal_eval(raw.decode('latin1'))
        if not isinstance(header, dict):
            raise ValueError('Invalid generated-array header object')
        shape = header.get('shape')
        if (header.get('descr') not in ('|u1', '<u1', '>u1')
                or header.get('fortran_order') is not False
                or not isinstance(shape, tuple) or len(shape) != 4
                or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in shape)):
            raise ValueError('Generated sample must be uint8 NHWC')
        if member.file_size != overhead + length + math.prod(shape):
            raise ValueError('Generated-array declared length differs from shape')
        return shape


def _finite(value, positive=False):
    return (not isinstance(value, bool) and isinstance(value, (float, int))
            and math.isfinite(value) and (value > 0 if positive else value >= 0))


def _point_location(root, sample):
    # results / one exact curve root / known method / step_XXXXXXX / exact tag
    path = PurePosixPath(sample)
    if len(path.parts) != 5 or path.parts[0] != 'results':
        raise ValueError('Outside the exact legacy curve layout')
    _, run, method, step_name, name = path.parts
    if run not in ROOT_METHODS or method not in ROOT_METHODS[run]:
        raise ValueError('Curve root/method is not approved')
    match = re.fullmatch(r'step_(\d{7})', step_name)
    if not match:
        raise ValueError('Invalid curve step directory')
    step = int(match.group(1))
    if method.startswith('mcrr_budget_'):
        permitted = {10000}
    else:
        permitted = {10000, 20000, 30000, 40000, 50000, 60000, 70000, 70440}
    if step not in permitted:
        raise ValueError('Curve step is outside the audited protocol')
    tag = f'places365_fidcurve_{method}_step{step:07d}_cfg15_10k'
    if name != 'samples_' + tag + '.npz':
        raise ValueError('Generated curve sample tag differs')
    source = ('results/' + METHOD_RUNS[method] + '/' +
              ('checkpoint_final.pt' if step == 70440 else f'checkpoints/{step:07d}.pt'))
    return dict(run=run, method=method, step=step, final=step == 70440,
                tag=tag, source=source, point_dir=path.parent.as_posix(),
                curve_root='results/' + run)


def _verify_one(root, spec, protected):
    if not isinstance(spec, dict):
        raise ValueError('Invalid audited curve specification')
    sample = relative(root, spec.get('path'))
    location = _point_location(root, sample)
    path = safe(root, sample)
    before = identity(path, target=True)
    wanted = spec.get('audit_identity')
    if not isinstance(wanted, dict):
        raise ValueError('Missing audited curve file identity')
    for key in ('bytes', 'mtime_ns', 'inode', 'nlink'):
        if (isinstance(wanted.get(key), bool) or not isinstance(wanted.get(key), int)
                or wanted[key] != before[key]):
            raise ValueError('Audited sample identity changed: ' + key)
    where = location['point_dir']
    point_path = where + '/point_summary.json'
    point = _read(root, point_path, protected)
    normalized = _normalized_point(root, point)
    audited = _normalized_point(root, spec.get('point'))
    if normalized != audited:
        raise ValueError('Point summary differs from audited evidence')
    metric_rel = where + '/samples_' + location['tag'] + '.places365_val_adm_metrics.json'
    if (point.get('method') != location['method']
            or type(point.get('step')) is not int or point['step'] != location['step']
            or type(point.get('is_final')) is not bool or point['is_final'] != location['final']
            or type(point.get('num_samples')) is not int or point['num_samples'] != 10000
            or normalized['ckpt'] != location['source']
            or normalized['sample_npz'] != sample
            or normalized['metric_json'] != metric_rel):
        raise ValueError('Point does not match the approved source/step/sample protocol')
    for key in ('fid', 'sfid', 'inception_score'):
        if not _finite(point.get(key), key == 'inception_score'):
            raise ValueError('Invalid point metric: ' + key)

    # Exact original checkpoint required. A similarly named final is NOT a
    # substitute for a missing numbered checkpoint.
    source = _retained(root, location['source'], protected)
    source_info = identity(source)
    for name in ('run_metadata.json', 'metadata.json'):
        parent = PurePosixPath('results') / METHOD_RUNS[location['method']]
        candidate = (parent / name).as_posix()
        if safe(root, candidate).exists():
            _read(root, candidate, protected)

    summary_rel = where + '/summary_' + location['tag'] + '.json'
    summary = _read(root, summary_rel, protected)
    results = _read(root, where + '/results.json', protected)
    if set(results) != {location['tag']} or results[location['tag']] != summary:
        raise ValueError('Sampler result and summary do not bind the same single tag')
    if (summary.get('tag') != location['tag']
            or type(summary.get('num_samples')) is not int or summary['num_samples'] != 10000
            or type(summary.get('step')) is not int or summary['step'] != location['step']
            or summary.get('sampler') != 'heun' or summary.get('num_steps') != 250
            or summary.get('cfg_scale') != 1.5 or summary.get('label_mode') != 'random'
            or relative(root, summary.get('ckpt')) != location['source']
            or relative(root, summary.get('npz')) != sample
            or relative(root, summary.get('summary')) != summary_rel
            or relative(root, summary.get('sample_dir')) != sample[:-4]):
        raise ValueError('Sampler receipt differs from approved source and sample')

    metrics = _read(root, metric_rel, protected)
    if (type(metrics.get('num_samples')) is not int or metrics['num_samples'] != 10000
            or relative(root, metrics.get('sample_npz')) != sample
            or relative(root, metrics.get('ref_npz')) != REFERENCE
            or relative(root, metrics.get('inception_graph')) != INCEPTION):
        raise ValueError('Metric receipt uses a different sample/reference')
    for key in ('fid', 'sfid', 'inception_score'):
        if not _finite(metrics.get(key), key == 'inception_score') or metrics[key] != point[key]:
            raise ValueError('Metric receipt and point summary differ: ' + key)
    for item in (REFERENCE, INCEPTION, CONFIG):
        _retained(root, item, protected)

    table = json.loads(_bounded_text(root, location['curve_root'] + '/fid_curve.json', protected))
    if not isinstance(table, list) or not all(isinstance(row, dict) for row in table):
        raise ValueError('Curve table must be a list of points')
    matches = [row for row in table if row.get('method') == location['method']
               and row.get('step') == location['step']]
    if len(matches) != 1 or _normalized_point(root, matches[0]) != normalized:
        raise ValueError('Curve table is missing, duplicate or inconsistent for this point')
    csv_text = _bounded_text(root, location['curve_root'] + '/fid_curve.csv', protected)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    matches = [row for row in rows if row.get('method') == location['method']
               and row.get('step') == str(location['step'])]
    if len(matches) != 1:
        raise ValueError('Curve CSV is missing or duplicate for this point')
    row = matches[0]
    if (row.get('num_samples') != '10000' or row.get('is_final') != str(location['final'])
            or any(relative(root, row.get(key)) != normalized[key] for key in POINT_PATH_FIELDS)
            or any(float(row.get(key, 'nan')) != point[key] for key in ('fid', 'sfid', 'inception_score'))):
        raise ValueError('Curve CSV differs from this point')

    if npz_shape(path) != (10000, 256, 256, 3):
        raise ValueError('Curve array is not the approved 10K RGB256 output')
    if identity(path, target=True) != before:
        raise ValueError('Curve sample changed during eligibility verification')
    proof = digest(dict(point=point, summary=summary, metrics=metrics,
                        source=source_info, audited_sample=before))
    return (dict(id='curve:' + sample, kind='exact_files', paths=[sample],
                 role='verified_curve_10k_sample', proof_id=proof),
            [location['curve_root'], 'results/' + METHOD_RUNS[location['method']]])


def discover_curves(root, specs):
    """Return eligible exact-file groups and keep all inconclusive points intact."""
    root = Path(root)
    if not isinstance(specs, list):
        raise ValueError('Curve specifications must be a list')
    groups, skipped, protected, scopes, seen = [], [], set(), set(), set()
    for spec in specs:
        name = spec.get('path') if isinstance(spec, dict) else repr(spec)
        if isinstance(name, str) and name in seen:
            raise ValueError('Duplicate audited curve specification: ' + name)
        if isinstance(name, str):
            seen.add(name)
        keep = set()
        try:
            group, locks = _verify_one(root, spec, keep)
        except (OSError, ValueError, KeyError, TypeError, SyntaxError, struct.error, zipfile.BadZipFile) as exc:
            skipped.append(dict(path=name, reason=str(exc)))
            if isinstance(name, str):
                try:
                    path = safe(root, relative(root, name))
                    identity(path)
                    keep.add(path.relative_to(root).as_posix())
                except (OSError, ValueError):
                    pass
        else:
            groups.append(group)
            scopes.update(locks)
        protected.update(keep)
    return dict(groups=sorted(groups, key=lambda value: value['id']), skipped=skipped,
                protected_paths=sorted(protected), lock_scopes=sorted(scopes))
