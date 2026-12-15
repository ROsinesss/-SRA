"""Read-only, exact-allowlist eligibility policy for historical smoke weights.

This module never deletes files, imports torch, or hashes large model payloads.
It binds signed producer metadata and preserved formal runs before offering
audited smoke weights to the separate streaming cleanup engine.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

try:
    import project_cleanup_safety as safety
except ImportError:  # Package import from unittest/project root.
    from scripts import project_cleanup_safety as safety


HEX = re.compile(r'[0-9a-f]{64}')
WEIGHTS = {'latest.pt', 'checkpoint_final.pt', 'teacher_final.pt',
           'projector_final.pt', 'fork.pt'}
LEGACY = {
    'places365_sitB2_ft_from_disploss_smoke':
        ('places365_sitB2_ft_from_disploss_10ep_cached_hflip', 'baseline', None),
    'places365_sitB2_ft_mcrr_lam0003_layer2_smoke':
        ('places365_sitB2_ft_mcrr_lam0003_layer2_10ep_cached_hflip', 'mcrr', .003),
    'places365_sitB2_ft_disperse_lam025_layer2_smoke':
        ('places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip', 'disperse', .25),
}
SIGNED = {
    'places365_self_dynamics_v2_residual_h6_smoke',
    'places365_self_dynamics_v2_residual_h8_smoke',
    'places365_self_dynamics_v2_sra_h2_smoke',
    'places365_self_residual_h6_cap_v1_smoke',
    'places365_self_residual_v1_smoke',
    'places365_sra_pilot_v1_smoke',
    'places365_whiten_full_v1_smoke',
    'places365_self_residual_teacher_v1_smoke',
}


def signature(value):
    # Match geometry_pilot.signature exactly, NOT the engine's compact digest.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(root, relative, protected):
    value = safety.load_json(root, relative, limit=64 * 1024**2)
    protected.add(relative)
    return value


def _ordinary(root, relative, protected=None):
    safety.identity(safety.safe(root, relative))
    if protected is not None:
        protected.add(relative)


def _signed(root, relative, protected):
    value = _read(root, relative, protected)
    cfg = value.get('protocol')
    _require(isinstance(cfg, dict) and value.get('signature') == signature(cfg),
             'Producer protocol signature invalid: ' + relative)
    return value['signature'], cfg


def _path_reference(root, value):
    """Only recognize project-local producer path fields, not arbitrary strings."""
    if not isinstance(value, str):
        return None
    base = Path(root).as_posix().rstrip('/') + '/'
    text = value.replace('\\', '/')
    if text.startswith(base):
        text = text[len(base):]
    if not text.startswith(('results/', 'pretrained/', 'data/')):
        return None
    safety.safe(root, text)
    return text


def _declared_sources(root, cfg, protected):
    for key in ('source', 'teacher', 'init', 'init_ckpt'):
        value = _path_reference(root, cfg.get(key))
        if value:
            _ordinary(root, value, protected)


def _train(root, scope, protected, steps=None):
    sig, cfg = _signed(root, scope + '/metadata.json', protected)
    done = _read(root, scope + '/TRAIN_DONE.json', protected)
    files = done.get('files')
    _require(done.get('signature') == sig and isinstance(files, dict),
             'Training completion is not bound to metadata')
    _require(HEX.fullmatch(str(files.get('checkpoint_final.pt', ''))) is not None,
             'Training final checkpoint receipt absent')
    _require(files.get('metadata.json') == safety.sha(safety.safe(root, scope + '/metadata.json')),
             'Training metadata digest differs from receipt')
    if steps is not None:
        _require(cfg.get('steps') == steps, 'Training step budget differs')
    _ordinary(root, scope + '/checkpoint_final.pt')
    return sig, cfg, files


def _audited(root, relative, pins):
    _require(isinstance(pins, dict) and relative in pins,
             'Target is not present in the reviewed inventory: ' + relative)
    pin = pins[relative]
    _require(isinstance(pin, dict), 'Malformed audit identity')
    got = safety.identity(safety.safe(root, relative), target=True)
    for key, alternative in (('bytes', 'logical_bytes'), ('mtime_ns', 'mtime_ns'),
                             ('inode', 'inode'), ('nlink', 'hardlinks')):
        expected = pin.get(key, pin.get(alternative))
        _require(expected is not None and int(expected) == got[key],
                 'Audited smoke file changed (%s): %s' % (key, relative))
    _require(pin.get('kind', 'file') == 'file', 'Audit target was not a regular file')
    return relative


def _receipt_targets(root, scope, files, pins):
    paths = []
    for relative in sorted(pins):
        if not relative.startswith(scope + '/'):
            raise ValueError('Audit file outside exact smoke scope')
        name = relative[len(scope) + 1:]
        # Small matrices and statistics are purposefully not disposable here.
        if name not in WEIGHTS:
            continue
        _require(HEX.fullmatch(str(files.get(name, ''))) is not None,
                 'Audited smoke weight absent from producer receipt: ' + name)
        paths.append(_audited(root, relative, pins))
    _require(paths, 'No audited disposable smoke weights remain')
    _require(scope + '/checkpoint_final.pt' in paths,
             'Final smoke checkpoint is not in the reviewed target set')
    return paths


def _known(spec):
    """Specs are data, not permission to broaden the cleanup allowlist."""
    scope, formal, mode = spec.get('scope'), spec.get('formal'), spec.get('mode')
    _require(isinstance(scope, str) and isinstance(formal, str), 'Missing exact smoke/formal scope')
    if mode == 'geometry':
        base = 'results/places365_geometry_pilot_v2/'
        arms = {name + '_layer2_seed0' for name in ('baseline', 'repa', 'relation')}
        _require(scope.startswith(base + 'smoke/') and scope[len(base + 'smoke/'):] in arms
                 and formal == base + 'train/' + scope.rsplit('/', 1)[1],
                 'Unsupported geometry smoke scope')
        return None, None
    if mode in ('anchored', 'fixed'):
        base = ('places365_anchored_mid50k_v1_2k' if mode == 'anchored'
                else 'places365_fixed50k_teacher_1k_v1')
        arms = ('baseline', 'sra_residual_h2', 'residual_h6') if mode == 'anchored' else (
            'baseline', 'raw_h10', 'top64_h10')
        expected = {'results/' + base + '_' + arm + '_smoke/train/full':
                    'results/' + base + '_' + arm + '/train/full' for arm in arms}
        _require(expected.get(scope) == formal, 'Unsupported shared smoke branch')
        parent, formal_parent = 'results/' + base + '_smoke', 'results/' + base
        _require(spec.get('parent', parent) == parent
                 and spec.get('formal_parent', formal_parent) == formal_parent,
                 'Unexpected shared smoke parent')
        return parent, formal_parent
    if mode == 'signed':
        name = scope.split('/')[1] if len(scope.split('/')) >= 2 else ''
        _require(name in SIGNED and scope == 'results/' + name + '/train/full'
                 and formal == 'results/' + name[:-6] + '/train/full',
                 'Unsupported signed smoke workflow')
        return 'results/' + name, 'results/' + name[:-6]
    if mode == 'legacy':
        name = scope.removeprefix('results/')
        _require(name in LEGACY and scope == 'results/' + name
                 and formal == 'results/' + LEGACY[name][0],
                 'Unsupported legacy smoke; unique ImageNet smoke is retained')
        return None, None
    raise ValueError('Unsupported smoke verification mode')


def _formal_receipt(root, scope, protected, steps):
    sig, cfg, files = _train(root, scope, protected, steps)
    for name in files:
        if name in WEIGHTS or name == 'statistics_final.pt':
            relative = scope + '/' + name
            _ordinary(root, relative, protected)
    return sig, cfg


def _shared(root, spec, parent, formal_parent, protected):
    psig, pcfg = _signed(root, parent + '/PROTOCOL.json', protected)
    fsig, fcfg = _signed(root, formal_parent + '/PROTOCOL.json', protected)
    formal_steps = 2000 if spec['mode'] == 'anchored' else 1000
    _require(pcfg.get('smoke') is True and pcfg.get('steps') == 4
             and fcfg.get('smoke') is False and fcfg.get('steps') == formal_steps,
             'Shared workflow is not the known smoke/formal budget')
    _require(pcfg.get('workflow') == formal_parent.split('/')[-1]
             and fcfg.get('workflow') == pcfg['workflow'], 'Shared workflow identity differs')
    for key in ('source', 'source_sha256', 'teacher', 'teacher_sha256', 'init', 'init_sha256',
                'lr', 'seed', 'teacher_layer', 'student_layer'):
        if key in pcfg or key in fcfg:
            _require(pcfg.get(key) == fcfg.get(key), 'Shared smoke/formal setting differs: ' + key)
    scope, formal = spec['scope'], spec['formal']
    branch = scope.split('/')[1][len(formal_parent.split('/')[-1]) + 1:-6]
    for run, shared_sig in ((scope.rsplit('/train/', 1)[0], psig),
                            (formal.rsplit('/train/', 1)[0], fsig)):
        _, branch_cfg = _signed(root, run + '/PROTOCOL.json', protected)
        _require(branch_cfg == {'shared': shared_sig, 'arm': branch},
                 'Branch not bound to the declared shared workflow')
    _, cfg, files = _train(root, scope, protected, 4)
    _, formal_cfg = _formal_receipt(root, formal, protected, formal_steps)
    _require(cfg.get('workflow') == psig and formal_cfg.get('workflow') == fsig
             and cfg.get('condition') == branch and formal_cfg.get('condition') == branch,
             'Training condition/workflow differs')
    last = _read(root, scope + '/log_0004.json', protected)
    _require(last.get('step') == 4, 'Smoke did not reach its declared final update')
    _declared_sources(root, pcfg, protected)
    _declared_sources(root, fcfg, protected)
    return _receipt_targets(root, scope, files, spec['audit_files'])


def _signed_workflow(root, spec, parent, formal_parent, protected):
    psig, pcfg = _signed(root, parent + '/PROTOCOL.json', protected)
    fsig, fcfg = _signed(root, formal_parent + '/PROTOCOL.json', protected)
    count = pcfg.get('steps')
    _require(pcfg.get('smoke') is True and type(count) is int and 1 <= count <= 10
             and fcfg.get('smoke') is False and fcfg.get('steps') == 1000,
             'Not a completed short smoke workflow')
    for key in ('workflow', 'lr', 'seed', 'layer', 'student_layer', 'teacher_layer', 'coefficient'):
        _require(pcfg.get(key) == fcfg.get(key), 'Smoke/formal setting differs: ' + key)
    _, cfg, files = _train(root, spec['scope'], protected, count)
    _, formal_cfg = _formal_receipt(root, spec['formal'], protected, 1000)
    _require(cfg.get('workflow') == psig and formal_cfg.get('workflow') == fsig,
             'Training not bound to its smoke/formal workflow')
    final_log = _read(root, spec['scope'] + '/log_%04d.json' % count, protected)
    _require(final_log.get('step') == count, 'Smoke final training record absent')
    _declared_sources(root, fcfg, protected)
    return _receipt_targets(root, spec['scope'], files, spec['audit_files'])


def _geometry(root, spec, protected):
    scope, formal = spec['scope'], spec['formal']
    s = _read(root, scope + '/run_metadata.json', protected)
    f = _read(root, formal + '/run_metadata.json', protected)
    cfg, full = s.get('configuration'), f.get('configuration')
    _require(isinstance(cfg, dict) and isinstance(full, dict)
             and s.get('config_signature') == signature(cfg)
             and f.get('config_signature') == signature(full), 'Geometry config signature invalid')
    method = scope.rsplit('/', 1)[1].split('_layer', 1)[0]
    _require(cfg.get('max_steps') == 2 and full.get('max_steps') == 1000
             and cfg.get('grad_accum_steps') == 1 and cfg.get('ckpt_every') == 1
             and cfg.get('method') == method and cfg.get('layer') == 2 and cfg.get('seed') == 0,
             'Geometry smoke configuration differs')
    except_keys = {'max_steps', 'grad_accum_steps', 'ckpt_every', 'log_every'}
    _require({k: v for k, v in cfg.items() if k not in except_keys}
             == {k: v for k, v in full.items() if k not in except_keys},
             'Geometry formal run differs beyond smoke budget')
    final = formal + '/checkpoint_final.pt'
    _ordinary(root, final, protected)
    # Formal evaluation gives an independently recorded final checkpoint digest.
    done_path = 'results/places365_geometry_pilot_v2/eval/' + scope.rsplit('/', 1)[1] + '/DONE.json'
    done = _read(root, done_path, protected)
    contract = done.get('protocol')
    _require(isinstance(contract, dict) and done.get('signature') == signature(contract)
             and contract.get('train_signature') == f['config_signature']
             and HEX.fullmatch(str(contract.get('checkpoint_sha256', ''))) is not None,
             'Formal geometry evaluation not bound to final training')
    metric = _path_reference(root, done.get('metrics'))
    _require(metric is not None and metric.startswith(done_path.rsplit('/', 1)[0] + '/'),
             'Geometry metrics outside completed evaluation')
    measured = _read(root, metric, protected)
    _require(contract.get('samples') == 10000 and measured.get('num_samples') == 10000
             and all(type(measured.get(k)) in (int, float) and math.isfinite(measured[k])
                     for k in ('fid', 'sfid', 'inception_score')),
             'Formal geometry evaluation metrics incomplete')
    _require(done.get('metrics_sha256') == safety.sha(safety.safe(root, metric)),
             'Geometry retained metric changed')
    # A bounded log is enough for this two-update disposable smoke, not tensor proof.
    log = scope + '/train.jsonl'
    path = safety.safe(root, log)
    _require(safety.identity(path)['bytes'] <= 1024**2, 'Geometry smoke log unexpectedly large')
    with path.open('rb') as stream:
        raw = stream.read(1024**2 + 1)
    _require(len(raw) <= 1024**2, 'Geometry smoke log grew beyond bounded read')
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    _require(rows and rows[-1].get('step') == 2, 'Geometry smoke incomplete')
    protected.add(log)
    _declared_sources(root, cfg, protected)
    expected = {scope + '/checkpoint_final.pt', scope + '/checkpoints/0000001.pt'}
    pins = spec['audit_files']
    _require(set(pins) == expected, 'Geometry smoke target set differs from reviewed pair')
    return [_audited(root, name, pins) for name in sorted(expected)]


def _legacy(root, spec, protected):
    scope, formal = spec['scope'], spec['formal']
    name = scope.split('/')[1]
    _, loss, coefficient = LEGACY[name]
    s = _read(root, scope + '/run_metadata.json', protected)
    f = _read(root, formal + '/run_metadata.json', protected)
    a, b = s.get('args'), f.get('args')
    _require(isinstance(a, dict) and isinstance(b, dict), 'Legacy training arguments absent')
    _require(a.get('max_steps') == 2000 and b.get('max_steps') == 70440
             and not a.get('resume') and not b.get('resume'), 'Legacy smoke/formal budget or resume differs')
    _require(_path_reference(root, a.get('out_dir')) == scope
             and _path_reference(root, b.get('out_dir')) == formal,
             'Legacy output path differs')
    _require(a.get('model_name') == 'SiT-B/2' and a.get('num_classes') == 365
             and a.get('lr') == 2e-5 and a.get('loss_type', 'baseline') == loss,
             'Legacy smoke is not the allowed recipe')
    if coefficient is not None:
        _require(a.get('reg_lambda') == coefficient and a.get('feature_layer') == 2,
                 'Legacy regularizer strength/layer differs')
    changes = {'out_dir', 'max_steps', 'log_every', 'ckpt_every'}
    _require({k: v for k, v in a.items() if k not in changes}
             == {k: v for k, v in b.items() if k not in changes},
             'Legacy formal configuration differs beyond budget/output')
    for key in ('latent_shape', 'label_shape', 'cache_metadata', 'model_name', 'model_depth'):
        _require(key in s and s.get(key) == f.get(key), 'Legacy retained data/model differs: ' + key)
    _ordinary(root, formal + '/checkpoint_final.pt', protected)
    _ordinary(root, formal + '/checkpoints/0050000.pt', protected)
    _declared_sources(root, a, protected)
    expected = {scope + '/checkpoint_final.pt', scope + '/checkpoints/0001000.pt',
                scope + '/checkpoints/0002000.pt'}
    _require(set(spec['audit_files']) == expected, 'Legacy smoke target set differs')
    return [_audited(root, value, spec['audit_files']) for value in sorted(expected)]


def discover_smoke(root, specs):
    """Return eligible exact groups, skipped reasons, and protected evidence.

    Old audit pins bind sizes/mtime/inode/link counts but ignore the device ID,
    which can differ across cluster mount instances. Live engine identities
    remain strict between plan and apply. This is metadata verification, not
    a fresh tensor-content or bitwise-duplicate claim.
    """
    root = Path(root)
    result = dict(groups=[], skipped=[], protected_paths=[], lock_scopes=[])
    seen = set()
    for spec in specs:
        scope = spec.get('scope', '<missing>') if isinstance(spec, dict) else '<invalid>'
        protected = set()
        try:
            _require(isinstance(spec, dict), 'Malformed smoke specification')
            _require(scope not in seen, 'Duplicate smoke specification')
            seen.add(scope)
            parent, formal_parent = _known(spec)
            safety.safe(root, scope)
            safety.safe(root, spec['formal'])
            mode = spec['mode']
            if mode in ('anchored', 'fixed'):
                paths = _shared(root, spec, parent, formal_parent, protected)
            elif mode == 'signed':
                paths = _signed_workflow(root, spec, parent, formal_parent, protected)
            elif mode == 'geometry':
                paths = _geometry(root, spec, protected)
            else:
                paths = _legacy(root, spec, protected)
            _require(not set(paths) & protected, 'Smoke target is also protected source/evidence')
            result['groups'].append(dict(id='smoke:' + scope, role='proven_smoke_weights',
                                         kind='exact_files', paths=paths, owner_scope=scope))
            result['protected_paths'].extend(sorted(protected))
            result['lock_scopes'].extend([scope, '/'.join(PurePosixPath(scope).parts[:2])])
            if parent:
                result['lock_scopes'].append(parent)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result['skipped'].append(dict(scope=scope, reason=str(exc)))
    result['protected_paths'] = sorted(set(result['protected_paths']))
    result['lock_scopes'] = sorted(set(result['lock_scopes']))
    return result
