#!/usr/bin/env python3
"""Verified cleanup of the three author-approved, audit-pinned candidate classes.

No glob deletion, model loading, network access, recursive deletion or training.
Scientific metadata and every non-smoke model are retained. Unknown evidence
fails closed; a missing source checkpoint never licenses sample deletion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

try:
    import project_cleanup_safety as safety
    from project_cleanup_curve_policy import discover_curves
    from project_cleanup_smoke_policy import discover_smoke
except ImportError:
    from scripts import project_cleanup_safety as safety
    from scripts.project_cleanup_curve_policy import discover_curves
    from scripts.project_cleanup_smoke_policy import discover_smoke

POLICY = 'scripts/project_cleanup_candidates_20261102.json'
SERVER_ROOT = '/path/to/mcr2diff_project'
OLD_PLAN_ID = '41e424e7c8a419a3393da9fbec50eb66c50ba3f326431e3df5417b86d6ea52a4'


def old_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def local_path(root, value):
    """Convert the producer's exact project prefix; reject other absolutes."""
    value = str(value)
    prefix = str(root).replace('\\', '/') + '/'
    if value.startswith(prefix):
        value = value[len(prefix):]
    safety.safe(root, value)
    return value


def audit_identity(root, path, before):
    got = safety.identity(safety.safe(root, path))
    # st_dev can legitimately differ across GPFS compute-node mounts. In-job
    # plan/apply comparisons still use strict device identity in the engine.
    for key in ('bytes', 'mtime_ns', 'inode', 'nlink'):
        if got[key] != before[key]:
            raise ValueError('Audited source changed (%s): %s' % (key, path))
    if 'sha256' in before and safety.sha(safety.safe(root, path)) != before['sha256']:
        raise ValueError('Audited metadata content changed: ' + path)


def metadata_set(root, image_leaves):
    """Visit metadata directories, never enumerate known image-only leaves."""
    found, pending = set(), ['results']
    while pending:
        rel = pending.pop()
        directory = safety.safe(root, rel)
        with os.scandir(directory) as entries:
            for entry in entries:
                child = rel + '/' + entry.name
                if entry.is_symlink():
                    raise ValueError('Linked result entry appeared: ' + child)
                if entry.is_dir(follow_symlinks=False):
                    if child not in image_leaves:
                        pending.append(child)
                elif entry.name.lower().endswith('.json'):
                    safety.identity(safety.safe(root, child))
                    found.add(child)
    return found


def retired_pngs(root, policy):
    proof_dir = policy['retirement_dir']
    paths = [proof_dir + '/' + name for name in ('plan.json', 'report.json', 'verification.json')]
    plan, report, verification = [safety.load_json(root, name) for name in paths]
    if (plan.get('plan_id') != OLD_PLAN_ID or report.get('plan_id') != OLD_PLAN_ID
            or verification.get('plan_id') != OLD_PLAN_ID
            or plan['plan_id'] != old_digest({k: v for k, v in plan.items() if k != 'plan_id'})
            or plan.get('root') != str(root)
            or report.get('status') != 'CLEANUP_VERIFIED'
            or verification.get('status') != 'CLEANUP_VERIFIED'
            or verification.get('remaining') != []
            or report.get('deleted_count') != len(plan['candidates'])):
        raise ValueError('Previous verified retirement proof is absent or inconsistent')
    rows = {x['path']: x for x in plan['candidates'] if x['role'] == 'completed_short_eval_samples'}
    if set(rows) != {x['sample'] for x in policy['png_specs']}:
        raise ValueError('Retired sample set differs from the reviewed 77 batches')
    groups, skipped, protected, scopes = [], [], set(paths), set()
    for spec in policy['png_specs']:
        try:
            row = rows[spec['sample']]
            sample = safety.safe(root, row['path'])
            if sample.exists():
                raise ValueError('Previously retired NPZ reappeared; retain this batch')
            if (row['completion'] != spec['completion'] or row['run'] != spec['run']
                    or spec['path'] != row['path'][:-4]):
                raise ValueError('Retirement and PNG directory identity differ')
            for name, before in row['preserved'].items():
                audit_identity(root, name, before)
            done = safety.load_json(root, row['completion'])
            protocol = done.get('protocol', {})
            options = protocol.get('evaluation', protocol)
            if (done.get('signature') != old_digest(protocol)
                    or local_path(root, done['sample_npz']) != row['path']
                    or options.get('samples') != 10000):
                raise ValueError('Signed evaluation no longer matches the reviewed PNG batch')
            folder = safety.safe(root, spec['path'])
            if not folder.is_dir():
                raise ValueError('PNG directory no longer exists')
            group = dict(id='png:' + spec['path'], role='retired_short_eval_png',
                         kind='png_directory', path=spec['path'], count=10000,
                         width=256, height=256, retirement_plan_id=OLD_PLAN_ID,
                         proof=list(sorted(row['preserved'])))
            groups.append(group)
            protected.update(row['preserved'])
            scopes.add('results/' + row['run'])
            before_eval = row['completion'].split('/eval/')[0]
            scopes.add(before_eval)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            skipped.append(dict(path=spec['path'], reason=str(exc)))
    return dict(groups=groups, skipped=skipped, protected_paths=sorted(protected),
                lock_scopes=sorted(scopes))


def referenced_elsewhere(group, edges):
    if group['kind'] == 'png_directory':
        targets = [group['path']]
        owner = group['path'].rsplit('/', 1)[0]
    else:
        targets = group['paths']
        owner = group.get('owner_scope')
        if not owner:
            owner = '/'.join(targets[0].split('/')[:2])
    for edge in edges:
        if any(edge['target'] == t or edge['target'].startswith(t + '/') for t in targets):
            metadata = edge['metadata']
            if metadata.startswith(owner + '/'):
                continue
            # Old evidence packs contain copies of producer metadata, not new
            # training inputs. Preserve these copies and their recorded values.
            if metadata.startswith('results/places365_evidence_pack'):
                continue
            return metadata
    return None


class Policy:
    def __init__(self, policy):
        self.policy = policy

    def __call__(self, root):
        root = safety.project_root(root)
        data = self.policy
        if data.get('schema') != 1:
            raise ValueError('Unknown reviewed-candidate policy')
        if data.get('policy_id') != safety.digest({k: v for k, v in data.items() if k != 'policy_id'}):
            raise ValueError('Reviewed-candidate policy changed')
        # Detect changes/new metadata since the returned audit, rather than
        # treating its old references as an exhaustive live dependency graph.
        expected = data['audit_metadata']
        found = metadata_set(root, set(data['image_only_dirs']))
        if found != set(expected):
            raise ValueError('Result metadata set changed since audit; new=%s missing=%s' %
                             (sorted(found - set(expected))[:5], sorted(set(expected) - found)[:5]))
        for name, before in expected.items():
            audit_identity(root, name, before)
        outputs = [retired_pngs(root, data), discover_smoke(root, data['smoke_specs']),
                   discover_curves(root, data['curve_specs'])]
        groups, skipped, protected, scopes = [], [], set(expected), set()
        for result in outputs:
            skipped.extend(result['skipped'])
            protected.update(result['protected_paths'])
            scopes.update(result['lock_scopes'])
            for group in result['groups']:
                ref = referenced_elsewhere(group, data['references'])
                if ref:
                    skipped.append(dict(path=group['id'], reason='Referenced outside producer scope: ' + ref))
                else:
                    groups.append(group)
        selected = {name for group in groups if group['kind'] == 'exact_files' for name in group['paths']}
        # Every audited non-selected model (including all formal training and
        # matrix states), core samples and required data remains bound.
        for name, before in data['retained_assets'].items():
            if name in selected:
                continue
            audit_identity(root, name, before)
            protected.add(name)
        protected.update(data['critical_paths'])
        return dict(groups=groups, skipped=skipped, protected_paths=sorted(protected),
                    lock_scopes=sorted(scopes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'plan', 'apply', 'verify'))
    parser.add_argument('--root', default=SERVER_ROOT)
    parser.add_argument('--plan')
    parser.add_argument('--confirm')
    args = parser.parse_args()
    root = safety.project_root(args.root)
    if str(root) != SERVER_ROOT:
        raise ValueError('Production CLI is restricted to the reviewed server project root')
    policy = Policy(safety.load_json(root, POLICY))
    if args.action in ('run', 'plan'):
        safety.idle()
        info = safety.create_plan(root, policy)
        args.plan = info['plan']
        _, planned = safety.read_plan(root, args.plan)
        totals = {}
        for group in planned['discovery']['groups']:
            entry = totals.setdefault(group['role'], dict(groups=0, files=0, bytes=0))
            entry['groups'] += 1
            entry['files'] += planned['group_counts'][group['id']]
            entry['bytes'] += planned['group_bytes'][group['id']]
        for role, entry in sorted(totals.items()):
            print('[eligible] %s groups=%d files=%d logical_GiB=%.3f' %
                  (role, entry['groups'], entry['files'], entry['bytes'] / 2**30), flush=True)
        for item in planned['discovery']['skipped']:
            print('[keep/skipped]', item, flush=True)
        if args.action == 'plan':
            safety.archive_report(root, args.plan)
            return 0
    if args.action in ('run', 'apply'):
        report = safety.apply_plan(root, args.plan, policy, args.confirm)
        safety.archive_report(root, args.plan)
        return 0 if report['status'] == 'CLEANUP_VERIFIED' else 1
    if args.action == 'verify':
        if not args.plan:
            parser.error('--plan required')
        report = safety.verify_plan(root, args.plan)
        return 0 if report['status'] == 'CLEANUP_VERIFIED' else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
