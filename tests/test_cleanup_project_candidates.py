"""Synthetic policy/retirement tests; never touch user research payloads."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts import cleanup_project_candidates as c
from scripts import project_cleanup_safety as s


class ProjectPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='cleanup_policy_', dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        (self.root / 'results').mkdir()

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def fixture(self):
        run = 'places365_fixture'
        sample = 'results/' + run + '/eval/full/attempt_1/samples_full.npz'
        done_rel = 'results/' + run + '/eval/full/DONE.json'
        source_rel = 'results/' + run + '/train/full/checkpoint_final.pt'
        self.write(source_rel, {'not_a_real_model': True})
        protocol = dict(evaluation=dict(samples=10000))
        self.write(done_rel, dict(protocol=protocol, signature=c.old_digest(protocol),
                                  sample_npz=(self.root / sample).as_posix()))
        preserved = s.binding(self.root, [source_rel, done_rel])
        row = dict(path=sample, role='completed_short_eval_samples', run=run,
                   completion=done_rel, preserved=preserved)
        plan = dict(root=str(self.root), candidates=[row])
        plan['plan_id'] = c.old_digest(plan)
        proof = 'storage_cleanup_reports/old_verified'
        self.write(proof + '/plan.json', plan)
        self.write(proof + '/report.json', dict(status='CLEANUP_VERIFIED', plan_id=plan['plan_id'], deleted_count=1))
        self.write(proof + '/verification.json', dict(status='CLEANUP_VERIFIED', plan_id=plan['plan_id'], remaining=[]))
        (self.root / sample[:-4]).mkdir(parents=True)
        spec = dict(path=sample[:-4], sample=sample, run=run, completion=done_rel)
        return dict(retirement_dir=proof, png_specs=[spec]), plan, source_rel, done_rel

    def test_retired_pngs_bind_original_proof_and_source(self):
        policy, plan, source, done = self.fixture()
        with patch.object(c, 'OLD_PLAN_ID', plan['plan_id']):
            result = c.retired_pngs(self.root, policy)
        self.assertEqual(len(result['groups']), 1)
        self.assertEqual(result['groups'][0]['count'], 10000)
        self.assertIn(source, result['protected_paths'])
        self.assertIn(done, result['protected_paths'])
        self.assertEqual(result['skipped'], [])

    def test_missing_source_retains_batch(self):
        policy, plan, source, _ = self.fixture()
        (self.root / source).unlink()
        with patch.object(c, 'OLD_PLAN_ID', plan['plan_id']):
            result = c.retired_pngs(self.root, policy)
        self.assertEqual(result['groups'], [])
        self.assertEqual(len(result['skipped']), 1)

    def test_reappeared_npz_is_not_treated_as_retired(self):
        policy, plan, _, _ = self.fixture()
        self.write(policy['png_specs'][0]['sample'], {'new': True})
        with patch.object(c, 'OLD_PLAN_ID', plan['plan_id']):
            result = c.retired_pngs(self.root, policy)
        self.assertEqual(result['groups'], [])
        self.assertIn('reappeared', result['skipped'][0]['reason'])

    def test_failed_or_changed_old_proof_refuses(self):
        policy, plan, _, _ = self.fixture()
        report = policy['retirement_dir'] + '/report.json'
        self.write(report, dict(status='FAILED', plan_id=plan['plan_id'], deleted_count=1))
        with patch.object(c, 'OLD_PLAN_ID', plan['plan_id']):
            with self.assertRaises(ValueError):
                c.retired_pngs(self.root, policy)

    def test_cross_node_device_not_stable_but_inode_and_content_are(self):
        p = self.write('results/x/meta.json', {'x': 1})
        before = s.binding(self.root, ['results/x/meta.json'])['results/x/meta.json']
        before['device'] += 1000
        c.audit_identity(self.root, 'results/x/meta.json', before)
        changed = dict(before, inode=before['inode'] + 1)
        with self.assertRaisesRegex(ValueError, 'inode'):
            c.audit_identity(self.root, 'results/x/meta.json', changed)
        self.write('results/x/meta.json', {'x': 2})
        with self.assertRaises(ValueError):
            c.audit_identity(self.root, 'results/x/meta.json', before)

    def test_metadata_enumeration_excludes_known_image_only_leaves(self):
        self.write('results/x/metadata.json', {})
        self.write('results/x/images/hidden.json', {})
        got = c.metadata_set(self.root, {'results/x/images'})
        self.assertEqual(got, {'results/x/metadata.json'})

    def test_new_metadata_refuses_before_discovery(self):
        self.write('results/unexpected/metadata.json', {})
        body = dict(schema=1, audit_metadata={}, image_only_dirs=[])
        body['policy_id'] = s.digest(body)
        with self.assertRaisesRegex(ValueError, 'metadata set changed'):
            c.Policy(body)(self.root)

    def test_bad_policy_digest_refuses(self):
        body = dict(schema=1, policy_id='bad')
        with self.assertRaisesRegex(ValueError, 'policy changed'):
            c.Policy(body)(self.root)

    def test_complete_policy_merges_retirement_with_global_retention(self):
        body, plan, source, done = self.fixture()
        body.update(schema=1, audit_metadata={done: s.identity(self.root / done)},
                    image_only_dirs=[], retained_assets={source: s.identity(self.root / source)},
                    critical_paths=[source], references=[], smoke_specs=[], curve_specs=[])
        body['policy_id'] = s.digest(body)
        empty = dict(groups=[], skipped=[], protected_paths=[], lock_scopes=[])
        with patch.object(c, 'OLD_PLAN_ID', plan['plan_id']), \
                patch.object(c, 'discover_smoke', return_value=empty), \
                patch.object(c, 'discover_curves', return_value=empty):
            found = c.Policy(body)(self.root)
        self.assertEqual(len(found['groups']), 1)
        self.assertIn(source, found['protected_paths'])
        self.assertIn(done, found['protected_paths'])
        self.assertNotIn(body['png_specs'][0]['path'], found['protected_paths'])

    def test_cross_producer_references_prevent_retirement(self):
        group = dict(kind='exact_files', paths=['results/test_smoke/train/full/latest.pt'],
                     owner_scope='results/test_smoke/train/full')
        own = dict(metadata='results/test_smoke/train/full/metadata.json', target=group['paths'][0])
        self.assertIsNone(c.referenced_elsewhere(group, [own]))
        other = dict(metadata='results/formal/train/metadata.json', target=group['paths'][0])
        self.assertEqual(c.referenced_elsewhere(group, [other]), other['metadata'])

    def test_absolute_or_traversal_paths_refused(self):
        for name in ('/tmp/other', '../other', 'results/../../other'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                c.local_path(self.root, name)

    def test_upload_script_does_not_request_gpu_or_activate_conda(self):
        p = Path(__file__).resolve().parents[1] / 'scripts/slurm_cleanup_verified_project_candidates.sh'
        raw = p.read_bytes()
        self.assertNotIn(b'\r', raw)
        self.assertNotIn(b'--gres', raw)
        self.assertNotIn(b'conda activate', raw)
        self.assertIn(b'--confirm CLEAN_VERIFIED_PROJECT_CANDIDATES', raw)

    def test_actual_direct_cli_help_has_no_project_namespace_dependency(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(root / 'scripts/cleanup_project_candidates.py'), '--help'],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('plan', result.stdout)


if __name__ == '__main__':
    unittest.main()
