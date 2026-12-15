"""Temporary-fixture eligibility tests; no real research artifacts are removed."""
import copy
import csv
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import project_cleanup_curve_policy as c


class CurvePolicyTests(unittest.TestCase):
    def setUp(self):
        temporary = Path(__file__).resolve().parents[1] / 'tmp'
        temporary.mkdir(exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(prefix='curve_policy_', dir=temporary)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name).resolve()

    def write(self, rel, value):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        return path

    def read(self, rel):
        return json.loads((self.root / rel).read_text())

    def fixture(self, method='baseline', step=10000):
        run = next(run for run, methods in c.ROOT_METHODS.items() if method in methods)
        tag = f'places365_fidcurve_{method}_step{step:07d}_cfg15_10k'
        where = f'results/{run}/{method}/step_{step:07d}'
        sample = where + '/samples_' + tag + '.npz'
        metric = where + '/samples_' + tag + '.places365_val_adm_metrics.json'
        summary_rel = where + '/summary_' + tag + '.json'
        source = ('results/' + c.METHOD_RUNS[method] + '/' +
                  ('checkpoint_final.pt' if step == 70440 else f'checkpoints/{step:07d}.pt'))
        abs_path = lambda rel: c.SERVER_ROOT + '/' + rel
        point = dict(method=method, display_name='Fixture', step=step, is_final=step == 70440,
                     ckpt=abs_path(source), num_samples=10000, fid=12., sfid=24.,
                     inception_score=13., sample_npz=abs_path(sample), metric_json=abs_path(metric))
        self.write(source, b'preserved-source')
        self.write('results/' + c.METHOD_RUNS[method] + '/run_metadata.json', dict(seed=0))
        for rel in (c.REFERENCE, c.INCEPTION, c.CONFIG):
            self.write(rel, b'preserved-input')
        payload = b'\x93NUMPY\x01\x00'
        header = repr(dict(descr='|u1', fortran_order=False, shape=(1, 2, 2, 3))).encode() + b'\n'
        payload += struct.pack('<H', len(header)) + header + bytes(12)
        path = self.root / sample
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('arr_0.npy', payload)
        self.write(where + '/point_summary.json', point)
        summary = dict(tag=tag, num_samples=10000, step=step, sampler='heun',
                       num_steps=250, cfg_scale=1.5, label_mode='random', ckpt=abs_path(source),
                       npz=abs_path(sample), summary=abs_path(summary_rel), sample_dir=abs_path(sample[:-4]))
        self.write(summary_rel, summary)
        self.write(where + '/results.json', {tag: summary})
        self.write(metric, dict(sample_npz=abs_path(sample), ref_npz=abs_path(c.REFERENCE),
                               inception_graph=abs_path(c.INCEPTION), num_samples=10000,
                               fid=12., sfid=24., inception_score=13.))
        self.write('results/' + run + '/fid_curve.json', [point])
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(point))
        writer.writeheader()
        writer.writerow(point)
        self.write('results/' + run + '/fid_curve.csv', out.getvalue().encode())
        spec = dict(path=sample, point=copy.deepcopy(point), audit_identity=c.identity(path))
        return dict(spec=spec, sample=sample, metric=metric, point=where + '/point_summary.json',
                    summary=summary_rel, results=where + '/results.json', source=source,
                    table='results/' + run + '/fid_curve.json', tag=tag)

    def discover(self, fixture):
        # The fixture's tiny real ZIP exercises metadata gates without writing
        # a 1.96GB payload. The independent header tests below do not mock it.
        with patch.object(c, 'npz_shape', return_value=(10000, 256, 256, 3)):
            return c.discover_curves(self.root, [fixture['spec']])

    def test_valid_fixture_is_read_only_and_protects_sources_and_metadata(self):
        f = self.fixture()
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        result = self.discover(f)
        self.assertEqual(result['skipped'], [])
        self.assertEqual(result['groups'][0]['paths'], [f['sample']])
        self.assertEqual(result['groups'][0]['role'], 'verified_curve_10k_sample')
        self.assertIn(f['source'], result['protected_paths'])
        self.assertIn(f['metric'], result['protected_paths'])
        self.assertNotIn(f['sample'], result['protected_paths'])
        self.assertEqual(len(result['lock_scopes']), 2)
        self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_missing_numbered_source_does_not_fall_back_to_final(self):
        f = self.fixture('mcrr_budget_rho005')
        (self.root / f['source']).unlink()
        self.write('results/' + c.METHOD_RUNS['mcrr_budget_rho005'] + '/checkpoint_final.pt', b'not-proven-identical')
        result = self.discover(f)
        self.assertEqual(result['groups'], [])
        self.assertIn(f['sample'], result['protected_paths'])
        self.assertIn('0010000.pt', result['skipped'][0]['reason'])

    def test_all_four_roots_and_final_source_are_supported(self):
        for method, step in [('baseline', 70440), ('mcrr_lam003', 20000),
                             ('mcrr_budget_rho010', 10000), ('mcrr_budget_rho025', 10000)]:
            with self.subTest(method=method):
                f = self.fixture(method, step)
                self.assertEqual(len(self.discover(f)['groups']), 1)

    def test_root_method_step_tag_and_core50k_are_rejected(self):
        f = self.fixture()
        for old, new in [('places365_fid_curve_adm', 'eval_places365_main_baseline_seed1'),
                         ('/baseline/', '/unknown/'), ('step_0010000', 'step_0005000'),
                         ('cfg15_10k.npz', 'cfg15_50k.npz')]:
            spec = copy.deepcopy(f['spec'])
            spec['path'] = spec['path'].replace(old, new)
            self.assertEqual(c.discover_curves(self.root, [spec])['groups'], [])

    def test_old_point_and_audit_identity_changes_refuse(self):
        f = self.fixture()
        for change in ('bytes', 'mtime_ns', 'inode', 'nlink'):
            spec = copy.deepcopy(f['spec'])
            spec['audit_identity'][change] += 1
            with patch.object(c, 'npz_shape', return_value=(10000, 256, 256, 3)):
                self.assertEqual(c.discover_curves(self.root, [spec])['groups'], [])
        f['spec']['audit_identity']['device'] += 7
        self.assertEqual(len(self.discover(f)['groups']), 1)
        f['spec']['point']['fid'] += .1
        self.assertEqual(self.discover(f)['groups'], [])

    def test_metrics_mismatch_nan_and_foreign_reference_refuse(self):
        f = self.fixture()
        original = self.read(f['metric'])
        for key, value in [('fid', 13.), ('sfid', float('nan')), ('inception_score', 0),
                           ('num_samples', True), ('ref_npz', '/outside/reference.npz')]:
            changed = dict(original)
            changed[key] = value
            self.write(f['metric'], changed)
            self.assertEqual(self.discover(f)['groups'], [])
        self.write(f['metric'], original)

    def test_sampler_wrong_checkpoint_or_extra_result_tag_refuse(self):
        f = self.fixture()
        summary = self.read(f['summary'])
        summary['ckpt'] = c.SERVER_ROOT + '/results/' + c.METHOD_RUNS['baseline'] + '/checkpoint_final.pt'
        self.write(f['summary'], summary)
        self.write(f['results'], {f['tag']: summary})
        self.assertEqual(self.discover(f)['groups'], [])

    def test_duplicate_curve_table_and_spec_refuse(self):
        f = self.fixture()
        point = self.read(f['point'])
        self.write(f['table'], [point, point])
        self.assertEqual(self.discover(f)['groups'], [])
        with self.assertRaises(ValueError):
            c.discover_curves(self.root, [f['spec'], f['spec']])

    def test_missing_reference_or_config_refuses(self):
        f = self.fixture()
        (self.root / c.CONFIG).unlink()
        self.assertEqual(self.discover(f)['groups'], [])

    def test_real_npz_header_and_bad_shape_gate(self):
        f = self.fixture()
        self.assertEqual(c.npz_shape(self.root / f['sample']), (1, 2, 2, 3))
        result = c.discover_curves(self.root, [f['spec']])
        self.assertEqual(result['groups'], [])
        self.assertIn('10K RGB256', result['skipped'][0]['reason'])

    def test_real_invalid_npz_is_skipped_without_writes(self):
        f = self.fixture()
        path = self.write(f['sample'], b'not-a-zip')
        f['spec']['audit_identity'] = c.identity(path)
        self.assertEqual(c.discover_curves(self.root, [f['spec']])['groups'], [])


if __name__ == '__main__':
    unittest.main()
