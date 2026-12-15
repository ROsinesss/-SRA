"""Full-768 receipt gate tests using returned evidence, never executing it."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import unittest
from unittest import mock

from experiments.sra_residual_target import core as full
from experiments.sra_residual_ablation.reference import verify_full_reference

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'results/places365_sra_residual_target_evidence_20261021_060756_220222.tar.gz'
SERVER = '/path/to/mcr2diff_project'
REFERENCE = 'results/places365_sra_residual_target_1k_v1'
encode = lambda value: (json.dumps(value, indent=2)+'\n').encode()
digest = lambda value: hashlib.sha256(value).hexdigest()
signature = lambda value: digest(json.dumps(value, sort_keys=True).encode())


class FullResidualReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARCHIVE.is_file():
            raise unittest.SkipTest('Actual returned full-residual evidence fixture is unavailable')
        cls.snapshot = {}
        with tarfile.open(ARCHIVE) as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if (not member.isfile() or name.is_absolute() or '..' in name.parts
                        or member.name in cls.snapshot or member.size > 32*1024*1024):
                    raise ValueError('Unsafe evidence fixture member')
                cls.snapshot[member.name] = archive.extractfile(member).read()
        cls.raw_metrics = json.loads(cls.snapshot['run/SUMMARY.json'])['metrics']
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sra_ablation_reference_', dir=ROOT/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.run = self.root/REFERENCE
        self.run.mkdir(parents=True)
        def remap(value):
            if isinstance(value, str) and (value == SERVER or value.startswith(SERVER+'/')):
                return str(self.root/Path(value[len(SERVER):].lstrip('/')))
            if isinstance(value, list):
                return [remap(v) for v in value]
            if isinstance(value, dict):
                return {k:remap(v) for k,v in value.items()}
            return value
        self.jsons = {n[4:]:remap(json.loads(v)) for n,v in self.snapshot.items()
                      if n.startswith('run/') and n.endswith('.json')}
        for name, payload in self.snapshot.items():
            if name.startswith('source/'):
                dest = self.root/name[7:]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
        self.cfg = self.jsons['PROTOCOL.json']
        workflow = signature(self.cfg)
        self.jsons['SUMMARY.json']['workflow_signature'] = workflow
        self.jsons['GPU_SMOKE.json']['signature'] = workflow
        meta = self.jsons['train/sra/metadata.json']
        meta['protocol'] = full.training_protocol(self.cfg)
        meta['signature'] = signature(meta['protocol'])
        done = self.jsons['train/sra/TRAIN_DONE.json']
        done['signature'] = meta['signature']
        for name, row in self.jsons.items():
            if name.startswith('train/sra/records/'):
                row['signature'] = meta['signature']
        for name in done['files']:
            if name.endswith('.json'):
                done['files'][name] = digest(encode(self.jsons['train/sra/'+name]))
        # Relocate absolute receipts and re-sign the affected protocol chain.
        # The statistics bytes remain original; this gate only hashes them.
        for weights in ('model', 'ema'):
            receipt = self.jsons[f'eval/sra/{weights}/DONE.json']
            p = receipt['protocol']
            p['workflow_signature'] = workflow
            p['train_signature'] = meta['signature']
            receipt['signature'] = signature(p)
            metric_name = Path(receipt['metrics']).relative_to(self.run).as_posix()
            receipt['metrics_sha256'] = digest(encode(self.jsons[metric_name]))
            self.jsons[str(PurePosixPath(metric_name).parent/'evaluation_protocol.json')] = copy.deepcopy(p)
        for name, value in self.jsons.items():
            path = self.run/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(encode(value))
        (self.run/'train/sra/statistics.pt').write_bytes(self.snapshot['run/train/sra/statistics.pt'])

    def write(self, name, value):
        (self.run/name).write_bytes(encode(value))

    def verify(self):
        return verify_full_reference(self.root, REFERENCE, self.cfg)

    def refresh_log_receipt(self, name, value):
        self.write(name, value)
        done = copy.deepcopy(self.jsons['train/sra/TRAIN_DONE.json'])
        done['files'][name.removeprefix('train/sra/')] = digest(encode(value))
        self.write('train/sra/TRAIN_DONE.json', done)

    def test_actual_receipts_reuse_without_model_or_image_payloads(self):
        original_open = Path.open
        opened = []
        def guarded(path, *args, **kwargs):
            self.assertNotIn(path.suffix, ('.npy', '.npz'))
            if path.suffix == '.pt':
                self.assertEqual(path.name, 'statistics.pt')
            opened.append(path)
            return original_open(path, *args, **kwargs)
        with mock.patch.object(Path, 'open', guarded):
            result = self.verify()
        self.assertEqual(result['verified_training_logs'], 104)
        self.assertEqual(result['workflow_signature'], signature(self.cfg))
        self.assertTrue(any(p.name == 'statistics.pt' for p in opened))
        self.assertFalse(list(self.root.rglob('checkpoint_final.pt')))
        self.assertFalse(list(self.root.rglob('latest.pt')))
        self.assertTrue(all(n.endswith('.json') or n.endswith('/statistics.pt') for n in result['files']))
        for key, value in result['metrics'].items():
            for name in ('fid', 'sfid', 'inception_score', 'num_samples'):
                self.assertEqual(value[name], self.raw_metrics[key][name])
        for name, expected in result['files'].items():
            self.assertEqual(digest((self.root/name).read_bytes()), expected)

    def test_changed_expected_configuration_is_rejected(self):
        changed = copy.deepcopy(self.cfg)
        changed['optimizer']['lr'] *= 2
        with self.assertRaisesRegex(ValueError, 'full PROTOCOL differs'):
            verify_full_reference(self.root, REFERENCE, changed)

    def test_current_full_source_change_is_rejected(self):
        name = next(iter(self.cfg['sources']))
        path = self.root/name
        path.write_bytes(path.read_bytes()+b'\n# fixture change\n')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            self.verify()

    def test_changed_metric_without_receipt_refresh_is_rejected(self):
        receipt = self.jsons['eval/sra/model/DONE.json']
        name = Path(receipt['metrics']).relative_to(self.run).as_posix()
        value = copy.deepcopy(self.jsons[name])
        value['fid'] -= .5
        self.write(name, value)
        with self.assertRaisesRegex(ValueError, 'metric hash differs'):
            self.verify()

    def test_refreshed_metric_hash_still_requires_summary_agreement(self):
        receipt = copy.deepcopy(self.jsons['eval/sra/ema/DONE.json'])
        name = Path(receipt['metrics']).relative_to(self.run).as_posix()
        value = copy.deepcopy(self.jsons[name])
        value['fid'] -= .5
        self.write(name, value)
        receipt['metrics_sha256'] = digest(encode(value))
        self.write('eval/sra/ema/DONE.json', receipt)
        with self.assertRaisesRegex(ValueError, 'summary/metric value'):
            self.verify()

    def test_changed_training_step_after_hash_refresh_is_rejected(self):
        name = 'train/sra/records/step_001000.json'
        value = copy.deepcopy(self.jsons[name])
        value['step'] = 999
        self.refresh_log_receipt(name, value)
        with self.assertRaisesRegex(ValueError, 'log identity/schedule'):
            self.verify()

    def test_changed_statistics_state_after_hash_refresh_is_rejected(self):
        name = 'train/sra/records/step_000050.json'
        value = copy.deepcopy(self.jsons[name])
        value['statistics_after']['refresh_step'] = 1
        self.refresh_log_receipt(name, value)
        with self.assertRaisesRegex(ValueError, 'statistics counters'):
            self.verify()

    def test_missing_statistics_payload_is_rejected(self):
        (self.run/'train/sra/statistics.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'missing full statistics'):
            self.verify()

    def test_changed_statistics_bytes_are_rejected(self):
        path = self.run/'train/sra/statistics.pt'
        with path.open('ab') as stream:
            stream.write(b'fixture corruption')
        with self.assertRaisesRegex(ValueError, 'statistics.pt hash differs'):
            self.verify()

    def test_metric_path_escape_is_rejected(self):
        value = copy.deepcopy(self.jsons['eval/sra/model/DONE.json'])
        value['metrics'] = str(self.root/'outside.json')
        self.write('eval/sra/model/DONE.json', value)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            self.verify()

    def test_unsafe_training_receipt_is_rejected(self):
        value = copy.deepcopy(self.jsons['train/sra/TRAIN_DONE.json'])
        value['files']['../escape.json'] = '0'*64
        self.write('train/sra/TRAIN_DONE.json', value)
        with self.assertRaises(ValueError):
            self.verify()

    def test_changed_delta_does_not_pass_valid_metric_checks(self):
        value = copy.deepcopy(self.jsons['SUMMARY.json'])
        value['deltas']['model']['residual_minus_baseline']['fid'] = 0.
        self.write('SUMMARY.json', value)
        with self.assertRaisesRegex(ValueError, 'metric deltas differ'):
            self.verify()

    def test_missing_training_json_has_no_fallback(self):
        (self.run/'train/sra/records/step_000200.json').unlink()
        with self.assertRaisesRegex(ValueError, 'missing full-reference JSON'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
