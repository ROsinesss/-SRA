"""JSON-only provenance tests using the actual returned fast-EMA evidence.

The downloaded source snapshot is treated as bytes, never imported/executed.
No historical model weight or image payload is required or synthesized.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import unittest
from unittest import mock

from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_residual_target import reference as verifier


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'results/places365_sra_fast_ema_pilot_evidence_20261020_072455_000299.tar.gz'
SERVER_ROOT = '/path/to/mcr2diff_project'
REFERENCE = 'results/places365_sra_fast_ema_1k_v1'


def encode(value):
    return (json.dumps(value, indent=2)+'\n').encode()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class ResidualReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARCHIVE.is_file():
            raise unittest.SkipTest('Actual downloaded fast-EMA receipt fixture is unavailable')
        cls.snapshot = {}
        with tarfile.open(ARCHIVE, 'r:gz') as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if (not member.isfile() or path.is_absolute() or '..' in path.parts
                        or member.name in cls.snapshot or member.size > 10*1024*1024):
                    raise ValueError('Unsafe or oversized evidence member')
                cls.snapshot[member.name] = archive.extractfile(member).read()
        cls.raw_metrics = json.loads(cls.snapshot['run/SUMMARY.json'])['metrics']
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sra_residual_reference_', dir=ROOT/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.run = self.root/REFERENCE
        self.run.mkdir(parents=True)

        def remap(value):
            if isinstance(value, str):
                if value == SERVER_ROOT or value.startswith(SERVER_ROOT+'/'):
                    return str(self.root/Path(value[len(SERVER_ROOT):].lstrip('/')))
                return value
            if isinstance(value, list):
                return [remap(item) for item in value]
            if isinstance(value, dict):
                return {key:remap(item) for key, item in value.items()}
            return value

        self.jsons = {name[4:]:remap(json.loads(payload))
                      for name, payload in self.snapshot.items()
                      if name.startswith('run/') and name.endswith('.json')}
        for name, payload in self.snapshot.items():
            if name.startswith('source/'):
                target = self.root/name[7:]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
        self.cfg = self.jsons['PROTOCOL.json']
        self.workflow = signature(self.cfg)
        self.jsons['GPU_SMOKE.json']['signature'] = self.workflow
        self.jsons['SUMMARY.json']['workflow_signature'] = self.workflow
        # Absolute paths are relocated, so refresh all linked workflow,
        # training and metrics receipts rather than weakening the verifier.
        for arm in ('baseline', 'sra'):
            prefix = 'train/'+arm+'/'
            meta = self.jsons[prefix+'metadata.json']
            meta['protocol'] = fast.training_protocol(self.cfg, arm)
            meta['signature'] = signature(meta['protocol'])
            done = self.jsons[prefix+'TRAIN_DONE.json']
            done['signature'] = meta['signature']
            for name, row in self.jsons.items():
                if name.startswith(prefix+'records/'):
                    row['signature'] = meta['signature']
            for name in done['files']:
                if name.endswith('.json'):
                    done['files'][name] = digest(encode(self.jsons[prefix+name]))
            for weights in ('model', 'ema'):
                receipt = self.jsons[f'eval/{arm}/{weights}/DONE.json']
                protocol = receipt['protocol']
                protocol['workflow_signature'] = self.workflow
                protocol['train_signature'] = meta['signature']
                receipt['signature'] = signature(protocol)
                metric_name = Path(receipt['metrics']).relative_to(self.run).as_posix()
                receipt['metrics_sha256'] = digest(encode(self.jsons[metric_name]))
                attempt_name = str(PurePosixPath(metric_name).parent/'evaluation_protocol.json')
                self.jsons[attempt_name] = copy.deepcopy(protocol)
        for name, value in self.jsons.items():
            path = self.run/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(encode(value))

    def write(self, relative, value):
        (self.run/relative).write_bytes(encode(value))

    def verify(self):
        return verifier.verify_reference(self.root, REFERENCE, self.cfg)

    def test_actual_receipts_reuse_without_any_checkpoint_or_sample_payload(self):
        original_open = Path.open
        opened = []

        def guarded_open(path, *args, **kwargs):
            self.assertNotIn(path.suffix, ('.pt', '.npz', '.npy'))
            opened.append(str(path))
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, 'open', guarded_open):
            actual = self.verify()
        self.assertTrue(opened)
        self.assertEqual(actual['workflow_signature'], self.workflow)
        self.assertEqual(actual['reference_relative'], REFERENCE)
        self.assertEqual(actual['verified_training_logs'], 208)
        self.assertEqual(len(actual['files']), 227)
        self.assertTrue(all(name.endswith('.json') for name in actual['files']))
        self.assertFalse(list(self.root.rglob('*.pt')))
        self.assertFalse(list(self.root.rglob('*.npz')))
        for key, metric in actual['metrics'].items():
            for name in ('fid', 'sfid', 'inception_score', 'num_samples'):
                self.assertEqual(metric[name], self.raw_metrics[key][name])
        for name, expected in actual['files'].items():
            self.assertEqual(digest((self.root/name).read_bytes()), expected)
        json.dumps(actual, allow_nan=False)

    def test_changed_expected_configuration_is_rejected(self):
        changed = copy.deepcopy(self.cfg)
        changed['environment']['gpu'] = 'different GPU'
        with self.assertRaisesRegex(ValueError, 'PROTOCOL differs'):
            verifier.verify_reference(self.root, REFERENCE, changed)

    def test_current_old_source_change_is_rejected(self):
        name = next(iter(self.cfg['sources']))
        path = self.root/name
        path.write_bytes(path.read_bytes()+b'\n# changed fixture\n')
        with self.assertRaisesRegex(ValueError, 'old source changed'):
            self.verify()

    def test_changed_metric_without_receipt_refresh_is_rejected(self):
        done = self.jsons['eval/sra/model/DONE.json']
        name = Path(done['metrics']).relative_to(self.run).as_posix()
        value = copy.deepcopy(self.jsons[name])
        value['fid'] -= 1.
        self.write(name, value)
        with self.assertRaisesRegex(ValueError, 'metric hash differs'):
            self.verify()

    def test_refreshed_metric_hash_still_requires_summary_agreement(self):
        done = copy.deepcopy(self.jsons['eval/sra/model/DONE.json'])
        name = Path(done['metrics']).relative_to(self.run).as_posix()
        value = copy.deepcopy(self.jsons[name])
        value['fid'] -= 1.
        self.write(name, value)
        done['metrics_sha256'] = digest(encode(value))
        self.write('eval/sra/model/DONE.json', done)
        with self.assertRaisesRegex(ValueError, 'summary/metric values'):
            self.verify()

    def test_changed_training_step_rejected_after_log_hash_refresh(self):
        name = 'train/sra/records/step_001000.json'
        row = copy.deepcopy(self.jsons[name])
        row['step'] = 999
        self.write(name, row)
        done = copy.deepcopy(self.jsons['train/sra/TRAIN_DONE.json'])
        done['files']['records/step_001000.json'] = digest(encode(row))
        self.write('train/sra/TRAIN_DONE.json', done)
        with self.assertRaisesRegex(ValueError, 'log identity/schedule differs'):
            self.verify()

    def test_changed_completion_signature_is_rejected(self):
        done = copy.deepcopy(self.jsons['train/baseline/TRAIN_DONE.json'])
        done['signature'] = '0'*64
        self.write('train/baseline/TRAIN_DONE.json', done)
        with self.assertRaisesRegex(ValueError, 'training signature/protocol/step differs'):
            self.verify()

    def test_metric_path_escape_is_rejected(self):
        done = copy.deepcopy(self.jsons['eval/sra/ema/DONE.json'])
        done['metrics'] = str(self.root/'outside.json')
        self.write('eval/sra/ema/DONE.json', done)
        with self.assertRaisesRegex(ValueError, 'path escapes'):
            self.verify()

    def test_training_receipt_path_traversal_is_rejected(self):
        done = copy.deepcopy(self.jsons['train/sra/TRAIN_DONE.json'])
        done['files']['../../outside.pt'] = '0'*64
        self.write('train/sra/TRAIN_DONE.json', done)
        with self.assertRaisesRegex(ValueError, 'unsafe relative receipt path'):
            self.verify()

    def test_missing_training_json_does_not_fall_back_to_summary(self):
        (self.run/'train/baseline/records/step_000010.json').unlink()
        with self.assertRaisesRegex(ValueError, 'missing JSON receipt'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
