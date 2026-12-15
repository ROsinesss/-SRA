"""Strict 1K continuation-source gate tests from actual returned JSON bytes.

The old evidence archive does not contain ``latest.pt``. The two small byte
strings below are EXPLICITLY SYNTHETIC HASH FIXTURES, not torch checkpoints,
trained models, generated images or synthetic FID. They test this module's
hash/path gate only; trainer tests separately exercise complete resume loading.
Archived source snapshots are written as bytes, never imported or executed.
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
from experiments.sra_continue_5k import reference as verifier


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


class ContinueReferenceTests(unittest.TestCase):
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
        self.temp = tempfile.TemporaryDirectory(prefix='sra_continue_reference_', dir=ROOT/'tmp')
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
        self.synthetic = {}
        for arm in ('baseline', 'sra'):
            prefix = 'train/'+arm+'/'
            meta = self.jsons[prefix+'metadata.json']
            meta['protocol'] = fast.training_protocol(self.cfg, arm)
            meta['signature'] = signature(meta['protocol'])
            done = self.jsons[prefix+'TRAIN_DONE.json']
            done['signature'] = meta['signature']
            # These bytes ONLY stand in for the streamed file/hash contract.
            # They deliberately cannot pass production torch.load validation.
            self.synthetic[arm] = ('SYNTHETIC HASH FIXTURE; NOT A CHECKPOINT; '+arm).encode()
            done['files']['latest.pt'] = digest(self.synthetic[arm])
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
        for arm, payload in self.synthetic.items():
            self.latest(arm).write_bytes(payload)

    def latest(self, arm):
        return self.run/'train'/arm/'latest.pt'

    def write(self, relative, value):
        (self.run/relative).write_bytes(encode(value))

    def verify(self):
        return verifier.verify_controls(self.root, REFERENCE, self.cfg)

    def test_actual_json_receipts_plus_two_synthetic_hash_fixtures(self):
        original_open = Path.open
        binary_opened = []

        def guarded_open(path, *args, **kwargs):
            if path.suffix in ('.pt', '.npz', '.npy'):
                self.assertEqual(path.name, 'latest.pt')
                binary_opened.append(path)
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, 'open', guarded_open):
            actual = self.verify()
        self.assertEqual(set(binary_opened), {self.latest(arm) for arm in self.synthetic})
        self.assertEqual(len(binary_opened), 2)
        self.assertEqual(len(actual['files']), 227)
        self.assertTrue(all(name.endswith('.json') for name in actual['files']))
        self.assertEqual(actual['verified_training_logs'], 208)
        self.assertEqual(actual['workflow_signature'], self.workflow)
        self.assertEqual(actual['reference_relative'], REFERENCE)
        self.assertEqual(set(actual['resume_sources']), {'baseline', 'sra'})
        for arm, payload in self.synthetic.items():
            source = actual['resume_sources'][arm]
            self.assertEqual(source, dict(
                relative=f'{REFERENCE}/train/{arm}/latest.pt',
                sha256=digest(payload), bytes=len(payload), step=1000,
                signature=self.jsons[f'train/{arm}/TRAIN_DONE.json']['signature']))
        for key, metric in actual['metrics'].items():
            for name in ('fid', 'sfid', 'inception_score', 'num_samples'):
                self.assertEqual(metric[name], self.raw_metrics[key][name])
        for name, expected in actual['files'].items():
            self.assertEqual(digest((self.root/name).read_bytes()), expected)
        json.dumps(actual, allow_nan=False)

    def test_missing_latest_is_rejected_without_reading_final_fallback(self):
        self.latest('sra').unlink()
        (self.latest('sra').parent/'checkpoint_final.pt').write_bytes(b'NOT A RESUME FALLBACK')
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            self.assertNotEqual(path.name, 'checkpoint_final.pt')
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, 'open', guarded_open):
            with self.assertRaisesRegex(ValueError, 'latest.pt is required'):
                self.verify()

    def test_changed_latest_bytes_are_rejected(self):
        self.latest('baseline').write_bytes(self.synthetic['baseline']+b' CHANGED')
        with self.assertRaisesRegex(ValueError, 'checkpoint hash differs: baseline'):
            self.verify()

    def test_empty_latest_is_rejected(self):
        self.latest('sra').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'empty complete 1K resume checkpoint: sra'):
            self.verify()

    def test_expected_protocol_change_rejected_by_unchanged_old_gate(self):
        changed = copy.deepcopy(self.cfg)
        changed['steps'] = 5000
        with self.assertRaisesRegex(ValueError, 'PROTOCOL differs'):
            verifier.verify_controls(self.root, REFERENCE, changed)

    def test_wrong_source_optimizer_step_rejected_by_old_gate(self):
        done = copy.deepcopy(self.jsons['train/sra/TRAIN_DONE.json'])
        done['step'] = 999
        self.write('train/sra/TRAIN_DONE.json', done)
        with self.assertRaisesRegex(ValueError, 'training signature/protocol/step differs'):
            self.verify()

    def test_symlink_resume_source_is_rejected(self):
        outside = self.root/'outside.pt'
        outside.write_bytes(self.synthetic['sra'])
        self.latest('sra').unlink()
        try:
            self.latest('sra').symlink_to(outside)
        except (NotImplementedError, OSError) as error:
            self.skipTest('Host cannot create file symlinks: '+str(error))
        with self.assertRaisesRegex(ValueError, 'path escapes|symlink receipt path'):
            self.verify()

    def test_symlink_guard_branch_without_host_symlink_privilege(self):
        original = Path.is_symlink
        source = self.latest('sra')

        def pretend_symlink(path):
            return path == source or original(path)

        with mock.patch.object(Path, 'is_symlink', pretend_symlink):
            with self.assertRaisesRegex(ValueError, 'symlink receipt path'):
                self.verify()

    def test_checkpoint_mutation_during_streaming_hash_is_rejected(self):
        original = verifier.historical._sha
        source = self.latest('baseline')

        def mutate_after_hash(path):
            actual = original(path)
            if path == source:
                path.write_bytes(path.read_bytes()+b' CHANGED WHILE VERIFYING')
            return actual

        with mock.patch.object(verifier.historical, '_sha', mutate_after_hash):
            with self.assertRaisesRegex(ValueError, 'changed while hashing: baseline'):
                self.verify()

    def test_reference_directory_escape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'path escapes'):
            verifier.verify_controls(self.root, self.root.parent/'outside', self.cfg)

    def test_current_source_change_still_rejected(self):
        name = next(iter(self.cfg['sources']))
        path = self.root/name
        path.write_bytes(path.read_bytes()+b'\n# changed fixture bytes\n')
        with self.assertRaisesRegex(ValueError, 'old source changed'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
