"""Actual accepted JSON-byte reuse, plus isolated full-source hash gates.

Returned source snapshots are only hashed, never imported/executed. Tiny
latest.pt byte fixtures below are NOT trained checkpoints; the core tests
separately exercise actual Torch model/Adam/statistics/RNG restoration.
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

from experiments.sra_top64_cosine_5k import reference as ref
from experiments.sra_residual_ablation import run as oldrun

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'results/places365_sra_continue_5k_evidence_20261025_081907_856798.tar.gz'
TOP64 = ROOT/'results/places365_sra_residual_ablation_evidence_20261022_125924_708570.tar.gz'
digest = lambda value: hashlib.sha256(value).hexdigest()
encode = lambda value: (json.dumps(value, indent=2)+'\n').encode()


class AcceptedBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARCHIVE.is_file() or not TOP64.is_file():
            raise unittest.SkipTest('Actual returned evidence fixtures unavailable')
        (ROOT/'tmp').mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(prefix='top64_cosine_references_', dir=ROOT/'tmp')
        cls.root = Path(cls.temp.name).resolve()
        cls.manifest = json.loads((ref.HERE/'ACCEPTED_REFERENCES.json').read_bytes())['baseline']
        cls.originals = {}
        with tarfile.open(ARCHIVE) as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if (not member.isfile() or name.is_absolute() or '..' in name.parts
                        or member.size > 8*1024*1024):
                    raise ValueError('Unsafe actual evidence fixture')
                if member.name.startswith('run/') and member.name.endswith('.json'):
                    relative = ref.BASELINE_REFERENCE+'/'+member.name[4:]
                elif member.name.startswith('reference/') and member.name.endswith('.json'):
                    relative = 'results/places365_sra_fast_ema_1k_v1/'+member.name[10:]
                elif member.name.startswith('source/'):
                    relative = member.name[7:]
                else:
                    continue
                payload = archive.extractfile(member).read()
                if relative in cls.originals:
                    raise ValueError('Duplicate actual fixture')
                cls.originals[relative] = payload
                path = cls.root/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
        with tarfile.open(TOP64) as archive:
            cls.cfg = json.load(archive.extractfile('run/top64/PROTOCOL.json'))

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'temp'):
            cls.temp.cleanup()

    def verify(self, cfg=None, manifest=None):
        return ref._verify_baseline(self.root, cfg or self.cfg, manifest or self.manifest)

    def alter(self, name, payload):
        path = self.root/name
        self.addCleanup(path.write_bytes, self.originals[name])
        path.write_bytes(payload)

    def test_actual_1085_json_receipts_and_53_source_bytes_without_old_models(self):
        original = Path.open
        def guarded(path, *args, **kwargs):
            self.assertNotIn(path.suffix, ('.pt', '.npz', '.npy'))
            return original(path, *args, **kwargs)
        with mock.patch.object(Path, 'open', guarded):
            result = self.verify()
        self.assertEqual(len(result['files']), 1085)
        self.assertEqual(set(result['metrics']), {'1000', '3000', '5000'})
        self.assertAlmostEqual(result['metrics']['5000']['baseline_model']['fid'], 14.678653731, places=8)
        self.assertAlmostEqual(result['metrics']['5000']['baseline_ema']['fid'], 12.575352844, places=8)
        self.assertFalse(list(self.root.rglob('*.pt')))
        self.assertEqual(result['workflow_signature'], self.manifest['workflow_signature'])

    def test_modified_metric_even_with_refreshed_local_done_is_rejected_by_accepted_pin(self):
        name = next(n for n in self.manifest['files'] if '/step_5000/eval/baseline/model/' in n and n.endswith('/adm_metrics.json'))
        value = json.loads(self.originals[name])
        value['fid'] -= .5
        self.alter(name, encode(value))
        done_name = ref.BASELINE_REFERENCE+'/step_5000/eval/baseline/model/DONE.json'
        done = json.loads(self.originals[done_name])
        done['metrics_sha256'] = digest(encode(value))
        self.alter(done_name, encode(done))
        with self.assertRaisesRegex(ValueError, 'JSON changed or missing'):
            self.verify()

    def test_missing_baseline_log_is_not_skipped(self):
        name = ref.BASELINE_REFERENCE+'/step_3000/train/baseline/records/step_003000.json'
        path = self.root/name
        path.unlink()
        self.addCleanup(path.write_bytes, self.originals[name])
        with self.assertRaisesRegex(ValueError, 'JSON changed or missing'):
            self.verify()

    def test_changed_pinned_source_is_rejected(self):
        name = next(iter(self.manifest['sources']))
        self.alter(name, self.originals[name]+b'\n# fixture mutation\n')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            self.verify()

    def test_common_setting_change_is_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['evaluation']['steps'] = 100
        with self.assertRaisesRegex(ValueError, 'common setting differs: evaluation'):
            self.verify(cfg=cfg)

    def test_initialization_change_is_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['comparison']['initialization']['head_seed'] += 1
        with self.assertRaisesRegex(ValueError, 'initialization differs'):
            self.verify(cfg=cfg)

    def test_path_traversal_and_non_json_pins_are_rejected(self):
        for name in ('../outside.json', ref.BASELINE_REFERENCE+'/latest.pt'):
            manifest = copy.deepcopy(self.manifest)
            manifest['files'] = {name:'0'*64}
            with self.assertRaises(ValueError):
                self.verify(manifest=manifest)

    def test_mock_symlink_guard_without_windows_link_privileges(self):
        path = self.root/next(iter(self.manifest['files']))
        original = Path.is_symlink
        with mock.patch.object(Path, 'is_symlink', lambda p: p == path or original(p)):
            with self.assertRaisesRegex(ValueError, 'symlink'):
                self.verify()


class FullSourceGateTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix='top64_cosine_source_gate_', dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root/ref.TOP64_REFERENCE/'top64/train/sra'
        self.folder.mkdir(parents=True)
        self.latest = self.folder/'latest.pt'
        self.payload = b'SYNTHETIC HASH FIXTURE ONLY; NOT A TORCH CHECKPOINT'
        self.latest.write_bytes(self.payload)
        self.done = dict(step=1000, signature='a'*64, files={'latest.pt':digest(self.payload)})
        (self.folder/'TRAIN_DONE.json').write_bytes(encode(self.done))
        (self.folder/'metadata.json').write_bytes(encode(dict(signature='a'*64)))
        self.top = dict(files={}, initialization={'receipt':'synthetic'}, metrics={'top64_model':{}, 'top64_ema':{}})
        self.old = dict(comparison=dict(files={}), base_reference=dict(files={}))
        self.enterContext(mock.patch.object(ref, 'verify_top64_reference', return_value=self.top))
        self.enterContext(mock.patch.object(ref, '_verify_baseline', return_value=dict(files={}, metrics={})))
        self.enterContext(mock.patch.object(oldrun, 'arm_config', return_value={'target':'synthetic'}))

    def test_only_complete_latest_is_required_and_never_deserialized_here(self):
        result = ref.verify_controls(self.root, self.old)
        source = result['top64']['resume_sources']['sra']
        self.assertEqual(source['relative'], ref.TOP64_REFERENCE+'/top64/train/sra/latest.pt')
        self.assertEqual(source['sha256'], digest(self.payload))
        self.assertEqual(source['step'], 1000)
        self.assertIn('No constant-weight Top64', result['limitations'][-1])

    def test_final_only_has_no_fallback(self):
        self.latest.unlink()
        (self.folder/'checkpoint_final.pt').write_bytes(self.payload)
        with self.assertRaisesRegex(ValueError, 'latest.pt'):
            ref.verify_controls(self.root, self.old)

    def test_changed_actual_source_is_rejected(self):
        self.latest.write_bytes(self.payload+b' changed')
        with self.assertRaisesRegex(ValueError, 'differs from completion'):
            ref.verify_controls(self.root, self.old)

    def test_empty_actual_source_is_rejected(self):
        self.latest.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'differs from completion'):
            ref.verify_controls(self.root, self.old)

    def test_source_changed_during_hash_is_rejected(self):
        original = ref.historical._sha
        def change(path):
            value = original(path)
            if path == self.latest:
                path.write_bytes(self.payload+b' changed during hash')
            return value
        with mock.patch.object(ref.historical, '_sha', change):
            with self.assertRaisesRegex(ValueError, 'differs from completion'):
                ref.verify_controls(self.root, self.old)

    def test_wrong_source_global_step_is_rejected(self):
        self.done['step'] = 999
        (self.folder/'TRAIN_DONE.json').write_bytes(encode(self.done))
        with self.assertRaisesRegex(ValueError, '1K completion'):
            ref.verify_controls(self.root, self.old)


if __name__ == '__main__':
    unittest.main()
