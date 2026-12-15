"""Top64 reuse gate tests against returned bytes, never executing snapshots."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import unittest
from unittest import mock

from experiments.sra_residual_ablation import core as oldcore, run as oldrun
from experiments.sra_top64_subspace.reference import verify_top64_reference

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'results/places365_sra_residual_ablation_evidence_20261022_125924_708570.tar.gz'
SERVER = '/path/to/mcr2diff_project'
REFERENCE = 'results/places365_sra_residual_ablation_1k_v1'
encode = lambda value: (json.dumps(value, indent=2)+'\n').encode()
digest = lambda value: hashlib.sha256(value).hexdigest()
signature = lambda value: digest(json.dumps(value, sort_keys=True).encode())


class Top64ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARCHIVE.is_file():
            raise unittest.SkipTest('Actual returned ablation evidence fixture is unavailable')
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
        self.temp = tempfile.TemporaryDirectory(prefix='top64_reference_', dir=ROOT/'tmp')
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
                      if n in ('run/PROTOCOL.json', 'run/SUMMARY.json')
                      or n.startswith('run/top64/') and n.endswith('.json')}
        # Snapshotted code is written only for byte hashing, never imported.
        for name, payload in self.snapshot.items():
            if name.startswith('source/'):
                dest = self.root/name[7:]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
        self.cfg = self.jsons['PROTOCOL.json']
        workflow = signature(self.cfg)
        self.jsons['SUMMARY.json']['workflow_signature'] = workflow
        child_cfg = oldrun.arm_config(self.cfg, 'top64')
        self.jsons['top64/PROTOCOL.json'] = child_cfg
        self.jsons['top64/GPU_SMOKE.json']['signature'] = signature(child_cfg)
        meta = self.jsons['top64/train/sra/metadata.json']
        meta['protocol'] = oldcore.training_protocol(child_cfg)
        meta['signature'] = signature(meta['protocol'])
        done = self.jsons['top64/train/sra/TRAIN_DONE.json']
        done['signature'] = meta['signature']
        self.jsons['SUMMARY.json']['statistics']['top64']['signature'] = meta['signature']
        for name, row in self.jsons.items():
            if name.startswith('top64/train/sra/records/'):
                row['signature'] = meta['signature']
        for name in done['files']:
            if name.endswith('.json'):
                done['files'][name] = digest(encode(self.jsons['top64/train/sra/'+name]))
        # Relocation changes signatures and receipt hashes but not measured
        # numbers or original statistics bytes; the verifier never unpickles.
        for weights in ('model', 'ema'):
            receipt = self.jsons[f'top64/eval/sra/{weights}/DONE.json']
            p = receipt['protocol']
            p['workflow_signature'] = signature(child_cfg)
            p['train_signature'] = meta['signature']
            receipt['signature'] = signature(p)
            metric_name = Path(receipt['metrics']).relative_to(self.run).as_posix()
            receipt['metrics_sha256'] = digest(encode(self.jsons[metric_name]))
            self.jsons[str(PurePosixPath(metric_name).parent/'evaluation_protocol.json')] = copy.deepcopy(p)
        for name, value in self.jsons.items():
            path = self.run/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(encode(value))
        (self.run/'top64/train/sra/statistics.pt').write_bytes(self.snapshot['run/top64/train/sra/statistics.pt'])

    def write(self, name, value):
        (self.run/name).write_bytes(encode(value))

    def verify(self):
        return verify_top64_reference(self.root, REFERENCE, self.cfg)

    def refresh_log_receipt(self, name, value):
        self.write(name, value)
        done = copy.deepcopy(self.jsons['top64/train/sra/TRAIN_DONE.json'])
        done['files'][name.removeprefix('top64/train/sra/')] = digest(encode(value))
        self.write('top64/train/sra/TRAIN_DONE.json', done)

    def test_actual_top64_eight_metrics_without_old_model_or_image_payloads(self):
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
        self.assertEqual(len(result['metrics']), 8)
        self.assertTrue(any(p.name == 'statistics.pt' for p in opened))
        self.assertFalse(list(self.root.rglob('checkpoint_final.pt')))
        self.assertFalse(list(self.root.rglob('latest.pt')))
        self.assertFalse((self.run/'residual_only').exists())
        self.assertEqual(len(result['files']), 121)
        self.assertFalse(any('/residual_only/' in n for n in result['files']))
        self.assertTrue(all(n.endswith('.json') or n.endswith('/statistics.pt') for n in result['files']))
        for key, value in result['metrics'].items():
            for name in ('fid', 'sfid', 'inception_score', 'num_samples'):
                self.assertEqual(value[name], self.raw_metrics[key][name])
        for name, expected in result['files'].items():
            self.assertEqual(digest((self.root/name).read_bytes()), expected)

    def test_changed_expected_configuration_is_rejected(self):
        changed = copy.deepcopy(self.cfg)
        changed['optimizer']['lr'] *= 2
        with self.assertRaisesRegex(ValueError, 'master PROTOCOL differs'):
            verify_top64_reference(self.root, REFERENCE, changed)

    def test_current_pinned_source_change_is_rejected(self):
        name = next(iter(self.cfg['sources']))
        path = self.root/name
        path.write_bytes(path.read_bytes()+b'\n# fixture change\n')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            self.verify()

    def test_changed_metric_without_receipt_refresh_is_rejected(self):
        receipt = self.jsons['top64/eval/sra/model/DONE.json']
        name = Path(receipt['metrics']).relative_to(self.run).as_posix()
        value = copy.deepcopy(self.jsons[name])
        value['fid'] -= .5
        self.write(name, value)
        with self.assertRaisesRegex(ValueError, 'metric hash differs'):
            self.verify()

    def test_refreshed_metric_hash_still_requires_summary_agreement(self):
        receipt = copy.deepcopy(self.jsons['top64/eval/sra/ema/DONE.json'])
        name = Path(receipt['metrics']).relative_to(self.run).as_posix()
        value = copy.deepcopy(self.jsons[name])
        value['fid'] -= .5
        self.write(name, value)
        receipt['metrics_sha256'] = digest(encode(value))
        self.write('top64/eval/sra/ema/DONE.json', receipt)
        with self.assertRaisesRegex(ValueError, 'summary/metric value'):
            self.verify()

    def test_changed_training_step_after_hash_refresh_is_rejected(self):
        name = 'top64/train/sra/records/step_001000.json'
        value = copy.deepcopy(self.jsons[name])
        value['step'] = 999
        self.refresh_log_receipt(name, value)
        with self.assertRaisesRegex(ValueError, 'log identity/schedule'):
            self.verify()

    def test_changed_statistics_refresh_after_hash_refresh_is_rejected(self):
        name = 'top64/train/sra/records/step_000050.json'
        value = copy.deepcopy(self.jsons[name])
        value['statistics_after']['refresh_step'] = 1
        self.refresh_log_receipt(name, value)
        with self.assertRaisesRegex(ValueError, 'statistics counters'):
            self.verify()

    def test_changed_topk_after_hash_refresh_is_rejected(self):
        name = 'top64/train/sra/records/step_000010.json'
        value = copy.deepcopy(self.jsons[name])
        value['statistics_used']['config']['top_k'] = 32
        self.refresh_log_receipt(name, value)
        with self.assertRaisesRegex(ValueError, 'statistics counters'):
            self.verify()

    def test_missing_statistics_payload_is_rejected(self):
        (self.run/'top64/train/sra/statistics.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'missing Top64 statistics'):
            self.verify()

    def test_changed_statistics_bytes_are_rejected(self):
        path = self.run/'top64/train/sra/statistics.pt'
        with path.open('ab') as stream:
            stream.write(b'fixture corruption')
        with self.assertRaisesRegex(ValueError, 'statistics.pt hash differs'):
            self.verify()

    def test_metric_path_escape_is_rejected(self):
        value = copy.deepcopy(self.jsons['top64/eval/sra/model/DONE.json'])
        value['metrics'] = str(self.root/'outside.json')
        self.write('top64/eval/sra/model/DONE.json', value)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            self.verify()

    def test_unsafe_training_receipt_is_rejected(self):
        value = copy.deepcopy(self.jsons['top64/train/sra/TRAIN_DONE.json'])
        value['files']['../escape.json'] = '0'*64
        self.write('top64/train/sra/TRAIN_DONE.json', value)
        with self.assertRaises(ValueError):
            self.verify()

    def test_changed_delta_does_not_pass_valid_metric_checks(self):
        value = copy.deepcopy(self.jsons['SUMMARY.json'])
        value['deltas']['model']['top64_minus_residual']['fid'] = 0.
        self.write('SUMMARY.json', value)
        with self.assertRaisesRegex(ValueError, 'metric deltas differ'):
            self.verify()

    def test_missing_training_json_has_no_fallback(self):
        (self.run/'top64/train/sra/records/step_000200.json').unlink()
        with self.assertRaisesRegex(ValueError, 'missing Top64-reference JSON'):
            self.verify()

    def test_changed_child_protocol_is_rejected(self):
        value = copy.deepcopy(self.jsons['top64/PROTOCOL.json'])
        value['target']['top_k'] = 32
        self.write('top64/PROTOCOL.json', value)
        with self.assertRaisesRegex(ValueError, 'child PROTOCOL differs'):
            self.verify()

    def test_changed_nested_control_metric_is_rejected(self):
        value = copy.deepcopy(self.jsons['SUMMARY.json'])
        value['metrics']['residual_ema']['fid'] += .1
        self.write('SUMMARY.json', value)
        with self.assertRaisesRegex(ValueError, 'changed nested control metric'):
            self.verify()

    def test_changed_sampler_options_are_rejected(self):
        receipt = self.jsons['top64/eval/sra/model/DONE.json']
        attempt = Path(receipt['metrics']).relative_to(self.run).parent.as_posix()
        tag = 'sra_model_n10000_s42'
        value = copy.deepcopy(self.jsons[attempt+'/summary_'+tag+'.json'])
        value['num_steps'] = 100
        self.write(attempt+'/summary_'+tag+'.json', value)
        self.write(attempt+'/results.json', {tag:value})
        with self.assertRaisesRegex(ValueError, 'sampler options'):
            self.verify()

    def test_changed_sample_header_receipt_is_rejected(self):
        value = copy.deepcopy(self.jsons['top64/eval/sra/model/DONE.json'])
        value['sample_info']['shape'][0] = 50000
        self.write('top64/eval/sra/model/DONE.json', value)
        with self.assertRaisesRegex(ValueError, 'sample metadata receipt'):
            self.verify()

    def test_extra_summary_metric_is_rejected(self):
        value = copy.deepcopy(self.jsons['SUMMARY.json'])
        value['metrics']['stale_model'] = value['metrics']['top64_model']
        self.write('SUMMARY.json', value)
        with self.assertRaisesRegex(ValueError, 'master metric arms'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
