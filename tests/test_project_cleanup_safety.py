"""Real temporary-directory cleanup tests; never target a user data tree."""
import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import project_cleanup_safety as s


def png(width=256, height=256):
    header = b'IHDR' + struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + struct.pack('>I', 13) + header + struct.pack('>I', zlib.crc32(header) & 0xffffffff)


class CleanupSafetyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cleanup_synthetic_',
            dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.directory = 'results/places365_fixture/eval/samples_fixture'
        self.keep = self.write('results/places365_fixture/train/latest.pt', b'original training')
        self.meta = self.write('results/places365_fixture/train/metadata.json', b'{"seed":0}')
        for i in range(3):
            self.write(self.directory + '/%06d.png' % i, png())
        self.discovery = dict(groups=[dict(id='png_fixture', role='proven_retired_png',
                                          kind='png_directory', path=self.directory, count=3)],
                              protected_paths=[str(self.keep.relative_to(self.root)).replace('\\', '/'),
                                               str(self.meta.relative_to(self.root)).replace('\\', '/')],
                              skipped=[], lock_scopes=[])

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        return path

    def discover(self, root):
        self.assertEqual(root, self.root)
        return self.discovery

    def plan(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return s.create_plan(self.root, self.discover)

    def apply(self, info):
        with contextlib.redirect_stdout(io.StringIO()):
            return s.apply_plan(self.root, info['plan'], self.discover, s.CONFIRM,
                                check_runtime=False)

    def test_real_plan_apply_verify_archive(self):
        info = self.plan()
        self.assertEqual(info['count'], 3)
        self.assertTrue((self.root / self.directory / '000000.png').exists())
        report = self.apply(info)
        self.assertEqual(report['status'], 'CLEANUP_VERIFIED')
        self.assertEqual(report['deleted_count'], 3)
        self.assertEqual(report['deleted_logical_bytes'], 3 * len(png()))
        self.assertEqual(self.keep.read_bytes(), b'original training')
        self.assertTrue(self.meta.exists())
        with contextlib.redirect_stdout(io.StringIO()):
            verification = s.verify_plan(self.root, info['plan'])
            archive = s.archive_report(self.root, info['plan'])
        self.assertEqual(verification['remaining'], 0)
        with tarfile.open(archive, 'r:gz') as stream:
            self.assertEqual(len(stream.getmembers()), 5)
        with gzip.open(Path(info['report_dir']) / 'deleted.jsonl.gz', 'rt') as stream:
            journal = [json.loads(line) for line in stream]
        self.assertEqual([row['event'] for row in journal], ['DELETE_INTENT', 'DELETED'])
        self.assertEqual(len(journal[-1]['paths']), 3)

    def test_change_last_target_stops_before_first_unlink(self):
        info = self.plan()
        self.write(self.directory + '/000002.png', png(32, 32))
        report = self.apply(info)
        self.assertEqual(report['status'], 'FAILED_RETAINED')
        self.assertEqual(report['deleted_count'], 0)
        self.assertTrue((self.root / self.directory / '000000.png').exists())

    def test_protected_file_changed_refuses_cleanup(self):
        info = self.plan()
        self.meta.write_bytes(b'{"seed":1}')
        report = self.apply(info)
        self.assertEqual(report['status'], 'FAILED_RETAINED')
        self.assertIn('Retained', report['error'])
        self.assertTrue((self.root / self.directory / '000000.png').exists())

    def test_extra_file_or_nested_directory_is_never_deleted(self):
        for extra in ('unknown.txt', 'nested/unknown.txt'):
            with self.subTest(extra=extra):
                path = self.write(self.directory + '/' + extra, b'keep')
                with self.assertRaisesRegex(ValueError, 'Unexpected'):
                    self.plan()
                path.unlink()
                if path.parent.name == 'nested':
                    path.parent.rmdir()

    def test_wrong_header_retained(self):
        self.write(self.directory + '/000001.png', b'not a generated image')
        with self.assertRaisesRegex(ValueError, 'PNG'):
            self.plan()

    def test_header_crc_or_dimensions_retained(self):
        for value in (png(32, 32), png()[:-1] + b'\x00'):
            self.write(self.directory + '/000001.png', value)
            with self.assertRaisesRegex(ValueError, 'PNG'):
                self.plan()

    def test_wrong_confirmation_and_reapply_refused(self):
        info = self.plan()
        with self.assertRaisesRegex(ValueError, 'confirmation'):
            s.apply_plan(self.root, info['plan'], self.discover, 'wrong', check_runtime=False)
        self.apply(info)
        with self.assertRaisesRegex(ValueError, 'already attempted'):
            self.apply(info)

    def test_policy_change_stops_without_deletion(self):
        info = self.plan()
        self.discovery['skipped'].append(dict(reason='new dependency'))
        report = self.apply(info)
        self.assertEqual(report['status'], 'FAILED_RETAINED')
        self.assertEqual(report['deleted_count'], 0)

    def test_manifest_tamper_refused(self):
        info = self.plan()
        manifest = Path(info['report_dir']) / 'targets.jsonl.gz'
        with manifest.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            self.apply(info)

    def test_duplicate_overlapping_or_protected_targets_refused(self):
        for mode in ('duplicate', 'overlap', 'protected'):
            with self.subTest(mode=mode):
                old = list(self.discovery['groups'])
                try:
                    if mode == 'duplicate':
                        self.discovery['groups'] += [dict(old[0])]
                    elif mode == 'overlap':
                        self.discovery['groups'] += [dict(id='extra', role='fixture', kind='exact_files',
                            paths=[self.directory + '/000001.png'])]
                    else:
                        self.discovery['groups'] = [dict(id='extra', role='fixture', kind='exact_files',
                            paths=[self.keep.relative_to(self.root).as_posix()])]
                    with self.assertRaises(ValueError):
                        self.plan()
                finally:
                    self.discovery['groups'] = old

    def test_non_results_or_cifar_core_targets_refused(self):
        for name in ('data/input.npy', 'scripts/a.py',
                     'results/cifar10_sra_scratch20k_v1/train/latest.pt',
                     'results/places365_main_baseline_seed1/checkpoint_final.pt'):
            self.write(name, b'keep')
            self.discovery['groups'] = [dict(id='bad', role='fixture', kind='exact_files', paths=[name])]
            with self.assertRaisesRegex(ValueError, 'Core/current/non-results'):
                self.plan()

    def test_unsafe_relative_paths_refused(self):
        for name in ('../outside', '/outside', 'C:/outside', 'results\\outside', './results'):
            with self.assertRaises(ValueError):
                s.safe(self.root, name)

    def test_partial_unlink_failure_accurately_journaled(self):
        info = self.plan()
        original = Path.unlink
        def fail(path, *args, **kwargs):
            if path.name == '000001.png':
                raise OSError('synthetic unlink failure')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'unlink', fail):
            report = self.apply(info)
        self.assertEqual(report['status'], 'FAILED_PARTIAL')
        self.assertEqual(report['deleted_count'], 1)
        self.assertTrue((self.root / self.directory / '000001.png').exists())
        with gzip.open(Path(info['report_dir']) / 'deleted.jsonl.gz', 'rt') as stream:
            rows = [json.loads(line) for line in stream]
        self.assertEqual(rows[-1]['paths'], [self.directory + '/000000.png'])

    def test_idle_fails_closed_on_error_active_and_timeout(self):
        cases = [OSError('missing'), subprocess.TimeoutExpired('squeue', 30),
                 subprocess.CompletedProcess([], 1, '', 'DOWN'),
                 subprocess.CompletedProcess([], 0, '12345\n', '')]
        for value in cases:
            with self.subTest(value=value):
                kwargs = dict(side_effect=value) if isinstance(value, Exception) else dict(return_value=value)
                with patch.object(s.subprocess, 'run', **kwargs):
                    with self.assertRaises(RuntimeError):
                        s.idle()

    def test_busy_runtime_prevents_any_unlink(self):
        info = self.plan()
        with patch.object(s, 'idle', side_effect=RuntimeError('active job')):
            with contextlib.redirect_stdout(io.StringIO()):
                report = s.apply_plan(self.root, info['plan'], self.discover, s.CONFIRM)
        self.assertEqual(report['deleted_count'], 0)
        self.assertEqual(report['status'], 'FAILED_RETAINED')

    def test_native_symlink_and_report_symlink_rejected(self):
        outside = self.root / 'outside'
        outside.mkdir()
        try:
            (self.root / 'storage_cleanup_reports').symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            self.skipTest('Native symlink unavailable: ' + str(exc))
        with self.assertRaisesRegex(ValueError, 'Linked'):
            self.plan()
        self.assertEqual(list(outside.iterdir()), [])

    def test_native_hardlinked_target_rejected(self):
        target = self.root / self.directory / '000000.png'
        try:
            os.link(target, self.root / 'hardlinked.png')
        except OSError as exc:
            self.skipTest('Native hardlink unavailable: ' + str(exc))
        with self.assertRaisesRegex(ValueError, 'single-linked'):
            self.plan()

    def test_mock_reparse_and_hardlink_checks(self):
        import types
        target = self.root / self.directory / '000000.png'
        real = target.lstat()
        fields = dict(st_mode=real.st_mode, st_nlink=2, st_size=real.st_size,
                      st_mtime_ns=real.st_mtime_ns, st_dev=real.st_dev, st_ino=real.st_ino)
        with patch.object(Path, 'lstat', return_value=types.SimpleNamespace(**fields)):
            with self.assertRaises(ValueError):
                s.identity(target, target=True)
        self.assertTrue(s.linked(types.SimpleNamespace(st_mode=real.st_mode, st_file_attributes=1024)))


if __name__ == '__main__':
    unittest.main()
