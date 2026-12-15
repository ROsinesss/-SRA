import datetime as dt
import gzip
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.cleanup_storage_verified import (archive_pass, safe, verify_pixels,
    run_cleanup, recover, retire, fingerprint)


class CleanupTests(unittest.TestCase):
    def fixture(self, root):
        from PIL import Image
        import numpy as np
        paths = {'results/places365_main_baseline_seed1/checkpoints/0010000.pt': b'model bytes',
                 'results/places365_main_baseline_seed1/checkpoint_final.pt': b'final bytes',
                 'data/keep.bin': b'data must survive',
                 'scripts/audit_server_storage.py': b'# original audit tool\n'}
        for rel, value in paths.items():
            p = root/rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(value)
        png = root/'results/eval_test/samples_test/000000.png'
        png.parent.mkdir(parents=True)
        Image.new('RGB', (2, 2), (1, 2, 3)).save(png)
        npz = root/'results/eval_test/samples_test.npz'
        np.savez(npz, np.full((1, 2, 2, 3), [1, 2, 3], dtype=np.uint8))
        def row(p):
            s = p.stat()
            return dict(path=p.relative_to(root).as_posix(), logical_bytes=s.st_size,
                        mtime_utc=dt.datetime.fromtimestamp(s.st_mtime, dt.timezone.utc).isoformat())
        model = row(root/next(iter(paths)))
        model['evidence'] = 'results/places365_main_baseline_seed1/checkpoint_final.pt'
        pngrow = dict(row(png), evidence=npz.relative_to(root).as_posix())
        files = [row(root/p) for p in paths]+[row(npz)]
        plan = dict(server_root=str(root), source_audit='test', delete=[model, pngrow],
                    preserve=[dict(r, strict_size=(r['path'] != 'scripts/audit_server_storage.py'))
                              for r in files if r['path'] != model['path']], backup_files=files)
        backup = root/'storage_backup_all_test'
        backup.mkdir()
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w:gz') as t:
            for r in files:
                t.add(root/r['path'], arcname=r['path'])
        raw = buffer.getvalue()
        volumes = []
        for i, start in enumerate(range(0, len(raw), 100)):
            name = 'project_backup.tar.gz.part-%04d' % i
            (backup/name).write_bytes(raw[start:start+100])
            volumes.append(dict(name=name, bytes=len(raw[start:start+100])))
        (backup/'BACKUP_COMPLETE.json').write_text(json.dumps(dict(volumes=volumes,
            volume_count=len(volumes), max_volume_bytes=100)))
        (backup/'backup_manifest.json').write_text(json.dumps(dict(server_root=str(root), source_audit='test', files=files)))
        pp = root/'plan.gz'
        with gzip.open(pp, 'wt', encoding='utf-8') as f:
            json.dump(plan, f)
        return plan, pp, backup, png

    @patch('scripts.cleanup_storage_verified.idle')
    def test_clean_recover_and_preserve(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            before = {r['path']: (root/r['path']).read_bytes() for r in plan['preserve']}
            run_cleanup(root, pp, None)
            report = next(root.glob('storage_cleanup_reports/*/report.json'))
            self.assertEqual(json.loads(report.read_text())['status'], 'CLEANUP_VERIFIED_BACKUP_RETAINED')
            self.assertFalse(png.exists())
            self.assertTrue((backup/'project_backup.tar.gz.part-0000').exists())
            for rel, content in before.items():
                self.assertEqual((root/rel).read_bytes(), content)
            recover(root, pp, report)
            self.assertTrue(png.exists())
            self.assertEqual((root/plan['delete'][0]['path']).read_bytes(), b'model bytes')

    @patch('scripts.cleanup_storage_verified.idle')
    def test_changed_protected_file_blocks_retirement(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            run_cleanup(root, pp, None)
            report = next(root.glob('storage_cleanup_reports/*/report.json'))
            (root/'data/keep.bin').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                retire(root, pp, report, 'DELETE_LAST_INTERMEDIATE_CHECKPOINT_BACKUP')
            self.assertTrue((backup/'project_backup.tar.gz.part-0000').exists())

    @patch('scripts.cleanup_storage_verified.idle')
    def test_explicit_retirement(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            run_cleanup(root, pp, None)
            report = next(root.glob('storage_cleanup_reports/*/report.json'))
            with self.assertRaises(ValueError):
                retire(root, pp, report, None)
            retire(root, pp, report, 'DELETE_LAST_INTERMEDIATE_CHECKPOINT_BACKUP')
            self.assertEqual(list(backup.glob('project_backup.tar.gz.part-*')), [])
            self.assertTrue((root/'data/keep.bin').exists())

    @patch('scripts.cleanup_storage_verified.idle')
    def test_broken_backup_blocks_all_deletion(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            p = backup/'project_backup.tar.gz.part-0000'
            content = bytearray(p.read_bytes())
            content[0] ^= 255
            p.write_bytes(content)
            with self.assertRaises((OSError, ValueError, EOFError)):
                run_cleanup(root, pp, None)
            self.assertTrue(png.exists())
            self.assertTrue((root/plan['delete'][0]['path']).exists())

    def test_path_escape_and_pixels(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            for rel in ['../bad', '/bad', 'a/../bad', 'a\\bad', 'C:/bad']:
                with self.assertRaises(ValueError):
                    safe(root, rel)
            self.assertEqual(verify_pixels(root, plan['delete']), 1)
            Image.new('RGB', (2, 2), (9, 9, 9)).save(png)
            s = png.stat()
            plan['delete'][1].update(logical_bytes=s.st_size,
                mtime_utc=dt.datetime.fromtimestamp(s.st_mtime, dt.timezone.utc).isoformat())
            with self.assertRaisesRegex(ValueError, 'exact RGB'):
                verify_pixels(root, plan['delete'])

    @patch('scripts.cleanup_storage_verified.idle')
    def test_missing_volume_blocks_all_deletion(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            (backup/'project_backup.tar.gz.part-0001').unlink()
            with self.assertRaises(FileNotFoundError):
                run_cleanup(root, pp, None)
            self.assertTrue(png.exists())
            self.assertTrue((root/plan['delete'][0]['path']).exists())

    @patch('scripts.cleanup_storage_verified.idle')
    def test_interrupted_deletion_recover(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            original = Path.unlink
            def interrupt_on_png(path, *args, **kwargs):
                if path == png:
                    raise OSError('simulated interruption')
                return original(path, *args, **kwargs)
            with patch.object(Path, 'unlink', interrupt_on_png):
                with self.assertRaisesRegex(OSError, 'interruption'):
                    run_cleanup(root, pp, None)
            report = next(root.glob('storage_cleanup_reports/*/report.json'))
            self.assertEqual(json.loads(report.read_text())['status'], 'FAILED_BACKUP_RETAINED')
            self.assertFalse((root/plan['delete'][0]['path']).exists())
            recover(root, pp, report)
            self.assertEqual((root/plan['delete'][0]['path']).read_bytes(), b'model bytes')
            self.assertTrue(png.exists())

    def test_gzip_crc_trailer_is_checked(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            parts = sorted(backup.glob('project_backup.tar.gz.part-*'))
            content = bytearray(b''.join(p.read_bytes() for p in parts))
            content[-8] ^= 255
            corrupt = root/'corrupt.gz'
            corrupt.write_bytes(content)
            with self.assertRaises((OSError, EOFError)):
                archive_pass([corrupt], {r['path']: r for r in plan['backup_files']})

    @patch('scripts.cleanup_storage_verified.idle')
    def test_reuploaded_audit_tool_preserves_current_version(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            tool = root/'scripts/audit_server_storage.py'
            tool.write_bytes(b'# reuploaded current audit tool, different size\n')
            before = tool.read_bytes()
            run_cleanup(root, pp, None)
            report = next(root.glob('storage_cleanup_reports/*/report.json'))
            state = json.loads(report.read_text())
            self.assertEqual(state['refreshed_preserved_files'], ['scripts/audit_server_storage.py'])
            self.assertEqual(tool.read_bytes(), before)
            self.assertEqual(state['status'], 'CLEANUP_VERIFIED_BACKUP_RETAINED')

    @patch('scripts.cleanup_storage_verified.idle')
    def test_changed_checkpoint_still_blocks_deletion(self, idle):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan, pp, backup, png = self.fixture(root)
            target = root/plan['delete'][0]['path']
            target.write_bytes(b'changed checkpoint')
            with self.assertRaisesRegex(ValueError, 'Audited cleanup source changed'):
                run_cleanup(root, pp, None)
            self.assertTrue(target.exists())
            self.assertTrue(png.exists())


if __name__ == '__main__':
    unittest.main()
