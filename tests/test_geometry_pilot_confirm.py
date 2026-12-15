import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from scripts.places365_official_sit.run_geometry_pilot_confirm import cleanup, digest, verify_archive, execute


class ResultsOnlyTests(unittest.TestCase):
    def fixture(self, root):
        run = root / 'results/test_run'
        files = ['train/arm/run_metadata.json', 'train/arm/train.jsonl',
                 'eval/arm/DONE.json', 'eval/arm/attempt/adm_metrics.json']
        for rel in files:
            p = run / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('{}')
        cache = root / 'data/places365_geometry_pilot_spc64/DONE.json'
        cache.parent.mkdir(parents=True)
        cache.write_text('{}')
        (run/'eval/arm/DONE.json').write_text(json.dumps({'metrics': str(run/'eval/arm/attempt/adm_metrics.json')}))
        archive = root / 'results/evidence.tar.gz'
        with tarfile.open(archive, 'w:gz') as t:
            for rel in files:
                t.add(run/rel, arcname=str((run/rel).relative_to(root)))
            t.add(cache, arcname='data/paired_cache_manifest.json')
        payload = run/'train/arm/checkpoint_final.pt'
        payload.write_bytes(b'synthetic test checkpoint')
        stat = payload.stat()
        receipt = dict(archive=str(archive.relative_to(root)), archive_digest=digest(archive),
                       cleanup=[dict(path=str(payload.relative_to(root)), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)])
        return run, payload, receipt

    def test_verified_cleanup_is_idempotent_and_preserves_records(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, payload, receipt = self.fixture(root)
            cleanup(root, run, receipt)
            self.assertFalse(payload.exists())
            cleanup(root, run, receipt)
            self.assertTrue((run/'train/arm/run_metadata.json').exists())
            self.assertEqual(json.loads((run/'RESULTS_ONLY.json').read_text())['status'], 'COMPLETE_RESULTS_ONLY')

    def test_corrupt_archive_retains_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, payload, receipt = self.fixture(root)
            (root/receipt['archive']).write_bytes(b'bad')
            with self.assertRaises(ValueError):
                cleanup(root, run, receipt)
            self.assertTrue(payload.exists())

    def test_changed_record_retains_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, payload, receipt = self.fixture(root)
            (run/'train/arm/run_metadata.json').write_text('changed')
            with self.assertRaises(ValueError):
                cleanup(root, run, receipt)
            self.assertTrue(payload.exists())

    def test_escape_or_metadata_deletion_refused(self):
        for bad in ('results/other/checkpoint_final.pt', 'results/test_run/train/arm/run_metadata.json'):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                run, payload, receipt = self.fixture(root)
                receipt['cleanup'][0]['path'] = bad
                with self.assertRaises(ValueError):
                    cleanup(root, run, receipt)
                self.assertTrue(payload.exists())

    def test_wrong_arm_archive_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, payload, receipt = self.fixture(root)
            other = root/'results/other'
            with self.assertRaises(ValueError):
                verify_archive(root, root/receipt['archive'], other)
            self.assertTrue(payload.exists())

    def test_checkpointless_retry_preserves_old_log(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = root/'results/places365_geometry_confirm_v1_seed1_baseline'
            train = run/'train/baseline_layer2_seed1'
            train.mkdir(parents=True)
            (train/'train.jsonl').write_text('partial evidence')
            with patch('scripts.places365_official_sit.run_geometry_pilot_confirm.subprocess.run', side_effect=RuntimeError('stop before real training')):
                with self.assertRaises(RuntimeError):
                    execute(root, 1, 'baseline')
            archived = list(run.glob('interrupted_training_*'))
            self.assertEqual(len(archived), 1)
            self.assertEqual((archived[0]/'train.jsonl').read_text(), 'partial evidence')
            self.assertFalse(train.exists())

if __name__ == '__main__':
    unittest.main()
