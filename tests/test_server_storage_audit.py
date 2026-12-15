import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.audit_server_storage import Advisor, MAIN_RUNS, ORIGINAL_RUNS, audit


class StorageAuditTests(unittest.TestCase):
    def test_required_data_and_original_trajectory_protected(self):
        with tempfile.TemporaryDirectory() as d:
            a = Advisor(Path(d))
            self.assertEqual(a.classify(Path('data/smoke/checkpoints/0010000.pt'), 50)[0], 'KEEP_REQUIRED')
            self.assertEqual(a.classify(Path('pretrained/tmp/a.pt'), 50)[0], 'KEEP_REQUIRED')
            p = Path('results') / ORIGINAL_RUNS[0] / 'checkpoints/0010000.pt'
            self.assertEqual(a.classify(p, 50)[0], 'KEEP_TRAJECTORY')
            self.assertEqual(a.classify(Path('paper-workspace/figures/000000.png'),50)[0], 'KEEP_SOURCE_EVIDENCE')

    def test_intermediate_requires_nonempty_final(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = Path('results') / MAIN_RUNS[0] / 'checkpoints/0010000.pt'
            self.assertEqual(Advisor(root).classify(p, 1)[0], 'KEEP_RECOVERY')
            final = root / 'results' / MAIN_RUNS[0] / 'checkpoint_final.pt'
            final.parent.mkdir(parents=True)
            final.write_bytes(b'not-loaded-as-torch')
            self.assertEqual(Advisor(root).classify(p, 1)[0], 'CANDIDATE_AFTER_BACKUP')
            self.assertEqual(Advisor(root).classify(final.relative_to(root),1)[0], 'KEEP_FINAL_MODEL')
            self.assertEqual(Advisor(root).classify(Path('results/unknown/checkpoints/0010000.pt'),1)[0], 'REVIEW_MODEL')

    def make_samples(self, root, n=2):
        directory = root / 'results/eval_demo/samples_demo'
        directory.mkdir(parents=True)
        (directory/'000000.png').write_bytes(b'fake-image-not-opened')
        header = repr({'descr':'|u1', 'fortran_order':False, 'shape':(n,1,1,3)}).encode()+b'\n'
        payload = b'\x93NUMPY\x01\x00' + struct.pack('<H',len(header)) + header + bytes(n*3)
        with zipfile.ZipFile(directory.with_name('samples_demo.npz'),'w') as z:
            z.writestr('arr_0.npy',payload)
        metric = directory.with_name('samples_demo.places365_val_adm_metrics.json')
        metric.write_text(json.dumps(dict(sample_npz='/server/samples_demo.npz',num_samples=n,fid=8.,sfid=10.,inception_score=14.)))
        return directory, metric

    def test_png_requires_matching_complete_sample_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder, metric = self.make_samples(root)
            rel = (folder/'000000.png').relative_to(root)
            self.assertEqual(Advisor(root).classify(rel, 4)[0], 'CANDIDATE_AFTER_BACKUP')
            m = json.loads(metric.read_text()); m['num_samples'] = 99
            metric.write_text(json.dumps(m))
            self.assertEqual(Advisor(root).classify(rel, 4)[0], 'REVIEW_SAMPLES')
            metric.unlink()
            self.assertEqual(Advisor(root).classify(rel, 4)[0], 'REVIEW_SAMPLES')

    def test_full_scan_outputs_report_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_samples(root)
            p = root / 'results' / MAIN_RUNS[0]
            (p/'checkpoints').mkdir(parents=True)
            (p/'checkpoint_final.pt').write_bytes(b'final')
            (p/'checkpoints/0010000.pt').write_bytes(b'intermediate')
            before = {str(x.relative_to(root)):x.read_bytes() for x in root.rglob('*') if x.is_file()}
            with patch('scripts.audit_server_storage.job_snapshot', return_value={'status':'test'}):
                result, archive = audit(root)
                second, _ = audit(root)
            self.assertEqual(result['scan_status'], 'COMPLETE_INVENTORY')
            self.assertEqual(result['files'], len(before))
            self.assertEqual(second['files'], result['files'])
            self.assertTrue(archive.is_file())
            for rel, content in before.items():
                self.assertEqual((root/rel).read_bytes(),content)
            inv = next((root/'storage_audits').glob('*/inventory.csv.gz'))
            with gzip.open(inv,'rt') as f:
                self.assertIn('KEEP_FINAL_MODEL',f.read())


if __name__ == '__main__':
    unittest.main()
