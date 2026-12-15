import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from scripts.backup_storage_selection import batches, pack, verify


class BackupSelectionTests(unittest.TestCase):
    def fixture(self,root):
        f=root/'results/run/checkpoint_final.pt'
        f.parent.mkdir(parents=True)
        f.write_bytes(b'plain test bytes, never unpickled')
        row=dict(path=f.relative_to(root).as_posix(),logical_bytes=f.stat().st_size,
            mtime_utc=dt.datetime.fromtimestamp(f.stat().st_mtime,dt.timezone.utc).isoformat(),
            decision='KEEP_FINAL_MODEL')
        return f,dict(server_root=str(root),source_audit='test.tar.gz',files=[row])

    def test_pack_verify_without_touching_source_or_extracting(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            src,plan=self.fixture(root)
            before=src.read_bytes()
            archive=pack(plan,'critical',1,4,root)
            receipt=verify(archive,plan,root/'receipts')
            self.assertEqual(src.read_bytes(),before)
            self.assertEqual(json.loads(receipt.read_text())['files'],1)

    def test_modified_source_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            src,plan=self.fixture(root)
            src.write_bytes(b'changed-size')
            with self.assertRaises(ValueError):
                pack(plan,'critical',1,4,root)

    def test_nested_download_zip_stream_verification(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            src,plan=self.fixture(root)
            archive=pack(plan,'critical',1,4,root)
            wrapper=root/'download.zip'
            with zipfile.ZipFile(wrapper,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.write(archive,arcname=archive.name)
            receipt=verify(wrapper,plan,root/'receipts',archive.name)
            self.assertEqual(json.loads(receipt.read_text())['zip_member'],archive.name)
            with self.assertRaises(ValueError):
                verify(wrapper,plan,root/'receipts','nonexistent.tar.gz')

    def test_wrong_plan_and_truncated_archive_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            src,plan=self.fixture(root)
            archive=pack(plan,'critical',1,4,root)
            wrong=dict(plan,source_audit='wrong')
            with self.assertRaises(ValueError):
                verify(archive,wrong,root/'receipts')
            content=archive.read_bytes()
            archive.write_bytes(content[:len(content)//2])
            with self.assertRaises((EOFError, OSError, ValueError)):
                verify(archive,plan,root/'receipts')


if __name__=='__main__':
    unittest.main()
