"""Tiny real CIFAR decode/cache/reference roundtrips, no network or GPU."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import re
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.cifar10_sra_scratch20k import data

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('cifar_scratch_local_download',
    ROOT/'scripts/prepare_cifar10_sra_scratch20k_data.py')
DOWNLOAD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DOWNLOAD)


class CifarScratchDataTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix='cifar_scratch_data_',dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rng = np.random.default_rng(160)
        self.images = rng.integers(0,256,size=(10,32,32,3),dtype=np.uint8)
        self.labels = np.arange(10,dtype=np.int64)

    def test_real_tiny_decode_writer_reference_and_inspection_roundtrip(self):
        blobs = {}
        for index,name in enumerate(data.TRAIN_FILES):
            values = self.images[2*index:2*index+2].transpose(0,3,1,2).reshape(2,3072)
            blobs[name] = pickle.dumps(dict(data=values,labels=self.labels[2*index:2*index+2].tolist()),protocol=2)
        images,labels = data._decode_training_batches(blobs,expected_count=10)
        np.testing.assert_array_equal(images,self.images)
        np.testing.assert_array_equal(labels,self.labels)
        folder = self.root/'ready';folder.mkdir()
        receipt = data._write_canonical(folder,images,labels,dict(fixture=True),expected_count=10)
        actual_images,actual_labels,actual_receipt = data._inspect_canonical(folder,expected_count=10)
        self.assertEqual(receipt,actual_receipt)
        self.assertIsInstance(actual_images,np.memmap)
        np.testing.assert_array_equal(actual_images,self.images)
        np.testing.assert_array_equal(actual_labels,self.labels)
        self.assertEqual(receipt['split'],'train')
        self.assertEqual(set(receipt['files']),set(data.FILES))

    def test_float_nchw_cache_roundtrips_to_exact_original_rgb8(self):
        normalized = self.images.astype(np.float32)/127.5-1.
        images,labels = data._canonical_arrays(normalized.transpose(0,3,1,2),self.labels,10)
        np.testing.assert_array_equal(images,self.images)
        self.assertEqual(images.dtype,np.uint8)
        self.assertEqual(labels.dtype,np.int64)
        half = normalized.astype(np.float16)
        np.testing.assert_array_equal(data._canonical_arrays(half,self.labels,10)[0],self.images)

    def test_invalid_shape_class_balance_dtype_and_quantization_are_rejected(self):
        cases = [
            (self.images[:9],self.labels[:9]),
            (self.images,self.labels.astype(np.float32)),
            (self.images,np.zeros(10,dtype=np.int64)),
            (self.images.astype(np.int16),self.labels),
            (np.zeros_like(self.images,dtype=np.float32),self.labels),
            (np.full_like(self.images,np.nan,dtype=np.float32),self.labels),
        ]
        for images,labels in cases:
            with self.subTest(shape=images.shape,dtype=images.dtype),self.assertRaises(ValueError):
                data._canonical_arrays(images,labels,10)
        with self.assertRaises(ValueError):
            data._canonical_arrays(self.images,np.arange(1,11,dtype=np.int64),10)

    def test_discovery_order_and_missing_upload_path(self):
        with self.assertRaisesRegex(FileNotFoundError,'MISSING_CIFAR10_DATA.*cifar-10-python.tar.gz'):
            data.discover(self.root)
        raw = self.root/'datasets/cifar10/cifar-10-batches-py';raw.mkdir(parents=True)
        for name in data.TRAIN_FILES:(raw/name).touch()
        self.assertEqual(data.discover(self.root),raw)
        archive = self.root/'data'/data.ARCHIVE_NAME;archive.parent.mkdir();archive.touch()
        self.assertEqual(data.discover(self.root),archive)

    def test_bad_archive_identity_never_deserializes_pickle(self):
        archive = self.root/data.ARCHIVE_NAME;archive.write_bytes(b'not official data')
        with patch.object(data.pickle,'load') as load,self.assertRaisesRegex(ValueError,'no pickle was loaded'):
            data._load_source(archive)
        load.assert_not_called()

    def test_raw_batches_all_verified_before_any_deserialization(self):
        for name in data.TRAIN_FILES:(self.root/name).write_bytes(b'not official')
        with patch.object(data.pickle,'load') as load,self.assertRaisesRegex(ValueError,'identity mismatch'):
            data._load_source(self.root)
        load.assert_not_called()

    def archive(self,members):
        value = io.BytesIO()
        with tarfile.open(fileobj=value,mode='w:gz') as archive:
            for name,kind in members:
                item = tarfile.TarInfo(name)
                if kind=='link':item.type=tarfile.SYMTYPE;item.linkname='/outside'
                elif kind=='directory':item.type=tarfile.DIRTYPE
                else:item.size=1
                archive.addfile(item,io.BytesIO(b'x') if item.isfile() else None)
        value.seek(0)
        return tarfile.open(fileobj=value,mode='r:gz')

    def test_tar_members_reject_duplicate_escape_symlink_and_windows_paths(self):
        bad = [
            [('same','file'),('same','file')],
            [('../escape','file')], [('/absolute','file')], [('cifar/link','link')],
            [('C:/temp/file','file')], [('a\\b','file')],
        ]
        for members in bad:
            with self.subTest(members=members),self.archive(members) as archive,self.assertRaises(ValueError):
                data._safe_tar_members(archive)
        with self.archive([('cifar','directory'),('cifar/one','file')]) as archive:
            self.assertEqual(len(data._safe_tar_members(archive)),2)

    def test_prepared_cache_is_source_independent_and_refuses_partial_overwrite(self):
        folder = self.root/data.CACHE;folder.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'Incomplete canonical'):
            data.prepare(self.root)
        # Production wrappers never accept a tiny training split.
        data._write_canonical(folder,self.images,self.labels,dict(path='no-longer-present'),expected_count=10)
        with self.assertRaisesRegex(ValueError,'protocol/signature'):
            data.inspect(self.root)
        with patch.object(data,'inspect',return_value=(self.images,self.labels,{'already':'valid'})) as inspect:
            self.assertEqual(data.prepare(self.root,source=self.root/'missing'),{'already':'valid'})
            inspect.assert_called_once_with(self.root.resolve())

    def test_metadata_and_pixel_tampering_fail_inspection(self):
        folder = self.root/'ready';folder.mkdir()
        good = data._write_canonical(folder,self.images,self.labels,dict(fixture=True),10)
        altered = copy.deepcopy(good);altered['split']='test'
        data.atomic_json(folder/'DATA.json',altered)
        with self.assertRaisesRegex(ValueError,'protocol/signature'):
            data._inspect_canonical(folder,10)
        data.atomic_json(folder/'DATA.json',good)
        changed = self.images.copy();changed[0,0,0,0]^=1
        np.save(folder/'images.npy',changed)
        with self.assertRaisesRegex(ValueError,'file missing/changed'):
            data._inspect_canonical(folder,10)

    def test_same_reference_required_even_if_recertified_file_hash(self):
        folder = self.root/'ready';folder.mkdir()
        good = data._write_canonical(folder,self.images,self.labels,dict(fixture=True),10)
        swapped = self.images[::-1].copy()
        np.savez(folder/'reference_train_50k.npz',swapped)
        name='reference_train_50k.npz'
        good['files'][name] = dict(bytes=(folder/name).stat().st_size,sha256=data.sha256(folder/name))
        good['signature'] = data.signature({k:v for k,v in good.items() if k!='signature'})
        data.atomic_json(folder/'DATA.json',good)
        with self.assertRaisesRegex(ValueError,'same unaugmented training pixels'):
            data._inspect_canonical(folder,10)

    def test_local_parallel_ranges_resume_prefix_and_assemble_in_byte_order(self):
        whole=b'abcdefghijklmnop'
        partial=self.root/'cifar.tar.gz.download';partial.write_bytes(whole[:3])
        requests=[]
        class Response(io.BytesIO):
            status=206
            def __init__(self,start,end):
                super().__init__(whole[start:end+1])
                self.headers={'Content-Range':f'bytes {start}-{end}/{len(whole)}',
                              'Content-Length':str(end-start+1)}
        def open_range(request,timeout):
            start,end=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',request.get_header('Range')).groups())
            requests.append((start,end))
            return Response(start,end)
        with patch.object(DOWNLOAD.urllib.request,'urlopen',side_effect=open_range):
            DOWNLOAD._download_ranges(partial,workers=4,total=len(whole),part_bytes=4)
        self.assertEqual(partial.read_bytes(),whole)
        self.assertEqual(sorted(requests),[(3,6),(7,10),(11,14),(15,15)])

    def test_local_range_rejects_wrong_response_before_touching_partial(self):
        class Response(io.BytesIO):
            status=200
            headers={'Content-Length':'4'}
        with patch.object(DOWNLOAD.urllib.request,'urlopen',return_value=Response(b'xxxx')),\
                self.assertRaisesRegex(ValueError,'exact requested byte range'):
            DOWNLOAD._fetch_part(2,5,self.root,total=8)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_local_range_resumes_one_incomplete_part(self):
        target=self.root/'part_000000002_000000005.partial';target.write_bytes(b'cd')
        class Response(io.BytesIO):
            status=206
            headers={'Content-Range':'bytes 4-5/8','Content-Length':'2'}
        with patch.object(DOWNLOAD.urllib.request,'urlopen',return_value=Response(b'ef')) as opened:
            path=DOWNLOAD._fetch_part(2,5,self.root,total=8)
        self.assertEqual(path.read_bytes(),b'cdef')
        self.assertEqual(opened.call_args[0][0].get_header('Range'),'bytes=4-5')

    def test_local_download_preserves_wrong_existing_output_without_network(self):
        target=self.root/'cifar.tar.gz';target.write_bytes(b'existing-user-file')
        with patch.object(DOWNLOAD.urllib.request,'urlopen') as opened,\
                self.assertRaisesRegex(ValueError,'retained without overwrite'):
            DOWNLOAD.download(target)
        opened.assert_not_called()
        self.assertEqual(target.read_bytes(),b'existing-user-file')

    def test_local_range_connection_limit_is_enforced_without_network(self):
        for workers in (0,5,True,1.5):
            with self.subTest(workers=workers),patch.object(DOWNLOAD.urllib.request,'urlopen') as opened,\
                    self.assertRaisesRegex(ValueError,'between1 and4'):
                DOWNLOAD._download_ranges(self.root/'download',workers=workers,total=8)
            opened.assert_not_called()


if __name__=='__main__':
    unittest.main()
