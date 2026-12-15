"""Offline CIFAR-10 discovery and canonical RGB training/reference preparation.

Only verified official pickle files are deserialized. This module never opens a
network connection; downloading is a separate, local-machine-only CLI action.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import tarfile
import tempfile

import numpy as np

from experiments.cifar10_sra_scratch20k.protocol import atomic_json, inside, sha256, signature

ARCHIVE_NAME = 'cifar-10-python.tar.gz'
ARCHIVE_MD5 = 'c58f30108f718f92721af3b95e74349a'
TRAIN_FILES = {
    'data_batch_1': 'c99cafc152244af753f735de768cd75f',
    'data_batch_2': 'd4bba439e000b95fd0a9bffe97cbabec',
    'data_batch_3': '54ebc095f3ab1f0389bbae665268c751',
    'data_batch_4': '634d18415352ddfa80567beed471001a',
    'data_batch_5': '482c414d41f54cd18b22e5b47cb7c3cb',
}
CACHE = Path('data/cifar10_sra_scratch20k')
FILES = ('images.npy', 'labels.npy', 'reference_train_50k.npz')


def _md5(path):
    value = hashlib.md5()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def candidates(root):
    root = Path(root).resolve()
    return [root/'data'/ARCHIVE_NAME,
            root/'datasets/cifar10/cifar-10-batches-py',
            root/'datasets/cifar-10-batches-py',
            root/'data/cifar10_pixels_32',
            root/'datasets/cifar10'/ARCHIVE_NAME]


def discover(root):
    """Find one complete supported source without walking the whole filesystem."""
    for path in candidates(root):
        if path.is_file():
            return path
        if path.is_dir() and (all((path/n).is_file() for n in TRAIN_FILES)
                or all((path/n).is_file() for n in ('images.npy','labels.npy'))):
            return path
    target = Path(root).resolve()/'data'/ARCHIVE_NAME
    raise FileNotFoundError(
        'MISSING_CIFAR10_DATA: no complete supported local CIFAR-10 source. '
        'The server is offline; upload cifar-10-python.tar.gz to '+str(target)+
        ' (or reuse a complete raw/cache directory), then rerun prepare.')


def _canonical_arrays(images, labels, expected_count=50000):
    """Validate one non-augmented training split and convert losslessly to RGB8."""
    images, labels = np.asarray(images), np.asarray(labels)
    if (isinstance(expected_count,bool) or not isinstance(expected_count,int)
            or expected_count < 10 or expected_count % 10):
        raise ValueError('expected_count must be a positive multiple of10')
    if images.shape == (expected_count,3,32,32):
        images = images.transpose(0,2,3,1)
    if images.shape != (expected_count,32,32,3):
        raise ValueError('Expected CIFAR train images[N,32,32,3], got '+str(images.shape))
    if images.dtype == np.uint8:
        canonical = np.ascontiguousarray(images)
    elif images.dtype.kind == 'f':
        if (not np.isfinite(images).all() or float(images.min()) < -1.000001
                or float(images.max()) > 1.000001):
            raise ValueError('Floating cached pixels must be finite and normalized to[-1,1]')
        integer = np.rint((images.astype(np.float64)+1.)*127.5)
        if float(integer.min()) < 0 or float(integer.max()) > 255:
            raise ValueError('Invalid normalized RGB range')
        canonical = np.ascontiguousarray(integer.astype(np.uint8))
        reconstructed = canonical.astype(np.float64)/127.5-1.
        tolerance = max(2e-6,float(np.finfo(images.dtype).eps)*.6)
        if not np.allclose(images,reconstructed,rtol=0.,atol=tolerance):
            raise ValueError('Cached floating images do not round-trip to original RGB8 pixels; refusing quantization')
    else:
        raise ValueError('Only uint8 or exact normalized floating RGB cache is supported')
    if labels.shape != (expected_count,) or labels.dtype.kind not in 'iu':
        raise ValueError('Expected integer CIFAR labels[N]')
    labels = np.ascontiguousarray(labels.astype(np.int64))
    if labels.min() < 0 or labels.max() > 9:
        raise ValueError('CIFAR labels must be in0..9')
    if not np.array_equal(np.bincount(labels,minlength=10),np.full(10,expected_count//10)):
        raise ValueError('Expected balanced CIFAR training split; each class must have5000 images')
    return canonical,labels


def _decode_training_batches(blobs,expected_count=50000):
    arrays,labels = [],[]
    batch_count = expected_count//len(TRAIN_FILES)
    for name in TRAIN_FILES:
        payload = pickle.load(io.BytesIO(blobs[name]),encoding='latin1')
        if not isinstance(payload,dict):
            raise ValueError('Invalid official batch: '+name)
        value = payload.get('data',payload.get(b'data'))
        target = payload.get('labels',payload.get(b'labels'))
        value,target = np.asarray(value),np.asarray(target)
        if value.shape != (batch_count,3072) or value.dtype != np.uint8 or target.shape != (batch_count,):
            raise ValueError('Official CIFAR batch has unexpected shape or dtype: '+name)
        arrays.append(value.reshape(batch_count,3,32,32).transpose(0,2,3,1))
        labels.append(target)
    return _canonical_arrays(np.concatenate(arrays),np.concatenate(labels),expected_count)


def _safe_tar_members(archive):
    members = archive.getmembers()
    if len(members) != len({m.name for m in members}):
        raise ValueError('Duplicate CIFAR archive member')
    for member in members:
        pure = PurePosixPath(member.name)
        if (pure.is_absolute() or '..' in pure.parts or '\\' in member.name or ':' in member.name
                or not (member.isfile() or member.isdir())):
            raise ValueError('Unsafe CIFAR archive member: '+member.name)
        if member.isfile() and member.size > 64*1024*1024:
            raise ValueError('Oversized CIFAR archive member: '+member.name)
    return members


def _load_source(source):
    source = Path(source).resolve()
    if source.is_file():
        if _md5(source) != ARCHIVE_MD5:
            raise ValueError('Official CIFAR archive identity mismatch; no pickle was loaded: '+str(source))
        with tarfile.open(source,'r:gz') as archive:
            members = _safe_tar_members(archive)
            available = {m.name:m for m in members if m.isfile()}
            blobs = {}
            for name,digest in TRAIN_FILES.items():
                key = 'cifar-10-batches-py/'+name
                if key not in available:
                    raise ValueError('Missing official CIFAR training batch: '+key)
                value = archive.extractfile(available[key]).read()
                if hashlib.md5(value).hexdigest() != digest:
                    raise ValueError('Official CIFAR training batch identity mismatch: '+name)
                blobs[name] = value
        images,labels = _decode_training_batches(blobs)
        return images,labels,dict(kind='official_archive',md5=ARCHIVE_MD5)
    if source.is_dir() and all((source/n).is_file() for n in TRAIN_FILES):
        # Verify all five before deserializing even the first pickle.
        for name,digest in TRAIN_FILES.items():
            if (source/name).is_symlink() or _md5(source/name) != digest:
                raise ValueError('Official CIFAR raw training batch identity mismatch: '+name)
        blobs = {name:(source/name).read_bytes() for name in TRAIN_FILES}
        images,labels = _decode_training_batches(blobs)
        return images,labels,dict(kind='official_raw_training_batches',batch_md5=dict(TRAIN_FILES))
    if source.is_dir() and all((source/n).is_file() for n in ('images.npy','labels.npy')):
        if any((source/n).is_symlink() for n in ('images.npy','labels.npy')):
            raise ValueError('Symlinked cache source is not allowed')
        images = np.load(source/'images.npy',mmap_mode='r',allow_pickle=False)
        labels = np.load(source/'labels.npy',mmap_mode='r',allow_pickle=False)
        old_shape,old_dtype = list(images.shape),str(images.dtype)
        images,labels = _canonical_arrays(images,labels)
        return images,labels,dict(kind='existing_balanced_training_pixel_cache',
            original_shape=old_shape,original_dtype=old_dtype,
            files={n:dict(bytes=(source/n).stat().st_size,sha256=sha256(source/n))
                   for n in ('images.npy','labels.npy')},
            provenance='Validated shape/pixel roundtrip/class balance; not independently certified as official original pixel order')
    raise FileNotFoundError('Incomplete or unsupported CIFAR source: '+str(source))


def _write_canonical(folder,images,labels,source_receipt,expected_count=50000):
    """Shared writer used by actual prepare and tiny real-pipeline fixtures."""
    folder = Path(folder)
    images,labels = _canonical_arrays(images,labels,expected_count)
    np.save(folder/'images.npy',images,allow_pickle=False)
    np.save(folder/'labels.npy',labels,allow_pickle=False)
    np.savez(folder/'reference_train_50k.npz',images)
    value = dict(version=1,status='READY',dataset='CIFAR-10',split='train',count=expected_count,
        image_shape=[expected_count,32,32,3],image_dtype='uint8',label_dtype='int64',
        class_counts=np.bincount(labels,minlength=10).tolist(),reference='CIFAR-10 training images only; no test images',
        training_normalization='RGB8 /127.5 -1, performed by the training input adapter',
        source=source_receipt,
        files={n:dict(bytes=(folder/n).stat().st_size,sha256=sha256(folder/n)) for n in FILES})
    value['signature'] = signature(value)
    atomic_json(folder/'DATA.json',value)
    return value


def _inspect_canonical(folder,expected_count=50000):
    folder = Path(folder).resolve()
    metadata = folder/'DATA.json'
    if not metadata.is_file():
        raise FileNotFoundError('Canonical CIFAR DATA.json is missing; run offline prepare')
    value = json.loads(metadata.read_bytes())
    unsigned = {k:v for k,v in value.items() if k!='signature'}
    if (value.get('signature') != signature(unsigned) or value.get('version') != 1
            or value.get('status') != 'READY' or value.get('dataset') != 'CIFAR-10'
            or value.get('split') != 'train' or value.get('count') != expected_count
            or value.get('image_shape') != [expected_count,32,32,3]
            or value.get('image_dtype') != 'uint8' or value.get('label_dtype') != 'int64'
            or value.get('class_counts') != [expected_count//10]*10
            or set(value.get('files',{})) != set(FILES)):
        raise ValueError('Canonical CIFAR data protocol/signature changed')
    for name,receipt in value['files'].items():
        path = inside(folder/name,folder)
        if (not path.is_file() or path.stat().st_size != receipt['bytes']
                or sha256(path) != receipt['sha256']):
            raise ValueError('Canonical CIFAR file missing/changed: '+name)
    images = np.load(folder/'images.npy',mmap_mode='r',allow_pickle=False)
    labels = np.load(folder/'labels.npy',mmap_mode='r',allow_pickle=False)
    if images.dtype != np.uint8 or labels.dtype != np.int64:
        raise ValueError('Canonical cache must retain uint8/int64 dtypes')
    _canonical_arrays(images,labels,expected_count)
    with np.load(folder/'reference_train_50k.npz',allow_pickle=False) as reference:
        if reference.files != ['arr_0'] or not np.array_equal(reference['arr_0'],images):
            raise ValueError('CIFAR reference must contain the same unaugmented training pixels')
    return images,labels,value


def inspect(root):
    """Validate prepared train pixels/reference; original source may be absent."""
    root = Path(root).resolve()
    folder = inside(root/CACHE,root/'data')
    return _inspect_canonical(folder)


def prepare(root,source=None):
    """Idempotent offline preparation; never overwrite an incomplete cache."""
    root = Path(root).resolve()
    folder = inside(root/CACHE,root/'data')
    if (folder/'DATA.json').is_file():
        return inspect(root)[2]
    if folder.exists():
        raise ValueError('Incomplete canonical CIFAR cache retained at '+str(folder)+
            '; inspect/rename it before retrying. Existing files are never overwritten.')
    if source is None:
        chosen = discover(root)
    else:
        source = Path(source)
        chosen = (source if source.is_absolute() else root/source).resolve()
    images,labels,receipt = _load_source(chosen)
    try:
        location = chosen.relative_to(root).as_posix()
    except ValueError:
        location = str(chosen)
    receipt['path'] = location
    folder.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.cifar10_scratch20k_prepare_',dir=folder.parent))
    value = _write_canonical(stage,images,labels,receipt)
    _inspect_canonical(stage)
    # The target never exists before commit; rename will fail instead of
    # merging if another preparation has already installed a complete cache.
    if folder.exists():
        raise FileExistsError('Another preparation created the target; temporary output retained: '+str(stage))
    stage.rename(folder)
    return value

