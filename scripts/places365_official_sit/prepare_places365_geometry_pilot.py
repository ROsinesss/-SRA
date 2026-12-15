"""Build a small exact-row RGB/latent subset from the original parquet source.

No VAE re-encoding; the original sampled latent rows are copied unchanged.
Run on CPU before GPU experiments. A complete cache is immutable and checked.
"""
from __future__ import annotations
import argparse
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.places365_official_sit.geometry_pilot import atomic_json, balanced_rows, load_paired, sha256
from scripts.places365_official_sit.prepare_places365_parquet_latents import (
    center_crop_arr, image_bytes, import_pyarrow, parquet_files,
)


def prepare(args):
    latent_dir, out = Path(args.latent_dir).resolve(), Path(args.out_dir).resolve()
    cache_meta = json.loads((latent_dir / 'metadata.json').read_text())
    if cache_meta['split'] != 'train':
        raise ValueError('This pilot subset must originate from the train parquet cache')
    source = Path(args.parquet_dir or cache_meta['source']).resolve()
    if source != Path(cache_meta['source']).resolve():
        raise ValueError('Parquet source differs from cache metadata; verify provenance before using a relocated cache')
    config = dict(latent_dir=str(latent_dir), parquet_dir=str(source),
                  samples_per_class=args.samples_per_class, seed=args.seed,
                  cache_metadata_sha256=sha256(latent_dir / 'metadata.json'))
    if out.exists():
        _, previous = load_paired(out, verify_hashes=True)
        if previous['selection'] != config:
            raise ValueError('Existing paired cache has a different selection; choose a new out_dir')
        print('[skip] complete, hash-verified paired cache', out)
        return
    labels = np.load(latent_dir / 'labels.npy', mmap_mode='r')
    latents = np.load(latent_dir / 'latents.npy', mmap_mode='r')
    variants = int(cache_meta['variants'])
    if (cache_meta['image_size'] != 256 or cache_meta['latent_size'] != 32 or
            not np.isclose(cache_meta['vae_scale'], .18215) or
            len(labels) != cache_meta['num_latents'] or latents.shape != (len(labels), 4, 32, 32)):
        raise ValueError('Unexpected source latent protocol or shape')
    originals, rows = balanced_rows(labels, variants, args.samples_per_class, args.seed)
    pq = import_pyarrow()
    shards = parquet_files(source, 'train')
    if sum(pq.ParquetFile(p).metadata.num_rows for p in shards) != cache_meta['num_images']:
        raise ValueError('Parquet row count no longer matches original cache')
    out.parent.mkdir(parents=True, exist_ok=True)
    required = len(rows) * (256 * 256 * 3 + 4 * 32 * 32 * 2) + 1024**3
    if shutil.disk_usage(out.parent).free < required:
        raise RuntimeError(f'Need at least {required / 1024**3:.2f} GiB free')
    out.mkdir()
    np.save(out / 'source_rows.npy', rows)
    np.save(out / 'labels.npy', np.asarray(labels[rows], dtype=np.int64))
    z = np.lib.format.open_memmap(out / 'latents.npy', mode='w+', dtype=np.float16, shape=(len(rows), 4, 32, 32))
    for start in range(0, len(rows), 256):
        z[start:start+256] = latents[rows[start:start+256]]
    z.flush()
    rgb = np.lib.format.open_memmap(out / 'rgb.npy', mode='w+', dtype=np.uint8, shape=(len(rows), 256, 256, 3))
    source_index = pointer = 0
    shard_manifest = []
    for shard in shards:
        shard_manifest.append(dict(name=shard.name, bytes=shard.stat().st_size))
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=128, columns=['image', 'label']):
            ys = np.asarray(batch.column('label').to_pylist(), dtype=np.int64)
            expected = labels[source_index*variants:(source_index+len(ys))*variants:variants]
            if not np.array_equal(ys, expected):
                raise ValueError(f'Parquet/cache label order mismatch at original row {source_index}')
            stop = source_index + len(ys)
            end_pointer = int(np.searchsorted(originals, stop))
            if end_pointer > pointer:
                images = batch.column('image').to_pylist()
                for k in range(pointer, end_pointer):
                    local = int(originals[k] - source_index)
                    with Image.open(io.BytesIO(image_bytes(images[local], source))) as image:
                        crop = np.asarray(center_crop_arr(image, 256))
                    rgb[k*variants] = crop
                    if variants == 2:
                        rgb[k*variants+1] = crop[:, ::-1]
                pointer = end_pointer
            source_index = stop
        print(f'[prepare] {shard.name}: originals {source_index}, selected {pointer}/{len(originals)}', flush=True)
    if source_index != cache_meta['num_images'] or pointer != len(originals):
        raise RuntimeError('Incomplete image traversal')
    rgb.flush()
    del rgb, z
    files = {}
    for name in ('rgb.npy', 'latents.npy', 'labels.npy', 'source_rows.npy'):
        p = out / name
        files[name] = dict(bytes=p.stat().st_size, sha256=sha256(p))
    atomic_json(out / 'DONE.json', dict(schema=1, selection=config, files=files,
        num_rows=len(rows), num_originals=len(originals), variants=variants,
        source_shards=shard_manifest, source_cache_metadata=cache_meta,
        pairing_validation='same original parquet path, complete row count and full label order; original cache has no per-image checksum'))
    print('[done] paired cache:', out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--latent-dir', required=True)
    p.add_argument('--parquet-dir', default=None)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--samples-per-class', type=int, default=64)
    p.add_argument('--seed', type=int, default=20260928)
    args = p.parse_args()
    if args.samples_per_class < 1:
        p.error('samples-per-class must be positive')
    prepare(args)


if __name__ == '__main__':
    main()
