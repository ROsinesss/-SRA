"""Run on the internet-connected LOCAL machine; server never downloads anything."""
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
SOURCE = 'https://codeload.github.com/facebookresearch/dinov2/tar.gz/' + COMMIT
WEIGHTS = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth'


def download(url, target):
    if target.is_file():
        print('[reuse]', target, target.stat().st_size, flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.download')
    print('[download]', url, flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'MCRR-offline-preparation/1.0'})
    with urllib.request.urlopen(request, timeout=90) as response, partial.open('wb') as out:
        expected = int(response.headers.get('Content-Length', 0))
        count, last = 0, time.monotonic()
        while True:
            chunk = response.read(1024**2)
            if not chunk:
                break
            out.write(chunk)
            count += len(chunk)
            if time.monotonic() - last > 10:
                print('[progress] %.1f MiB' % (count/1024**2), flush=True)
                last = time.monotonic()
    if not count or (expected and count != expected):
        raise ValueError('Incomplete download')
    partial.replace(target)
    print('[downloaded]', target.name, count, flush=True)


def main():
    cache = ROOT/'tmp/geometry-pilot-offline-downloads'
    src = cache/('dinov2-'+COMMIT+'.tar.gz')
    weight = cache/'dinov2_vitb14_pretrain.pth'
    download(SOURCE, src)
    download(WEIGHTS, weight)
    staging = cache/'source'
    staging.mkdir(exist_ok=True)
    with tarfile.open(src, 'r:gz') as t:
        for member in t:
            p = PurePosixPath(member.name)
            if not p.parts or p.parts[0] != 'dinov2-'+COMMIT or '..' in p.parts or p.is_absolute():
                raise ValueError('Unexpected archive path')
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError('Unexpected archive link/special file')
            target = staging.joinpath(*p.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(member) as stream, target.open('wb') as out:
                shutil.copyfileobj(stream, out)
    # Real frozen teacher check, offline local torch.hub load; no fake targets.
    import sys
    sys.path.insert(0, str(ROOT))
    import torch
    from scripts.places365_official_sit.geometry_pilot import DinoTeacher
    torch.set_num_threads(2)
    teacher = DinoTeacher(staging, weight, torch.device('cpu'))
    with torch.no_grad():
        z = teacher(torch.zeros(1,256,256,3,dtype=torch.uint8))
    assert tuple(z.shape) == (1,256,768) and bool(torch.isfinite(z).all())
    assert not any(p.requires_grad for p in teacher.parameters())
    print('[verified] real DINOv2 strict load + CPU forward (1,256,768)', flush=True)
    del teacher, z
    manifest = dict(commit=COMMIT, source_url=SOURCE, weights_url=WEIGHTS,
                    weights_bytes=weight.stat().st_size,
                    check='strict state load + real CPU forward, finite (1,256,768)',
                    note='No manual hash check required. Python packages NOT included.')
    manifest_path = cache/'OFFLINE_TEACHER.json'
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    from scripts.build_geometry_pilot_upload import FILES
    archive = ROOT/'paper-workspace/submission/places365-geometry-pilot-OFFLINE-2026-10-06.tar.gz'
    with tarfile.open(archive, 'w:gz') as t:
        for rel in FILES:
            t.add(ROOT/rel, arcname=rel, recursive=False)
        for p in sorted(staging.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
                t.add(p, arcname='pretrained/dinov2/'+p.relative_to(staging).as_posix(), recursive=False)
        t.add(weight, arcname='pretrained/dinov2_vitb14_pretrain.pth', recursive=False)
        t.add(manifest_path, arcname='pretrained/dinov2/OFFLINE_TEACHER.json', recursive=False)
    with tarfile.open(archive, 'r:gz') as t:
        names = set()
        for m in t:
            assert m.isfile() and m.name not in names
            names.add(m.name)
            with t.extractfile(m) as f:
                while f.read(8*1024**2):
                    pass
        assert 'pretrained/dinov2/hubconf.py' in names
        assert 'pretrained/dinov2_vitb14_pretrain.pth' in names
    print('[ready]', archive, archive.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
