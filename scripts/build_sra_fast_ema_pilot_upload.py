"""Build an additive offline upload without changing the official SRA pilot."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_official_pilot import core as base


def payload():
    old = ROOT/'experiments/sra_official_pilot'
    manifest = json.loads((old/'PROJECT_SOURCES.json').read_text())
    deps = dict(manifest['project_sources'])
    for name, digest in deps.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Original project dependency changed: '+name)
    # All original code is an immutable dependency, NOT an upload destination.
    deps.update({p.relative_to(ROOT).as_posix():base.sha256(p)
                 for p in old.iterdir() if p.is_file()})
    for name in ('sit.py','loss.py','train.py','ORIGIN.json','LICENSE'):
        path = ROOT/'experiments/sra_numeric_parity/vendor'/name
        deps[path.relative_to(ROOT).as_posix()] = base.sha256(path)
    name = 'scripts/places365_official_sit/slurm_sra_official_pilot.sh'
    deps[name] = base.sha256(ROOT/name)  # original.configure receipts this source
    for name in ('losses','models','scripts','scripts/places365_official_sit','utils'):
        path = ROOT/name/'__init__.py'
        if path.is_file():
            deps[path.relative_to(ROOT).as_posix()] = base.sha256(path)
    receipt = dict(project_sources=dict(sorted(deps.items())),
        scope='Unchanged existing server files checked internally; upload never overwrites original experiments')
    new = 'experiments/sra_fast_ema_pilot/'
    names = [new+n for n in ('core.py','run.py','README.md','requirements.txt')]
    names += ['scripts/places365_official_sit/slurm_sra_fast_ema_pilot.sh',
              'scripts/build_sra_fast_ema_pilot_upload.py', 'tests/test_sra_fast_ema_pilot.py']
    data = {n:(ROOT/n).read_bytes() for n in names}
    receipt_name = new+'PROJECT_SOURCES.json'
    data[receipt_name] = (json.dumps(receipt, indent=2)+'\n').encode()
    # Generated manifest only, a mechanical receipt rather than a source edit.
    (ROOT/receipt_name).write_bytes(data[receipt_name])
    return data, deps


def main():
    base.upstream()
    data, deps = payload()
    for name, value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Unsafe upload path: '+name)
        if name in deps:
            raise ValueError('Upload would overwrite original source: '+name)
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or not value.startswith(b'#!/bin/bash\n') or b'local -n' in value):
            raise ValueError('Slurm must use portable LF Bash')
    out = ROOT/'paper-workspace/submission/sra-fast-ema-pilot-upload-2026-10-19.tar.gz'
    temp = out.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            item = tarfile.TarInfo(name)
            item.size = len(value)
            item.mode = 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data):
            raise ValueError('Upload member list changed')
        for name, value in data.items():
            if archive.extractfile(name).read() != value:
                raise ValueError('Upload bytes changed: '+name)
    temp.replace(out)
    print(out)
    print(out.stat().st_size, 'bytes;', len(data), 'new files;', len(deps), 'unchanged dependencies checked')


if __name__ == '__main__':
    main()
