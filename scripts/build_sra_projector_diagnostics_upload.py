"""Build an additive offline diagnostic upload, never bundle model weights."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_fast_ema_pilot import run as previous
from experiments.sra_projector_diagnostics import core


def payload():
    deps = previous.sources()  # already-validated, immutable existing project closure
    prefix = 'experiments/sra_projector_diagnostics/'
    names = [prefix+n for n in ('core.py','metrics.py','run.py','README.md','requirements.txt')]
    names += ['scripts/places365_official_sit/slurm_sra_projector_diagnostics.sh',
              'scripts/build_sra_projector_diagnostics_upload.py','tests/test_sra_projector_diagnostics.py']
    data = {n:(ROOT/n).read_bytes() for n in names}
    manifest = dict(project_sources=deps,scope='Existing offline dependencies; checked internally, never overwritten by this upload')
    name = prefix+'PROJECT_SOURCES.json'
    data[name] = (json.dumps(manifest,indent=2)+'\n').encode()
    (ROOT/name).write_bytes(data[name])  # generated mechanical receipt
    return data,deps


def main():
    core.base.upstream()
    data,deps = payload()
    for name,value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Unsafe/nonadditive upload path: '+name)
        if name.endswith('.py'):
            compile(value,name,'exec')
        if name.endswith('.sh') and (b'\r' in value or not value.startswith(b'#!/bin/bash\n') or b'local -n' in value):
            raise ValueError('Slurm wrapper must be LF portable Bash')
    destination = ROOT/'paper-workspace/submission/sra-projector-diagnostics-upload-2026-10-20.tar.gz'
    temporary = destination.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz') as archive:
        for name,value in data.items():
            item = tarfile.TarInfo(name)
            item.size,item.mode = len(value),0o644
            archive.addfile(item,io.BytesIO(value))
    with tarfile.open(temporary) as archive:
        if archive.getnames()!=list(data):
            raise ValueError('Upload member list mismatch')
        for name,value in data.items():
            if archive.extractfile(name).read()!=value:
                raise ValueError('Upload bytes mismatch: '+name)
    temporary.replace(destination)
    print(destination)
    print(destination.stat().st_size,'bytes;',len(data),'new files;',len(deps),'old dependencies checked')


if __name__=='__main__':
    main()
