"""Build an additive offline upload; never replace verified SRA dependencies."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_fast_ema_pilot import run as previous
from experiments.sra_official_pilot import core as base


def payload():
    deps = previous.sources()
    prefix = 'experiments/sra_residual_target/'
    names = [prefix+n for n in ('core.py','moments.py','reference.py','run.py','README.md','requirements.txt')]
    names += ['scripts/places365_official_sit/slurm_sra_residual_target.sh',
        'scripts/build_sra_residual_target_upload.py','tests/test_sra_residual_target.py',
        'tests/test_sra_residual_reference.py']
    data = {n:(ROOT/n).read_bytes() for n in names}
    manifest = prefix+'PROJECT_SOURCES.json'
    value = dict(project_sources=dict(sorted(deps.items())),
        scope='Verified existing fast-EMA/official SRA dependencies, never upload/overwrite these paths')
    data[manifest] = (json.dumps(value,indent=2)+'\n').encode()
    (ROOT/manifest).write_bytes(data[manifest])  # generated mechanical receipt
    return data,deps


def main():
    base.upstream()
    data,deps = payload()
    for name,value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Unsafe/additive-only payload violation: '+name)
        if name.endswith('.py'):
            compile(value,name,'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Slurm must be portable LF Bash')
    target = ROOT/'paper-workspace/submission/sra-residual-target-upload-2026-10-20.tar.gz'
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for name,value in data.items():
            item = tarfile.TarInfo(name)
            item.size,item.mode = len(value),0o644
            archive.addfile(item,io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data):
            raise ValueError('Payload member list mismatch')
        for name,value in data.items():
            if archive.extractfile(name).read() != value:
                raise ValueError('Payload bytes differ: '+name)
    temp.replace(target)
    print(target)
    print(target.stat().st_size,'bytes;',len(data),'new files;',len(deps),'unchanged existing dependencies checked')


if __name__ == '__main__':
    main()
