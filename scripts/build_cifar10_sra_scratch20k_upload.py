"""Build a dependency-closed offline code packet; data is uploaded separately."""
from __future__ import annotations
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_residual_sl1_headlr_1k import run as previous

FOLDER = 'experiments/cifar10_sra_scratch20k/'
FILES = tuple(FOLDER+n for n in ('protocol.py','core.py','training.py','data.py','evaluate.py','run.py','README.md','requirements.txt'))+(
    'scripts/prepare_cifar10_sra_scratch20k_data.py',
    'scripts/build_cifar10_sra_scratch20k_upload.py',
    'scripts/cifar10_sra_scratch20k/slurm_cifar10_sra_scratch20k.sh',
    'scripts/cifar10_sra_scratch20k/submit_cifar10_sra_scratch20k.sh',
    'tests/test_cifar10_sra_scratch20k_core.py',
    'tests/test_cifar10_sra_scratch20k_data.py',
    'tests/test_cifar10_sra_scratch20k_evaluate.py',
    'tests/test_cifar10_sra_scratch20k_workflow.py')
OUT = 'paper-workspace/submission/cifar10-sra-scratch20k-upload-2026-11-02.tar.gz'


def build():
    old = previous.sources()
    if len(old)!=166:
        raise ValueError('Unexpected immutable dependency closure')
    manifest = (json.dumps(dict(project_sources=old,
        scope='Existing utilities/pinned native SRA only; no old weights, datasets or experimental settings are reused'),indent=2)+'\n').encode()
    (ROOT/FOLDER/'PROJECT_SOURCES.json').write_bytes(manifest)
    new = {name:(ROOT/name).read_bytes() for name in FILES}
    new[FOLDER+'PROJECT_SOURCES.json'] = manifest
    if set(new)&set(old):
        raise ValueError('New experiment must not overwrite any old source')
    payload = {name:(ROOT/name).read_bytes() for name in old}
    payload.update(new)
    for name,value in payload.items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe upload name')
        if name.endswith('.py'):
            compile(value,name,'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target = ROOT/OUT
    target.parent.mkdir(parents=True,exist_ok=True)
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for name,value in payload.items():
            item = tarfile.TarInfo(name)
            item.size,item.mode = len(value),0o644
            archive.addfile(item,io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames()!=list(payload) or any(archive.extractfile(n).read()!=v for n,v in payload.items()):
            raise ValueError('Actual upload byte verification failed')
    temp.replace(target)
    print(target)
    print(target.stat().st_size,'bytes;',len(new),'new files;',len(old),'unchanged dependencies;',len(payload),'total files')
    return target


if __name__=='__main__':
    build()
