"""Build additive offline continuation payload; existing sources stay immutable."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_fast_ema_pilot import core as base, run as previous

NAMES = (
    'experiments/sra_continue_5k/core.py',
    'experiments/sra_continue_5k/reference.py',
    'experiments/sra_continue_5k/run.py',
    'experiments/sra_continue_5k/README.md',
    'experiments/sra_continue_5k/requirements.txt',
    'scripts/places365_official_sit/slurm_sra_continue_5k.sh',
    'scripts/places365_official_sit/submit_sra_continue_5k.sh',
    'scripts/build_sra_continue_5k_upload.py',
    'tests/test_sra_continue_5k_core.py',
    'tests/test_sra_continue_5k_reference.py',
    'tests/test_sra_continue_5k_workflow.py',
)


def payload():
    deps = previous.sources()
    name = 'experiments/sra_residual_target/reference.py'
    deps[name] = base.sha256(ROOT/name)  # JSON-only gate, not the residual training pipeline.
    data = {name:(ROOT/name).read_bytes() for name in NAMES}
    name = 'experiments/sra_continue_5k/PROJECT_SOURCES.json'
    value = dict(project_sources=dict(sorted(deps.items())),
        scope='Unchanged existing40 SRA sources plus one JSON-only reference verifier; no old source overwritten')
    data[name] = (json.dumps(value,indent=2)+'\n').encode()
    (ROOT/name).write_bytes(data[name])  # Mechanically generated source receipt.
    return data,deps


def main():
    data,deps = payload()
    for name,value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Unsafe/additive-only payload violation: '+name)
        if name.endswith('.py'):
            compile(value,name,'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    out = ROOT/'paper-workspace/submission/sra-continue-5k-upload-2026-10-23.tar.gz'
    temp = out.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for name,value in data.items():
            member = tarfile.TarInfo(name)
            member.size,member.mode = len(value),0o644
            archive.addfile(member,io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data):
            raise ValueError('Archive member list differs')
        for name,value in data.items():
            if archive.extractfile(name).read() != value:
                raise ValueError('Archive bytes differ: '+name)
    temp.replace(out)
    print(out)
    print(out.stat().st_size,'bytes;',len(data),'new files;',len(deps),'existing sources checked, not overwritten')


if __name__ == '__main__':
    main()
