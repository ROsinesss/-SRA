"""Build the additive offline subspace-only upload; never replace old sources."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_residual_ablation import run as previous

NAMES = (
    'experiments/sra_top64_subspace/core.py',
    'experiments/sra_top64_subspace/moments.py',
    'experiments/sra_top64_subspace/reference.py',
    'experiments/sra_top64_subspace/run.py',
    'experiments/sra_top64_subspace/README.md',
    'experiments/sra_top64_subspace/requirements.txt',
    'scripts/places365_official_sit/slurm_sra_top64_subspace.sh',
    'scripts/build_sra_top64_subspace_upload.py',
    'tests/test_sra_top64_subspace_core.py',
    'tests/test_sra_top64_subspace_reference.py',
    'tests/test_sra_top64_subspace_workflow.py',
)


def payload():
    deps = previous.sources()
    data = {name: (ROOT / name).read_bytes() for name in NAMES}
    manifest = 'experiments/sra_top64_subspace/PROJECT_SOURCES.json'
    value = dict(project_sources=dict(sorted(deps.items())),
        scope='All existing residual/SRA/Top64 sources verified, not uploaded or overwritten')
    data[manifest] = (json.dumps(value, indent=2) + '\n').encode()
    (ROOT / manifest).write_bytes(data[manifest])  # Generated provenance receipt.
    return data, deps


def main():
    data, deps = payload()
    for name, value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Unsafe/additive-only upload violation: ' + name)
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target = ROOT / 'paper-workspace/submission/sra-top64-subspace-upload-2026-10-22.tar.gz'
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(value), 0o644
            archive.addfile(member, io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data):
            raise ValueError('Payload member list differs')
        for name, value in data.items():
            if archive.extractfile(name).read() != value:
                raise ValueError('Payload bytes differ: ' + name)
    temp.replace(target)
    print(target)
    print(target.stat().st_size, 'bytes;', len(data), 'additive files;', len(deps), 'existing sources not overwritten')


if __name__ == '__main__':
    main()
