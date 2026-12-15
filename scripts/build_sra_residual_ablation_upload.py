"""Build a tiny additive offline payload without overwriting the fixed controls."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_residual_target import run as previous

NAMES = (
    'experiments/sra_residual_ablation/core.py',
    'experiments/sra_residual_ablation/moments.py',
    'experiments/sra_residual_ablation/reference.py',
    'experiments/sra_residual_ablation/run.py',
    'experiments/sra_residual_ablation/README.md',
    'experiments/sra_residual_ablation/requirements.txt',
    'scripts/places365_official_sit/slurm_sra_residual_ablation.sh',
    'scripts/build_sra_residual_ablation_upload.py',
    'tests/test_sra_residual_ablation_core.py',
    'tests/test_sra_residual_ablation_reference.py',
    'tests/test_sra_residual_ablation_workflow.py',
)


def payload():
    deps = previous.sources()
    data = {name: (ROOT / name).read_bytes() for name in NAMES}
    manifest = 'experiments/sra_residual_ablation/PROJECT_SOURCES.json'
    value = dict(project_sources=dict(sorted(deps.items())),
        scope='Existing full768 residual/SRA dependencies verified, not uploaded or overwritten')
    data[manifest] = (json.dumps(value, indent=2) + '\n').encode()
    (ROOT / manifest).write_bytes(data[manifest])  # Generated mechanical provenance receipt.
    return data, deps


def main():
    data, deps = payload()
    for name, value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Unsafe/additive-only payload violation: ' + name)
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target = ROOT / 'paper-workspace/submission/sra-residual-ablation-upload-2026-10-21.tar.gz'
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(value), 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data):
            raise ValueError('Payload member list differs')
        for name, value in data.items():
            if archive.extractfile(name).read() != value:
                raise ValueError('Payload bytes differ: ' + name)
    temp.replace(target)
    print(target)
    print(target.stat().st_size, 'bytes;', len(data), 'additive files;', len(deps), 'existing dependencies not overwritten')


if __name__ == '__main__':
    main()
