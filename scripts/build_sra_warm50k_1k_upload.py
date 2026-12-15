"""Build additive offline warm50K upload; do not overwrite old sources."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_official_pilot import core as base
from experiments.sra_residual_ablation import run as old_ablation

NAMES = (
    'experiments/sra_warm50k_1k/source50k.py',
    'experiments/sra_warm50k_1k/core.py',
    'experiments/sra_warm50k_1k/run.py',
    'experiments/sra_warm50k_1k/README.md',
    'experiments/sra_warm50k_1k/requirements.txt',
    'experiments/sra_warm50k_1k/SOURCE_EXPECTED.json',
    'scripts/places365_official_sit/slurm_sra_warm50k_1k.sh',
    'scripts/places365_official_sit/submit_sra_warm50k_1k.sh',
    'scripts/build_sra_warm50k_1k_upload.py',
    'tests/test_sra_warm50k_1k_source.py',
    'tests/test_sra_warm50k_1k_core.py',
    'tests/test_sra_warm50k_1k_workflow.py',
)


def payload():
    deps = old_ablation.sources()
    data = {name:(ROOT/name).read_bytes() for name in NAMES}
    name = 'experiments/sra_warm50k_1k/PROJECT_SOURCES.json'
    value = dict(project_sources=dict(sorted(deps.items())),
        scope='Pinned existing native SRA, legacy backbone/cache/evaluator and Top64 moments; new files only in upload')
    data[name] = (json.dumps(value, indent=2)+'\n').encode()
    (ROOT/name).write_bytes(data[name])  # Mechanically generated dependency receipt.
    return data, deps


def main():
    data, deps = payload()
    for name, value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Unsafe/additive-only payload violation: '+name)
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value
                                     or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    out = ROOT/'paper-workspace/submission/sra-warm50k-1k-upload-2026-10-26.tar.gz'
    temp = out.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(value), 0o644
            archive.addfile(member, io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data):
            raise ValueError('Archive member set differs')
        for name, value in data.items():
            if archive.extractfile(name).read() != value:
                raise ValueError('Archive bytes differ: '+name)
    temp.replace(out)
    print(out)
    print(out.stat().st_size, 'bytes;', len(data), 'new files;', len(deps), 'old sources checked, not overwritten')


if __name__ == '__main__':
    main()
