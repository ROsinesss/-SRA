"""Build additive offline Top64 cosine-continuation upload, no old file overwrite."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_official_pilot import core as base
from experiments.sra_residual_ablation import run as old_ablation
from experiments.sra_continue_5k import run as old_continue

NAMES = (
    'experiments/sra_top64_cosine_5k/core.py',
    'experiments/sra_top64_cosine_5k/reference.py',
    'experiments/sra_top64_cosine_5k/run.py',
    'experiments/sra_top64_cosine_5k/README.md',
    'experiments/sra_top64_cosine_5k/requirements.txt',
    'experiments/sra_top64_cosine_5k/ACCEPTED_REFERENCES.json',
    'scripts/places365_official_sit/slurm_sra_top64_cosine_5k.sh',
    'scripts/places365_official_sit/submit_sra_top64_cosine_5k.sh',
    'scripts/build_sra_top64_cosine_5k_upload.py',
    'tests/test_sra_top64_cosine_5k_core.py',
    'tests/test_sra_top64_cosine_5k_reference.py',
    'tests/test_sra_top64_cosine_5k_workflow.py',
)


def payload():
    deps = old_ablation.sources()
    for name, digest in old_continue.sources().items():
        if name in deps and deps[name] != digest:
            raise ValueError('Conflicting existing source receipt: '+name)
        deps[name] = digest
    name = 'experiments/sra_top64_subspace/reference.py'
    deps[name] = base.sha256(ROOT/name)  # Only the original-Top64 receipt verifier.
    data = {name: (ROOT/name).read_bytes() for name in NAMES}
    name = 'experiments/sra_top64_cosine_5k/PROJECT_SOURCES.json'
    value = dict(project_sources=dict(sorted(deps.items())),
        scope='Immutable original Top64, accepted baseline/SRA continuation and original-Top64 JSON gate; additive upload only')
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
    out = ROOT/'paper-workspace/submission/sra-top64-cosine-5k-upload-2026-10-25.tar.gz'
    temp = out.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(value), 0o644
            archive.addfile(member, io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data):
            raise ValueError('Archive member list differs')
        for name, value in data.items():
            if archive.extractfile(name).read() != value:
                raise ValueError('Archive bytes differ: '+name)
    temp.replace(out)
    print(out)
    print(out.stat().st_size, 'bytes;', len(data), 'new files;', len(deps), 'old sources checked, not overwritten')


if __name__ == '__main__':
    main()
