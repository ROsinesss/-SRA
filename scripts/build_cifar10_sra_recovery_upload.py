"""Build a small additive logging-only retry packet; never touch sealed sources."""
from __future__ import annotations

import io
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'scripts/cifar10_sra_scratch20k/recover_with_logs.py',
    'scripts/cifar10_sra_scratch20k/slurm_recover_cifar10_sra_scratch20k.sh',
    'scripts/cifar10_sra_scratch20k/RECOVERY_README.md',
    'scripts/build_cifar10_sra_recovery_upload.py',
    'tests/test_cifar10_sra_recovery_logging.py',
)
OUT = 'paper-workspace/submission/cifar10-sra-scratch20k-recovery-upload-2026-11-02.tar.gz'


def build():
    payload = {name: (ROOT/name).read_bytes() for name in FILES}
    for name, value in payload.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name:
            raise ValueError('Unsafe archive path')
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Slurm entrypoint must be LF Bash')
    target = ROOT/OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    with tarfile.open(temporary, 'w:gz') as archive:
        for name, value in payload.items():
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(value), 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(temporary) as archive:
        if archive.getnames() != list(FILES):
            raise ValueError('Unexpected recovery upload members')
        if any(archive.extractfile(name).read() != value for name, value in payload.items()):
            raise ValueError('Recovery upload payload mismatch')
    temporary.replace(target)
    print(target)
    print(target.stat().st_size, 'bytes;', len(FILES), 'additive files; no data or old source replacement')
    return target


if __name__ == '__main__':
    build()
