"""Package only the new read-only full-project audit entrypoints and tests."""
from __future__ import annotations

import io
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'scripts/audit_project_research_storage.py',
    'scripts/slurm_audit_project_research_storage.sh',
    'scripts/README_project_research_storage_audit.md',
    'scripts/build_project_research_storage_audit_upload.py',
    'tests/test_project_research_storage_audit.py',
)
OUT = 'paper-workspace/submission/project-research-storage-audit-upload-2026-11-02.tar.gz'


def build():
    payload = {name:(ROOT/name).read_bytes() for name in FILES}
    for name, value in payload.items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or ':' in name or '\\' in name:
            raise ValueError('Unsafe upload path')
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected LF Bash')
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
            raise ValueError('Unexpected upload members')
        if any(archive.extractfile(name).read() != value for name, value in payload.items()):
            raise ValueError('Upload payload differs from tested source')
    temporary.replace(target)
    print(target)
    print(target.stat().st_size, 'bytes;', len(FILES), 'additive read-only audit files')
    return target


if __name__ == '__main__':
    build()
