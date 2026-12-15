"""Build the additive offline cleanup packet; no existing experiment files change."""
from __future__ import annotations

import io
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'scripts/cleanup_completed_eval_storage.py',
    'scripts/run_completed_eval_cleanup.sh',
    'scripts/README_completed_eval_cleanup.md',
    'scripts/build_completed_eval_cleanup_upload.py',
    'tests/test_completed_eval_cleanup.py',
)
OUT = 'paper-workspace/submission/completed-eval-storage-cleanup-upload-2026-11-02.tar.gz'


def build():
    contents = {name:(ROOT/name).read_bytes() for name in FILES}
    for name, value in contents.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name:
            raise ValueError('Unsafe upload path')
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value
                or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target = ROOT/OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    with tarfile.open(temporary, 'w:gz') as archive:
        for name, value in contents.items():
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(value), 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(temporary) as archive:
        if archive.getnames() != list(FILES):
            raise ValueError('Upload members differ from explicit file list')
        if any(archive.extractfile(name).read() != value for name, value in contents.items()):
            raise ValueError('Upload differs from tested source')
    temporary.replace(target)
    print(target)
    print(target.stat().st_size, 'bytes;', len(FILES), 'additive files')
    return target


if __name__ == '__main__':
    build()
