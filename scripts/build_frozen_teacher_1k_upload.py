"""Build a small additive offline upload; no checkpoints or historical sources overwritten."""
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ['scripts/places365_official_sit/'+n for n in (
    'frozen_teacher_1k.py', 'run_frozen_teacher_1k.py', 'slurm_frozen_teacher_1k.sh',
    'README_frozen_teacher_1k_zh.md')] + ['tests/test_frozen_teacher_1k.py']


def main():
    out = ROOT/'paper-workspace/submission/places365-fixed50k-teacher-1k-upload-2026-10-17.tar.gz'
    contents = {n:(ROOT/n).read_bytes() for n in FILES}
    shell = contents['scripts/places365_official_sit/slurm_frozen_teacher_1k.sh']
    if not shell.startswith(b'#!/bin/bash\n') or b'\r' in shell or b'local -n' in shell:
        raise ValueError('Nonportable shell payload')
    with tarfile.open(out, 'w:gz') as tar:
        for n, value in contents.items():
            item = tarfile.TarInfo(n)
            item.size = len(value); item.mode = 0o644
            tar.addfile(item, io.BytesIO(value))
    with tarfile.open(out) as tar:
        if tar.getnames() != FILES:
            raise ValueError('Unexpected upload members')
        for n, value in contents.items():
            if tar.extractfile(n).read() != value:
                raise ValueError('Changed upload payload')
            if n.endswith('.py'):
                compile(value, n, 'exec')
    print(out)
    print(out.stat().st_size, 'bytes;', len(FILES), 'verified members')


if __name__ == '__main__':
    main()
