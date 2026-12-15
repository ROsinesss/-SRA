"""Build a small incremental offline upload; no external downloads or manual hash file."""
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'scripts/places365_official_sit/mechanism_pilot.py',
    'scripts/places365_official_sit/run_mechanism_pilot.py',
    'scripts/places365_official_sit/slurm_mechanism_pilot.sh',
    'scripts/places365_official_sit/README_mechanism_pilot_zh.md',
    'tests/test_mechanism_pilot.py',
]

def main():
    target = ROOT/'paper-workspace/submission/places365-mechanism-pilot-upload-2026-10-08.tar.gz'
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, 'w:gz') as tar:
        for name in FILES:
            tar.add(ROOT/name, arcname=name, recursive=False)
    with tarfile.open(target, 'r:gz') as tar:
        assert set(tar.getnames()) == set(FILES)
        for name in FILES:
            assert tar.extractfile(name).read() == (ROOT/name).read_bytes()
        assert b'\r\n' not in tar.extractfile(FILES[2]).read(), 'Slurm needs LF line endings'
    print(target)
    print('verified members:', len(FILES), 'bytes:', target.stat().st_size)

if __name__ == '__main__':
    main()
