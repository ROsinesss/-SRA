"""Small incremental upload for an already installed offline pilot."""
from pathlib import Path
import tarfile

FILES = [
    'scripts/places365_official_sit/run_places365_geometry_pilot.py',
    'scripts/places365_official_sit/run_geometry_pilot_confirm.py',
    'scripts/places365_official_sit/slurm_geometry_pilot_confirm.sh',
    'scripts/places365_official_sit/README_geometry_pilot_confirm_zh.md',
    'tests/test_geometry_pilot_confirm.py',
]

def main():
    root = Path(__file__).resolve().parents[1]
    target = root/'paper-workspace/submission/places365-geometry-confirm-2026-10-07.tar.gz'
    with tarfile.open(target, 'w:gz') as t:
        for rel in FILES:
            path = root/rel
            if path.suffix == '.py':
                compile(path.read_bytes(), rel, 'exec')
            if path.suffix == '.sh' and b'\r' in path.read_bytes():
                raise ValueError('Shell file must use LF')
            t.add(path, arcname=rel, recursive=False)
    with tarfile.open(target, 'r:gz') as t:
        assert t.getnames() == FILES
        for m in t:
            assert m.isfile() and t.extractfile(m).read() == (root/m.name).read_bytes()
    print(target)
    print('Verified', len(FILES), 'members;', target.stat().st_size, 'bytes')

if __name__ == '__main__':
    main()
