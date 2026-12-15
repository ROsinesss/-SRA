"""Package explicit pilot files only. No data, weights or environments."""
from pathlib import Path
import tarfile

FILES = [
    'scripts/places365_official_sit/geometry_pilot.py',
    'scripts/places365_official_sit/prepare_places365_geometry_pilot.py',
    'scripts/places365_official_sit/train_places365_geometry_pilot.py',
    'scripts/places365_official_sit/run_places365_geometry_pilot.py',
    'scripts/places365_official_sit/slurm_places365_geometry_pilot.sh',
    'scripts/places365_official_sit/slurm_prepare_geometry_pilot.sh',
    'scripts/places365_official_sit/setup_geometry_pilot_teacher.sh',
    'scripts/places365_official_sit/check_geometry_pilot_offline.py',
    'scripts/places365_official_sit/README_geometry_pilot_zh.md',
    'scripts/places365_official_sit/README_geometry_pilot_v2_zh.md',
    'tests/test_places365_geometry_pilot.py',
]

def main():
    root = Path(__file__).resolve().parents[1]
    out = root/'paper-workspace/submission/places365-geometry-pilot-upload-2026-10-06.tar.gz'
    with tarfile.open(out, 'w:gz') as t:
        for rel in FILES:
            path = root/rel
            if path.suffix == '.py':
                compile(path.read_bytes(), rel, 'exec')
            if path.suffix == '.sh' and b'\r' in path.read_bytes():
                raise ValueError('Shell must use LF: '+rel)
            t.add(path, arcname=rel, recursive=False)
    with tarfile.open(out, 'r:gz') as t:
        assert t.getnames() == FILES
        for m in t:
            assert m.isfile() and t.extractfile(m).read() == (root/m.name).read_bytes()
    print(out)
    print('Verified %d members, %d bytes' % (len(FILES), out.stat().st_size))

if __name__ == '__main__':
    main()
