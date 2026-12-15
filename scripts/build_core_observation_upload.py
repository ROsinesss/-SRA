"""Build and byte-verify the incremental offline observation package."""
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'scripts/places365_official_sit/observe_core_models.py',
    'scripts/places365_official_sit/slurm_observe_core_models.sh',
    'scripts/places365_official_sit/README_core_observation_zh.md',
    'tests/test_observe_core_models.py',
]

def main():
    expected = {n: (ROOT / n).read_bytes() for n in FILES}
    out = ROOT / 'paper-workspace/submission/places365-core-observation-upload-2026-10-10.tar.gz'
    with tarfile.open(out, 'w:gz') as archive:
        for n, data in expected.items():
            item = tarfile.TarInfo(n)
            item.size = len(data)
            item.mode = 0o644
            archive.addfile(item, io.BytesIO(data))
    with tarfile.open(out, 'r:gz') as archive:
        assert len(archive.getnames()) == len(expected)
        assert set(archive.getnames()) == set(expected)
        for n, data in expected.items():
            assert archive.extractfile(n).read() == data
            if n.endswith('.py'):
                compile(data, n, 'exec')
            if n.endswith('.sh'):
                assert b'\r\n' not in data
    print(out)
    print('Verified', len(expected), 'members;', out.stat().st_size, 'bytes')

if __name__ == '__main__':
    main()
