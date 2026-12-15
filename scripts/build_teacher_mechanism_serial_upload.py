"""Build additive offline upload and verify every archived member against source."""
import io
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in (
    'teacher_mechanism_serial.py','slurm_teacher_mechanism_serial.sh','README_teacher_mechanism_serial_zh.md')]
FILES+=['tests/test_teacher_mechanism_serial.py']


def main():
    expected={name:(ROOT/name).read_bytes() for name in FILES}
    target=ROOT/'paper-workspace/submission/places365-teacher-mechanism-serial-upload-2026-10-11.tar.gz'
    with tarfile.open(target,'w:gz') as tar:
        for name,data in expected.items():
            entry=tarfile.TarInfo(name); entry.size=len(data); entry.mode=0o644
            tar.addfile(entry,io.BytesIO(data))
    with tarfile.open(target,'r:gz') as tar:
        assert len(tar.getnames())==len(expected) and set(tar.getnames())==set(expected)
        for name,data in expected.items():
            assert tar.extractfile(name).read()==data
            if name.endswith('.py'): compile(data,name,'exec')
            if name.endswith('.sh'): assert b'\r' not in data
    print(target)
    print('Verified',len(expected),'members;',target.stat().st_size,'bytes; no manual checksum file required')


if __name__=='__main__': main()
