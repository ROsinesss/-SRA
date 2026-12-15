"""Build and inspect additive offline package."""
import io
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('teacher_velocity_overlap.py',
    'slurm_teacher_velocity_overlap.sh','README_teacher_velocity_overlap_zh.md')]+['tests/test_teacher_velocity_overlap.py']


def main():
    expected={n:(ROOT/n).read_bytes() for n in FILES}
    out=ROOT/'paper-workspace/submission/places365-teacher-velocity-overlap-upload-2026-10-11.tar.gz'
    with tarfile.open(out,'w:gz') as tar:
        for name,data in expected.items():
            item=tarfile.TarInfo(name);item.size=len(data);item.mode=0o644;tar.addfile(item,io.BytesIO(data))
    with tarfile.open(out,'r:gz') as tar:
        assert len(tar.getnames())==len(expected) and set(tar.getnames())==set(expected)
        for name,data in expected.items():
            assert tar.extractfile(name).read()==data
            if name.endswith('.py'):compile(data,name,'exec')
            if name.endswith('.sh'):assert b'\r' not in data
    print(out);print('Verified',len(expected),'files;',out.stat().st_size,'bytes')


if __name__=='__main__':main()
