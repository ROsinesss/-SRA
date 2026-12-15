"""Build a small additive upload against the already-installed project."""
import io
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in
       ('late_function_audit.py','slurm_late_function_audit.sh','README_late_function_audit_zh.md')]
FILES+=['tests/test_late_function_audit.py']


def main():
    expected={n:(ROOT/n).read_bytes() for n in FILES}
    out=ROOT/'paper-workspace/submission/places365-late-function-upload-2026-10-11.tar.gz'
    with tarfile.open(out,'w:gz') as archive:
        for name,data in expected.items():
            item=tarfile.TarInfo(name);item.size=len(data);item.mode=0o644
            archive.addfile(item,io.BytesIO(data))
    with tarfile.open(out,'r:gz') as archive:
        assert len(archive.getnames())==len(expected) and set(archive.getnames())==set(expected)
        for name,data in expected.items():
            assert archive.extractfile(name).read()==data
            if name.endswith('.py'):compile(data,name,'exec')
            if name.endswith('.sh'):assert b'\r' not in data
    print(out);print('Verified',len(expected),'files;',out.stat().st_size,'bytes')


if __name__=='__main__':main()
