import io
import tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('self_residual_teacher.py','slurm_self_residual_teacher.sh','README_self_residual_teacher_zh.md','whiten_full.py')]+['tests/test_self_residual_teacher.py']
if __name__=='__main__':
    out=ROOT/'paper-workspace/submission/places365-self-residual-teacher-upload-2026-10-14.tar.gz'
    payload={n:(ROOT/n).read_bytes() for n in FILES}
    with tarfile.open(out,'w:gz') as t:
        for n,b in payload.items():
            i=tarfile.TarInfo(n);i.size=len(b);i.mode=0o644;t.addfile(i,io.BytesIO(b))
    with tarfile.open(out) as t:
        assert t.getnames()==FILES
        for n,b in payload.items():assert t.extractfile(n).read()==b
    print(out);print('Verified files:',len(FILES),'bytes:',out.stat().st_size)
