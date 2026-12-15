"""Small additive offline upload; verify archive bytes against local files."""
import io
import tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in
       ('self_residual_pilot.py','slurm_self_residual_pilot.sh','README_self_residual_pilot_zh.md','whiten_full.py')]+['tests/test_self_residual_pilot.py']
def main():
    out=ROOT/'paper-workspace/submission/places365-self-residual-upload-2026-10-14.tar.gz'
    payload={n:(ROOT/n).read_bytes() for n in FILES}
    with tarfile.open(out,'w:gz') as t:
        for n,b in payload.items():
            item=tarfile.TarInfo(n);item.size=len(b);item.mode=0o644;t.addfile(item,io.BytesIO(b))
    with tarfile.open(out) as t:
        assert t.getnames()==FILES
        for n,b in payload.items():assert t.extractfile(n).read()==b
    print(out);print(out.stat().st_size,'bytes;',len(FILES),'verified files')
if __name__=='__main__':main()
