"""Additive offline package; byte verification without user hash steps."""
import io
import tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('whiten_full.py','slurm_whiten_full.sh','README_whiten_full_zh.md')]+['tests/test_whiten_full.py']
def main():
    out=ROOT/'paper-workspace/submission/places365-whiten-full-upload-2026-10-14.tar.gz'
    payload={n:(ROOT/n).read_bytes() for n in FILES}
    with tarfile.open(out,'w:gz') as t:
        for n,b in payload.items():
            i=tarfile.TarInfo(n);i.size=len(b);i.mode=0o644;t.addfile(i,io.BytesIO(b))
    with tarfile.open(out) as t:
        if t.getnames()!=FILES:raise ValueError('Membership mismatch')
        for n,b in payload.items():
            if t.extractfile(n).read()!=b:raise ValueError('Payload mismatch')
    print(out);print(out.stat().st_size,'bytes; verified',len(FILES),'files')
if __name__=='__main__':main()
