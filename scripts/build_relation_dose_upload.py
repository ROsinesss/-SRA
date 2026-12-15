"""Build additive, byte-verified offline package."""
import io
import tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('relation_dose.py','slurm_relation_dose.sh','README_relation_dose_zh.md')]+['tests/test_relation_dose.py']
def main():
    path=ROOT/'paper-workspace/submission/places365-relation-dose-upload-2026-10-14.tar.gz'
    data={n:(ROOT/n).read_bytes() for n in FILES}
    with tarfile.open(path,'w:gz') as t:
        for n,b in data.items():
            i=tarfile.TarInfo(n); i.size=len(b); i.mode=0o644; t.addfile(i,io.BytesIO(b))
    with tarfile.open(path) as t:
        if t.getnames()!=FILES: raise ValueError('Membership changed')
        for n,b in data.items():
            if t.extractfile(n).read()!=b: raise ValueError('Payload changed')
    print(path); print(path.stat().st_size,'bytes; verified',len(FILES),'files')
if __name__=='__main__': main()
