"""Additive upload archive. Does not overwrite previous experimental sources."""
import io
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('content_readability.py','slurm_content_readability.sh','README_content_readability_zh.md')]
FILES+=['tests/test_content_readability.py']

def main():
    out=ROOT/'paper-workspace/submission/places365-content-readability-upload-2026-10-14.tar.gz'
    expected={n:(ROOT/n).read_bytes() for n in FILES}
    with tarfile.open(out,'w:gz') as tar:
        for name,data in expected.items():
            info=tarfile.TarInfo(name); info.size=len(data); info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
    with tarfile.open(out,'r:gz') as tar:
        if tar.getnames()!=FILES: raise ValueError('Archive membership mismatch')
        for name,data in expected.items():
            if tar.extractfile(name).read()!=data: raise ValueError('Archive payload mismatch: '+name)
    print(out); print('Verified',len(FILES),'files;',out.stat().st_size,'bytes')

if __name__=='__main__': main()
