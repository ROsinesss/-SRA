"""Build incremental offline follow-up package; no large artifacts."""
import io
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/core_content_followup.py',
       'scripts/places365_official_sit/slurm_core_content_followup.sh',
       'scripts/places365_official_sit/README_core_content_followup_zh.md',
       'tests/test_core_content_followup.py']

def main():
    expected={n:(ROOT/n).read_bytes() for n in FILES}
    target=ROOT/'paper-workspace/submission/places365-core-content-upload-2026-10-10.tar.gz'
    with tarfile.open(target,'w:gz') as t:
        for n,b in expected.items():
            info=tarfile.TarInfo(n);info.size=len(b);info.mode=0o644;t.addfile(info,io.BytesIO(b))
    with tarfile.open(target,'r:gz') as t:
        assert len(t.getnames())==len(expected) and set(t.getnames())==set(expected)
        for n,b in expected.items():
            assert t.extractfile(n).read()==b
            if n.endswith('.py'):compile(b,n,'exec')
            if n.endswith('.sh'):assert b'\r\n' not in b
    print(target);print('Verified',len(expected),'members;',target.stat().st_size,'bytes')

if __name__=='__main__':main()
