"""Build the five-file offline warm-start experiment; old sources untouched."""
import io
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in (
    'anchored_self_distill.py','run_anchored_self_distill.py',
    'slurm_anchored_self_distill.sh','README_anchored_self_distill_zh.md')]
FILES+=['tests/test_anchored_self_distill.py']


def main():
    out=ROOT/'paper-workspace/submission/places365-anchored-mid50k-upload-2026-10-16.tar.gz'
    payload={n:(ROOT/n).read_bytes() for n in FILES}
    shell=payload['scripts/places365_official_sit/slurm_anchored_self_distill.sh']
    assert shell.startswith(b'#!/bin/bash\n') and b'\r' not in shell
    with tarfile.open(out,'w:gz') as tar:
        for n,value in payload.items():
            item=tarfile.TarInfo(n);item.size=len(value);item.mode=0o644
            tar.addfile(item,io.BytesIO(value))
    with tarfile.open(out) as tar:
        assert tar.getnames()==FILES
        for n,value in payload.items():
            assert tar.extractfile(n).read()==value
            if n.endswith('.py'):compile(value,n,'exec')
    print(out);print(out.stat().st_size,'bytes;',len(FILES),'verified members')


if __name__=='__main__':main()
