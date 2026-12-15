"""Build the additive offline dynamics revision, verifying exact tar payloads."""
import io
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in (
    'self_distill_dynamics.py','run_self_distill_dynamics.py',
    'slurm_self_distill_dynamics.sh','README_self_distill_dynamics_zh.md')]
FILES+=['tests/test_self_distill_dynamics.py']


def main():
    out=ROOT/'paper-workspace/submission/places365-self-dynamics-v2-upload-2026-10-15.tar.gz'
    payload={n:(ROOT/n).read_bytes() for n in FILES}
    shell=payload['scripts/places365_official_sit/slurm_self_distill_dynamics.sh']
    assert shell.startswith(b'#!/bin/bash\n') and b'\r' not in shell
    with tarfile.open(out,'w:gz') as tar:
        for n,value in payload.items():
            info=tarfile.TarInfo(n);info.size=len(value);info.mode=0o644
            tar.addfile(info,io.BytesIO(value))
    with tarfile.open(out) as tar:
        assert tar.getnames()==FILES
        for n,value in payload.items():assert tar.extractfile(n).read()==value
    print(out);print(out.stat().st_size,'bytes;',len(FILES),'verified files')


if __name__=='__main__':main()
