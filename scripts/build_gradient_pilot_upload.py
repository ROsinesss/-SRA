"""Build and verify explicit incremental upload. No weight/download/hash sidecar."""
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=[
    'scripts/places365_official_sit/gradient_pilot.py',
    'scripts/places365_official_sit/run_gradient_pilot.py',
    'scripts/places365_official_sit/slurm_gradient_pilot.sh',
    'scripts/places365_official_sit/README_gradient_pilot_zh.md',
    'tests/test_gradient_pilot.py',
]

def main():
    out=ROOT/'paper-workspace/submission/places365-gradient-pilot-upload-2026-10-09.tar.gz'
    with tarfile.open(out,'w:gz') as t:
        for n in FILES:t.add(ROOT/n,arcname=n,recursive=False)
    with tarfile.open(out,'r:gz') as t:
        assert len(t.getmembers())==len(FILES) and set(t.getnames())==set(FILES)
        for n in FILES:
            b=t.extractfile(n).read();assert b==(ROOT/n).read_bytes()
            if n.endswith('.py'):compile(b,n,'exec')
            if n.endswith('.sh'):assert b'\r\n' not in b and b.startswith(b'#!/bin/bash\n')
    print(out);print('verified',len(FILES),'members;',out.stat().st_size,'bytes')

if __name__=='__main__':main()
