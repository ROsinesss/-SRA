"""Build pinned-upstream additive parity payload and dependency receipts."""
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_numeric_parity import parity


def main():
    parity.upstream()  # Verify immutable vendor bytes before packaging.
    files=['experiments/sra_numeric_parity/'+n for n in (
        'README.md','requirements.txt','parity.py','run.py','vendor/ORIGIN.json',
        'vendor/loss.py','vendor/sit.py','vendor/train.py','vendor/LICENSE')]
    files+=['scripts/places365_official_sit/slurm_sra_numeric_parity.sh','tests/test_sra_numeric_parity.py']
    deps={}
    for module in list(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if not name:continue
        path=Path(name).resolve()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT):
            relative=path.relative_to(ROOT).as_posix()
            if relative not in files and relative!=Path(__file__).relative_to(ROOT).as_posix():
                deps[relative]=parity.digest(path)
    manifest=dict(project_sources=deps,scope='Existing project modules must match these bytes; upload does not overwrite them')
    data={n:(ROOT/n).read_bytes() for n in files}
    data['experiments/sra_numeric_parity/PROJECT_SOURCES.json']=json.dumps(manifest,indent=2).encode()
    # Generated build receipt, also needed by a local CLI smoke run.
    (ROOT/'experiments/sra_numeric_parity/PROJECT_SOURCES.json').write_bytes(data['experiments/sra_numeric_parity/PROJECT_SOURCES.json'])
    shell=data['scripts/places365_official_sit/slurm_sra_numeric_parity.sh']
    assert shell.startswith(b'#!/bin/bash\n') and b'\r' not in shell and b'local -n' not in shell
    out=ROOT/'paper-workspace/submission/sra-numeric-parity-upload-2026-10-17.tar.gz'
    with tarfile.open(out,'w:gz') as tar:
        for name,value in data.items():
            item=tarfile.TarInfo(name);item.size=len(value);item.mode=0o644
            tar.addfile(item,io.BytesIO(value))
    with tarfile.open(out) as tar:
        assert tar.getnames()==list(data)
        for name,value in data.items():
            assert tar.extractfile(name).read()==value
            if name.endswith('.py'):compile(value,name,'exec')
    print(out)
    print(out.stat().st_size,'bytes',len(data),'files;',len(deps),'existing project sources pinned')


if __name__=='__main__':main()
