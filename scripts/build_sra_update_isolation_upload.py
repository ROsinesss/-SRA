"""Build an additive, offline one-update isolation payload."""
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_update_isolation import isolation as i


def main():
    i.p.upstream()
    previous=ROOT/'paper-workspace/submission/sra-numeric-parity-v2-upload-2026-10-17.tar.gz'
    with tarfile.open(previous) as tar:
        data={m.name:tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    for name,value in data.items():
        if (ROOT/name).read_bytes()!=value:
            raise ValueError('Previous source payload changed: '+name)
    names=['experiments/sra_update_isolation/'+n for n in ('isolation.py','run.py','README.md','requirements.txt')]
    names+=['tests/test_sra_update_isolation.py','scripts/places365_official_sit/slurm_sra_update_isolation.sh']
    data.update({n:(ROOT/n).read_bytes() for n in names})
    deps={}
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if not path:continue
        path=Path(path).resolve()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT):
            name=path.relative_to(ROOT).as_posix()
            if name not in data and path!=Path(__file__).resolve():deps[name]=i.p.digest(path)
    name='experiments/sra_update_isolation/PROJECT_SOURCES.json'
    data[name]=json.dumps(dict(project_sources=deps,scope='Existing dependency receipts; no shared training code overwritten'),indent=2).encode()
    (ROOT/name).write_bytes(data[name])
    shell=data['scripts/places365_official_sit/slurm_sra_update_isolation.sh']
    assert shell.startswith(b'#!/bin/bash\n') and b'\r' not in shell and b'local -n' not in shell
    out=ROOT/'paper-workspace/submission/sra-update-isolation-upload-2026-10-18.tar.gz'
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
    print(out.stat().st_size,'bytes;',len(data),'files;',len(deps),'existing dependencies pinned')


if __name__=='__main__':main()
