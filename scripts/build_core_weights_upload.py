"""Build offline restore wrapper plus provenance reference from verified prior evidence."""
import io
import json
from pathlib import Path
import tarfile
from audit_mechanism_results import readtar, digest

ROOT=Path(__file__).resolve().parents[1]
REF='scripts/places365_official_sit/core_weights_reference.json'
FILES=['scripts/places365_official_sit/restore_core_weights.py',
       'scripts/places365_official_sit/slurm_restore_core_weights.sh',
       'scripts/places365_official_sit/README_restore_core_weights_zh.md',
       'tests/test_restore_core_weights.py']

def reference():
    source=ROOT/'results/places365_mechanism_pilot_v1_ALL_RESULTS.tar.gz'
    outer=readtar(source.read_bytes());ref=dict(source=source.name,source_digest=digest(source.read_bytes()),arms={})
    for arm in ('baseline','repa','repa_linear'):
        receipt=json.loads(outer[arm+'_COMPLETE.json'])
        b=outer[arm+'_evidence.tar.gz'];assert digest(b)==receipt['archive_digest']
        inner=readtar(b);assert set(inner)==set(receipt['files'])
        for n,b in inner.items():assert digest(b)==receipt['files'][n]
        def get(name):
            found=[b for n,b in inner.items() if n.endswith('/'+name)]
            assert len(found)==1
            return json.loads(found[0])
        ref['arms'][arm]=dict(metadata=get('metadata.json'),checkpoint_digest=get('DONE.json')['protocol']['checkpoint'],
            probe=get('probe.json'),diagnostics={f'diagnostics_{s:04d}.json':get(f'diagnostics_{s:04d}.json') for s in (0,500,1000)})
        for n,h in get('metadata.json')['protocol']['sources'].items():assert digest((ROOT/n).read_bytes())==h
    return ref

def main():
    generated=json.dumps(reference(),ensure_ascii=False,indent=2).encode()
    expected={n:(ROOT/n).read_bytes() for n in FILES};expected[REF]=generated
    out=ROOT/'paper-workspace/submission/places365-core-weights-upload-2026-10-09.tar.gz'
    with tarfile.open(out,'w:gz') as t:
        for n,b in expected.items():
            info=tarfile.TarInfo(n);info.size=len(b);info.mode=0o644;t.addfile(info,io.BytesIO(b))
    with tarfile.open(out,'r:gz') as t:
        assert len(t.getnames())==len(expected) and set(t.getnames())==set(expected)
        for n,b in expected.items():
            assert t.extractfile(n).read()==b
            if n.endswith('.py'):compile(b,n,'exec')
            if n.endswith('.sh'):assert b'\r\n' not in b
    print(out);print('verified',len(expected),'members;',out.stat().st_size,'bytes')

if __name__=='__main__':main()
