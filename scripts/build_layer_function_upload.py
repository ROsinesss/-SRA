"""Small incremental offline upload; verify all members without extracting."""
import io
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('layer_guidance_pilot.py','core_function_test.py',
       'run_layer_function_pilot.py','slurm_layer_function_pilot.sh','README_layer_function_pilot_zh.md')]+['tests/test_layer_function_pilot.py']
def main():
    expected={n:(ROOT/n).read_bytes() for n in FILES}
    out=ROOT/'paper-workspace/submission/places365-layer-function-upload-2026-10-10.tar.gz'
    with tarfile.open(out,'w:gz') as t:
        for n,b in expected.items():
            item=tarfile.TarInfo(n);item.size=len(b);item.mode=0o644;t.addfile(item,io.BytesIO(b))
    with tarfile.open(out,'r:gz') as t:
        assert len(t.getnames())==len(expected) and set(t.getnames())==set(expected)
        for n,b in expected.items():
            assert t.extractfile(n).read()==b
            if n.endswith('.py'):compile(b,n,'exec')
            if n.endswith('.sh'):assert b'\r\n' not in b
    print(out);print('Verified',len(expected),'files;',out.stat().st_size,'bytes')
if __name__=='__main__':main()
