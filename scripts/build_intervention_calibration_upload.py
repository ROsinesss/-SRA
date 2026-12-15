"""Additive upload to the already installed offline experiment project."""
import io
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('calibrate_teacher_intervention.py',
    'slurm_intervention_calibration.sh','README_intervention_calibration_zh.md')]+['tests/test_intervention_calibration.py']


def main():
    expected={n:(ROOT/n).read_bytes() for n in FILES}
    out=ROOT/'paper-workspace/submission/places365-intervention-calibration-upload-2026-10-11.tar.gz'
    with tarfile.open(out,'w:gz') as tar:
        for name,data in expected.items():
            info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
    with tarfile.open(out,'r:gz') as tar:
        assert len(tar.getnames())==len(expected) and set(tar.getnames())==set(expected)
        for name,data in expected.items():
            assert tar.extractfile(name).read()==data
            if name.endswith('.py'):compile(data,name,'exec')
            if name.endswith('.sh'):assert b'\r' not in data
    print(out);print('Verified',len(expected),'files;',out.stat().st_size,'bytes')


if __name__=='__main__':main()
