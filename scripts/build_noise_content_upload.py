"""Build and verify the additive offline A+B1 upload archive."""
import io
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in
       ('noise_content_readout.py','slurm_noise_content_readout.sh','README_noise_content_readout_zh.md')]
FILES+=['tests/test_noise_content_readout.py']


def main():
    out=ROOT/'paper-workspace/submission/places365-noise-content-upload-2026-10-13.tar.gz'
    expected={name:(ROOT/name).read_bytes() for name in FILES}
    with tarfile.open(out,'w:gz') as tar:
        for name,data in expected.items():
            info=tarfile.TarInfo(name); info.size=len(data); info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
    with tarfile.open(out,'r:gz') as tar:
        assert tar.getnames()==FILES
        for name,data in expected.items(): assert tar.extractfile(name).read()==data
    print(out)
    print('Verified',len(FILES),'additive files;',out.stat().st_size,'bytes')


if __name__=='__main__': main()
