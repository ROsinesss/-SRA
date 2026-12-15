"""Build verified additive offline C upload, no checkpoints or data included."""
import io
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/places365_official_sit/'+n for n in ('window_sampling.py','run_window_sampling.py',
       'slurm_window_sampling.sh','README_window_sampling_zh.md')]+['tests/test_window_sampling.py']


def main():
    out=ROOT/'paper-workspace/submission/places365-window-sampling-upload-2026-10-13.tar.gz'
    expected={n:(ROOT/n).read_bytes() for n in FILES}
    with tarfile.open(out,'w:gz') as tar:
        for name,data in expected.items():
            info=tarfile.TarInfo(name); info.size=len(data); info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
    with tarfile.open(out) as tar:
        assert tar.getnames()==FILES
        for name,data in expected.items(): assert tar.extractfile(name).read()==data
    print(out); print('Verified',len(FILES),'files;',out.stat().st_size,'bytes')


if __name__=='__main__': main()
