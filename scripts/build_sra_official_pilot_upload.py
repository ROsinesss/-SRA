"""Build and re-read a small additive offline pilot upload; never bundle weights."""
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_official_pilot import core, run
from scripts.disploss_paper_repro import sample_adm_npz
import vae_utils


def main():
    core.upstream()
    deps = {}
    for module in list(sys.modules.values()):
        value = getattr(module, '__file__', None)
        if not value:
            continue
        path = Path(value).resolve()
        if path.is_file() and path.suffix == '.py' and path.is_relative_to(ROOT):
            name = path.relative_to(ROOT).as_posix()
            if not name.startswith('experiments/sra_official_pilot/') and path != Path(__file__).resolve():
                deps[name] = core.sha256(path)
    for name in ('scripts/disploss_official_sit/eval_adm_fid_official.py',
                 'sitecustomize.py',
                 'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml'):
        deps[name] = core.sha256(ROOT/name)
    manifest = dict(project_sources=dict(sorted(deps.items())),
        scope='Existing local project dependencies; checked on server, never overwritten by this incremental upload')
    name = 'experiments/sra_official_pilot/PROJECT_SOURCES.json'
    # A generated receipt, not a hand-authored code edit.
    (ROOT/name).write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    names = ['experiments/sra_official_pilot/'+n for n in
             ('core.py','run.py','sample.py','evaluate.py','README.md','requirements.txt','PROJECT_SOURCES.json')]
    names += ['experiments/sra_numeric_parity/vendor/'+n for n in ('sit.py','loss.py','train.py','ORIGIN.json','LICENSE')]
    names += ['tests/test_sra_official_pilot.py', 'scripts/places365_official_sit/slurm_sra_official_pilot.sh',
              'scripts/build_sra_official_pilot_upload.py']
    data = {n:(ROOT/n).read_bytes() for n in names}
    shell = data['scripts/places365_official_sit/slurm_sra_official_pilot.sh']
    if b'\r' in shell or not shell.startswith(b'#!/bin/bash\n') or b'local -n' in shell:
        raise ValueError('Slurm wrapper is not portable LF Bash')
    out = ROOT/'paper-workspace/submission/sra-official-pilot-upload-2026-10-18.tar.gz'
    with tarfile.open(out, 'w:gz') as archive:
        for name, value in data.items():
            item = tarfile.TarInfo(name)
            item.size = len(value)
            item.mode = 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(out) as archive:
        assert archive.getnames() == list(data)
        for name, value in data.items():
            assert archive.extractfile(name).read() == value
            if name.endswith('.py'):
                compile(value, name, 'exec')
    print(out)
    print(out.stat().st_size, 'bytes;', len(data), 'files;', len(deps), 'existing dependencies receipted')


if __name__ == '__main__':
    main()
