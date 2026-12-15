"""Build an additive v2 recovery upload, preserving all audited old sources."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_warm50k_mapping_diagnostic import run as diagnostic

NAMES = (
    'experiments/sra_warm50k_1k_v2/run.py',
    'experiments/sra_warm50k_1k_v2/gate.py',
    'experiments/sra_warm50k_1k_v2/README.md',
    'experiments/sra_warm50k_1k_v2/requirements.txt',
    'scripts/places365_official_sit/slurm_sra_warm50k_1k_v2.sh',
    'scripts/places365_official_sit/submit_sra_warm50k_1k_v2.sh',
    'scripts/build_sra_warm50k_1k_v2_upload.py',
    'tests/test_sra_warm50k_v2_gate.py',
    'tests/test_sra_warm50k_v2_workflow.py',
)


def main():
    deps = diagnostic.sources()
    data = {name:(ROOT/name).read_bytes() for name in NAMES}
    name = 'experiments/sra_warm50k_1k_v2/PROJECT_SOURCES.json'
    data[name] = (json.dumps(dict(project_sources=deps,
        scope='All audited v1 and diagnostic sources are immutable; v2 upload is additive only'), indent=2)+'\n').encode()
    (ROOT/name).write_bytes(data[name])  # Generated build receipt, not hand-edited code.
    for name, value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Additive upload violation: '+name)
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value
                or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    out = ROOT/'paper-workspace/submission/sra-warm50k-1k-v2-upload-2026-10-26.tar.gz'
    temp = out.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(value), 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(temp) as archive:
        if archive.getnames() != list(data) or any(archive.extractfile(n).read()!=v for n,v in data.items()):
            raise ValueError('Extracted upload differs from the intended bytes')
    temp.replace(out)
    print(out)
    print(out.stat().st_size, 'bytes;', len(data), 'new files;', len(deps), 'old sources checked, not overwritten')


if __name__ == '__main__':
    main()
