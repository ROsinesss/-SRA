"""Package additive v2 tooling plus the byte-identical pinned v1 oracle."""
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_numeric_parity_v2 import diagnostics as d


def main():
    d.p.upstream()
    old = ROOT/'paper-workspace/submission/sra-numeric-parity-upload-2026-10-17.tar.gz'
    with tarfile.open(old) as tar:
        data = {m.name:tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    # Never ship a silently changed oracle/helper under the old receipt.
    for name, value in data.items():
        if (ROOT/name).read_bytes() != value:
            raise ValueError('Original payload source changed: '+name)
    files = ['experiments/sra_numeric_parity_v2/'+n for n in
             ('diagnostics.py', 'run.py', 'README.md', 'requirements.txt')]
    files += ['tests/test_sra_numeric_parity_v2.py',
              'scripts/places365_official_sit/slurm_sra_numeric_parity_v2.sh']
    data.update({n:(ROOT/n).read_bytes() for n in files})
    deps = {}
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if not name:
            continue
        path = Path(name).resolve()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT):
            relative = path.relative_to(ROOT).as_posix()
            if relative not in data and path != Path(__file__).resolve():
                deps[relative] = d.p.digest(path)
    receipt = json.dumps(dict(project_sources=deps, scope='Existing dependencies; no shared training files overwritten'), indent=2).encode()
    receipt_name = 'experiments/sra_numeric_parity_v2/PROJECT_SOURCES.json'
    (ROOT/receipt_name).write_bytes(receipt)
    data[receipt_name] = receipt
    shell = data['scripts/places365_official_sit/slurm_sra_numeric_parity_v2.sh']
    assert shell.startswith(b'#!/bin/bash\n') and b'\r' not in shell and b'local -n' not in shell
    out = ROOT/'paper-workspace/submission/sra-numeric-parity-v2-upload-2026-10-17.tar.gz'
    with tarfile.open(out, 'w:gz') as tar:
        for name, value in data.items():
            item = tarfile.TarInfo(name); item.size = len(value); item.mode = 0o644
            tar.addfile(item, io.BytesIO(value))
    with tarfile.open(out) as tar:
        assert tar.getnames() == list(data)
        for name, value in data.items():
            assert tar.extractfile(name).read() == value
            if name.endswith('.py'):
                compile(value, name, 'exec')
    print(out)
    print(out.stat().st_size, 'bytes;', len(data), 'files;', len(deps), 'existing dependencies pinned')


if __name__ == '__main__':
    main()
