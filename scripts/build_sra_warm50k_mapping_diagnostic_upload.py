"""Additive diagnostic upload; never overwrites the failed training pipeline."""
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_warm50k_1k import run as old

NAMES=(
    'experiments/sra_warm50k_mapping_diagnostic/run.py',
    'experiments/sra_warm50k_mapping_diagnostic/diagnostics.py',
    'experiments/sra_warm50k_mapping_diagnostic/README.md',
    'experiments/sra_warm50k_mapping_diagnostic/requirements.txt',
    'scripts/places365_official_sit/slurm_sra_warm50k_mapping_diagnostic.sh',
    'scripts/build_sra_warm50k_mapping_diagnostic_upload.py',
    'tests/test_sra_warm50k_mapping_diagnostic.py',
)


def main():
    deps=old.sources()
    data={name:(ROOT/name).read_bytes() for name in NAMES}
    name='experiments/sra_warm50k_mapping_diagnostic/PROJECT_SOURCES.json'
    value=dict(project_sources=deps,scope='Immutable original failed warm50K training and its complete dependency closure')
    data[name]=(json.dumps(value,indent=2)+'\n').encode()
    (ROOT/name).write_bytes(data[name])
    for name,value in data.items():
        path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:raise ValueError('Additive-only violation')
        if name.endswith('.py'):compile(value,name,'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value):raise ValueError('Expected portable LF Bash')
    out=ROOT/'paper-workspace/submission/sra-warm50k-mapping-diagnostic-upload-2026-10-26.tar.gz'
    temp=out.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for name,value in data.items():
            item=tarfile.TarInfo(name);item.size=len(value);item.mode=0o644
            archive.addfile(item,io.BytesIO(value))
    with tarfile.open(temp) as archive:
        assert archive.getnames()==list(data)
        assert all(archive.extractfile(name).read()==value for name,value in data.items())
    temp.replace(out)
    print(out)
    print(out.stat().st_size,'bytes;',len(data),'new files;',len(deps),'existing source files checked, not overwritten')


if __name__=='__main__':main()
