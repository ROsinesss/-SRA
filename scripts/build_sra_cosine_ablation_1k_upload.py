"""Create an additive offline upload, binding actual completed cosine controls."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_cosine_teacher_1k import run as previous

FOLDER = 'experiments/sra_cosine_ablation_1k/'
NAMES = (
    FOLDER+'core.py', FOLDER+'reference.py', FOLDER+'run.py',
    FOLDER+'README.md', FOLDER+'requirements.txt',
    'scripts/places365_official_sit/slurm_sra_cosine_ablation_1k.sh',
    'scripts/places365_official_sit/submit_sra_cosine_ablation_1k.sh',
    'scripts/build_sra_cosine_ablation_1k_upload.py',
    'tests/test_sra_cosine_ablation_core.py',
    'tests/test_sra_cosine_ablation_workflow.py',
)
ARCHIVE = 'results/places365_sra_cosine_teacher_1k_evidence_20261029_034717_730592.tar.gz'
OUT = 'paper-workspace/submission/sra-cosine-ablation-1k-upload-2026-10-29.tar.gz'


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False)+'\n').encode('utf-8')


def reference_expected(path):
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len({m.name for m in members}):
            raise ValueError('Duplicate reference members')
        files, warm_files = {}, {}
        for member in members:
            pure = PurePosixPath(member.name)
            if (not member.isfile() or pure.is_absolute() or '..' in pure.parts
                    or '\\' in member.name or ':' in member.name):
                raise ValueError('Unsafe reference evidence member')
            name = member.name
            if name in ('run/PROTOCOL.json', 'run/SUMMARY.json', 'run/MAPPING_GATE.json') or (
                    name.startswith('run/cos_ema099/') and name.endswith('.json')):
                files[name.removeprefix('run/')] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
            if name.startswith('reference/'):
                warm_files[name.removeprefix('reference/')] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
        cfg = json.load(archive.extractfile('run/PROTOCOL.json'))
        summary = json.load(archive.extractfile('run/SUMMARY.json'))
        if (cfg.get('version') != 'sra_cosine_teacher_1k_v1' or summary.get('status') != 'COMPLETE'
                or summary.get('workflow_signature') != previous.base.signature(cfg)
                or cfg['reference']['files'] != warm_files
                or cfg['sources'] != previous.sources()):
            raise ValueError('Expected the audited unchanged completed cosine experiment')
        for weights in ('model','ema'):
            if 'cos_ema099/eval/sra/'+weights+'/DONE.json' not in files:
                raise ValueError('Missing original cosine control evaluation')
    return dict(version=1,run_relative='results/places365_sra_cosine_teacher_1k_v1',
        source_archive=Path(path).name, files=dict(sorted(files.items())),
        warm_files=dict(sorted(warm_files.items())))


def build():
    deps = previous.sources()
    data = {name:(ROOT/name).read_bytes() for name in NAMES}
    generated = {
        FOLDER+'PROJECT_SOURCES.json':encode(dict(project_sources=deps,
            scope='All106 existing sources remain immutable; upload only new ablation files')),
        FOLDER+'REFERENCE_EXPECTED.json':encode(reference_expected(ROOT/ARCHIVE)),
    }
    # Generated build receipts, not hand-written source edits.
    for name,value in generated.items():
        (ROOT/name).write_bytes(value)
        data[name] = value
    for name,value in data.items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or name in deps:
            raise ValueError('Additive upload violation')
        if name.endswith('.py'):
            compile(value,name,'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value
                or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target = ROOT/OUT
    target.parent.mkdir(parents=True,exist_ok=True)
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for name,value in data.items():
            item = tarfile.TarInfo(name)
            item.size,item.mode = len(value),0o644
            archive.addfile(item,io.BytesIO(value))
    with tarfile.open(temp,'r:gz') as archive:
        if archive.getnames() != list(data) or any(archive.extractfile(n).read()!=v for n,v in data.items()):
            raise ValueError('Upload differs from intended source bytes')
    temp.replace(target)
    print(target)
    print(target.stat().st_size,'bytes;',len(data),'new files;',len(deps),'old sources verified, not overwritten')
    return target


if __name__=='__main__':
    build()
