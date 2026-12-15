"""Build a new-files-only offline upload and pin the audited control receipts."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_warm50k_1k_v2 import run as previous

FOLDER = 'experiments/sra_cosine_teacher_1k/'
NAMES = (
    FOLDER+'core.py', FOLDER+'reference.py', FOLDER+'run.py',
    FOLDER+'README.md', FOLDER+'requirements.txt',
    'scripts/places365_official_sit/slurm_sra_cosine_teacher_1k.sh',
    'scripts/places365_official_sit/submit_sra_cosine_teacher_1k.sh',
    'scripts/build_sra_cosine_teacher_1k_upload.py',
    'tests/test_sra_cosine_teacher_core.py',
    'tests/test_sra_cosine_teacher_workflow.py',
)
ARCHIVE = 'results/places365_sra_warm50k_1k_v2_evidence_20261027_185739_301743.tar.gz'
OUT = 'paper-workspace/submission/sra-cosine-teacher-1k-upload-2026-10-28.tar.gz'


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False)+'\n').encode('utf-8')


def reference_expected(path):
    with tarfile.open(path, 'r:gz') as archive:
        names = archive.getnames()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate reference evidence members')
        files = {}
        for member in archive.getmembers():
            pure = PurePosixPath(member.name)
            if not member.isfile() or pure.is_absolute() or '..' in pure.parts:
                raise ValueError('Unsafe reference evidence member')
            name = member.name
            if name in ('run/PROTOCOL.json', 'run/SUMMARY.json', 'run/MAPPING_GATE.json') or (
                    name.startswith(('run/baseline/', 'run/sra/')) and name.endswith('.json')):
                files[name.removeprefix('run/')] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
        protocol = json.load(archive.extractfile('run/PROTOCOL.json'))
        summary = json.load(archive.extractfile('run/SUMMARY.json'))
        if (protocol.get('version') != 'sra_warm50k_1k_v2' or summary.get('status') != 'COMPLETE'
                or summary.get('workflow_signature') != previous.base.signature(protocol)):
            raise ValueError('Reference is not the audited complete warm50K v2 experiment')
        for condition in ('baseline', 'sra'):
            for weights in ('model', 'ema'):
                expected = condition+'/eval/sra/'+weights+'/DONE.json'
                if expected not in files:
                    raise ValueError('Missing control evaluation: '+expected)
    return dict(version=1, run_relative='results/places365_sra_warm50k_1k_v2',
        source_archive=Path(path).name, files=dict(sorted(files.items())))


def build():
    deps = previous.sources()
    data = {name:(ROOT/name).read_bytes() for name in NAMES}
    generated = {
        FOLDER+'PROJECT_SOURCES.json':encode(dict(project_sources=deps,
            scope='All existing94 warm50K v2 sources remain immutable; only new experiment files are uploaded')),
        FOLDER+'REFERENCE_EXPECTED.json':encode(reference_expected(ROOT/ARCHIVE)),
    }
    # Mechanical generated receipts; hand-written code is edited with apply_patch.
    for name, value in generated.items():
        (ROOT/name).write_bytes(value)
        data[name] = value
    for name, value in data.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in deps:
            raise ValueError('Additive upload violation: '+name)
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value
                or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target = ROOT/OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(value), 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(temp, 'r:gz') as archive:
        if archive.getnames() != list(data) or any(archive.extractfile(n).read()!=v for n,v in data.items()):
            raise ValueError('Upload differs from intended source bytes')
    temp.replace(target)
    print(target)
    print(target.stat().st_size, 'bytes;', len(data), 'new files;', len(deps), 'existing sources checked, not overwritten')
    return target


if __name__ == '__main__':
    build()
