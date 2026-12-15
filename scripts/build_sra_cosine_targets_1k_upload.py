"""Build additive target/strength upload bound to the audited combo evidence."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_cosine_combo_1k import run as previous

FOLDER='experiments/sra_cosine_targets_1k/'
FILES=(FOLDER+'core.py',FOLDER+'reference.py',FOLDER+'run.py',FOLDER+'README.md',FOLDER+'requirements.txt',
    'scripts/places365_official_sit/slurm_sra_cosine_targets_1k.sh',
    'scripts/places365_official_sit/submit_sra_cosine_targets_1k.sh',
    'scripts/build_sra_cosine_targets_1k_upload.py',
    'tests/test_sra_cosine_targets_core.py','tests/test_sra_cosine_targets_workflow.py')
ARCHIVE='results/places365_sra_cosine_combo_1k_evidence_20261030_213619_874252.tar.gz'
OUT='paper-workspace/submission/sra-cosine-targets-1k-upload-2026-10-30.tar.gz'


def encode(value):return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8')


def reference_expected(path):
    with tarfile.open(path,'r:gz') as tar:
        members=tar.getmembers()
        if len(members)!=len({m.name for m in members}):raise ValueError('Duplicate combo evidence member')
        files={};bundles={}
        for member in members:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Unsafe combo evidence member')
            if member.name.startswith('run/') and member.name.endswith('.json'):
                files[member.name.removeprefix('run/')]=hashlib.sha256(tar.extractfile(member).read()).hexdigest()
        js=lambda name:json.load(tar.extractfile(name))
        cfg,summary=js('run/PROTOCOL.json'),js('run/SUMMARY.json')
        if (cfg.get('version')!='sra_cosine_combo_1k_v1' or summary.get('status')!='COMPLETE'
                or summary['workflow_signature']!=previous.base.signature(cfg) or cfg['sources']!=previous.sources()):
            raise ValueError('Expected unchanged completed combo evidence')
        bundles=cfg['reference']['bundles']
        for label,bundle in bundles.items():
            for name,digest in bundle['files'].items():
                if hashlib.sha256(tar.extractfile('reference/'+label+'/'+name).read()).hexdigest()!=digest:
                    raise ValueError('Nested historical reference changed')
        for condition in ('combo',):
            for weights in ('model','ema'):
                if condition+'/eval/sra/'+weights+'/DONE.json' not in files:
                    raise ValueError('Missing completed combo evaluation')
    return dict(version=1,run_relative='results/places365_sra_cosine_combo_1k_v1',
        source_archive=Path(path).name,files=dict(sorted(files.items())),prior_bundles=bundles)


def build():
    deps=previous.sources()
    data={name:(ROOT/name).read_bytes() for name in FILES}
    generated={FOLDER+'PROJECT_SOURCES.json':encode(dict(project_sources=deps,
        scope='All130 existing sources immutable; upload adds only the two target/strength forks')),
        FOLDER+'REFERENCE_EXPECTED.json':encode(reference_expected(ROOT/ARCHIVE))}
    for name,value in generated.items():
        (ROOT/name).write_bytes(value);data[name]=value
    for name,value in data.items():
        pure=PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or name in deps:raise ValueError('Additive upload violation')
        if name.endswith('.py'):compile(value,name,'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target=ROOT/OUT;target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as tar:
        for name,value in data.items():
            item=tarfile.TarInfo(name);item.size=len(value);item.mode=0o644
            tar.addfile(item,io.BytesIO(value))
    with tarfile.open(temp,'r:gz') as tar:
        if tar.getnames()!=list(data) or any(tar.extractfile(n).read()!=v for n,v in data.items()):
            raise ValueError('Upload byte mismatch')
    temp.replace(target)
    print(target);print(target.stat().st_size,'bytes;',len(data),'new files;',len(deps),'unchanged old dependencies')
    return target


if __name__=='__main__':build()


