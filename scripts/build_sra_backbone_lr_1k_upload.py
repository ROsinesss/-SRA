"""Build additive high-backbone-LR upload bound to actual completed lowLR evidence."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_cosine_targets_1k import run as previous

FOLDER='experiments/sra_backbone_lr_1k/'
FILES=(FOLDER+'core.py',FOLDER+'reference.py',FOLDER+'run.py',FOLDER+'README.md',FOLDER+'requirements.txt',
    'scripts/places365_official_sit/slurm_sra_backbone_lr_1k.sh',
    'scripts/places365_official_sit/submit_sra_backbone_lr_1k.sh',
    'scripts/build_sra_backbone_lr_1k_upload.py',
    'tests/test_sra_backbone_lr_core.py','tests/test_sra_backbone_lr_workflow.py')
ARCHIVE='results/places365_sra_cosine_targets_1k_evidence_20261031_143122_095419.tar.gz'
LEGACY_ARCHIVE='results/places365_sra_warm50k_1k_v2_evidence_20261027_185739_301743.tar.gz'
OUT='paper-workspace/submission/sra-backbone-lr-sl1-1k-upload-2026-10-31.tar.gz'


def encode(value):return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8')


def reference_expected(path):
    with tarfile.open(path,'r:gz') as tar:
        members=tar.getmembers()
        if len(members)!=len({m.name for m in members}):raise ValueError('Duplicate lowLR target evidence member')
        files={};bundles={}
        for member in members:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Unsafe lowLR target evidence member')
            if member.name.startswith('run/') and member.name.endswith('.json'):
                files[member.name.removeprefix('run/')]=hashlib.sha256(tar.extractfile(member).read()).hexdigest()
        js=lambda name:json.load(tar.extractfile(name))
        cfg,summary=js('run/PROTOCOL.json'),js('run/SUMMARY.json')
        if (cfg.get('version')!='sra_cosine_targets_1k_v1' or summary.get('status')!='COMPLETE'
                or summary['workflow_signature']!=previous.base.signature(cfg) or cfg['sources']!=previous.sources()):
            raise ValueError('Expected unchanged completed lowLR target evidence')
        bundles=cfg['reference']['bundles']
        for label,bundle in bundles.items():
            for name,digest in bundle['files'].items():
                if hashlib.sha256(tar.extractfile('reference/'+label+'/'+name).read()).hexdigest()!=digest:
                    raise ValueError('Nested historical reference changed')
        for condition in ('residual_top64','strong_cosine'):
            for weights in ('model','ema'):
                if condition+'/eval/sra/'+weights+'/DONE.json' not in files:
                    raise ValueError('Missing completed lowLR targets evaluation')
    # The new residual arm uses Smooth-L1, so bind the actual old Smooth-L1
    # residual outputs instead of relabelling the completed cosine arm.
    with tarfile.open(ROOT/LEGACY_ARCHIVE,'r:gz') as tar:
        members=tar.getmembers()
        if len(members)!=len({m.name for m in members}):raise ValueError('Duplicate Smooth-L1 evidence member')
        legacy_files={}
        for member in members:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Unsafe Smooth-L1 evidence member')
            if member.name.startswith('run/top64/') and member.name.endswith('.json'):
                legacy_files[member.name.removeprefix('run/')]=hashlib.sha256(tar.extractfile(member).read()).hexdigest()
        js=lambda name:json.load(tar.extractfile(name))
        old_cfg,old_summary=js('run/PROTOCOL.json'),js('run/SUMMARY.json')
        if (old_cfg.get('version')!='sra_warm50k_1k_v2' or old_summary.get('status')!='COMPLETE'
                or old_summary['workflow_signature']!=previous.base.signature(old_cfg)
                or old_cfg.get('source_receipt')!=cfg['source_receipt']
                or old_cfg.get('alignment',{}).get('type')!='sml1'
                or old_cfg['alignment'].get('beta')!=.05 or len(legacy_files)!=118):
            raise ValueError('Expected actual completed Top64 Smooth-L1 reference')
        previous.reference.assert_common(old_cfg,cfg)
        # These root JSONs were already bound by the prior warm reference.
        warm=bundles['warm']
        for name in ('PROTOCOL.json','SUMMARY.json','MAPPING_GATE.json'):
            if hashlib.sha256(tar.extractfile('run/'+name).read()).hexdigest()!=warm['files'][name]:
                raise ValueError('Smooth-L1 root differs from prior warm reference')
        for weights in ('model','ema'):
            if 'top64/eval/sra/'+weights+'/DONE.json' not in legacy_files:
                raise ValueError('Missing completed Smooth-L1 Top64 evaluation')
    return dict(version=1,run_relative='results/places365_sra_cosine_targets_1k_v1',
        source_archive=Path(path).name,files=dict(sorted(files.items())),prior_bundles=bundles,
        legacy_top64_files=dict(sorted(legacy_files.items())),
        legacy_source_archive=Path(LEGACY_ARCHIVE).name,
        legacy_run_relative='results/places365_sra_warm50k_1k_v2')


def build():
    deps=previous.sources()
    data={name:(ROOT/name).read_bytes() for name in FILES}
    generated={FOLDER+'PROJECT_SOURCES.json':encode(dict(project_sources=deps,
        scope='All142 existing sources immutable; upload adds only three matched high-backbone-LR forks')),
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




