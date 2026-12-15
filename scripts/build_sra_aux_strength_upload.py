"""Build additive offline diagnostic upload from the audited October30 receipts."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_cosine_ablation_1k import run as previous

FOLDER='experiments/sra_aux_strength/'
FILES=(FOLDER+'core.py',FOLDER+'inputs.py',FOLDER+'fixtures.py',FOLDER+'run.py',
    FOLDER+'README.md',FOLDER+'requirements.txt',
    'scripts/places365_official_sit/slurm_sra_aux_strength.sh',
    'scripts/build_sra_aux_strength_upload.py',
    'tests/test_sra_aux_strength_core.py','tests/test_sra_aux_strength_workflow.py')
ARCHIVE='results/places365_sra_cosine_ablation_1k_evidence_20261030_045505_322947.tar.gz'
OUT='paper-workspace/submission/sra-aux-strength-upload-2026-10-30.tar.gz'


def encode(value):return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8')


def reference_expected(path):
    with tarfile.open(path,'r:gz') as tar:
        members=tar.getmembers()
        if len(members)!=len({m.name for m in members}):raise ValueError('Duplicate reference member')
        for member in members:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Unsafe reference member')
        js=lambda name:json.load(tar.extractfile(name))
        cfg,summary=js('run/PROTOCOL.json'),js('run/SUMMARY.json')
        if (cfg.get('version')!='sra_cosine_ablation_1k_v1' or summary.get('status')!='COMPLETE'
                or summary['workflow_signature']!=previous.base.signature(cfg) or cfg['sources']!=previous.sources()):
            raise ValueError('Expected unchanged completed October30 ablation evidence')
        files={};states={}
        def bind(member,relative):
            content=tar.extractfile(member).read()
            digest=hashlib.sha256(content).hexdigest()
            if relative in files and files[relative]!=digest:raise ValueError('Reference collision')
            files[relative]=digest
        new_root='results/places365_sra_cosine_ablation_1k_v1'
        cos_root='results/places365_sra_cosine_teacher_1k_v1'
        for prefix,root in (('run/',new_root),('reference/cosine/',cos_root)):
            for name in ('PROTOCOL.json','SUMMARY.json','MAPPING_GATE.json'):
                bind(prefix+name,root+'/'+name)
        for key,prefix,root,condition in (
            ('cosine05','reference/cosine/',cos_root,'cos_ema099'),
            ('lambda02','run/',new_root,'lambda02'),
            ('headlr1e4','run/',new_root,'headlr1e4')):
            relative=root+'/'+condition
            for name in ('PROTOCOL.json','train/sra/metadata.json','train/sra/TRAIN_DONE.json'):
                bind(prefix+condition+'/'+name,relative+'/'+name)
            md=js(prefix+condition+'/train/sra/metadata.json')
            done=js(prefix+condition+'/train/sra/TRAIN_DONE.json')
            if done.get('step')!=1000 or done.get('global_step')!=51000 or done['signature']!=previous.base.signature(md['protocol']):
                raise ValueError('Incomplete historical raw/Adam state')
            states[key]=dict(condition=condition,checkpoint=relative+'/train/sra/latest.pt',
                checkpoint_sha256=done['files']['latest.pt'],metadata=relative+'/train/sra/metadata.json',
                done=relative+'/train/sra/TRAIN_DONE.json',local_step=1000,global_step=51000,
                head_lr=1e-4 if key=='headlr1e4' else 2e-5)
        receipt=cfg['source_receipt']
        states['common50k']=dict(condition='fresh_mature50k',checkpoint=receipt['source_relative'],
            checkpoint_sha256=receipt['source_sha256'],local_step=0,global_step=50000,head_lr=2e-5)
    return dict(version=1,source_archive=Path(path).name,source_receipt=receipt,
        files=dict(sorted(files.items())),states=states,
        policy='Bound JSON and complete latest checkpoints; no old results are overwritten or retrained')


def build():
    deps=previous.sources()
    evidence=[]
    for name in ('scripts/places365_official_sit/prepare_places365_parquet_latents.py',
                 'scripts/places365_official_sit/prepare_places365_official_latents.py'):
        lines=(ROOT/name).read_text(encoding='utf-8').splitlines()
        start=next(i for i,line in enumerate(lines) if 'if args.include_hflip:' in line and
                   i+1<len(lines) and 'image_buffer.append' in lines[i+1])
        excerpt=lines[max(0,start-3):start+3]
        if not any('image_buffer.append(image_to_tensor(cropped))' in line for line in excerpt):
            raise ValueError('Cannot verify adjacent original/hflip cache writer layout')
        evidence.append(dict(path=name,source_sha256=previous.base.sha256(ROOT/name),
            excerpt_start_line=max(0,start-3)+1,excerpt_end_line=start+3,excerpt=excerpt,
            role='Build-time layout evidence only; file need not exist on diagnostic server'))
    generated={FOLDER+'PROJECT_SOURCES.json':encode(dict(project_sources=deps,
        scope='Existing sources immutable; new diagnostic upload is additive')),
        FOLDER+'REFERENCE_EXPECTED.json':encode(reference_expected(ROOT/ARCHIVE)),
        FOLDER+'CACHE_LAYOUT.json':encode(dict(version=1,image_id='row_id // 2',
            row_order=['original','hflip'],writer_evidence=evidence,
            applicability='Only the hash-pinned full cache with include_hflip=True and variants=2'))}
    data={name:(ROOT/name).read_bytes() for name in FILES}
    for name,value in generated.items():
        (ROOT/name).write_bytes(value)
        data[name]=value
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
        if tar.getnames()!=list(data) or any(tar.extractfile(name).read()!=value for name,value in data.items()):
            raise ValueError('Built upload differs from intended source bytes')
    temp.replace(target)
    print(target);print(target.stat().st_size,'bytes;',len(data),'new files;',len(deps),'old dependencies verified')
    return target


if __name__=='__main__':build()
