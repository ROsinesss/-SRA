"""Offline SRA numerical parity entrypoint. No long training or FID."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

import argparse
from contextlib import nullcontext
import datetime
import gc
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
import tarfile
import time
import traceback
import uuid
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.sra_numeric_parity import parity


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def source_files():
    paths = set(HERE.rglob('*.py')) | set(HERE.rglob('*.json'))
    paths |= {HERE/'README.md',HERE/'requirements.txt',HERE/'vendor/LICENSE',
              ROOT/'scripts/places365_official_sit/slurm_sra_numeric_parity.sh',
              ROOT/'tests/test_sra_numeric_parity.py'}
    for module in list(sys.modules.values()):
        name = getattr(module,'__file__',None)
        if name:
            path = Path(name).resolve()
            if path.is_file() and path.suffix == '.py' and path.is_relative_to(ROOT):
                paths.add(path)
    return {p.relative_to(ROOT).as_posix():parity.digest(p) for p in sorted(paths) if '__pycache__' not in p.parts}


def finish(folder,report):
    drift=[name for name,expected in report['sources'].items() if parity.digest(ROOT/name)!=expected]
    if drift:
        report['status']='ERROR_NOT_VERIFIED'
        report['source_drift_during_run']=drift
    write(folder/'REPORT.json',report)
    lines = ['# SRA numerical parity', '', 'Status: '+report['status'], '',
             'This is method-implementation parity, NOT training/FID reproduction.', '',
             '| Case | Recipe | Result |', '|---|---|---|']
    for case in report.get('cases',[]):
        lines.append('| '+('SiT-B/2 existing weights' if case['full'] else 'tiny nonzero 12-block')+
                     ' | '+case['recipe']['name']+' | '+case['status']+' |')
    if report.get('error'):
        lines.extend(['','Error: '+report['error']])
    lines.extend(['','See REPORT.json for feature/loss/gradient/optimizer/EMA errors and negative controls.',
                  'No old source, checkpoint or result was modified.'])
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    archive = folder.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for path in sorted(folder.glob('*')):
            if path.is_file():
                tar.add(path,arcname=path.name)
        for name in report['sources']:
            tar.add(ROOT/name,arcname='source/'+name)
    print('[status]',report['status'],flush=True)
    print('[download]',archive,flush=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=('tiny','all'),default='tiny')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--checkpoint',default='pretrained/disploss_checkpoints/sit_b2_disploss.pt')
    parser.add_argument('--output-root',default='results')
    args = parser.parse_args()
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    tag = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    output_root=Path(args.output_root)
    if not output_root.is_absolute():output_root=ROOT/output_root
    folder = output_root/('sra_numeric_parity_'+tag)
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = ROOT/checkpoint
    report = dict(status='STARTED',suite=args.suite,device=args.device,cases=[],sources=source_files(),
        environment=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
            torchvision=importlib.metadata.version('torchvision'),timm=importlib.metadata.version('timm'),
            numpy=np.__version__,cuda_build=torch.version.cuda),
        protocol=dict(seed=0,precision='FP32; TF32 off; math SDPA only; deterministic algorithms',
            coefficient=.2,loss='original SmoothL1 beta .05',rounds_per_case=2,accum=2,
            output_mapping='per-patch first4 velocity channels, unused tail gradient must equal0',
            clock='official sigma=1-project_r, official velocity=-project_velocity; explicit reference wrapper',
            tolerances=dict(atol=parity.ATOL,rtol=parity.RTOL,update_atol=parity.UPDATE_ATOL,update_rtol=parity.UPDATE_RTOL),
            recipes=[dict(name='official_early_stage',lr=1e-4,clip=1.),dict(name='legacy_transfer',lr=2e-5,clip=None)],
            scope='Numerical equivalence only. No image generation, FID, long training, whitening or residual targets.'),
        checkpoint=None,notes=['Official vendor files pinned and checked automatically; no manual hash step.',
            'Official teacher ap_head is unused in eval and excluded from EMA comparison.',
            'Fixture RNG is isolated from CFG; controlled draws compare formulas, not global RNG stream ordering.',
            'Official train.py is never imported; only its original update_ema AST is compiled.',
            'Full case uses existing pretrained weights as a numerical fixture, not as a released SRA checkpoint.'])
    begun = time.monotonic()
    try:
        manifest=json.loads((HERE/'PROJECT_SOURCES.json').read_text())
        for name,expected in manifest['project_sources'].items():
            if parity.digest(ROOT/name)!=expected:
                raise ValueError('Existing project source differs from tested package: '+name)
        report['project_source_count']=len(manifest['project_sources'])
        _,_,_,origin = parity.upstream()
        report['upstream'] = origin
        if args.device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable; use Slurm on A100 or --device cpu --suite tiny')
            report['environment']['gpu'] = torch.cuda.get_device_name(0)
        if args.suite == 'all':
            if not checkpoint.is_file():
                raise FileNotFoundError('Required existing pretrained weight: '+str(checkpoint))
            report['checkpoint'] = dict(path=str(checkpoint),bytes=checkpoint.stat().st_size,sha256=parity.digest(checkpoint))
        backend = torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False) if args.device=='cuda' else nullcontext()
        with backend:
            for full in ([False] if args.suite=='tiny' else [False,True]):
                for recipe in report['protocol']['recipes']:
                    result = parity.run_case(full,args.device,checkpoint if full else None,recipe,
                        rounds=2,negative_controls=not full and recipe['name']=='official_early_stage')
                    report['cases'].append(result)
                    gc.collect()
                    if args.device=='cuda':
                        torch.cuda.empty_cache()
                    # Stop on first meaningful mismatch, but always archive evidence.
                    if result['status']!='MATCH':
                        report['status']='MISMATCH'
                        report['elapsed_seconds']=time.monotonic()-begun
                        finish(folder,report)
                        return 2
        report['status']='ALL_NUMERIC_CHECKS_MATCH'
    except Exception as error:
        report['status']='ERROR_NOT_VERIFIED'
        report['error']=str(error)
        report['traceback']=traceback.format_exc()
    report['elapsed_seconds']=time.monotonic()-begun
    finish(folder,report)
    return 0 if report['status']=='ALL_NUMERIC_CHECKS_MATCH' else 1


if __name__=='__main__':
    raise SystemExit(main())
