"""Offline one-update isolation entrypoint. No long training or FID."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sra_update_isolation import isolation as i
from experiments.sra_numeric_parity_v2 import run as v2
HERE = Path(__file__).resolve().parent


def source_files():
    result = v2.source_files()
    for path in list(HERE.glob('*'))+[
        ROOT/'tests/test_sra_update_isolation.py',
        ROOT/'scripts/places365_official_sit/slurm_sra_update_isolation.sh']:
        if path.is_file():
            result[path.relative_to(ROOT).as_posix()] = i.p.digest(path)
    return result


def finish(folder, report):
    drift = [n for n,h in report['sources'].items() if not (ROOT/n).is_file() or i.p.digest(ROOT/n)!=h]
    if drift:
        report.update(status='ERROR_NOT_VERIFIED', source_drift_during_run=drift)
    (folder/'REPORT.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# SRA update isolation', '', 'Status: '+report['status'], '',
        'This does NOT replace the previous v2 MISMATCH or reproduce training/FID gains.', '',
        '| Size | Recipe | Actual first update | Common-gradient Adam exact | All-state replay exact | Matched EMA replay exact | Case |',
        '|---|---|---|---|---|---|---|']
    for c in report['cases']:
        lines.append('| '+('full' if c['full'] else 'tiny')+' | '+c['recipe']['name']+' | '+
            c['actual_first_update']['status']+' | '+str(c['adam']['bit_identical'])+' | '+
            str(c['common_all_state_replay']['bit_identical_activations'])+' | '+
            str(c['ema']['matched_arithmetic_and_position']['replay']['bit_identical_activations'])+' | '+c['status']+' |')
    lines += ['', '## Failed gates']
    for c in report['cases']:
        lines.append(str(c['full'])+' / '+c['recipe']['name']+': '+str([n for n,v in c['gates'].items() if not v]))
    if report.get('error'):
        lines += ['', 'Error: '+report['error']]
    if report['case_errors']:
        lines += ['', 'Case errors: '+str(report['case_errors'])]
    lines += ['', 'REPORT.json separates native replay, common-state interventions, Adam, EMA, FM reduction and linear-shape probes.',
              'Thresholds are unchanged; exactness is reported separately. No large tensors/checkpoints saved.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    archive = folder.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        for name in ('REPORT.json', 'REPORT.md'):
            tar.add(folder/name, arcname=name)
        for name in report['sources']:
            tar.add(ROOT/name, arcname='source/'+name)
    print('[status]', report['status'], flush=True)
    print('[download]', archive, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('tiny','all'), default='tiny')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--checkpoint', default='pretrained/disploss_checkpoints/sit_b2_disploss.pt')
    parser.add_argument('--output-root', default='results')
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    root = Path(args.output_root)
    if not root.is_absolute(): root = ROOT/root
    folder = root/('sra_update_isolation_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute(): checkpoint = ROOT/checkpoint
    report = dict(status='STARTED', suite=args.suite, device=args.device, cases=[], case_errors=[],
        sources=source_files(), environment=dict(python=sys.version, platform=platform.platform(),
            torch=torch.__version__, timm=importlib.metadata.version('timm'),
            torchvision=importlib.metadata.version('torchvision'), numpy=np.__version__, cuda_build=torch.version.cuda),
        protocol=dict(seed=0, precision='FP32, TF32 off, deterministic, math SDPA',
            recipes=[dict(name='official_early_stage', lr=1e-4, clip=1.), dict(name='legacy_transfer', lr=2e-5, clip=None)],
            actual_optimizer_updates_per_case=1, accumulation=2,
            common_gradient_optimizer_replays=2,
            adam='AdamW weight_decay=0 foreach=False default betas/eps; same already-clipped gradient',
            noise_times=[.015625,.25,.625,.9375],
            tolerances=dict(atol=i.p.ATOL, rtol=i.p.RTOL, update_atol=i.p.UPDATE_ATOL,
                            update_rtol=i.p.UPDATE_RTOL, fp64_atol=1e-12, fp64_rtol=1e-9),
            scope='One-update isolation only; no training/FID, previous MISMATCH retained'),
        notes=['Common-state replay includes position buffers/parameters and the student head.',
               'Native and counterfactual matched EMA results remain separate.',
               'An ISOLATION_GATES_PASS is not a claim that native v2 feature checks passed.'])
    start = time.monotonic()
    try:
        manifest = json.loads((HERE/'PROJECT_SOURCES.json').read_text())
        for name,h in manifest['project_sources'].items():
            if i.p.digest(ROOT/name)!=h:
                raise ValueError('Existing project source changed: '+name)
        report['project_source_count'] = len(manifest['project_sources'])
        *_, report['upstream'] = i.p.upstream()
        if args.device=='cuda':
            if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
            report['environment']['gpu'] = torch.cuda.get_device_name(0)
        if args.suite=='all':
            if not checkpoint.is_file(): raise FileNotFoundError(str(checkpoint))
            report['checkpoint'] = dict(path=str(checkpoint), bytes=checkpoint.stat().st_size, sha256=i.p.digest(checkpoint))
        backend = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False) if args.device=='cuda' else nullcontext()
        with backend:
            for full in ([False] if args.suite=='tiny' else [False,True]):
                for recipe in report['protocol']['recipes']:
                    try:
                        report['cases'].append(i.run_case(full, args.device, checkpoint if full else None, recipe))
                    except Exception as error:
                        report['case_errors'].append(dict(full=full, recipe=recipe['name'], error=str(error), traceback=traceback.format_exc()))
                    gc.collect()
                    if args.device=='cuda': torch.cuda.empty_cache()
        if report['case_errors'] or len(report['cases'])!=(2 if args.suite=='tiny' else 4):
            report['status']='ERROR_NOT_VERIFIED'
        elif all(c['status']=='ISOLATION_GATES_PASS' for c in report['cases']):
            report['status']='ISOLATION_GATES_PASS'
        else:
            report['status']='ISOLATION_REQUIRES_ATTENTION'
    except Exception as error:
        report.update(status='ERROR_NOT_VERIFIED', error=str(error), traceback=traceback.format_exc())
    report['elapsed_seconds'] = time.monotonic()-start
    finish(folder, report)
    return 0 if report['status']=='ISOLATION_GATES_PASS' else 2


if __name__=='__main__':
    raise SystemExit(main())
