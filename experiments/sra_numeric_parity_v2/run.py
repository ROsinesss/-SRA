"""Offline SRA first-divergence diagnostics and candidate compatibility checks."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import argparse
from contextlib import nullcontext
import datetime
import gc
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
from experiments.sra_numeric_parity import run as v1
from experiments.sra_numeric_parity_v2 import diagnostics as d

HERE = Path(__file__).resolve().parent


def source_files():
    sources = v1.source_files()
    paths = list(HERE.glob('*'))+[ROOT/'tests/test_sra_numeric_parity_v2.py',
            ROOT/'scripts/places365_official_sit/slurm_sra_numeric_parity_v2.sh']
    for path in paths:
        if path.is_file():
            sources[path.relative_to(ROOT).as_posix()] = d.p.digest(path)
    return sources


def finish(folder, report):
    drift = [name for name, expected in report['sources'].items() if d.p.digest(ROOT/name) != expected]
    if drift:
        report.update(status='ERROR_NOT_VERIFIED', source_drift_during_run=drift)
    v1.write(folder/'REPORT.json', report)
    lines = ['# SRA numerical localization v2', '', 'Status: '+report['status'], '',
             'Compatibility-only verdict; the original-path MISMATCH is not overwritten.',
             'No full training or FID. Oracle and tolerances unchanged.', '',
             '## Forward-only ablations', '',
             '| Size | Variant | Microbatch | Student first difference / first failure | Teacher first difference / first failure |',
             '|---|---|---|---|---|']
    for item in report['diagnostics']:
        for variant in item['variants']:
            for index, micro in enumerate(variant['microbatches']):
                cells = []
                for side in ('student', 'teacher'):
                    cells.append(str(micro[side]['first_nonidentical'])+' / '+str(micro[side]['first_over_tolerance']))
                lines.append('| '+('full' if item['full'] else 'tiny')+' | '+variant['name']+' | '+str(index)+' | '+' | '.join(cells)+' |')
    lines += ['', '## Two-update compatible-path cases', '', '| Size | Recipe | Result |', '|---|---|---|']
    for case in report['cases']:
        lines.append('| '+('full' if case['full'] else 'tiny')+' | '+case['recipe']['name']+' | '+case['status']+' |')
    for error in report['case_errors']:
        lines += ['', 'Unverified case: '+str(error)]
    if report.get('error'):
        lines += ['', 'Execution error: '+report['error']]
    lines += ['', 'REPORT.json contains per-element failures, all-layer traces, gradient/Adam/EMA checks and negative controls.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    archive = folder.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        for path in sorted(folder.glob('*')):
            if path.is_file():
                tar.add(path, arcname=path.name)
        for name in report['sources']:
            tar.add(ROOT/name, arcname='source/'+name)
    print('[status]', report['status'], flush=True)
    print('[download]', archive, flush=True)
    print('[scope] v2 compatibility verdict does not replace the original MISMATCH', flush=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('tiny', 'all'), default='tiny')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--checkpoint', default='pretrained/disploss_checkpoints/sit_b2_disploss.pt')
    parser.add_argument('--output-root', default='results')
    parser.add_argument('--forward-only', action='store_true',
                        help='Only the four forward ablations; explicitly not optimizer parity')
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    root = Path(args.output_root)
    if not root.is_absolute():
        root = ROOT/root
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    folder = root/('sra_numeric_parity_v2_'+stamp)
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = ROOT/checkpoint
    report = dict(status='STARTED', version=2, suite=args.suite, device=args.device, forward_only=args.forward_only,
        sources=source_files(), diagnostics=[], cases=[], case_errors=[],
        environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
            torchvision=v1.importlib.metadata.version('torchvision'),
            timm=v1.importlib.metadata.version('timm'), numpy=np.__version__, cuda_build=torch.version.cuda),
        protocol=dict(seed=0, precision='FP32, TF32 off, math SDPA, deterministic algorithms',
            coefficient=.2, loss='original SmoothL1 beta .05', rounds_per_case=2, accum=2,
            tolerances=dict(atol=d.p.ATOL, rtol=d.p.RTOL,
                            update_atol=d.p.UPDATE_ATOL, update_rtol=d.p.UPDATE_RTOL),
            noise_times=[.015625, .25, .625, .9375],
            mapping='same explicit reversed clock and per-patch 8-to-4 output mapping as v1',
            recipes=[dict(name='official_early_stage', lr=1e-4, clip=1.),
                     dict(name='legacy_transfer', lr=2e-5, clip=None)],
            changes='candidate-only CPU frequency and noise-clock arithmetic; oracle/tolerances unchanged',
            scope='No full training/FID. Original-path diagnostics and compatible-path tests are distinct.'),
        notes=['No shared backbone, old SRA source, checkpoint or old result is modified.',
               'Two-factor forward ablations do not update any model.',
               'Case mismatches do not skip later recipes; OOM/errors remain unverified, not MATCH.',
               'Only summary statistics are archived, not large weights or activations.'])
    start = time.monotonic()
    try:
        manifest = json.loads((HERE/'PROJECT_SOURCES.json').read_text())
        for name, expected in manifest['project_sources'].items():
            if d.p.digest(ROOT/name) != expected:
                raise ValueError('Project source differs from tested payload: '+name)
        report['project_source_count'] = len(manifest['project_sources'])
        *_, report['upstream'] = d.p.upstream()
        if args.device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable; run --suite all on the server A100')
            report['environment']['gpu'] = torch.cuda.get_device_name(0)
        if args.suite == 'all':
            if not checkpoint.is_file():
                raise FileNotFoundError(str(checkpoint))
            report['checkpoint'] = dict(path=str(checkpoint), bytes=checkpoint.stat().st_size,
                                        sha256=d.p.digest(checkpoint))
        backend = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True,
                     enable_mem_efficient=False) if args.device == 'cuda' else nullcontext()
        with backend:
            for full in ([False] if args.suite == 'tiny' else [False, True]):
                report['diagnostics'].append(d.diagnose(full, args.device, checkpoint if full else None))
                if args.forward_only:
                    continue
                for recipe in report['protocol']['recipes']:
                    try:
                        report['cases'].append(d.run_compatible_case(full=full, device=args.device,
                            checkpoint=checkpoint if full else None, recipe=recipe,
                            negative_controls=not full and recipe['name']=='official_early_stage'))
                    except Exception as error:
                        report['case_errors'].append(dict(full=full, recipe=recipe['name'],
                            error=str(error), traceback=traceback.format_exc()))
                    gc.collect()
                    if args.device == 'cuda':
                        torch.cuda.empty_cache()
        expected = 2 if args.suite == 'tiny' else 4
        if args.forward_only:
            report['status'] = 'FORWARD_DIAGNOSTICS_ONLY_NOT_UPDATE_VERIFIED'
        elif report['case_errors'] or len(report['cases']) != expected:
            report['status'] = 'ERROR_NOT_VERIFIED'
        elif all(c['status']=='MATCH' for c in report['cases']):
            report['status'] = 'COMPATIBLE_PATH_MATCH_ORIGINAL_REPORTED_SEPARATELY'
        else:
            report['status'] = 'MISMATCH'
    except Exception as error:
        report.update(status='ERROR_NOT_VERIFIED', error=str(error), traceback=traceback.format_exc())
    report['elapsed_seconds'] = time.monotonic()-start
    finish(folder, report)
    return 0 if report['status'] in ('COMPATIBLE_PATH_MATCH_ORIGINAL_REPORTED_SEPARATELY',
                                   'FORWARD_DIAGNOSTICS_ONLY_NOT_UPDATE_VERIFIED') else 2


if __name__ == '__main__':
    raise SystemExit(main())
