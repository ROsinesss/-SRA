"""Matched subset pilot: baseline, REPA-adapted, local relation, shuffled relation.

Reuses the established model/flow convention. Isolated outputs, atomic resumable
checkpoints, frozen local DINO teacher, no dependency downloads at training time.
"""
from __future__ import annotations
import argparse
import copy
import datetime
import json
import random
import sys
import time
import platform
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy
from scripts.places365_official_sit.geometry_pilot import (
    Auxiliary, DinoTeacher, atomic_json, load_paired, sha256, signature,
)


def configuration(args, meta):
    cfg = {k: v for k, v in vars(args).items() if k not in ('out_dir', 'resume', 'precheck_only', 'verify_data')}
    cfg['paired_manifest'] = signature(meta)
    cfg['code_hashes'] = {name: sha256(ROOT / name) for name in (
        'scripts/places365_official_sit/geometry_pilot.py',
        'scripts/places365_official_sit/train_places365_geometry_pilot.py',
        'scripts/places365_official_sit/train_places365_finetune_cached_latents.py', 'models/dit.py')}
    cfg['init_sha256'] = sha256(args.init_ckpt)
    if args.method not in ('baseline', 'latent_relation'):
        if not (Path(args.teacher_repo) / 'hubconf.py').is_file():
            raise FileNotFoundError('Missing local DINOv2 repository/hubconf.py')
        cfg['teacher_sha256'] = sha256(args.teacher_weights)
        cfg['teacher_source_sha256'] = signature({str(p.relative_to(args.teacher_repo)): sha256(p)
            for p in sorted(Path(args.teacher_repo).rglob('*.py'))})
    return cfg


def validate_existing(out, sig, max_steps):
    metadata = out / 'run_metadata.json'
    if out.exists() and any(out.iterdir()):
        if not metadata.is_file():
            raise ValueError('Nonempty output without metadata; choose another out_dir')
        if json.loads(metadata.read_text())['config_signature'] != sig:
            raise ValueError('Configuration changed; choose a new run directory')
        final = out / 'checkpoint_final.pt'
        if final.exists():
            saved = torch.load(final, map_location='cpu', weights_only=False)
            if saved.get('config_signature') != sig or saved.get('step') != max_steps:
                raise ValueError('Final checkpoint contract mismatch')


def optimization_step(model, auxiliary, teacher, x1, y, rgb, layer, coeff, accum, amp_dtype, measure=False):
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), device=x1.device)
    xt = (1-t[:, None, None, None])*x0 + t[:, None, None, None]*x1
    target = x1-x0  # Existing project's time increases from noise to data.
    with legacy.amp_context(x1.device, amp_dtype):
        pred, features = model(xt, t, y, return_features=True, feature_layer_idx=layer)
        fm = F.mse_loss(legacy.velocity_channels(pred, xt).float(), target.float())
    aux = fm.new_zeros(())
    if teacher is not None:
        # Frozen teacher in FP32, common to both teacher-based objectives.
        with torch.no_grad():
            z = teacher(rgb)
        aux = auxiliary(features.float(), z)
    elif auxiliary.method == 'latent_relation':
        # A simple intra-image control, NOT a reproduction of full SPARE.
        z = F.unfold(x1, kernel_size=2, stride=2).transpose(1, 2)
        aux = auxiliary(features.float(), z)
    loss = fm + coeff * aux
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss; refusing to save a completed run')
    stats = dict(fm=float(fm.detach()), auxiliary=float(aux.detach()), total=float(loss.detach()))
    if measure and auxiliary.method != 'baseline':
        gf, = torch.autograd.grad(fm, features, retain_graph=True)
        ga, = torch.autograd.grad(coeff*aux, features, retain_graph=True)
        gf, ga = gf.float().flatten(), ga.float().flatten()
        stats['feature_gradient_ratio'] = float(ga.norm() / gf.norm().clamp_min(1e-12))
        stats['feature_gradient_cosine'] = float(F.cosine_similarity(gf, ga, dim=0))
    (loss / accum).backward()
    return stats


def checkpoint(path, model, ema, auxiliary, opt, sampler, args, cfg, step):
    payload = dict(model=model.state_dict(), ema=ema.state_dict(), auxiliary=auxiliary.state_dict(),
                   opt=opt.state_dict(), sampler_state=sampler.state_dict(),
                   rng_state=legacy.capture_rng_state(), step=step, epoch=-1,
                   pilot_config=cfg, config_signature=signature(cfg),
                   args=SimpleNamespace(model='SiT-B/2', image_size=256, num_classes=365,
                       path_type='Linear', prediction='velocity', seed=args.seed, loss_type=args.method))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pt.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def run(args):
    if args.amp_dtype not in ('none', 'bf16'):
        raise ValueError('FP16 is disabled because this trainer does not use GradScaler')
    arrays, meta = load_paired(args.paired_dir, verify_hashes=args.verify_data)
    if len(arrays['labels']) < args.micro_batch_size:
        raise ValueError('Subset smaller than microbatch')
    cfg = configuration(args, meta)
    sig = signature(cfg)
    out = Path(args.out_dir)
    final = out / 'checkpoint_final.pt'
    validate_existing(out, sig, args.max_steps)
    if args.precheck_only:
        print(json.dumps(dict(status='precheck_ok', config_signature=sig, rows=len(arrays['labels']),
                              original_images=meta['num_originals'], method=args.method,
                              protocol='subset_pilot_not_old_full_data_baseline'), indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Real training requires CUDA; use unit tests for CPU smoke')
    # Never trust a completion marker without comparing the requested protocol.
    metadata_file = out / 'run_metadata.json'
    if out.exists() and any(out.iterdir()):
        if not metadata_file.is_file():
            raise ValueError('Nonempty output without metadata; choose another out_dir')
        if final.exists():
            print('[skip] verified completed run', out)
            return
        if not args.resume:
            raise ValueError('Nonempty incomplete run: pass --resume')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    model_args = SimpleNamespace(model_name='SiT-B/2', input_size=32, in_channels=4,
                                 num_classes=365, class_dropout_prob=.1)
    model = legacy.build_model(model_args, device)
    info = legacy.load_init_checkpoint(model, args.init_ckpt, device, 365, True)
    if info['missing_keys'] != ['y_embedder.embedding_table.weight'] or info['unexpected_keys']:
        raise ValueError('Initialization must match the existing ImageNet-to-Places protocol')
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    common_rng = legacy.capture_rng_state()
    auxiliary = Auxiliary(args.method).to(device)
    teacher = None if args.method in ('baseline', 'latent_relation') else DinoTeacher(args.teacher_repo, args.teacher_weights, device)
    # Extra head/teacher construction must not shift data noise/time/CFG streams.
    legacy.restore_rng_state(common_rng)
    params = list(model.parameters()) + list(auxiliary.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    sampler = legacy.ShuffledMemmapSampler(len(arrays['labels']), args.seed)
    start = 0
    if args.resume:
        candidates = sorted((out / 'checkpoints').glob('[0-9]'*7 + '.pt'))
        if candidates:
            saved = torch.load(candidates[-1], map_location='cpu', weights_only=False)
            if saved['config_signature'] != sig:
                raise ValueError('Resume checkpoint configuration mismatch')
            model.load_state_dict(saved['model'], strict=True)
            ema.load_state_dict(saved['ema'], strict=True)
            auxiliary.load_state_dict(saved['auxiliary'], strict=True)
            opt.load_state_dict(saved['opt'])
            sampler.load_state_dict(saved['sampler_state'])
            legacy.restore_rng_state(saved['rng_state'])
            start = saved['step']
            print('[resume]', candidates[-1], 'step', start)
        elif metadata_file.exists():
            raise ValueError('No checkpoint to resume; choose a new directory (no silent restart)')
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / 'train.jsonl'
    if start and log_path.exists():
        lines = log_path.read_text(encoding='utf-8').splitlines()
        retained = []
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A crash may leave an incomplete final line.
            if row['step'] <= start:
                retained.append(line)
        backup = out / f'train_before_resume_{datetime.datetime.now():%Y%m%d_%H%M%S_%f}.jsonl'
        log_path.rename(backup)
        log_path.write_text('\n'.join(retained) + ('\n' if retained else ''), encoding='utf-8')
    if not metadata_file.exists():
        atomic_json(metadata_file, dict(config_signature=sig, configuration=cfg, init_info=info,
            scope='balanced subset pilot; not a full Places365 REPA reproduction',
            layer_indexing='zero-based, matches existing project',
            environment=dict(python=sys.version, platform=platform.platform(),
                             packages={name: importlib.metadata.version(name) for name in
                                       ('numpy', 'timm', 'Pillow', 'PyYAML')},
                             torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0))))
    model.train()
    auxiliary.train()
    started = time.monotonic()
    for step in range(start, args.max_steps):
        opt.zero_grad(set_to_none=True)
        metrics = []
        for micro in range(args.grad_accum_steps):
            idx = sampler.next_indices(args.micro_batch_size)
            x1 = torch.from_numpy(np.array(arrays['latents'][idx], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.array(arrays['labels'][idx], dtype=np.int64)).to(device)
            rgb = None if teacher is None else torch.from_numpy(np.array(arrays['rgb'][idx])).to(device)
            metrics.append(optimization_step(model, auxiliary, teacher, x1, y, rgb, args.layer,
                0 if args.method == 'baseline' else args.coeff, args.grad_accum_steps, args.amp_dtype,
                measure=(micro == 0 and ((step+1) % args.log_every == 0 or step == start))))
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Nonfinite gradients')
        opt.step()
        legacy.update_ema(ema, model, .9999)
        if (step+1) % args.log_every == 0 or step == start:
            row = {k: float(np.mean([m[k] for m in metrics if k in m])) for k in metrics[0]}
            row.update(step=step+1, elapsed_seconds=time.monotonic()-started,
                       segment_start_step=start,
                       max_memory_gib=torch.cuda.max_memory_allocated()/1024**3)
            with (out / 'train.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row)+'\n')
            print('[train]', json.dumps(row), flush=True)
        if (step+1) % args.ckpt_every == 0 and step+1 < args.max_steps:
            checkpoint(out / 'checkpoints' / f'{step+1:07d}.pt', model, ema, auxiliary, opt, sampler, args, cfg, step+1)
    checkpoint(final, model, ema, auxiliary, opt, sampler, args, cfg, args.max_steps)
    print('[done]', final)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired-dir', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--init-ckpt', required=True)
    p.add_argument('--teacher-repo', default='pretrained/dinov2')
    p.add_argument('--teacher-weights', default='pretrained/dinov2_vitb14_pretrain.pth')
    p.add_argument('--method', choices=['baseline', 'repa', 'relation', 'relation_shuffle', 'latent_relation'], required=True)
    p.add_argument('--layer', type=int, default=2)
    p.add_argument('--coeff', type=float, default=.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=1000)
    p.add_argument('--micro-batch-size', type=int, default=8)
    p.add_argument('--grad-accum-steps', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--amp-dtype', choices=['none', 'bf16'], default='none')
    p.add_argument('--ckpt-every', type=int, default=250)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--precheck-only', action='store_true')
    p.add_argument('--verify-data', action='store_true')
    args = p.parse_args()
    if not 0 <= args.layer < 12 or args.coeff < 0 or not np.isfinite(args.coeff):
        p.error('Invalid layer or coefficient')
    if min(args.max_steps, args.micro_batch_size, args.grad_accum_steps, args.ckpt_every, args.log_every) < 1:
        p.error('Step and batch counts must be positive')
    if args.method == 'relation_shuffle' and args.micro_batch_size < 2:
        p.error('Shuffle requires microbatch >=2')
    if not np.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        p.error('Invalid lr/seed')
    for key in ('paired_dir', 'out_dir', 'init_ckpt', 'teacher_repo', 'teacher_weights'):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    run(args)


if __name__ == '__main__':
    main()
