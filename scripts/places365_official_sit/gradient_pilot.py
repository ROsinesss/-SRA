"""Two-arm linear REPA strength/conflict follow-up; old pilot files unchanged."""
from __future__ import annotations
import argparse
import copy
import json
import math
import platform
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy
from scripts.places365_official_sit.geometry_pilot import Auxiliary, DinoTeacher, atomic_json, load_paired, sha256, signature
from losses.mcr2 import MCR2Loss
from losses.disploss import DispersionLoss

ARMS = ('linear_weak', 'linear_conflict')
COEFF = dict(linear_weak=.1, linear_conflict=.5)
TIMES = (.1, .5, .9)  # noise -> data, unlike some diffusion time conventions


def split_rows(arrays, variants=2, classes=365, heldout=8):
    """Split original identities, NOT augmented rows. Exactly 64 originals/class."""
    labels, source = arrays['labels'], arrays['source_rows']
    if variants != 2 or len(labels) % 2:
        raise ValueError('Requires original/hflip paired cache')
    grouped = np.asarray(labels).reshape(-1, 2)
    src = np.asarray(source).reshape(-1, 2)
    if not np.all(grouped[:, 0] == grouped[:, 1]) or not np.all(src[:, 0] % 2 == 0) or not np.all(src[:, 1] == src[:, 0]+1):
        raise ValueError('Broken original/hflip identity')
    if len(np.unique(src[:, 0])) != len(src):
        raise ValueError('Duplicate original identities')
    rng = np.random.default_rng(1729)
    train, valid, probe_train, probe_valid = [], [], [], []
    for c in range(classes):
        ids = np.flatnonzero(grouped[:, 0] == c)
        if len(ids) != 64:
            raise ValueError(f'Expected 64 originals for class {c}, got {len(ids)}')
        ids = rng.permutation(ids)
        va, tr = ids[:heldout], ids[heldout:]
        train.extend((tr[:, None]*2 + np.arange(2)).ravel().tolist())
        valid.extend((va[:, None]*2 + np.arange(2)).ravel().tolist())
        probe_train.append(int(tr[0]*2))
        probe_valid.append(int(va[0]*2))
    return {k: np.array(v, dtype=np.int64) for k, v in
            dict(train=train, valid=valid, probe_train=probe_train, probe_valid=probe_valid).items()}


class Objective(nn.Module):
    def __init__(self, arm, dim=768, target_dim=768, hidden=2048):
        super().__init__()
        self.coefficient = COEFF[arm]
        self.arm = arm = 'repa_linear'
        if arm in ('repa', 'head_only'):
            self.head = Auxiliary('repa', dim, target_dim, hidden).projector
        elif arm == 'repa_linear':
            self.head = nn.Linear(dim, target_dim)
        else:
            self.head = nn.Identity()
        self.rate = MCR2Loss(feature_dim=dim, eps=.5, ema_beta=.99, normalize=True) if arm == 'mcrr' else None
        self.disp = DispersionLoss()

    def forward(self, h, target=None):
        if self.arm in ('repa', 'repa_linear', 'head_only'):
            return -F.cosine_similarity(self.head(h.float()), target.detach().float(), dim=-1).mean()
        if self.arm == 'mcrr':
            return -self.rate(h.float().mean(1))
        if self.arm == 'disperse':
            return self.disp(h.float().flatten(1))
        return h.sum()*0


def losses(model, objective, teacher, x, y, rgb, layer, t=None, noise=None):
    noise = torch.randn_like(x) if noise is None else noise
    t = torch.rand(len(x), device=x.device) if t is None else t
    xt = (1-t[:, None, None, None])*noise + t[:, None, None, None]*x
    pred, h = model(xt, t, y, return_features=True, feature_layer_idx=layer)
    fm = F.mse_loss(legacy.velocity_channels(pred, xt).float(), (x-noise).float())
    target = teacher(rgb) if objective.arm in ('repa', 'repa_linear', 'head_only') else None
    aux = objective(h, target)
    return fm, aux, h


def grad_stats(fm, aux, params, coeff):
    gf = torch.autograd.grad(fm, params, retain_graph=True, allow_unused=True)
    ga = torch.autograd.grad(coeff*aux, params, retain_graph=True, allow_unused=True)
    dot = fm.new_zeros((), dtype=torch.float64)
    nf, na = dot.clone(), dot.clone()
    for f, a in zip(gf, ga):
        if f is not None:
            nf += f.detach().double().square().sum()
        if a is not None:
            na += a.detach().double().square().sum()
        if f is not None and a is not None:
            dot += (f.detach().double()*a.detach().double()).sum()
    nf, na, dot = float(nf.sqrt()), float(na.sqrt()), float(dot)
    return dict(flow_norm=nf, weighted_aux_norm=na, dot=dot,
                cosine=dot/(nf*na) if nf*na > 1e-20 else None,
                ratio=na/nf if nf > 1e-20 else None)


def shared_prefix(model, layer=2):
    return [p for n,p in model.named_parameters() if p.requires_grad and
            (not n.startswith('blocks.') or int(n.split('.')[1]) <= layer)
            and not n.startswith('final_layer.')]


class GradientAccumulator:
    """FM in .grad; separate weighted auxiliary buffers. Project ONCE after accumulation.

    Global prefix dot product, not per-layer/per-tensor. Head grads never projected.
    No norm rescaling. AdamW subsequently transforms this raw combined gradient.
    """
    def __init__(self, model, objective, layer=2):
        self.prefix = shared_prefix(model, layer)
        self.head = [p for p in objective.parameters() if p.requires_grad]
        self.params = self.prefix+self.head
        self.aux = [None]*len(self.params)

    def backward(self, fm, aux, coefficient, accumulation):
        (fm/accumulation).backward(retain_graph=True)
        grads = torch.autograd.grad(coefficient*aux/accumulation, self.params, allow_unused=True)
        for i,g in enumerate(grads):
            if g is not None:
                if self.aux[i] is None:
                    self.aux[i] = g.detach().clone()
                else:
                    self.aux[i].add_(g.detach())

    def finish(self, project):
        # float64 reductions avoid a large flattened allocation and cancellation.
        device=self.prefix[0].device
        dot=torch.zeros((),device=device,dtype=torch.float64)
        nf=dot.clone(); na=dot.clone()
        for p,a in zip(self.prefix,self.aux):
            if p.grad is not None: nf += p.grad.double().square().sum()
            if a is not None: na += a.double().square().sum()
            if p.grad is not None and a is not None: dot += (p.grad.double()*a.double()).sum()
        dot,nf,na = float(dot),float(nf),float(na)
        if not all(math.isfinite(x) for x in (dot,nf,na)):
            raise FloatingPointError('Nonfinite accumulated gradients')
        alpha = dot/nf if project and dot < 0 and nf > 1e-30 else 0.
        after=0.; after_dot=0.; removed=0.
        for i,(p,a) in enumerate(zip(self.params,self.aux)):
            if i < len(self.prefix):
                if alpha and p.grad is not None:
                    correction=p.grad.detach()*alpha
                    a = -correction if a is None else a-correction
                    removed += float(correction.double().square().sum())
                if a is not None:
                    after += float(a.double().square().sum())
                    if p.grad is not None: after_dot += float((p.grad.double()*a.double()).sum())
            if a is not None:
                if p.grad is None: p.grad=a
                else: p.grad.add_(a)
        return dict(project_enabled=project, conflict=dot<0, projected=alpha!=0.,
                    flow_norm=math.sqrt(nf), aux_norm_before=math.sqrt(na), aux_norm_after=math.sqrt(after),
                    dot_before=dot,dot_after=after_dot,
                    cosine_before=dot/math.sqrt(nf*na) if nf*na>1e-30 else None,
                    cosine_after=after_dot/math.sqrt(nf*after) if nf*after>1e-30 else None,
                    ratio_before=math.sqrt(na/nf) if nf>1e-30 else None,
                    ratio_after=math.sqrt(after/nf) if nf>1e-30 else None,
                    removed_norm=math.sqrt(removed),
                    removed_fraction=math.sqrt(removed/na) if na>1e-30 else 0.)


def batch(arrays, ids, device):
    return (torch.from_numpy(np.array(arrays['latents'][ids], dtype=np.float32)).to(device),
            torch.from_numpy(np.array(arrays['labels'][ids], dtype=np.int64)).to(device),
            torch.from_numpy(np.array(arrays['rgb'][ids])).to(device))


def geometry(h):
    z = h.detach().float().mean(1)
    s = torch.linalg.svdvals(F.normalize(z, dim=-1)).square()
    p = s/s.sum().clamp_min(1e-20)
    return dict(mean_pooled_norm=float(z.norm(dim=-1).mean()),
                normalized_pooled_erank=float(torch.exp(-(p*p.clamp_min(1e-20).log()).sum())),
                raw_flat_distance=float(torch.pdist(h.detach().flatten(1)).square().mean()/h[0].numel()))


def diagnose(model, objective, teacher, arrays, ids, layer, device):
    """Fixed heldout rows/noise; no CFG dropout; no changes to RNG or EMA Gram."""
    rng, state, mode = legacy.capture_rng_state(), copy.deepcopy(objective.state_dict()), model.training
    model.eval()
    records = []
    # Parameter-space conflict is measured on the common feature-producing prefix.
    prefix = [p for n, p in model.named_parameters() if p.requires_grad and
              (not n.startswith('blocks.') or int(n.split('.')[1]) <= layer)
              and not n.startswith('final_layer.')]
    try:
        for ti, tau in enumerate(TIMES):
            for start in range(0, len(ids), 8):
                objective.load_state_dict(state)
                torch.manual_seed(81000 + ti*1000 + start)
                x, y, rgb = batch(arrays, ids[start:start+8], device)
                fm, aux, h = losses(model, objective, teacher, x, y, rgb, layer,
                                    t=torch.full((len(x),), tau, device=device))
                row = dict(t=tau, start=start, n=len(x), flow=float(fm), auxiliary=float(aux), **geometry(h))
                if objective.arm not in ('baseline', 'head_only'):
                    row['shared_prefix_gradients'] = grad_stats(fm, aux, prefix, objective.coefficient)
                else:
                    row['shared_prefix_gradients'] = None
                records.append(row)
                del fm, aux, h
    finally:
        objective.load_state_dict(state)
        model.train(mode)
        legacy.restore_rng_state(rng)
    return records


def ridge_probe(train_x, train_y, test_x, test_y, ridge=1.):
    """Same freshly fit readout for ALL arms; no test-set fitting/tuning."""
    mu, sd = train_x.mean(0), train_x.std(0).clamp_min(1e-4)
    x = (train_x-mu)/sd
    q = (test_x-mu)/sd
    x = torch.cat([x, torch.ones(len(x), 1)], 1).double()
    q = torch.cat([q, torch.ones(len(q), 1)], 1).double()
    reg = torch.eye(x.shape[1], dtype=x.dtype)*ridge
    reg[-1, -1] = 0
    w = torch.linalg.solve(x.T@x/len(x) + reg, x.T@train_y.double()/len(x))
    def score(a, b):
        pred = (a@w).float()
        return dict(cosine=float(F.cosine_similarity(pred, b, dim=-1).mean()),
                    mse=float(F.mse_loss(pred, b)))
    return dict(train=score(x, train_y), heldout=score(q, test_y), ridge=ridge,
                train_tokens=len(x), heldout_tokens=len(q))


@torch.no_grad()
def probe(model, teacher, arrays, split, layer, device):
    model.eval()
    rng = legacy.capture_rng_state()
    result = []
    try:
        for ti, tau in enumerate(TIMES):
            sets = []
            for si, key in enumerate(('probe_train', 'probe_valid')):
                xs, ys = [], []
                for start in range(0, len(split[key]), 8):
                    torch.manual_seed(91000+ti*10000+si*1000+start)
                    x, y, rgb = batch(arrays, split[key][start:start+8], device)
                    noise = torch.randn_like(x)
                    _, h = model((1-tau)*noise+tau*x, torch.full((len(x),), tau, device=device), y,
                                 return_features=True, feature_layer_idx=layer)
                    target = teacher(rgb)
                    # Fixed 4x4 evenly spaced spatial grid; no learned selection.
                    side = math.isqrt(h.shape[1])
                    if side*side != h.shape[1] or target.shape[1] != h.shape[1]:
                        raise ValueError('Probe requires matched square spatial grid')
                    axis = np.linspace(0, side-1, min(4,side), dtype=int)
                    pos = torch.tensor([int(r*side+c) for r in axis for c in axis], device=device)
                    xs.append(h[:,pos].float().flatten(0,1).cpu())
                    ys.append(F.normalize(target[:,pos].float(), dim=-1).flatten(0,1).cpu())
                sets.append((torch.cat(xs), torch.cat(ys)))
            result.append(dict(t=tau, **ridge_probe(*sets[0], *sets[1])))
    finally:
        legacy.restore_rng_state(rng)
    return result


def protocol(args, meta, split):
    return dict(schema=2, arm=args.arm, seed=0, steps=args.steps, layer=2, lr=2e-5,
                gradient_rule='global_prefix_projection_after_accum_before_adam' if args.arm=='linear_conflict' else 'unmodified_sum',
                micro_batch=8, accumulation=args.accum, coefficient=COEFF[args.arm],
                precision='float32_tf32', teacher='local_dinov2_vitb14_frozen',
                split={k:v.tolist() for k,v in split.items()}, paired_manifest=signature(meta),
                init=sha256(args.init), teacher_weights=sha256(args.teacher_weights),
                teacher_source=signature({str(p.relative_to(args.teacher_repo)):sha256(p) for p in sorted(args.teacher_repo.rglob('*.py'))}),
                sources={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),
                    ROOT/'scripts/places365_official_sit/geometry_pilot.py',
                    ROOT/'scripts/places365_official_sit/train_places365_finetune_cached_latents.py',
                    ROOT/'models/dit.py', ROOT/'losses/mcr2.py', ROOT/'losses/disploss.py']})


def save(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def run(args):
    arrays, meta = load_paired(args.paired_dir)
    split = split_rows(arrays, meta['variants'])
    cfg = protocol(args, meta, split)
    sig = signature(cfg)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    metadata = out/'metadata.json'
    if metadata.exists():
        if json.loads(metadata.read_text())['signature'] != sig:
            raise ValueError('Changed protocol/code/data: use a fresh run key')
    elif any(out.iterdir()):
        raise ValueError('Unowned nonempty output')
    if args.precheck:
        print('[precheck]', args.arm, sig, flush=True)
        return
    if (out/'TRAIN_DONE.json').exists():
        done = json.loads((out/'TRAIN_DONE.json').read_text())
        if done['signature'] != sig:
            raise ValueError('Completion signature mismatch')
        for name, digest in done['files'].items():
            if sha256(out/name) != digest:
                raise ValueError('Completed evidence changed: '+name)
        print('[skip]', args.arm, flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for full pilot')
    device = torch.device('cuda')
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = legacy.build_model(SimpleNamespace(model_name='SiT-B/2', input_size=32, in_channels=4,
                               num_classes=365, class_dropout_prob=.1), device)
    info = legacy.load_init_checkpoint(model, str(args.init), device, 365, True)
    if info['missing_keys'] != ['y_embedder.embedding_table.weight'] or info['unexpected_keys']:
        raise ValueError('Initialization mismatch')
    rng = legacy.capture_rng_state()
    objective = Objective(args.arm).to(device)
    teacher = DinoTeacher(args.teacher_repo, args.teacher_weights, device)
    legacy.restore_rng_state(rng)
    if args.arm == 'head_only':
        model.requires_grad_(False)
    params = [p for p in list(model.parameters())+list(objective.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0)
    sampler = legacy.ShuffledMemmapSampler(len(split['train']), 0)
    latest = out/'latest.pt'
    start = 0
    if latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=False)
        if ck['signature'] != sig:
            raise ValueError('Resume signature mismatch')
        model.load_state_dict(ck['model']); objective.load_state_dict(ck['objective'])
        opt.load_state_dict(ck['opt']); sampler.load_state_dict(ck['sampler'])
        legacy.restore_rng_state(ck['rng']); start = ck['step']
        del ck
    if not metadata.exists():
        atomic_json(metadata, dict(signature=sig, protocol=cfg, init_info=info,
                    environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)),
                    limitations='single seed; heldout from training corpus; no causal or bit-exact guarantee'))
    # Scattered, deterministic heldout panel, same across arms; whole flip pairs excluded from training.
    ids = np.random.default_rng(31).permutation(split['valid'][::2])[:32]
    def snapshot(step):
        atomic_json(out/f'diagnostics_{step:04d}.json', dict(step=step, signature=sig,
                    rows=ids.tolist(), records=diagnose(model, objective, teacher, arrays, ids, 2, device)))
    if start == 0:
        snapshot(0)
    started = time.monotonic()
    for step in range(start, args.steps):
        model.train()  # Frozen backbone still uses identical CFG dropout during head-only training.
        opt.zero_grad(set_to_none=True)
        accumulator = GradientAccumulator(model, objective)
        values = []
        for _ in range(args.accum):
            idx = split['train'][sampler.next_indices(8)]
            x,y,rgb = batch(arrays, idx, device)
            fm, aux, _ = losses(model, objective, teacher, x,y,rgb,2)
            loss = COEFF[args.arm]*aux if args.arm == 'head_only' else fm+COEFF[args.arm]*aux
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            accumulator.backward(fm, aux, COEFF[args.arm], args.accum)
            values.append((float(fm.detach()), float(aux.detach())))
        gradient_record = accumulator.finish(args.arm=='linear_conflict')
        del accumulator
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Nonfinite gradient')
        opt.step()
        atomic_json(out/f'gradient_{step+1:04d}.json', dict(step=step+1, signature=sig, **gradient_record))
        if (step+1)%100 == 0 or step == start:
            row = dict(step=step+1, flow=float(np.mean(values,0)[0]), auxiliary=float(np.mean(values,0)[1]),
                       segment_start=start, elapsed=time.monotonic()-started)
            atomic_json(out/f'log_{step+1:04d}.json', row)
            print('[train]', args.arm, row, flush=True)
        if step+1 in (args.steps//2, args.steps):
            snapshot(step+1)
        if (step+1)%100 == 0 or step+1 == args.steps:
            save(latest, dict(model=model.state_dict(), objective=objective.state_dict(), opt=opt.state_dict(),
                             sampler=sampler.state_dict(), rng=legacy.capture_rng_state(), step=step+1, signature=sig))
    atomic_json(out/'probe.json', dict(signature=sig, records=probe(model, teacher, arrays, split, 2, device),
                meaning='fresh identical ridge readout of raw conditional tokens; not deployed use or classification'))
    if args.arm != 'head_only':
        save(out/'checkpoint_final.pt', dict(model=model.state_dict()))
    save(out/'projector_final.pt', dict(objective=objective.state_dict(), signature=sig))
    atomic_json(out/'retained_weights.json', {name:sha256(out/name) for name in ('checkpoint_final.pt','projector_final.pt')})
    files = {p.name:sha256(p) for p in out.glob('*.json') if p.name != 'TRAIN_DONE.json'}
    atomic_json(out/'TRAIN_DONE.json', dict(signature=sig, files=files))
    print('[done]', args.arm, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--paired-dir', type=Path, default=ROOT/'data/places365_geometry_pilot_spc64')
    p.add_argument('--init', type=Path, default=ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt')
    p.add_argument('--teacher-repo', type=Path, default=ROOT/'pretrained/dinov2')
    p.add_argument('--teacher-weights', type=Path, default=ROOT/'pretrained/dinov2_vitb14_pretrain.pth')
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--accum', type=int, default=32)
    p.add_argument('--precheck', action='store_true')
    a = p.parse_args()
    if a.steps < 2 or a.accum < 1:
        p.error('Invalid steps/accum')
    run(a)


if __name__ == '__main__':
    main()
