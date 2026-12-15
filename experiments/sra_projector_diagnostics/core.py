"""Controlled head prefit and short SRA replay; never edits existing runs."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.sra_official_pilot import core as base
from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_projector_diagnostics import metrics

STEPS = 400
PREFIT_STEPS = 200
ARMS = ('baseline', 'random', 'prefit')
atomic_json, sha256, signature = base.atomic_json, base.sha256, base.signature


@contextmanager
def preserve_rng():
    state = base.legacy.capture_rng_state()
    try:
        yield
    finally:
        base.legacy.restore_rng_state(state)


def backbone_digest(model):
    return base.state_digest({k:v for k,v in model.state_dict().items() if not k.startswith('ap_head.')})


def install_prefit(model, teacher, head_state):
    """Change student head ONLY. Teacher starts identically in every arm."""
    before = backbone_digest(model)
    teacher_before = base.state_digest(teacher.state_dict())
    with preserve_rng():
        model.ap_head.load_state_dict(head_state, strict=True)
    after = backbone_digest(model)
    teacher_after = base.state_digest(teacher.state_dict())
    if before != after or teacher_before != teacher_after:
        raise RuntimeError('Prefit installation changed backbone or teacher')
    return dict(backbone_before=before, backbone_after=after,
        teacher_before=teacher_before, teacher_after=teacher_after,
        head_sha256=base.state_digest(model.ap_head.state_dict()))


def prefit_gate(before, after, min_relative=.01):
    if not all(math.isfinite(v) for v in (before, after, min_relative)) or before < 0 or after < 0 or not 0 <= min_relative < 1:
        raise ValueError('Invalid prefit gate values')
    return bool(before > 0 and after <= before*(1-min_relative))


def _head_loss(head, features, batch=8):
    device = next(head.parameters()).device
    count = len(features['student'])
    total = 0.
    with torch.no_grad():
        for start in range(0, count, batch):
            x = features['student'][start:start+batch].detach().to(device=device, dtype=torch.float32)
            y = features['teacher'][start:start+batch].detach().to(device=device, dtype=torch.float32)
            loss = F.smooth_l1_loss(head(x), y, beta=.05)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite head validation loss')
            total += float(loss)*len(x)/count
    return total


def prefit_head(head, train_features, valid_features, steps=PREFIT_STEPS, batch=8, seed=31415):
    """Fit only P on frozen CPU feature pairs; no shared RNG or Adam state."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or batch < 1:
        raise ValueError('Invalid prefit budget')
    for features in (train_features, valid_features):
        x, y = features['student'], features['teacher']
        if x.ndim != 3 or x.shape != y.shape or len(x) == 0:
            raise ValueError('Invalid frozen feature cache')
        if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
            raise ValueError('Nonfinite frozen feature cache')
    flags = [(m, m.training) for m in head.modules()]
    device = next(head.parameters()).device
    with preserve_rng():
        try:
            head.train()
            opt = base.optimizer(head)
            sampler = torch.Generator(device='cpu').manual_seed(seed)
            before = dict(train=_head_loss(head, train_features, batch), valid=_head_loss(head, valid_features, batch))
            curve = [dict(step=0, **before)]
            for step in range(1, steps+1):
                ids = torch.randint(len(train_features['student']), (batch,), generator=sampler)
                x = train_features['student'][ids].detach().to(device=device, dtype=torch.float32)
                target = train_features['teacher'][ids].detach().to(device=device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                loss = F.smooth_l1_loss(head(x), target, beta=.05)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite head prefit')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if step % 20 == 0 or step == steps:
                    curve.append(dict(step=step, train=_head_loss(head, train_features, batch),
                        valid=_head_loss(head, valid_features, batch)))
            after = {k:curve[-1][k] for k in ('train','valid')}
            return dict(before=before, after=after, steps=steps, batch=batch, seed=seed,
                relative_valid_improvement=(before['valid']-after['valid'])/max(before['valid'],1e-12),
                gate_passed=prefit_gate(before['valid'],after['valid']),
                gate_min_relative_improvement=.01, curve=curve,
                policy='final head, no best-validation selection; optimizer discarded before joint training')
        finally:
            head.zero_grad(set_to_none=True)
            for module, flag in flags:
                module.training = flag


def joint_update(model, teacher, opt, batches, arm, step):
    if arm not in ARMS:
        raise ValueError('Unknown diagnostic arm')
    return fast.update(model, teacher, opt, batches, 'baseline' if arm == 'baseline' else 'sra', step)


def diagnostic_rows(arrays, split, monitor_images=32):
    train, valid = split['probe_train'].copy(), split['probe_valid'].copy()
    chosen = []
    for label in np.linspace(0, 364, monitor_images, dtype=np.int64):
        candidates = [int(r) for r in split['valid']
                      if int(r) % 2 == 0 and int(arrays['labels'][r]) == label and int(r) != int(valid[label])]
        if not candidates:
            raise ValueError('No independent held-out monitor original')
        chosen.append(candidates[0])
    monitor = np.asarray(chosen,dtype=np.int64)
    identities = [set((np.asarray(arrays['source_rows'][rows])//2).tolist()) for rows in (train,valid,monitor)]
    if any(identities[i] & identities[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError('Prefit/validation/monitor original-image leakage')
    joint_ids = set((np.asarray(arrays['source_rows'][split['train']])//2).tolist())
    if identities[1] & joint_ids or identities[2] & joint_ids:
        raise ValueError('Held-out originals overlap joint training')
    return dict(head_train=train, head_valid=valid, monitor=monitor)


def fixed_batches(arrays, rows, device, seed=271828, sigmas=(.1,.3,.5,.7,.9), batch=8, classes=365):
    """Own CPU RNG, same epsilon/null labels across bins, delta=.1 per image."""
    rows = np.asarray(rows,dtype=np.int64)
    if len(rows) == 0 or batch < 1:
        raise ValueError('Empty fixed probe')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    clean = torch.from_numpy(np.array(arrays['latents'][rows],copy=True)).float()
    labels = torch.from_numpy(np.array(arrays['labels'][rows],copy=True)).long()
    noise = torch.randn(clean.shape,generator=generator)
    labels[torch.rand(len(rows),generator=generator) < .1] = classes
    result = []
    for sigma in sigmas:
        if not 0 < sigma < 1:
            raise ValueError('Invalid probe sigma')
        for start in range(0,len(rows),batch):
            end = min(start+batch,len(rows))
            result.append(dict(clean=clean[start:end].to(device), labels=labels[start:end].to(device),
                noise=noise[start:end].to(device), sigma=torch.full((end-start,),float(sigma),device=device),
                delta=torch.full((end-start,),.1,device=device), bin=f'sigma_{sigma:.1f}'))
    return result


def probe_identity(batches):
    values = {f'{i}_{key}':value for i,b in enumerate(batches) for key,value in b.items() if torch.is_tensor(value)}
    return base.state_digest(values)


def cache_features(model, teacher, arrays, rows, device, seed, batch=8):
    """Uniform official-style noise pairs, fixed once; no gradients/global RNG."""
    generator = torch.Generator(device='cpu').manual_seed(seed)
    source, target = [], []
    with preserve_rng(), torch.no_grad():
        for start in range(0,len(rows),batch):
            ids = rows[start:start+batch]
            x = torch.from_numpy(np.array(arrays['latents'][ids],copy=True)).to(device=device,dtype=torch.float32)
            y = torch.from_numpy(np.array(arrays['labels'][ids],copy=True)).long()
            sigma = torch.rand(len(ids),generator=generator)
            delta = .2*torch.rand(len(ids),generator=generator)
            epsilon = torch.randn(x.shape,generator=generator)
            y[torch.rand(len(ids),generator=generator)<.1] = 365
            pair = metrics.paired_features(model,teacher,x,y.to(device),epsilon.to(device),sigma.to(device),delta.to(device))
            source.append(pair['student_raw'].detach().cpu())
            target.append(pair['teacher_raw'].detach().cpu())
    return dict(student=torch.cat(source),teacher=torch.cat(target))


def prepare(root,run,cfg,arrays,rows,device='cuda'):
    folder = Path(run)/'prepare'
    folder.mkdir(exist_ok=True)
    done_path = folder/'DONE.json'
    sig = signature(cfg)
    if done_path.exists():
        done = json.loads(done_path.read_text())
        if done['workflow'] != sig:
            raise ValueError('Stale head prefit')
        for name,expected in done['files'].items():
            if sha256(folder/name) != expected:
                raise ValueError('Changed prefit artifact: '+name)
        return json.loads((folder/'PREFIT.json').read_text())
    model,teacher,receipt = fast.initialize(Path(root)/cfg['initial_checkpoint'],device)
    body_before,teacher_before = backbone_digest(model),base.state_digest(teacher.state_dict())
    model.requires_grad_(False)
    model.ap_head.requires_grad_(True)
    cache_path = folder/'head_cache.pt'
    with base.attention_context(device):
        train = cache_features(model,teacher,arrays,rows['head_train'],device,314159)
        valid = cache_features(model,teacher,arrays,rows['head_valid'],device,271829)
        base.save_torch(cache_path,dict(workflow=sig,train=train,valid=valid))
        result = prefit_head(model.ap_head,train,valid)
    if backbone_digest(model) != body_before or base.state_digest(teacher.state_dict()) != teacher_before:
        raise RuntimeError('Head prefit modified frozen backbone or teacher')
    head = {k:v.detach().cpu() for k,v in model.ap_head.state_dict().items()}
    base.save_torch(folder/'prefit_head.pt',dict(workflow=sig,head=head))
    result.update(initialization=receipt,backbone_unchanged=True,teacher_unchanged=True,
        head_sha256=base.state_digest(head),
        sampling='one uniform sigma/delta/Gaussian pair per original; train and validation use independent seeds',
        validation_scope='held-out for prefit gate; separate originals reserved for joint monitor')
    atomic_json(folder/'PREFIT.json',result)
    names = ('head_cache.pt','prefit_head.pt','PREFIT.json')
    atomic_json(done_path,dict(workflow=sig,files={n:sha256(folder/n) for n in names}))
    print('[prefit]',result['before'],result['after'],'gate',result['gate_passed'],flush=True)
    return result


def protocol(cfg,arm):
    if arm not in ARMS:
        raise ValueError('Unknown diagnostic arm')
    return dict(workflow=signature(cfg),arm=arm,steps=STEPS,ema=.99,
        warmup=200,max_alignment=0. if arm=='baseline' else .2,
        head='prefit' if arm=='prefit' else 'original random',
        observation='fixed independent monitor, same epsilon/labels across noise bins; no FID or gradient surgery')


def verified(folder,expected):
    path = Path(folder)/'DONE.json'
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if value['protocol'] != expected or value['signature'] != signature(expected):
        raise ValueError('Completed diagnostic belongs to another protocol')
    for name,digest in value['files'].items():
        if sha256(Path(folder)/name) != digest:
            raise ValueError('Changed completed diagnostic file: '+name)
    return value


def train(root,run,cfg,arm,arrays,split,rows,device='cuda'):
    folder = Path(run)/'train'/arm
    folder.mkdir(parents=True,exist_ok=True)
    contract = protocol(cfg,arm)
    if verified(folder,contract):
        print('[skip]',arm,flush=True)
        return
    sig = signature(contract)
    model,teacher,initialization = fast.initialize(Path(root)/cfg['initial_checkpoint'],device)
    change = None
    if arm == 'prefit':
        saved = torch.load(Path(run)/'prepare/prefit_head.pt',map_location='cpu',weights_only=False)
        if saved['workflow'] != signature(cfg):
            raise ValueError('Wrong prefit workflow')
        change = install_prefit(model,teacher,saved['head'])
    meta = dict(protocol=contract,signature=sig,initialization=initialization,head_installation=change)
    path = folder/'metadata.json'
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError('Diagnostic initialization changed')
    atomic_json(path,meta)
    opt = base.optimizer(model)  # NEW Adam for every arm; no prefit moments.
    sampler = base.legacy.ShuffledMemmapSampler(len(split['train']),0)
    probe = fixed_batches(arrays,rows['monitor'],device)
    probe_sig = probe_identity(probe)
    latest = folder/'latest.pt'
    step,previous,previous_step = 0,None,None
    resuming = latest.exists()
    if resuming:
        saved = torch.load(latest,map_location='cpu',weights_only=False)
        if saved['signature'] != sig or saved['probe_identity'] != probe_sig:
            raise ValueError('Invalid diagnostic resume identity')
        model.load_state_dict(saved['model'],strict=True)
        teacher.load_state_dict(saved['ema'],strict=True)
        opt.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        base.legacy.restore_rng_state(saved['rng'])
        step,previous,previous_step = saved['step'],saved['previous'],saved['previous_step']
        if isinstance(step,bool) or not isinstance(step,int) or not 0<=step<=STEPS:
            raise ValueError('Invalid diagnostic resume step')
        if not isinstance(previous_step,int) or not 0<=previous_step<=step:
            raise ValueError('Invalid previous-probe checkpoint step')
        del saved
        print('[resume]',arm,step,flush=True)
    logs = folder/'records'
    logs.mkdir(exist_ok=True)
    start = time.monotonic()

    def observe(k,values):
        nonlocal previous,previous_step
        prior_step = previous_step
        with preserve_rng():
            report,previous = metrics.evaluate_probe(model,teacher,probe,previous=previous)
        atomic_json(logs/f'step_{k:06d}.json',dict(step=k,signature=sig,probe_identity=probe_sig,
            previous_probe_step=prior_step,drift_interval_updates=None if prior_step is None else k-prior_step,
            update=values,probe=report,elapsed_current_session=time.monotonic()-start))
        previous_step = k

    def checkpoint():
        base.save_torch(latest,dict(step=step,signature=sig,probe_identity=probe_sig,
            model=model.state_dict(),ema=teacher.state_dict(),optimizer=opt.state_dict(),
            sampler=sampler.state_dict(),rng=base.legacy.capture_rng_state(),previous=previous,previous_step=previous_step))

    with base.attention_context(device):
        if step == 0 and not resuming:
            observe(0,None)
            checkpoint()
        while step < STEPS:
            ids = split['train'][sampler.next_indices(256)]
            batches = [(torch.from_numpy(np.array(arrays['latents'][r],copy=True)).to(device=device,dtype=torch.float32),
                        torch.from_numpy(np.array(arrays['labels'][r],copy=True)).to(device=device,dtype=torch.long))
                       for r in (ids[o:o+8] for o in range(0,256,8))]
            values = joint_update(model,teacher,opt,batches,arm,step+1)
            step += 1
            if step in (1,2,199,200,201) or step%20==0:
                observe(step,values)
                print('[probe]',arm,step,'lambda',values['alignment_weight'],flush=True)
            if step%100==0 or step==1 or step==STEPS:
                checkpoint()  # single rolling file, no full intermediate pile.
    names = ['metadata.json','latest.pt']+[p.relative_to(folder).as_posix() for p in sorted(logs.glob('*.json'))]
    atomic_json(folder/'DONE.json',dict(protocol=contract,signature=sig,steps=STEPS,
        files={n:sha256(folder/n) for n in names}))
    print('[done]',arm,flush=True)
