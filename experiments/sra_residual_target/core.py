"""Replace only the target pipeline in the audited fast-EMA SRA substrate."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.sra_official_pilot import core as base
from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_residual_target.moments import OnlineResidual

ARM = 'sra'  # Internal legacy evaluation slot, always under a NEW run directory.
METHOD = 'residual_whitened_h2'
STEPS = 1000


def spatial_center(value):
    if value.ndim != 3 or not bool(torch.isfinite(value).all()):
        raise ValueError('Teacher features must be finite [B,N,D]')
    return value-value.mean(dim=1, keepdim=True)


class TeacherTargetClock(torch.nn.Module):
    """Same incoming official sigma/input/labels; one native teacher forward.

    The full teacher still computes velocity, but ad=11 selects raw h10.
    A temporary h2 hook obtains the shallow basis without a second forward.
    The official loss, noise/time draws and student projection are unchanged.
    """
    def __init__(self, model, stats):
        super().__init__()
        self.model = model
        self.stats = stats

    def forward(self, x, t, y, ad):
        if ad != 8 or self.model.training:
            raise ValueError('Expected original teacher call ad=8 in eval mode')
        captured = {}
        def shallow(_module, _inputs, output):
            captured['h2'] = output.detach()
        handle = self.model.blocks[2].register_forward_hook(shallow)
        try:
            with torch.no_grad():
                velocity, deep, labels = self.model(x, 1-t, y, ad=11)
                if not torch.equal(labels, y):
                    raise RuntimeError('Teacher changed the actual student CFG labels')
                cs, cd = spatial_center(captured['h2']), spatial_center(deep)
                target = self.stats.target(cs, cd)  # PREVIOUS completed transform.
                self.stats.observe(cs, cd)
        finally:
            handle.remove()
        return -velocity, target, labels


def update(model, teacher, opt, batches, stats, step):
    coefficient = fast.alignment_weight('sra', step)
    if not batches or any(len(x) == 0 or len(x) != len(y) for x,y in batches):
        raise ValueError('Invalid accumulation')
    if stats.updates != step-1:
        raise ValueError('Statistics and optimizer update are not synchronized')
    used = stats.summary()
    if coefficient > 0. and not used['ready']:
        raise RuntimeError('Nonzero alignment without a completed target transform')
    model.train()
    teacher.eval().requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    stats.begin_step()
    criterion = base.make_loss()  # Original upstream SRALoss, unchanged.
    target_model = TeacherTargetClock(teacher, stats)
    count = sum(len(x) for x,_ in batches)
    fm_sum = aux_sum = 0.
    for x,y in batches:
        fm, aux = criterion(base.ReferenceClock(model), x, target_model, y)
        fm = fm.mean()
        loss = fm if coefficient == 0. else fm+coefficient*aux
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(aux)):
            raise FloatingPointError('Nonfinite residual-target loss')
        (loss*(len(x)/count)).backward()
        fm_sum += float(fm.detach())*len(x)/count
        aux_sum += float(aux.detach())*len(x)/count
    head_has_grad = any(p.grad is not None for p in model.ap_head.parameters())
    if head_has_grad != (coefficient > 0.):
        raise RuntimeError('Unexpected auxiliary-head gradient path')
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError('Teacher received gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    base.upstream()[2](teacher, model, decay=fast.EMA_DECAY)
    stats.end_step(step)  # Collected from pre-update teacher, once/global batch.
    after = stats.summary()
    return dict(step=step, fm=fm_sum, alignment=aux_sum,
        alignment_weight=coefficient, weighted_alignment=coefficient*aux_sum,
        objective=fm_sum+coefficient*aux_sum, ema_decay=fast.EMA_DECAY,
        preclip_grad_norm=float(norm), head_has_grad=head_has_grad,
        teacher_gradients_absent=True, statistics_used=used,
        statistics_after=after, target_cold_start=not used['ready'])


def training_protocol(cfg):
    return dict(fast.training_protocol(cfg, ARM), steps=STEPS, method=METHOD,
        target=cfg['target'], first_step='FM-only; collect first transform at end of update1')


def train(root, run, cfg, arrays, train_rows, device='cuda'):
    root,run = Path(root),Path(run)
    protocol = training_protocol(cfg)
    folder = run/'train'/ARM
    folder.mkdir(parents=True,exist_ok=True)
    if base.verified_training(folder,protocol):
        print('[skip] verified residual training',flush=True)
        return
    sig = base.signature(protocol)
    model,teacher,receipt = fast.initialize(root/cfg['initial_checkpoint'],device)
    expected = cfg.get('comparison',{}).get('initialization')
    if expected is not None and expected != receipt:
        raise ValueError('New model initialization differs from existing baseline/SRA')
    metadata = dict(signature=sig,protocol=protocol,initialization=receipt)
    path = folder/'metadata.json'
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError('Residual training initialization changed')
    base.atomic_json(path,metadata)
    stats = OnlineResidual(dim=model.y_embedder.embedding_table.weight.shape[1],device=device)
    opt = base.optimizer(model)
    sampler = base.legacy.ShuffledMemmapSampler(len(train_rows),cfg['seed'])
    latest,step = folder/'latest.pt',0
    if latest.exists():
        saved = torch.load(latest,map_location='cpu',weights_only=False)
        if saved['signature'] != sig or saved['initialization'] != receipt:
            raise ValueError('Resume identity changed')
        step = saved['step']
        if isinstance(step,bool) or not isinstance(step,int) or not 0 < step <= STEPS:
            raise ValueError('Invalid resume step')
        model.load_state_dict(saved['model'],strict=True)
        teacher.load_state_dict(saved['ema'],strict=True)
        opt.load_state_dict(saved['optimizer'])
        stats.load_state_dict(saved['statistics'])
        if stats.updates != step:
            raise ValueError('Resume statistics step differs')
        sampler.load_state_dict(saved['sampler'])
        base.legacy.restore_rng_state(saved['rng'])
        del saved
        print('[resume] residual',step,flush=True)
    logs = folder/'records'
    logs.mkdir(exist_ok=True)
    start = time.monotonic()
    with base.attention_context(device):
        while step < STEPS:
            ids = train_rows[sampler.next_indices(256)]
            batches = [(torch.from_numpy(np.array(arrays['latents'][r],copy=True)).to(device=device,dtype=torch.float32),
                torch.from_numpy(np.array(arrays['labels'][r],copy=True)).to(device=device,dtype=torch.long))
                for r in (ids[o:o+8] for o in range(0,256,8))]
            values = update(model,teacher,opt,batches,stats,step+1)
            step += 1
            if step in (1,2,199,200,201) or step%10 == 0:
                base.atomic_json(logs/f'step_{step:06d}.json',dict(signature=sig,**values,
                    teacher_tracking=fast.tracking(model,teacher),elapsed_current_session=time.monotonic()-start))
            if step == 1 or step%100 == 0 or step == STEPS:
                base.save_torch(latest,dict(step=step,signature=sig,initialization=receipt,
                    model=model.state_dict(),ema=teacher.state_dict(),optimizer=opt.state_dict(),
                    statistics=stats.state_dict(),sampler=sampler.state_dict(),rng=base.legacy.capture_rng_state()))
                print('[train] residual',step,'fm',values['fm'],'aux',values['alignment'],
                    'lambda',values['alignment_weight'],'stats',stats.summary(),flush=True)
    base.save_torch(folder/'checkpoint_final.pt',dict(step=STEPS,signature=sig,
        model=model.state_dict(),ema=teacher.state_dict()))
    base.save_torch(folder/'statistics.pt',dict(signature=sig,statistics=stats.state_dict()))
    names = ['metadata.json','checkpoint_final.pt','latest.pt','statistics.pt']
    names += [p.relative_to(folder).as_posix() for p in sorted(logs.glob('*.json'))]
    base.atomic_json(folder/'TRAIN_DONE.json',dict(signature=sig,step=STEPS,
        files={name:base.sha256(folder/name) for name in names}))
    print('[done] residual training',flush=True)
