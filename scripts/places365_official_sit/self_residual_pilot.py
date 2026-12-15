"""Online EMA self-teacher: h2 residualization of h10, soft whitening, h8 alignment."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import whiten_full as prior
from scripts.places365_official_sit.geometry_pilot import load_paired, atomic_json, signature, sha256
from scripts.places365_official_sit.restore_core_weights import reject_links, make_archive
serial, evaluation = prior.serial, prior.evaluation
base, guide = serial.base, serial.guide
RUN = 'places365_self_residual_v1'


def center(h):
    h = h.detach().double()
    return h - h.mean(1, keepdim=True)


def ramp(step, warm=200, rise=300):
    """One-based optimizer step. 200=0, 201=1/300, 500=1."""
    return min(1., max(0., (step-warm)/rise))


class JointEMA(torch.nn.Module):
    def __init__(self, dim=768, decay=.95, ridge=.01, shrink=.05, eps=.05):
        super().__init__()
        self.decay, self.ridge, self.shrink, self.eps = decay, ridge, shrink, eps
        for name in ('ss', 'sd', 'dd', 'A', 'W'):
            self.register_buffer(name, torch.zeros(dim, dim, dtype=torch.float64))
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))
        self.register_buffer('ready', torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def update(self, sums, count):
        if count <= 0: raise ValueError('No statistics tokens')
        for name, value in zip(('ss', 'sd', 'dd'), sums):
            value = value/count
            if not torch.isfinite(value).all(): raise FloatingPointError('Invalid covariance')
            dest = getattr(self, name)
            if self.updates.item() == 0: dest.copy_(value)
            else: dest.mul_(self.decay).add_(value, alpha=1-self.decay)
        self.updates.add_(1)

    @torch.no_grad()
    def refresh(self):
        dim = len(self.ss); eye = torch.eye(dim, device=self.ss.device, dtype=torch.float64)
        ss, dd = (self.ss+self.ss.T)/2, (self.dd+self.dd.T)/2
        ridge = self.ridge*(ss.trace()/dim).clamp_min(1e-12)
        A = torch.linalg.solve(ss+ridge*eye, self.sd)
        rr = dd-self.sd.T@A-A.T@self.sd+A.T@ss@A
        rr = (rr+rr.T)/2
        vals, vectors = torch.linalg.eigh(rr)
        scale = (dd.trace()/dim).clamp_min(1e-12)
        if vals.min() < -1e-6*scale: raise FloatingPointError('Residual covariance not PSD')
        vals = vals.clamp_min(0)
        tau = vals.mean().clamp_min(1e-12)
        softened = (1-self.shrink)*vals+(self.shrink+self.eps)*tau
        W = (vectors*softened.rsqrt()[None, :])@vectors.T
        if not torch.isfinite(A).all() or not torch.isfinite(W).all():
            raise FloatingPointError('Invalid residual transform')
        self.A.copy_(A); self.W.copy_(W); self.ready.fill_(True)
        return dict(residual_trace=float(vals.sum()), deep_trace=float(dd.trace()),
                    residual_fraction=float(vals.sum()/dd.trace().clamp_min(1e-12)),
                    eigen_min=float(vals.min()), eigen_max=float(vals.max()),
                    regression_ridge=float(ridge), relative_epsilon=self.eps,
                    shrinkage=self.shrink, covariance_updates=int(self.updates))

    @torch.no_grad()
    def target(self, shallow, deep):
        if not self.ready.item(): raise RuntimeError('Statistics not ready')
        residual = center(deep)-center(shallow)@self.A
        return F.normalize((residual@self.W).float(), dim=-1, eps=1e-8)


@torch.no_grad()
def update_teacher(teacher, student, decay):
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.lerp_(sp.detach(), 1-decay)
    for tb, sb in zip(teacher.buffers(), student.buffers()): tb.copy_(sb)


def student_forward(model, x, t, y):
    """Capture actual classifier-free dropped labels without changing student RNG."""
    labels = []
    hook = model.y_embedder.embedding_table.register_forward_pre_hook(
        lambda _module, args: labels.append(args[0].detach().clone()))
    try: pred, hidden = guide.forward_features(model, x, t, y, (8,))
    finally: hook.remove()
    if len(labels) != 1: raise RuntimeError('Expected one class embedding')
    return pred, hidden, labels[0]


def prepare(smoke):
    oldpath = ROOT/'results'/serial.RUN/'PROTOCOL.json'
    receipt = json.loads(oldpath.read_text()); old = receipt['protocol']
    if signature(old) != receipt['signature'] or old['smoke']: raise ValueError('Bad reference protocol')
    for name, digest in old['sources'].items():
        if sha256(ROOT/name) != digest: raise ValueError('Reference source changed: '+name)
    expected = dict(steps=1000, accum=32, micro_batch=8, seed=0, lr=2e-5,
                    final_samples=10000, sampling_seed=42, final_weights='raw model')
    for k, v in expected.items():
        if old[k] != v: raise ValueError('Unexpected reference setting '+k)
    arrays, meta = load_paired(ROOT/'data/places365_geometry_pilot_spc64', verify_hashes=True)
    if signature(meta) != old['previous']['previous_protocol']['protocol']['paired']:
        raise ValueError('Paired training data changed')
    if sha256(ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt') != old['init']:
        raise ValueError('Shared initialization changed')
    names = set(old['sources']) | {
        'scripts/places365_official_sit/'+n for n in
        ('self_residual_pilot.py', 'slurm_self_residual_pilot.sh', 'README_self_residual_pilot_zh.md', 'whiten_full.py')}
    cfg = dict(schema=1, workflow=RUN, smoke=smoke, steps=4 if smoke else 1000,
        accum=1 if smoke else 32, micro_batch=8, seed=0, lr=2e-5, coefficient=.5,
        shallow=2, teacher_layer=10, student_layer=8, teacher_decay=.99, stats_decay=.95,
        refresh=1 if smoke else 50, warm=1 if smoke else 200, rise=1 if smoke else 300,
        ridge_relative=.01, shrinkage=.05, epsilon_relative=.05,
        teacher_t=[.8,.95], student_t=[.1,.3], time='noise_to_data',
        aux_reduction='mean over entire batch, zero outside student interval; no active-fraction rescaling',
        teacher_noise='same noise/image/augmentation and actual dropped class labels as student',
        teacher_time_rng='isolated per microstep seed 810000+key',
        stats='all training tokens; joint moments accumulated per optimizer step; transforms lag current step',
        init=old['init'], paired=signature(meta), reference_signature=receipt['signature'],
        sources={n:sha256(ROOT/n) for n in sorted(names)}, cleanup=False,
        evaluation='raw student, 10K seed42 Heun250 CFG1.5 first3channels',
        note='Online EMA self-distillation; no external teacher forward or external feature target.')
    return arrays, cfg


def train(run, arrays, cfg):
    protocol = dict(workflow=signature(cfg), arm='full', steps=cfg['steps'], fork_step=None)
    sig = signature(protocol); out = run/'train/full'; reject_links(out); out.mkdir(parents=True, exist_ok=True)
    if (out/'metadata.json').exists():
        if json.loads((out/'metadata.json').read_text())['signature'] != sig: raise ValueError('Changed training')
    elif any(out.iterdir()): raise ValueError('Unowned training directory')
    if guide.verify_done(out, sig): print('[skip] training complete', flush=True); return
    device = torch.device('cuda')
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    model = serial.build_model(device)
    info = base.legacy.load_init_checkpoint(model, str(ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'), device, 365, True)
    if info['missing_keys'] != ['y_embedder.embedding_table.weight'] or info['unexpected_keys']:
        raise ValueError('Initialization mismatch')
    rng = base.legacy.capture_rng_state()
    objective = guide.MultiObjective((8,)).to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    stats = JointEMA(decay=cfg['stats_decay'], ridge=cfg['ridge_relative'],
                     shrink=cfg['shrinkage'], eps=cfg['epsilon_relative']).to(device)
    base.legacy.restore_rng_state(rng)
    params = list(model.parameters())+list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0)
    split = base.split_rows(arrays)
    sampler = base.legacy.ShuffledMemmapSampler(len(split['train']), 0)
    latest = out/'latest.pt'; start = 0
    if latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=False)
        if ck['signature'] != sig: raise ValueError('Resume identity mismatch')
        teacher.load_state_dict(ck['teacher']); stats.load_state_dict(ck['stats'])
        start = serial.restore(ck, model, objective, opt, sampler); del ck
    def state(step):
        ck = serial.state_dict(model, objective, opt, sampler, step, sig)
        ck.update(teacher=teacher.state_dict(), stats=stats.state_dict()); return ck
    if not (out/'metadata.json').exists():
        atomic_json(out/'metadata.json', dict(signature=sig, protocol=protocol, init_info=info,
            environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0))))
    begun = time.monotonic()
    for step in range(start+1, cfg['steps']+1):
        model.train(); teacher.eval(); opt.zero_grad(set_to_none=True)
        sums = [torch.zeros_like(stats.ss) for _ in range(3)]; count = active = 0; values = []
        weight = cfg['coefficient']*ramp(step, cfg['warm'], cfg['rise'])
        for micro in range(cfg['accum']):
            ids = split['train'][sampler.next_indices(cfg['micro_batch'])]
            x = torch.from_numpy(np.array(arrays['latents'][ids], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.array(arrays['labels'][ids], dtype=np.int64)).to(device)
            noise = torch.randn_like(x); t = torch.rand(len(x), device=device)
            if cfg['smoke']: t.fill_(.2)  # Exercise auxiliary path deterministically in smoke only.
            xt = (1-t[:,None,None,None])*noise+t[:,None,None,None]*x
            pred, hs, actual_y = student_forward(model, xt, t, y)
            fm = F.mse_loss(pred.float(), (x-noise).float())
            generator = torch.Generator(device=device).manual_seed(810000+(step-1)*cfg['accum']+micro)
            tt = cfg['teacher_t'][0]+(cfg['teacher_t'][1]-cfg['teacher_t'][0])*torch.rand(len(x),device=device,generator=generator)
            with torch.no_grad():
                _, ht = guide.forward_features(teacher, (1-tt[:,None,None,None])*noise+tt[:,None,None,None]*x,
                                               tt, actual_y, (cfg['shallow'],cfg['teacher_layer']))
                cs, cd = center(ht[cfg['shallow']]), center(ht[cfg['teacher_layer']])
                s, d = cs.flatten(0,1), cd.flatten(0,1)
                for dest, val in zip(sums, (s.T@s, s.T@d, d.T@d)): dest.add_(val)
                count += len(s)
            mask = (t >= cfg['student_t'][0]) & (t <= cfg['student_t'][1]); active += int(mask.sum())
            aux = fm.new_zeros(())
            if weight > 0 and mask.any():
                target = stats.target(ht[cfg['shallow']][mask], ht[cfg['teacher_layer']][mask])
                projected = objective.heads['8'](hs[8][mask].float())
                aux = -weight*F.cosine_similarity(projected, target, dim=-1).mean(1).sum()/len(x)
            loss = fm+aux
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            (loss/cfg['accum']).backward(); values.append((float(fm.detach()),float(aux.detach())))
            del ht, hs, pred
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Nonfinite gradients')
        opt.step(); update_teacher(teacher, model, cfg['teacher_decay'])
        stats.update(sums, count)
        if step % cfg['refresh'] == 0:
            diagnostic = stats.refresh()
            atomic_json(out/f'stats_{step:04d}.json', dict(step=step, **diagnostic))
        if step % 100 == 0 or step in (1, cfg['steps']):
            row = dict(step=step, flow=float(np.mean(values,axis=0)[0]), weighted_aux=float(np.mean(values,axis=0)[1]),
                       coefficient=weight, active_images=active, batch_images=cfg['micro_batch']*cfg['accum'],
                       elapsed_seconds=time.monotonic()-begun, stats_ready=bool(stats.ready), stats_updates=int(stats.updates))
            atomic_json(out/f'log_{step:04d}.json', row); base.save(latest,state(step)); print('[train]',row,flush=True)
    base.save(out/'checkpoint_final.pt',dict(model=model.state_dict()))
    base.save(out/'projector_final.pt',dict(objective=objective.state_dict(),signature=sig))
    base.save(out/'teacher_final.pt',dict(model=teacher.state_dict()))
    base.save(out/'statistics_final.pt',dict(stats=stats.state_dict(),signature=sig))
    files = {p.name:sha256(p) for p in out.iterdir() if p.suffix in ('.json','.pt') and p.name != 'TRAIN_DONE.json'}
    atomic_json(out/'TRAIN_DONE.json',dict(signature=sig,files=files))


def collect(run, cfg):
    current, contract = prior.metrics(run,'full')
    old = ROOT/'results'/serial.RUN
    metrics = {'self_residual':current}
    common = lambda c:{k:v for k,v in c.items() if k not in ('checkpoint','train_signature')}
    files = {str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    for arm in ('baseline','full'):
        value, reference = prior.metrics(old,arm)
        if common(contract) != common(reference): raise ValueError('Evaluation protocols differ')
        metrics[arm] = value
        for n in ('metadata.json','TRAIN_DONE.json'): files['reference/'+arm+'/'+n]=old/'train'/arm/n
        done = old/'eval'/arm/'DONE.json'; files['reference/'+arm+'/eval_DONE.json']=done
        files['reference/'+arm+'/metrics.json']=Path(json.loads(done.read_text())['metrics'])
    atomic_json(run/'SUMMARY.json',dict(metrics=metrics,
        deltas={arm:{k:current[k]-metrics[arm][k] for k in ('fid','sfid','inception_score')} for arm in ('baseline','full')},
        note='Single-seed 1000-step self-distillation, no mechanism or significance claim; raw student evaluated.'))
    files['SUMMARY.json']=run/'SUMMARY.json'
    files['statistics_final.pt']=run/'train/full/statistics_final.pt'
    for n in cfg['sources']: files['source/'+n.replace('\\','/')]=ROOT/n
    out=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(out,files); print('[download]',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','smoke','precheck','train','eval','collect'),default='all'); a=p.parse_args()
    arrays,cfg=prepare(a.stage=='smoke'); sig=signature(cfg)
    run=ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else '')); reject_links(run);run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            old=json.loads(path.read_text())
            if old['signature']!=sig or signature(old['protocol'])!=sig: raise ValueError('Workflow changed')
        elif any(q.name!='LOCK' for q in run.iterdir()): raise ValueError('Unowned directory')
        atomic_json(path,dict(signature=sig,protocol=cfg))
        evaluation.preflight_evaluation(ROOT)
        for arm in ('baseline','full'): prior.metrics(ROOT/'results'/serial.RUN,arm)
        if a.stage=='precheck': print('[ready] self residual pilot'); return
        if a.stage in ('all','smoke','train'):
            if not torch.cuda.is_available(): raise RuntimeError('Submit on GPU')
            train(run,arrays,cfg)
        if a.stage=='smoke': print('[done] GPU smoke including warmup, refresh and active alignment');return
        if a.stage in ('all','eval'):
            prior.release_training_memory(); previous=evaluation.evaluation_contract
            try:
                evaluation.evaluation_contract=serial.contract
                evaluation.evaluate(prior.options(run),('full',))
            finally: evaluation.evaluation_contract=previous
        if a.stage in ('all','collect'): collect(run,cfg)


if __name__=='__main__': main()
