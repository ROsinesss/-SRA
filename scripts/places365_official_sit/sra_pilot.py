"""SRA transfer control: raw EMA h7 teacher, h2 student, official Smooth-L1 head."""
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
RUN = 'places365_sra_pilot_v1'


def teacher_time(student_t, generator):
    """Noise-to-data code time; official noise-time decrement U(0,.2)."""
    delta = torch.rand(student_t.shape, device=student_t.device,
                       dtype=student_t.dtype, generator=generator)
    return (student_t + .2 * delta).clamp_max(1.)


class SimpleHead(torch.nn.Module):
    """Official SRA SimpleHead: D -> 2D -> D, SiLU, Xavier initialization."""
    def __init__(self, dim=768):
        super().__init__()
        self.linear1 = torch.nn.Linear(dim, 2*dim)
        self.linear2 = torch.nn.Linear(2*dim, dim)
        self.act = torch.nn.SiLU()
        for layer in (self.linear1, self.linear2):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.linear2(self.act(self.linear1(x)))


def alignment_loss(projected, target):
    return F.smooth_l1_loss(projected.float(), target.detach().float(), beta=.05)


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
    try: pred, hidden = guide.forward_features(model, x, t, y, (2,))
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
        ('sra_pilot.py', 'slurm_sra_pilot.sh', 'README_sra_pilot_zh.md', 'whiten_full.py')}
    cfg = dict(schema=1, workflow=RUN, smoke=smoke, steps=4 if smoke else 1000,
        accum=1 if smoke else 32, micro_batch=8, seed=0, lr=2e-5, coefficient=.2,
        teacher_layer=7, student_layer=2, teacher_decay=.9999,
        head='768-1536-768 SiLU Xavier-uniform zero-bias', head_seed=12345,
        loss='SmoothL1 mean beta=0.05; raw teacher tokens; no normalization',
        teacher_t_rule='min(student_t+U(0,0.2),1)', time='noise_to_data',
        aux_schedule='all times, from step 1, no warmup',
        teacher_noise='same noise/image/augmentation and actual dropped class labels as student',
        teacher_time_rng='isolated per-microbatch seed 810000+(step-1)*accum+micro',
        adaptation='Places365 pretrained fine-tuning; baseline optimizer and raw-weight evaluation, not original full training recipe',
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
    torch.manual_seed(cfg['head_seed'])
    objective = SimpleHead().to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    base.legacy.restore_rng_state(rng)
    params = list(model.parameters())+list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0)
    split = base.split_rows(arrays)
    sampler = base.legacy.ShuffledMemmapSampler(len(split['train']), 0)
    latest = out/'latest.pt'; start = 0
    if latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=False)
        if ck['signature'] != sig: raise ValueError('Resume identity mismatch')
        teacher.load_state_dict(ck['teacher'])
        start = serial.restore(ck, model, objective, opt, sampler); del ck
    def state(step):
        ck = serial.state_dict(model, objective, opt, sampler, step, sig)
        ck.update(teacher=teacher.state_dict()); return ck
    if not (out/'metadata.json').exists():
        atomic_json(out/'metadata.json', dict(signature=sig, protocol=protocol, init_info=info,
            environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0))))
    begun = time.monotonic()
    for step in range(start+1, cfg['steps']+1):
        model.train(); teacher.eval(); opt.zero_grad(set_to_none=True)
        values = []
        weight = cfg['coefficient']
        for micro in range(cfg['accum']):
            ids = split['train'][sampler.next_indices(cfg['micro_batch'])]
            x = torch.from_numpy(np.array(arrays['latents'][ids], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.array(arrays['labels'][ids], dtype=np.int64)).to(device)
            noise = torch.randn_like(x); t = torch.rand(len(x), device=device)
            xt = (1-t[:,None,None,None])*noise+t[:,None,None,None]*x
            pred, hs, actual_y = student_forward(model, xt, t, y)
            fm = F.mse_loss(pred.float(), (x-noise).float())
            generator = torch.Generator(device=device).manual_seed(810000+(step-1)*cfg['accum']+micro)
            tt = teacher_time(t, generator)
            with torch.no_grad():
                _, ht = guide.forward_features(teacher, (1-tt[:,None,None,None])*noise+tt[:,None,None,None]*x,
                                               tt, actual_y, (cfg['teacher_layer'],))
            aux = weight*alignment_loss(objective(hs[2].float()), ht[7])
            loss = fm+aux
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            (loss/cfg['accum']).backward(); values.append((float(fm.detach()),float(aux.detach())))
            del ht, hs, pred
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Nonfinite gradients')
        opt.step(); update_teacher(teacher, model, cfg['teacher_decay'])
        if step % 100 == 0 or step in (1, cfg['steps']):
            row = dict(step=step, flow=float(np.mean(values,axis=0)[0]), weighted_aux=float(np.mean(values,axis=0)[1]),
                       coefficient=weight, batch_images=cfg['micro_batch']*cfg['accum'],
                       elapsed_seconds=time.monotonic()-begun)
            atomic_json(out/f'log_{step:04d}.json', row); base.save(latest,state(step)); print('[train]',row,flush=True)
    base.save(out/'checkpoint_final.pt',dict(model=model.state_dict()))
    base.save(out/'projector_final.pt',dict(objective=objective.state_dict(),signature=sig))
    base.save(out/'teacher_final.pt',dict(model=teacher.state_dict()))
    files = {p.name:sha256(p) for p in out.iterdir() if p.suffix in ('.json','.pt') and p.name != 'TRAIN_DONE.json'}
    atomic_json(out/'TRAIN_DONE.json',dict(signature=sig,files=files))


def collect(run, cfg):
    current, contract = prior.metrics(run,'full')
    old = ROOT/'results'/serial.RUN
    metrics = {'sra':current}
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
        if a.stage=='precheck': print('[ready] SRA pilot'); return
        if a.stage in ('all','smoke','train'):
            if not torch.cuda.is_available(): raise RuntimeError('Submit on GPU')
            train(run,arrays,cfg)
        if a.stage=='smoke': print('[done] GPU smoke including SRA head, teacher and active alignment');return
        if a.stage in ('all','eval'):
            prior.release_training_memory(); previous=evaluation.evaluation_contract
            try:
                evaluation.evaluation_contract=serial.contract
                evaluation.evaluate(prior.options(run),('full',))
            finally: evaluation.evaluation_contract=previous
        if a.stage in ('all','collect'): collect(run,cfg)


if __name__=='__main__': main()
