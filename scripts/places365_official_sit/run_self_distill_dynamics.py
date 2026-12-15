"""Three revised self-distillation arms with fast EMA and energy-weighted residual targets."""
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
from scripts.places365_official_sit import self_distill_dynamics as dynamics
from scripts.places365_official_sit.sra_pilot import SimpleHead
RUN = 'places365_self_dynamics_v2'
ARMS = {
    'sra_h2': dict(student_layer=2, loss='smooth_l1', coefficient=.2, head='sra'),
    'residual_h8': dict(student_layer=8, loss='cosine', coefficient=.5, head='repa'),
    'residual_h6': dict(student_layer=6, loss='cosine', coefficient=.5, head='repa'),
}


def student_forward(model, x, t, y, layer):
    """Capture actual classifier-free dropped labels without changing student RNG."""
    labels = []
    hook = model.y_embedder.embedding_table.register_forward_pre_hook(
        lambda _module, args: labels.append(args[0].detach().clone()))
    try: pred, hidden = guide.forward_features(model, x, t, y, (layer,))
    finally: hook.remove()
    if len(labels) != 1: raise RuntimeError('Expected one class embedding')
    return pred, hidden, labels[0]


def prepare(arm, smoke):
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
        ('self_distill_dynamics.py', 'run_self_distill_dynamics.py', 'slurm_self_distill_dynamics.sh',
         'README_self_distill_dynamics_zh.md', 'whiten_full.py', 'sra_pilot.py',
         'self_residual_pilot.py', 'self_residual_h6_cap.py')}
    profile = ARMS[arm]
    cfg = dict(schema=2, workflow=RUN, arm=arm, smoke=smoke, steps=4 if smoke else 1000,
        accum=1 if smoke else 32, micro_batch=8, seed=0, lr=2e-5,
        **profile, shallow=2, teacher_layer=10, stats_decay=.95, ridge_relative=.01,
        epsilon_absolute=.05, refresh=1 if smoke else 50, warmup=2 if smoke else 200,
        teacher_ema_rule='min(0.999,(1+step)/(10+step)); one-based post-optimizer step',
        target='spatial-center -> ridge residual -> additive-epsilon soft whitening; no token normalization',
        patch_weights='clamp(norm(R)/(spatial_mean(norm(R))+1e-6),0,2), detached before whitening',
        head_seed=12345, teacher_noise_ratio=.1, noise_gate=.25, time='noise_to_data',
        teacher_t_rule='0.9+0.1*student_code_time; teacher noise_time=0.1*student noise_time',
        gating='student noise_time>0.25, equivalent code_time<0.75',
        reduction='full batch*patch mean; zero masked images; no active-count/weight renormalization',
        statistics='all teacher tokens, aggregate moments per optimizer step; refresh at step1 then every50; lagged during loss',
        bootstrap='first step collects statistics with auxiliary zero; later steps linear global warmup to200',
        teacher_noise='same clean latent/noise/actual dropped labels; deterministic teacher time',
        init=old['init'], paired=signature(meta), reference_signature=receipt['signature'],
        sources={n:sha256(ROOT/n) for n in sorted(names)}, cleanup=False,
        evaluation='raw student, 10K seed42 Heun250 CFG1.5 first3channels',
        note='SRA-derived h2 is a residual-target variant; these are combined revisions, not single-factor ablations.')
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
    objective = (SimpleHead() if cfg['head']=='sra' else guide.MultiObjective((cfg['student_layer'],))).to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    stats = dynamics.ResidualTarget(decay=cfg['stats_decay'], ridge_relative=cfg['ridge_relative'],
                                    epsilon=cfg['epsilon_absolute']).to(device)
    base.legacy.restore_rng_state(rng)
    params = list(model.parameters())+list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0)
    split = base.split_rows(arrays)
    sampler = base.legacy.ShuffledMemmapSampler(len(split['train']), 0)
    latest = out/'latest.pt'; start = 0
    if latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=False)
        if ck['signature'] != sig: raise ValueError('Resume identity mismatch')
        if ck['teacher_step'] != ck['step']: raise ValueError('Teacher step mismatch')
        teacher.load_state_dict(ck['teacher']); stats.load_state_dict(ck['stats'])
        if int(stats.updates) != ck['step']: raise ValueError('Statistics step mismatch')
        start = serial.restore(ck, model, objective, opt, sampler); del ck
    def state(step):
        ck = serial.state_dict(model, objective, opt, sampler, step, sig)
        ck.update(teacher=teacher.state_dict(), teacher_step=step, stats=stats.state_dict()); return ck
    if not (out/'metadata.json').exists():
        atomic_json(out/'metadata.json', dict(signature=sig, protocol=protocol, init_info=info,
            environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0))))
    begun = time.monotonic()
    for step in range(start+1, cfg['steps']+1):
        model.train(); teacher.eval(); opt.zero_grad(set_to_none=True)
        values = []
        sums = [torch.zeros_like(stats.ss) for _ in range(3)]; count = 0
        scheduled = cfg['coefficient']*dynamics.warmup(step,cfg['warmup'])
        weight = scheduled if bool(stats.ready) else 0.
        refresh_used = int(stats.refresh_step)
        for micro in range(cfg['accum']):
            ids = split['train'][sampler.next_indices(cfg['micro_batch'])]
            x = torch.from_numpy(np.array(arrays['latents'][ids], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.array(arrays['labels'][ids], dtype=np.int64)).to(device)
            noise = torch.randn_like(x); t = torch.rand(len(x), device=device)
            if cfg['smoke']: t = torch.linspace(.1,.9,len(x),device=device)
            xt, teacher_x, tt, mask = dynamics.paired_inputs(x,noise,t)
            pred, hs, actual_y = student_forward(model,xt,t,y,cfg['student_layer'])
            fm = F.mse_loss(pred.float(),(x-noise).float())
            with torch.no_grad():
                _, ht = guide.forward_features(teacher,teacher_x,tt,actual_y,(cfg['shallow'],cfg['teacher_layer']))
                moments,tokens = stats.moments(ht[cfg['shallow']],ht[cfg['teacher_layer']])
                for dest,value in zip(sums,moments): dest.add_(value)
                count += tokens
            aux = fm.new_zeros(()); patch_mean=0.; target_norm=0.; zero_fraction=0.
            if weight > 0:
                target,patch_weights = stats.target(ht[cfg['shallow']],ht[cfg['teacher_layer']])
                projected = (objective(hs[cfg['student_layer']].float()) if cfg['head']=='sra'
                             else objective.heads[str(cfg['student_layer'])](hs[cfg['student_layer']].float()))
                aux = weight*dynamics.weighted_alignment(projected,target,patch_weights,mask,cfg['loss'])
                patch_mean=float(patch_weights.mean())
                zero_fraction=float((patch_weights<1e-6).float().mean())
                target_norm=float(target.norm(dim=-1).mean())
                del target,projected,patch_weights
            loss = fm+aux
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            (loss/cfg['accum']).backward(); values.append((float(fm.detach()),float(aux.detach()),float(mask.float().mean()),patch_mean,target_norm,zero_fraction))
            del ht, hs, pred
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Nonfinite gradients')
        opt.step(); beta = dynamics.update_teacher(teacher,model,step)
        stats.update(sums,count)
        if step==1 or step % cfg['refresh']==0:
            atomic_json(out/f'stats_{step:04d}.json',stats.refresh(step))
        if step % 100 == 0 or step in (1, cfg['steps']):
            row = dict(step=step, flow=float(np.mean(values,axis=0)[0]), weighted_aux=float(np.mean(values,axis=0)[1]),
                       coefficient=weight, scheduled_coefficient=scheduled, teacher_beta=beta,
                       active_fraction=float(np.mean(values,axis=0)[2]), patch_weight_mean=float(np.mean(values,axis=0)[3]),
                       target_norm_mean=float(np.mean(values,axis=0)[4]), near_zero_weight_fraction=float(np.mean(values,axis=0)[5]),
                       stats_refresh_used=refresh_used, stats_refresh_after_step=int(stats.refresh_step),
                       batch_images=cfg['micro_batch']*cfg['accum'],
                       elapsed_seconds=time.monotonic()-begun)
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
    metrics = {cfg['arm']:current}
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
        note='Single-seed combined dynamics revisions; descriptive comparison, no single-factor causal conclusion.'))
    files['SUMMARY.json']=run/'SUMMARY.json'
    files['statistics_final.pt']=run/'train/full/statistics_final.pt'
    for n in cfg['sources']: files['source/'+n.replace('\\','/')]=ROOT/n
    out=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(out,files); print('[download]',out,flush=True)


def execute(arm, stage):
    arrays,cfg=prepare(arm,stage=='smoke'); sig=signature(cfg)
    run=ROOT/'results'/(RUN+'_'+arm+('_smoke' if cfg['smoke'] else ''))
    reject_links(run);run.mkdir(parents=True,exist_ok=True)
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
        for reference_arm in ('baseline','full'): prior.metrics(ROOT/'results'/serial.RUN,reference_arm)
        if stage=='precheck': print('[ready]',arm); return
        if stage in ('all','smoke','train'):
            if not torch.cuda.is_available(): raise RuntimeError('Submit on GPU')
            train(run,arrays,cfg)
        if stage=='smoke':
            row=json.loads((run/'train/full'/f"log_{cfg['steps']:04d}.json").read_text())
            if not (row['coefficient']>0 and row['weighted_aux']>0 and 0<row['active_fraction']<1
                    and row['patch_weight_mean']>0 and row['target_norm_mean']>0):
                raise ValueError('GPU smoke did not exercise gated, weighted alignment')
            print('[done] GPU smoke including fast EMA, gated weighted loss and residual-statistics refresh')
            return
        if stage in ('all','eval'):
            prior.release_training_memory(); previous=evaluation.evaluation_contract
            try:
                evaluation.evaluation_contract=serial.contract
                evaluation.evaluate(prior.options(run),('full',))
            finally: evaluation.evaluation_contract=previous
        if stage in ('all','collect'): collect(run,cfg)


def aggregate():
    files={}; metrics={}; contracts=[]
    for arm in ARMS:
        run=ROOT/'results'/(RUN+'_'+arm)
        receipt=json.loads((run/'PROTOCOL.json').read_text())
        cfg=receipt['protocol']
        if signature(cfg)!=receipt['signature'] or cfg['arm']!=arm or cfg['smoke']:
            raise ValueError('Invalid completed protocol: '+arm)
        for name,digest in cfg['sources'].items():
            if sha256(ROOT/name)!=digest: raise ValueError('Source changed: '+name)
            files['source/'+name]=ROOT/name
        value,contract=prior.metrics(run,'full'); metrics[arm]=value
        contracts.append({k:v for k,v in contract.items() if k not in ('train_signature','checkpoint')})
        for p in run.rglob('*.json'): files[arm+'/'+p.relative_to(run).as_posix()]=p
        files[arm+'/statistics_final.pt']=run/'train/full/statistics_final.pt'
    if any(c!=contracts[0] for c in contracts): raise ValueError('Unmatched evaluation contracts')
    for arm in ('baseline','full'):
        value,contract=prior.metrics(ROOT/'results'/serial.RUN,arm)
        if {k:v for k,v in contract.items() if k not in ('train_signature','checkpoint')}!=contracts[0]:
            raise ValueError('Unmatched reference evaluation')
        metrics[arm]=value
        old=ROOT/'results'/serial.RUN
        for n in ('metadata.json','TRAIN_DONE.json'): files['reference/'+arm+'/'+n]=old/'train'/arm/n
        p=old/'eval'/arm/'DONE.json'; files['reference/'+arm+'/eval_DONE.json']=p
        files['reference/'+arm+'/metrics.json']=Path(json.loads(p.read_text())['metrics'])
    summary=ROOT/'results'/(RUN+'_SUMMARY.json')
    atomic_json(summary,dict(metrics=metrics,deltas_vs_baseline={
        a:{k:metrics[a][k]-metrics['baseline'][k] for k in ('fid','sfid','inception_score')} for a in ARMS},
        note='Single-seed1000-step combined revisions; SRA arm is SRA-derived residual alignment.'))
    files['SUMMARY.json']=summary
    archive=ROOT/'results'/(RUN+'_RESULTS.tar.gz'); make_archive(archive,files)
    print('[download]',archive,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=tuple(ARMS),default='sra_h2')
    p.add_argument('--stage',choices=('all','smoke','precheck','train','eval','collect','aggregate'),default='all')
    a=p.parse_args()
    if a.stage=='aggregate': aggregate()
    else: execute(a.arm,a.stage)


if __name__=='__main__': main()
