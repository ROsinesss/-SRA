"""Offline, retained-state pilot: head control, teacher withdrawal, teacher content."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import layer_guidance_pilot as guide
from scripts.places365_official_sit import teacher_velocity_overlap as tv
from scripts.places365_official_sit import core_content_followup as content
from scripts.places365_official_sit import observe_core_models as obs
from scripts.places365_official_sit.geometry_pilot import atomic_json, signature, sha256, DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links, make_archive

base = guide.base
RUN = 'places365_teacher_mechanism_serial_v1'
ARMS = ('baseline', 'full', 'stop', 'mean', 'shuffle')
TIMES = (.1, .5, .9)
CONDITIONS = ('conditional', 'unconditional')


def transform_target(target, arm, key):
    """No global RNG consumption. Shuffle changes each image's patch assignment per step."""
    target = target.detach()
    if arm in ('full', 'stop', 'baseline'):
        return target
    if arm == 'mean':
        return target.mean(1, keepdim=True).expand_as(target)
    if arm == 'shuffle':
        generator = torch.Generator(device=target.device).manual_seed(710000 + int(key))
        order = torch.stack([torch.randperm(target.shape[1], device=target.device, generator=generator)
                             for _ in target])
        return target.gather(1, order[..., None].expand_as(target))
    raise ValueError(arm)


def train_loss(model, objective, teacher, x, y, rgb, arm, key, t=None, noise=None):
    noise = torch.randn_like(x) if noise is None else noise
    t = torch.rand(len(x), device=x.device) if t is None else t
    xt = (1-t[:, None, None, None])*noise + t[:, None, None, None]*x
    pred, hidden = guide.forward_features(model, xt, t, y, (8,))
    fm = F.mse_loss(pred.float(), (x-noise).float())
    if arm in ('baseline', 'stop'):
        return fm, fm.new_zeros(())
    with torch.no_grad():
        target = transform_target(teacher(rgb), arm, key)
    return fm, .5 * objective(hidden, target)[8]


def state_dict(model, objective, opt, sampler, step, sig):
    return dict(model=model.state_dict(), objective=objective.state_dict(), opt=opt.state_dict(),
                sampler=sampler.state_dict(), rng=base.legacy.capture_rng_state(), step=step, signature=sig)


def restore(ck, model, objective, opt, sampler):
    model.load_state_dict(ck['model'], strict=True)
    objective.load_state_dict(ck['objective'], strict=True)
    opt.load_state_dict(ck['opt'])
    sampler.load_state_dict(ck['sampler'])
    base.legacy.restore_rng_state(ck['rng'])
    return ck['step']


def build_model(device):
    return base.legacy.build_model(SimpleNamespace(model_name='SiT-B/2', input_size=32,
        in_channels=4, num_classes=365, class_dropout_prob=.1), device)


def prepare(smoke=False):
    # Reuse validated offline teacher/data identities, not guessed server paths.
    arrays, panel, repo, weights, prior, _ = content.prepare()
    _, head_panel, checkpoints, _, head_cfg = tv.prepare(smoke)
    init = ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'
    if sha256(init) != prior['previous_protocol']['protocol']['provenance']['baseline']['metadata']['protocol']['init']:
        raise ValueError('Initial checkpoint changed')
    if smoke:
        panel = {k: v.reshape(365, -1)[:4].flatten() for k, v in panel.items()}
    names = set(head_cfg['sources']) | {str(Path(__file__).relative_to(ROOT)),
        str(Path(guide.__file__).relative_to(ROOT)), str(Path(content.__file__).relative_to(ROOT)),
        str(Path(base.__file__).relative_to(ROOT)), 'models/dit.py'}
    cfg = dict(schema=1, smoke=smoke, steps=2 if smoke else 1000, fork_step=1 if smoke else 500,
        accum=1 if smoke else 32, micro_batch=8, seed=0, lr=2e-5, coefficient=.5,
        layer=8, previous=prior, head_protocol=head_cfg, init=sha256(init),
        panel={k: v.tolist() for k, v in panel.items()},
        sources={n: sha256(ROOT/n) for n in sorted(names)}, cleanup=False,
        shuffle='independent per-image patch permutation per microstep, isolated RNG',
        mean='raw patch mean repeated at every patch, cosine loss unchanged',
        final_samples=10000, sampling_seed=42, final_weights='raw model',
        warning='single-seed subset pilot; content controls also alter optimization difficulty')
    return arrays, panel, repo, weights, checkpoints, head_panel, cfg


def checked_training(run, arm):
    out = run/'train'/arm
    meta = json.loads((out/'metadata.json').read_text())
    if signature(meta['protocol']) != meta['signature'] or not guide.verify_done(out, meta['signature']):
        raise ValueError('Training incomplete: '+arm)
    return meta


def train(run, arm, inputs):
    arrays, _, repo, weights, _, _, cfg = inputs
    steps, fork, accum = cfg['steps'], cfg['fork_step'], cfg['accum']
    protocol = dict(workflow=signature(cfg), arm=arm, steps=steps, fork_step=fork)
    source = run/'train/full/fork.pt'
    if arm == 'stop':
        parent = checked_training(run, 'full')
        receipt = json.loads((source.parent/'TRAIN_DONE.json').read_text())
        if sha256(source) != receipt['files']['fork.pt']:
            raise ValueError('Branch source changed')
        protocol['fork_digest'] = receipt['files']['fork.pt']
        protocol['parent_signature'] = parent['signature']
    sig = signature(protocol)
    out = run/'train'/arm
    reject_links(out); out.mkdir(parents=True, exist_ok=True)
    metadata = out/'metadata.json'
    if metadata.exists():
        if json.loads(metadata.read_text())['signature'] != sig:
            raise ValueError('Training protocol changed')
    elif any(out.iterdir()):
        raise ValueError('Unowned training directory')
    if guide.verify_done(out, sig):
        print('[skip] train', arm, flush=True); return
    device = torch.device('cuda')
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    model = build_model(device)
    info = base.legacy.load_init_checkpoint(model,
        str(ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'), device, 365, True)
    if info['missing_keys'] != ['y_embedder.embedding_table.weight'] or info['unexpected_keys']:
        raise ValueError('Initialization mismatch')
    rng = base.legacy.capture_rng_state()
    objective = guide.MultiObjective((8,)).to(device)
    teacher = DinoTeacher(repo, weights, device)
    base.legacy.restore_rng_state(rng)
    params = list(model.parameters()) + list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0)
    split = base.split_rows(arrays)
    sampler = base.legacy.ShuffledMemmapSampler(len(split['train']), 0)
    latest = out/'latest.pt'; start = 0
    resume = latest if latest.exists() else (source if arm == 'stop' else None)
    if resume is not None:
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        expected = sig if resume == latest else protocol['parent_signature']
        if ck['signature'] != expected or (resume == source and ck['step'] != fork):
            raise ValueError('Resume/fork identity mismatch')
        start = restore(ck, model, objective, opt, sampler); del ck
    if not metadata.exists():
        atomic_json(metadata, dict(signature=sig, protocol=protocol, init_info=info,
            environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0))))
    begun = time.monotonic()
    for step in range(start, steps):
        model.train(); opt.zero_grad(set_to_none=True); values = []
        for micro in range(accum):
            ids = split['train'][sampler.next_indices(8)]
            x, y, rgb = base.batch(arrays, ids, device)
            fm, aux = train_loss(model, objective, teacher, x, y, rgb, arm, step*accum+micro)
            loss = fm + aux
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            (loss/accum).backward(); values.append([float(fm.detach()), float(aux.detach())])
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Nonfinite gradients')
        opt.step()
        if step+1 == fork and arm in ('full', 'baseline'):
            base.save(out/'fork.pt', state_dict(model, objective, opt, sampler, step+1, sig))
        if (step+1) % 100 == 0 or step+1 in (fork, steps) or step == start:
            row = dict(step=step+1, flow=float(np.mean(values, 0)[0]),
                weighted_aux=float(np.mean(values, 0)[1]), elapsed_seconds=time.monotonic()-begun)
            atomic_json(out/f'log_{step+1:04d}.json', row)
            base.save(latest, state_dict(model, objective, opt, sampler, step+1, sig))
            print('[train]', arm, row, flush=True)
    base.save(out/'checkpoint_final.pt', dict(model=model.state_dict()))
    base.save(out/'projector_final.pt', dict(objective=objective.state_dict(), signature=sig))
    files = {p.name: sha256(p) for p in out.iterdir() if p.suffix in ('.json', '.pt') and p.name != 'TRAIN_DONE.json'}
    atomic_json(out/'TRAIN_DONE.json', dict(signature=sig, files=files))


@contextmanager
def bypass_tail(model, layer=8):
    """Counterfactual identity tail, same h8 coordinates; includes real final AdaLN/LN."""
    handles = []
    try:
        for block in model.blocks[layer+1:]:
            handles.append(block.register_forward_hook(lambda _m, args, _out: args[0]))
        yield
    finally:
        for handle in handles: handle.remove()


def head_control(run, inputs):
    arrays, _, _, _, checkpoints, panel, cfg = inputs
    sig = signature(cfg); out = run/'head_control'; out.mkdir(exist_ok=True)
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    for arm, checkpoint in checkpoints.items():
        model = build_model(device)
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'], strict=True); del ck
        model.eval().requires_grad_(False)
        for tau in ((.5,) if cfg['smoke'] else (.5, .9)):
            for condition in CONDITIONS:
                path = out/f'{arm}_t{tau:.1f}_{condition}.json'
                if head_completed(path, sig): continue
                results = {}; matrices = {}
                for mode, layer in (('actual_h8', 8), ('actual_h11', 11), ('head_only_at_h8', 8)):
                    from contextlib import nullcontext
                    with (bypass_tail(model) if mode == 'head_only_at_h8' else nullcontext()):
                        fit, halves = tv.covariance_panel(model, arrays, panel['fit'], tau, condition, device, 0, layer=layer)
                        test, _ = tv.covariance_panel(model, arrays, panel['test'], tau, condition, device, 1, layer=layer)
                    vals, basis = tv.eigenbasis(fit)
                    results[mode] = dict(trace=float(torch.trace(test)), spectrum=vals.tolist(),
                        top_energy={str(r): tv.energy(test, basis[:, :r]) for r in (16,32,64)},
                        split_overlap={str(r): tv.overlap(tv.eigenbasis(halves[0])[1][:,:r],
                            tv.eigenbasis(halves[1])[1][:,:r]) for r in (16,32,64)})
                    matrices[mode] = (fit, test, basis)
                full, direct = matrices['actual_h8'], matrices['head_only_at_h8']
                results['same_h8_comparison'] = {str(r): dict(overlap=tv.overlap(full[2][:,:r], direct[2][:,:r]),
                    direct_basis_full_heldout_energy=tv.energy(full[1], direct[2][:,:r])) for r in (16,32,64)}
                npz = path.with_suffix('.npz')
                with npz.with_suffix('.tmp').open('wb') as f:
                    np.savez_compressed(f, **{mode+'_'+kind: values[i].numpy()
                        for mode, values in matrices.items() for i, kind in enumerate(('fit','test','basis'))})
                npz.with_suffix('.tmp').replace(npz)
                atomic_json(path, dict(signature=sig, results=results, covariance_digest=sha256(npz),
                    note='Identity tail is an off-distribution structural control, not a valid generator. No cross-layer vector angles.'))
                atomic_json(path.with_suffix('.DONE.json'), dict(signature=sig, digest=sha256(path)))
        del model; torch.cuda.empty_cache()


def head_completed(path, sig):
    if not obs.completed(path, sig):
        return False
    npz = path.with_suffix('.npz')
    return npz.is_file() and sha256(npz) == json.loads(path.read_text())['covariance_digest']


def readout(run, arm, inputs):
    arrays, panel, repo, weights, _, _, cfg = inputs
    source_arm = arm.removesuffix('_mid')
    checked_training(run, source_arm)
    checkpoint = run/'train'/source_arm/('fork.pt' if arm.endswith('_mid') else 'checkpoint_final.pt')
    sig = signature(dict(workflow=signature(cfg), checkpoint=sha256(checkpoint)))
    out = run/'readout'/arm; out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda'); torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    teacher = DinoTeacher(repo, weights, device)
    td = content.collect_tokens(teacher, arrays, panel, device); del teacher; torch.cuda.empty_cache()
    model = build_model(device)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True); del ck
    model.eval().requires_grad_(False)
    fy = torch.as_tensor(np.array(arrays['labels'][panel['fit']])).long()
    ty = torch.as_tensor(np.array(arrays['labels'][panel['test']])).long()
    classes = 4 if cfg['smoke'] else 365
    for tau in ((.5,) if cfg['smoke'] else TIMES):
        for condition in CONDITIONS:
            path = out/f't{tau:.1f}_{condition}.json'
            if obs.completed(path, sig): continue
            hs = content.collect_tokens(model, arrays, panel, device, tau, condition, layers=(8,11))
            scores = {str(k): content.content_readout(hs['fit'][k], td['fit']['teacher'],
                hs['test'][k], td['test']['teacher'], fy, ty, classes=classes) for k in (8,11)}
            del hs
            errors = []
            with torch.no_grad():
                for offset in range(0, len(panel['test']), 8):
                    ids = panel['test'][offset:offset+8]; x,y,_ = base.batch(arrays, ids, device)
                    noise = obs.noise_for(x, ids)
                    yy = y if condition == 'conditional' else torch.full_like(y,365)
                    pred,_ = model((1-tau)*noise+tau*x, torch.full((len(x),),tau,device=device),yy)
                    errors.extend((base.legacy.velocity_channels(pred,x)-(x-noise)).float().square().mean((1,2,3)).cpu().tolist())
            result = dict(signature=sig, arm=arm, t=tau, condition=condition, layers=scores,
                velocity_mse=float(np.mean(errors)), velocity_mse_per_image=errors, test_rows=panel['test'].tolist())
            json.dumps(result, allow_nan=False); atomic_json(path,result)
            atomic_json(path.with_suffix('.DONE.json'), dict(signature=sig,digest=sha256(path)))
            print('[readout]',arm,tau,condition,flush=True)


def contract(a, arm):
    checked_training(a.root/'results'/a.run_key, arm)
    result = list(content.prior_contract(a, arm))
    result[-1]['serial_source'] = sha256(Path(__file__))
    result[-1]['model_code'] = sha256(ROOT/'models/dit.py')
    return tuple(result)


def collect(run, inputs):
    cfg = inputs[-1]; sig = signature(cfg)
    for arm in ARMS: checked_training(run, arm)
    for arm in (*ARMS, 'baseline_mid', 'full_mid'):
        ck = run/'train'/arm.removesuffix('_mid')/('fork.pt' if arm.endswith('_mid') else 'checkpoint_final.pt')
        rsig = signature(dict(workflow=sig, checkpoint=sha256(ck)))
        for tau in TIMES:
            for condition in CONDITIONS:
                if not obs.completed(run/'readout'/arm/f't{tau:.1f}_{condition}.json',rsig):
                    raise ValueError('Missing readout: '+arm)
    for arm in ('baseline','late'):
        for tau in (.5,.9):
            for condition in CONDITIONS:
                p=run/'head_control'/f'{arm}_t{tau:.1f}_{condition}.json'
                if not obs.completed(p,sig) or sha256(p.with_suffix('.npz'))!=json.loads(p.read_text())['covariance_digest']:
                    raise ValueError('Missing/changed head control')
    summary = {}
    opts = SimpleNamespace(root=ROOT,run_key=run.name,samples=10000,sample_seed=42,eval_weights='model')
    for arm in ARMS:
        done = json.loads((run/'eval'/arm/'DONE.json').read_text())
        metric = Path(done['metrics']); metric.resolve().relative_to((run/'eval'/arm).resolve())
        if done['signature'] != signature(contract(opts,arm)[-1]) or sha256(metric)!=done['metrics_sha256']:
            raise ValueError('Invalid evaluation')
        summary[arm] = json.loads(metric.read_text())
    atomic_json(run/'SUMMARY.json',dict(metrics=summary,
        note='Final 10K FID primary, sFID/IS secondary; midpoint readouts only, not midpoint FID. Single training seed.'))
    files = {str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    files.update({str(p.relative_to(run)).replace('\\','/'):p for p in (run/'head_control').glob('*.npz')})
    for name in cfg['sources']: files['source/'+name] = ROOT/name
    target = run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(target,files)
    print('[download]',target,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','head','train','readout','eval','collect'),default='all')
    parser.add_argument('--worker',choices=('train','readout','head'))
    parser.add_argument('--arm',choices=(*ARMS,'baseline_mid','full_mid'))
    parser.add_argument('--smoke-inputs',action='store_true')
    args=parser.parse_args(); smoke=args.stage=='smoke' or args.smoke_inputs
    inputs=prepare(smoke); cfg=inputs[-1]; sig=signature(cfg)
    run=ROOT/'results'/(RUN+('_smoke' if smoke else '')); reject_links(run)
    if args.worker:
        receipt=json.loads((run/'PROTOCOL.json').read_text())
        if receipt['signature']!=sig: raise ValueError('Worker protocol differs')
        if args.worker=='head': head_control(run,inputs)
        elif args.worker=='train': train(run,args.arm,inputs)
        else: readout(run,args.arm,inputs)
        return
    run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            old=json.loads(path.read_text())
            if old['signature']!=sig or signature(old['protocol'])!=sig: raise ValueError('Workflow changed')
        elif any(p.name!='LOCK' for p in run.iterdir()): raise ValueError('Unowned run directory')
        atomic_json(path,dict(signature=sig,protocol=cfg))
        content.evaluation.preflight_evaluation(ROOT)
        if args.stage=='precheck': print('[ready] serial five-arm pilot; no deletions'); return
        if not torch.cuda.is_available(): raise RuntimeError('Submit to GPU node')
        def worker(stage, arm=None):
            cmd=[sys.executable,Path(__file__),'--worker',stage]
            if arm: cmd+=['--arm',arm]
            if smoke: cmd+=['--smoke-inputs']
            content.evaluation.call(cmd,ROOT)
        if args.stage in ('all','smoke','head'): worker('head')
        if args.stage in ('all','smoke','train'):
            for arm in ARMS: worker('train',arm)
        if args.stage in ('all','smoke','readout'):
            for arm in (*ARMS,'baseline_mid','full_mid'): worker('readout',arm)
        if smoke: print('[done] smoke; weights retained; no FID'); return
        if args.stage in ('all','eval'):
            opts=SimpleNamespace(root=ROOT,run_key=run.name,samples=10000,sample_seed=42,eval_weights='model')
            old=content.evaluation.evaluation_contract
            try:
                content.evaluation.evaluation_contract=contract
                content.evaluation.evaluate(opts,ARMS)
            finally: content.evaluation.evaluation_contract=old
        if args.stage in ('all','collect'): collect(run,inputs)


if __name__=='__main__': main()
