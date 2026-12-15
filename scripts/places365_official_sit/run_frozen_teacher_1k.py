"""Matched 1K student fine-tunes with a fixed 50K teacher; no external downloads."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import frozen_teacher_1k as objective
from scripts.places365_official_sit import run_anchored_self_distill as anchored
from scripts.places365_official_sit.geometry_pilot import atomic_json, signature, sha256, load_paired
from scripts.places365_official_sit.restore_core_weights import reject_links, make_archive

serial, guide, base, evaluation = anchored.serial, anchored.guide, anchored.base, anchored.evaluation
frozen = anchored.frozen
RUN = 'places365_fixed50k_teacher_1k_v1'
ARMS = ('baseline', 'raw_h10', 'top64_h10')
INIT = 'pretrained/disploss_checkpoints/sit_b2_disploss.pt'
TEACHER = anchored.SOURCE
CACHE = 'data/places365_geometry_pilot_spc64'


def sources():
    names = set()
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if not name:
            continue
        path = Path(name).resolve()
        if path.is_file() and path.suffix == '.py' and path.is_relative_to(ROOT):
            names.add(path.relative_to(ROOT).as_posix())
    names.update('scripts/places365_official_sit/'+n for n in (
        'slurm_frozen_teacher_1k.sh', 'README_frozen_teacher_1k_zh.md'))
    return {n: sha256(ROOT/n) for n in sorted(names)}


def prepare(smoke=False):
    path = ROOT/'results'/serial.RUN/'PROTOCOL.json'
    receipt = json.loads(path.read_text())
    old = receipt['protocol']
    if signature(old) != receipt['signature'] or old['smoke']:
        raise ValueError('Invalid legacy 1K protocol')
    expected = dict(steps=1000, accum=32, micro_batch=8, seed=0, lr=2e-5,
        coefficient=.5, layer=8, final_samples=10000, sampling_seed=42, final_weights='raw model')
    for key, value in expected.items():
        if old[key] != value:
            raise ValueError('Unexpected legacy setting: '+key)
    for name, digest in old['sources'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError('Legacy source changed: '+name)
    if sha256(ROOT/INIT) != old['init']:
        raise ValueError('Student pretrained initialization changed')
    arrays, meta = load_paired(ROOT/CACHE, verify_hashes=True)
    if signature(meta) != old['previous']['previous_protocol']['protocol']['paired']:
        raise ValueError('Old paired subset changed')
    split = base.split_rows(arrays)
    source = ROOT/TEACHER
    if not source.is_file():
        raise FileNotFoundError('Keep original 50K teacher; no automatic substitution: '+str(source))
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    objective.validate_teacher(checkpoint)
    original_metadata = source.parent.parent/'run_metadata.json'
    source_meta = json.loads(original_metadata.read_text())
    if source_meta['args'].get('loss_type', 'baseline') != 'baseline':
        raise ValueError('Teacher metadata is not baseline')
    teacher_state = checkpoint['model']
    del checkpoint  # teacher-only load; old optimizer is NEVER restored to the student
    cfg = dict(schema=1, workflow=RUN, smoke=smoke, steps=4 if smoke else 1000,
        accum=1 if smoke else 32, micro_batch=8, seed=0, lr=2e-5, coefficient=.5,
        student_layer=6, teacher_layer=10, layers='zero-based post-block h6/h10',
        init=INIT, init_sha256=old['init'], student_start='ImageNet pretrained; reset365class embedding; fresh Adam, not random-from-scratch',
        teacher=TEACHER, teacher_sha256=sha256(source), teacher_model_digest=frozen.tensor_digest(teacher_state),
        teacher_metadata_sha256=sha256(original_metadata), teacher_mode='raw step50000 frozen eval; no EMA updates',
        data=CACHE, paired=signature(meta), training_rows=len(split['train']),
        old_1k_protocol_signature=receipt['signature'],
        rank=64, target='h10 spatial center; raw global scalar std OR Top64 symmetric ZCA, no shallow subtraction',
        raw_std='one frozen scalar from calibration, not channelwise or per-patch normalization; cancels in cosine',
        calibration_seed=9001, calibration_batches=2 if smoke else 100, calibration_batch=8 if smoke else 32,
        calibration_split='student train rows only; teacher itself previously saw full Places365 training cache',
        times='code noise_to_data; all student times; teacher_code=.9+.1*student_code (noise_teacher=.1*noise_student)',
        pairing='same clean latent, exact Gaussian noise and actual CFG-dropped class labels',
        gate=False, warmup=0, patch_weights=False, reduction='unweighted all B*N negative cosine, fixed .5',
        head='same 768->2048->2048->768 REPA MLP/seed12345 as old1K',
        sources=sources(), cleanup=False,
        evaluation='raw model,10K,seed42,Heun250,CFG1.5 first3channels; new same-round baseline',
        scope='single seed; raw-vs-Top64 combines truncation and spectral flattening, not a mechanism isolation')
    return arrays, teacher_state, cfg


def workflow_folder(cfg):
    return ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else ''))


def run_folder(cfg, arm):
    return ROOT/'results'/(RUN+'_'+arm+('_smoke' if cfg['smoke'] else ''))


def verify_targets(shared, cfg):
    done = json.loads((shared/'targets.DONE.json').read_text())
    if done['signature'] != signature(cfg):
        raise ValueError('Target calibration protocol changed')
    for name in ('targets.pt', 'calibration.json'):
        if sha256(shared/name) != done['files'][name]:
            raise ValueError('Target calibration changed: '+name)
    payload = torch.load(shared/'targets.pt', map_location='cpu', weights_only=True)
    if payload['signature'] != signature(cfg) or payload['teacher_digest'] != cfg['teacher_model_digest']:
        raise ValueError('Wrong fixed teacher target')
    return payload


def build_teacher(state, cfg, device):
    teacher = serial.build_model(device)
    teacher.load_state_dict(state, strict=True)
    teacher.eval().requires_grad_(False)
    if frozen.tensor_digest(teacher.state_dict()) != cfg['teacher_model_digest']:
        raise ValueError('Wrong mature teacher weights')
    return teacher


@torch.no_grad()
def calibrate(shared, arrays, state, cfg):
    if (shared/'targets.DONE.json').exists():
        verify_targets(shared, cfg)
        print('[skip] verified shared target calibration', flush=True)
        return
    device = torch.device('cuda')
    teacher = build_teacher(state, cfg, device)
    train_rows = base.split_rows(arrays)['train']
    rows = np.random.default_rng(cfg['calibration_seed']).choice(train_rows,
        size=cfg['calibration_batches']*cfg['calibration_batch'], replace=False)
    generator = torch.Generator(device=device).manual_seed(cfg['calibration_seed'])
    cross = torch.zeros(768, 768, dtype=torch.float64, device=device)
    count = 0
    for batch, start in enumerate(range(0, len(rows), cfg['calibration_batch'])):
        ids = rows[start:start+cfg['calibration_batch']]
        x = torch.from_numpy(np.array(arrays['latents'][ids], dtype=np.float32)).to(device)
        y = torch.from_numpy(np.array(arrays['labels'][ids], dtype=np.int64)).to(device)
        noise = torch.randn(x.shape, device=device, generator=generator)
        t = torch.rand(len(x), device=device, generator=generator)
        _, tx, tt, _ = objective.dynamics.paired_inputs(x, noise, t)
        actual_y = torch.where(torch.rand(len(x), device=device, generator=generator)<.1, 365, y)
        _, ht = guide.forward_features(teacher, tx, tt, actual_y, (10,))
        d = objective.dynamics.center(ht[10]).flatten(0, 1)
        cross.add_(d.T@d)
        count += len(d)
        if batch == 0 or (batch+1)%10 == 0:
            print('[calibration]', batch+1, '/', cfg['calibration_batches'], flush=True)
    stats, diagnostics = objective.fit_targets(cross, count, cfg['rank'])
    if frozen.tensor_digest(teacher.state_dict()) != cfg['teacher_model_digest']:
        raise ValueError('Calibration modified teacher')
    sig = signature(cfg)
    base.save(shared/'targets.pt', dict(signature=sig, stats=stats, teacher_digest=cfg['teacher_model_digest']))
    atomic_json(shared/'calibration.json', dict(signature=sig, rows=rows.tolist(), images=len(rows),
        unique_original_images=len(set((rows//2).tolist())), teacher_before=cfg['teacher_model_digest'],
        teacher_after=cfg['teacher_model_digest'], teacher_code_interval=[.9, 1.],
        diagnostics=diagnostics, note='Training-only covariance fit. Correlated tokens, not independent images.'))
    atomic_json(shared/'targets.DONE.json', dict(signature=sig,
        files={n: sha256(shared/n) for n in ('targets.pt', 'calibration.json')}))


def training_protocol(cfg, arm, shared):
    return dict(workflow=signature(cfg), arm='full', condition=arm, steps=cfg['steps'], fork_step=None,
                student_start='pretrained step0, fresh optimizer', target_signature=sha256(shared/'targets.pt'))


def train(run, shared, arm, arrays, teacher_state, cfg):
    payload = verify_targets(shared, cfg)
    protocol = training_protocol(cfg, arm, shared)
    sig = signature(protocol)
    out = run/'train/full'
    reject_links(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'metadata.json').exists():
        if json.loads((out/'metadata.json').read_text())['signature'] != sig:
            raise ValueError('Changed training protocol')
    elif any(out.iterdir()):
        raise ValueError('Unowned training directory')
    if guide.verify_done(out, sig):
        print('[skip] verified training', arm, flush=True)
        return
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    device = torch.device('cuda')
    model = serial.build_model(device)
    info = base.legacy.load_init_checkpoint(model, str(ROOT/INIT), device, 365, True)
    if info['missing_keys'] != ['y_embedder.embedding_table.weight'] or info['unexpected_keys']:
        raise ValueError('Student initialization differs from old 1K')
    initial_digest = frozen.tensor_digest(model.state_dict())
    rng = base.legacy.capture_rng_state()
    head = guide.MultiObjective((6,)).to(device)
    teacher = targets = None
    if arm != 'baseline':
        teacher = build_teacher(teacher_state, cfg, device)
        targets = objective.FrozenTargets(payload['stats']).to(device)
    base.legacy.restore_rng_state(rng)
    params = list(model.parameters())+list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0)
    split = base.split_rows(arrays)
    sampler = base.legacy.ShuffledMemmapSampler(len(split['train']), cfg['seed'])
    start = 0
    latest = out/'latest.pt'
    if latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=False)
        start = frozen.restore_training(ck, model, head, opt, sampler, sig, protocol['target_signature'])
        del ck
    if not 0 <= start <= cfg['steps']:
        raise ValueError('Invalid resume step')
    if not (out/'metadata.json').exists():
        atomic_json(out/'metadata.json', dict(signature=sig, protocol=protocol, init_info=info,
            initial_model_digest=initial_digest, teacher_optimizer_loaded=False,
            environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0))))
    before = None if targets is None else frozen.tensor_digest(targets.state_dict())
    begun = time.monotonic()
    for step in range(start+1, cfg['steps']+1):
        model.train(); opt.zero_grad(set_to_none=True)
        values = []
        for micro in range(cfg['accum']):
            ids = split['train'][sampler.next_indices(cfg['micro_batch'])]
            x = torch.from_numpy(np.array(arrays['latents'][ids], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.array(arrays['labels'][ids], dtype=np.int64)).to(device)
            fm, aux, diag = objective.train_loss(model, head, teacher, targets, x, y, arm, cfg['coefficient'])
            loss = fm+aux
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            (loss/cfg['accum']).backward()
            values.append([float(fm.detach()), float(aux.detach()), diag['target_norm_mean'], diag['near_zero_target_fraction']])
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Nonfinite training gradients')
        opt.step()
        if step == 1 or step%100 == 0 or step == cfg['steps']:
            means = np.mean(values, axis=0)
            row = dict(step=step, flow=float(means[0]), weighted_aux=float(means[1]),
                coefficient=0. if arm == 'baseline' else cfg['coefficient'], active_fraction=1.,
                target_norm_mean=float(means[2]), near_zero_target_fraction=float(means[3]),
                elapsed_seconds=time.monotonic()-begun)
            atomic_json(out/f'log_{step:04d}.json', row)
            base.save(latest, frozen.pack_training(model, head, opt, sampler, step, sig, protocol['target_signature']))
            print('[train]', arm, row, flush=True)
    after = None if targets is None else frozen.tensor_digest(targets.state_dict())
    teacher_after = None if teacher is None else frozen.tensor_digest(teacher.state_dict())
    if before != after or (teacher is not None and teacher_after != cfg['teacher_model_digest']):
        raise ValueError('Frozen teacher or operators changed during training')
    atomic_json(out/'freeze_verification.json', dict(teacher_before=None if teacher is None else cfg['teacher_model_digest'],
        teacher_after=teacher_after, targets_before=before, targets_after=after, baseline_has_no_teacher=arm == 'baseline'))
    base.save(out/'checkpoint_final.pt', dict(model=model.state_dict(), step=cfg['steps']))
    base.save(out/'projector_final.pt', dict(objective=head.state_dict(), signature=sig))
    files = {p.name: sha256(p) for p in out.iterdir() if p.suffix in ('.pt', '.json') and p.name != 'TRAIN_DONE.json'}
    atomic_json(out/'TRAIN_DONE.json', dict(signature=sig, files=files))


def collect(cfg):
    shared = workflow_folder(cfg)
    verify_targets(shared, cfg)
    files = {'shared/'+n: shared/n for n in ('PROTOCOL.json', 'targets.pt', 'calibration.json', 'targets.DONE.json')}
    values, contracts, initial_states = {}, [], []
    for arm in ARMS:
        run = run_folder(cfg, arm)
        anchored.own_protocol(run, dict(shared=signature(cfg), arm=arm))
        meta = serial.checked_training(run, 'full')
        if meta['protocol'] != training_protocol(cfg, arm, shared):
            raise ValueError('Training does not match common workflow')
        initial_states.append(meta['initial_model_digest'])
        values[arm], contract = anchored.previous.prior.metrics(run, 'full')
        contracts.append({k: v for k, v in contract.items() if k not in ('train_signature', 'checkpoint')})
        for p in run.rglob('*.json'):
            files[arm+'/'+p.relative_to(run).as_posix()] = p
    if len(set(initial_states)) != 1 or any(c != contracts[0] for c in contracts):
        raise ValueError('Unmatched student initialization or endpoint evaluation')
    atomic_json(shared/'SUMMARY.json', dict(metrics=values, deltas_vs_same_round_baseline={
        arm: {k: values[arm][k]-values['baseline'][k] for k in ('fid', 'sfid', 'inception_score')} for arm in ARMS[1:]},
        note='New matched baseline. Pretrained student0->1K; fixed raw50K teacher h10 -> h6; raw vs Top64. Single seed only.'))
    files['SUMMARY.json'] = shared/'SUMMARY.json'
    for name, digest in cfg['sources'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError('Source changed before collection: '+name)
        files['source/'+name] = ROOT/name
    archive = ROOT/'results'/(RUN+'_RESULTS.tar.gz')
    make_archive(archive, files)
    print('[download]', archive, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, default='baseline')
    parser.add_argument('--stage', choices=('precheck', 'calibrate', 'smoke', 'all', 'train', 'eval', 'collect'), default='all')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    arrays, state, cfg = prepare(args.stage == 'smoke')
    shared = workflow_folder(cfg)
    reject_links(shared); shared.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (shared/'LOCK').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        anchored.own_protocol(shared, cfg)
        evaluation.preflight_evaluation(ROOT)
        if args.stage == 'precheck':
            print('[ready] pretrained student1K; frozen50K teacher; subset train rows', cfg['training_rows'], flush=True)
            return
        if args.stage == 'collect':
            collect(cfg)
            return
        if not torch.cuda.is_available():
            raise RuntimeError('Submit to A100 via Slurm')
        calibrate(shared, arrays, state, cfg)
        if args.stage == 'calibrate':
            return
        run = run_folder(cfg, args.arm)
        anchored.own_protocol(run, dict(shared=signature(cfg), arm=args.arm))
        if args.stage in ('all', 'train', 'smoke'):
            train(run, shared, args.arm, arrays, state, cfg)
        if args.stage == 'smoke':
            row = json.loads((run/'train/full/log_0004.json').read_text())
            if args.arm != 'baseline' and not row['target_norm_mean'] > 0:
                raise ValueError('Smoke did not exercise target construction')
            print('[done] GPU smoke', args.arm, flush=True)
            return
        if args.stage in ('all', 'eval'):
            del state
            anchored.previous.prior.release_training_memory()
            saved = evaluation.evaluation_contract
            try:
                evaluation.evaluation_contract = serial.contract
                evaluation.evaluate(anchored.previous.prior.options(run), ('full',))
            finally:
                evaluation.evaluation_contract = saved


if __name__ == '__main__':
    main()
