"""A + B1: frozen-model content readout and paired velocity corrections. Offline only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit import teacher_mechanism_serial as serial
from scripts.places365_official_sit.geometry_pilot import load_paired, atomic_json, signature, sha256, DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links, make_archive

obs, content = serial.obs, serial.content
RUN = 'places365_noise_content_v1'
ARMS = ('baseline', 'full')
LAYERS = (8, 11)  # zero-based, post-block


def relation(tokens):
    """Off-diagonal cosine pairs on a fixed spatial grid, no self-similarity entries."""
    z = F.normalize(tokens.float(), dim=-1)
    ij = torch.triu_indices(z.shape[1], z.shape[1], 1)
    gram = z @ z.transpose(-1, -2)
    return gram[:, ij[0], ij[1]]


def ci(values):
    """Image-level bootstrap, not tokens/pairs/noise replicas as independent units."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Expected finite per-image values')
    rng = np.random.default_rng(1717)
    draws = np.array([a[rng.integers(len(a), size=len(a))].mean() for _ in range(1000)])
    return dict(mean=float(a.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(), n=len(a))


def score_content(fx, tx, fy, ty, fl, tl, classes):
    """Fit-only class-position centering; matched and whole-image mismatched ridge probes.

    Token probe reconstructs teacher coordinates before Gram evaluation; this is
    linearly reconstructible teacher geometry, NOT a complete information estimator.
    Labels are diagnostic side information, including in the unconditional branch.
    """
    xm = content.class_means(fx, fl, classes)
    ym = content.class_means(fy, fl, classes)
    xr, yr = fx - xm[fl], fy - ym[fl]
    order = content.within_class_rotate(fl)
    fit = obs.fit_ridge(xr.flatten(0, 1), torch.cat([yr, yr[order]], -1).flatten(0, 1), ridge=1.)
    pred = obs.predict_ridge(fit, (tx-xm[tl]).flatten(0, 1)).reshape(len(tx), tx.shape[1], -1)
    d = ty.shape[-1]
    p, null = pred[..., :d]+ym[tl], pred[..., d:]+ym[tl]
    target = relation(ty)
    template = content.class_means(relation(fy), fl, classes)[tl]
    # Position-distance control uses fit-only teacher relations, pooled over classes.
    side = int(round(fy.shape[1] ** .5))
    if side*side != fy.shape[1]: raise ValueError('Expected square observation grid')
    ij = torch.triu_indices(side*side, side*side, 1)
    distance = (ij[0]//side-ij[1]//side).abs()+(ij[0]%side-ij[1]%side).abs()
    average = relation(fy).mean(0)
    dist_template = torch.empty_like(average)
    for dist in distance.unique(): dist_template[distance == dist] = average[distance == dist].mean()
    wrong = content.within_class_rotate(tl)
    spatial = {name: (value-target).square().mean(1).tolist() for name, value in
               dict(matched=relation(p), mismatched_fit=relation(null), class_position=template,
                    distance_only=dist_template[None].expand_as(target)).items()}
    spatial['wrong_image_target'] = (relation(p)-target[wrong]).square().mean(1).tolist()
    # Global target supplied separately by caller (mean over ALL teacher tokens).
    return spatial


def score_mean(fx, tx, fy, ty, fl, tl, classes):
    xm = content.class_means(fx, fl, classes); ym = content.class_means(fy, fl, classes)
    xr, yr = fx-xm[fl], fy-ym[fl]
    order = content.within_class_rotate(fl)
    fit = obs.fit_ridge(xr, torch.cat([yr, yr[order]], -1), ridge=1.)
    pred = obs.predict_ridge(fit, tx-xm[tl]); d = ty.shape[-1]
    p, null = pred[:, :d]+ym[tl], pred[:, d:]+ym[tl]
    return dict(matched=(p-ty).square().mean(1).tolist(),
                mismatched_fit=(null-ty).square().mean(1).tolist(),
                class_mean=(ym[tl]-ty).square().mean(1).tolist(),
                wrong_image_target=(p-ty[content.within_class_rotate(tl)]).square().mean(1).tolist())


@torch.no_grad()
def teacher_targets(teacher, arrays, panel, device):
    result = {}
    for name, rows in panel.items():
        patches, means = [], []
        for start in range(0, len(rows), 8):
            _, _, rgb = serial.base.batch(arrays, rows[start:start+8], device)
            tokens = F.normalize(teacher(rgb).float(), dim=-1)
            means.append(tokens.mean(1).cpu())
            patches.append(tokens[:, obs.positions(tokens.shape[1]).to(device)].cpu())
        result[name] = dict(patch=torch.cat(patches), mean=torch.cat(means))
    return result


@torch.no_grad()
def features(model, arrays, rows, tau, condition, device):
    buffers = {str(k): dict(patch=[], mean=[]) for k in LAYERS}
    buffers['latent'] = dict(patch=[], mean=[])
    for start in range(0, len(rows), 8):
        ids = rows[start:start+8]; x, y, _ = serial.base.batch(arrays, ids, device)
        xt = (1-tau)*obs.noise_for(x, ids)+tau*x
        yy = y if condition == 'conditional' else torch.full_like(y, 365)
        _, hs = obs.forward_layers(model, xt, torch.full((len(x),), tau, device=device), yy, LAYERS)
        # Fixed 2x2 VAE patches, same 16x16 lattice as SiT-B/2 (no learned encoder).
        hs = {str(k): v for k, v in hs.items()}
        hs['latent'] = F.unfold(xt, kernel_size=2, stride=2).transpose(1, 2)
        for key, h in hs.items():
            buffers[key]['patch'].append(h[:, obs.positions(h.shape[1]).to(device)].float().cpu())
            buffers[key]['mean'].append(h.float().mean(1).cpu())
    return {k: {c: torch.cat(v) for c, v in b.items()} for k, b in buffers.items()}


def correction(baseline, full, truth):
    b, f, y = baseline.double(), full.double(), truth.double()
    dims = tuple(range(1, b.ndim)); delta = f-b; error = b-y
    bm = error.square().mean(dims); fm = (f-y).square().mean(dims)
    directional = -2*(error*delta).mean(dims); cost = delta.square().mean(dims)
    if not torch.allclose(bm-fm, directional-cost, atol=1e-9, rtol=1e-6):
        raise ValueError('Paired correction identity failed')
    return dict(baseline_mse=bm, full_mse=fm, benefit=bm-fm,
                directional_benefit=directional, change_energy=cost)


def guided_velocity(conditional, unconditional, scale=1.5):
    # Match the retained pilot's sample_adm_npz.py: guide first THREE channels,
    # keep remaining velocity channels from the conditional prediction.
    result = conditional.clone()
    result[:, :3] = unconditional[:, :3]+scale*(conditional[:, :3]-unconditional[:, :3])
    return result


@torch.no_grad()
def paired_velocity(models, arrays, rows, tau, device, streams=(0, 1, 2), cfg_scale=1.5):
    cells = {c: {k: [] for k in ('baseline_mse','full_mse','benefit','directional_benefit','change_energy')}
             for c in serial.CONDITIONS}
    cfg_changes = []
    for stream in streams:
        batches = {c: {k: [] for k in cells[c]} for c in cells}
        cfg_batch = []
        for start in range(0, len(rows), 8):
            ids = rows[start:start+8]; x, y, _ = serial.base.batch(arrays, ids, device)
            noise = obs.noise_for(x, ids, stream=stream); xt = (1-tau)*noise+tau*x
            pred = {}
            for arm, model in models.items():
                pred[arm] = {}
                for condition in serial.CONDITIONS:
                    yy = y if condition == 'conditional' else torch.full_like(y, 365)
                    pred[arm][condition], _ = obs.forward_layers(model, xt, torch.full((len(x),),tau,device=device), yy, ())
            for condition in cells:
                values = correction(pred['baseline'][condition], pred['full'][condition], x-noise)
                for key, value in values.items(): batches[condition][key].extend(value.cpu().tolist())
            def guided(arm):
                p = pred[arm]; return guided_velocity(p['conditional'],p['unconditional'],cfg_scale)
            cfg_batch.extend((guided('full')-guided('baseline')).double().square().mean((1,2,3)).cpu().tolist())
        for condition in cells:
            for key in cells[condition]: cells[condition][key].append(batches[condition][key])
        cfg_changes.append(cfg_batch)
    summaries = {}
    for condition, data in cells.items():
        average = {k: np.mean(v, axis=0) for k, v in data.items()}
        summaries[condition] = {k: ci(v) for k,v in average.items()}
        summaries[condition]['fraction_images_benefit_positive'] = float(np.mean(average['benefit']>0))
        summaries[condition]['fraction_images_positive_all_streams'] = float(np.mean((np.array(data['benefit'])>0).all(0)))
    return dict(rows=rows.tolist(), noise_streams=list(streams), per_stream=cells, summary=summaries,
                cfg=dict(scale=cfg_scale, channels=3, change_energy_per_stream=cfg_changes,
                         summary=ci(np.mean(cfg_changes,axis=0)), note='sensitivity only; not CFG ground-truth MSE or sampling benefit'))


def prepare(smoke=False):
    previous = ROOT/'results'/serial.RUN
    receipt = json.loads((previous/'PROTOCOL.json').read_text()); old = receipt['protocol']
    if signature(old)!=receipt['signature'] or old['smoke']: raise ValueError('Need formal serial pilot')
    for name,h in old['sources'].items():
        if sha256(ROOT/name)!=h: raise ValueError('Prior source changed: '+name)
    core = old['previous']['previous_protocol']['protocol']
    arrays, meta = load_paired(ROOT/'data/places365_geometry_pilot_spc64', verify_hashes=True)
    if signature(meta)!=core['paired']: raise ValueError('Data changed')
    repo = ROOT/'pretrained/dinov2'; weights = ROOT/'pretrained/dinov2_vitb14_pretrain.pth'
    if sha256(weights)!=core['teacher'] or signature({str(p.relative_to(repo)):sha256(p) for p in sorted(repo.rglob('*.py'))})!=core['teacher_source']:
        raise ValueError('Teacher changed')
    checkpoints, provenance = {}, {}
    for arm in ARMS:
        folder = previous/'train'/arm; reject_links(folder)
        metadata = json.loads((folder/'metadata.json').read_text()); done = json.loads((folder/'TRAIN_DONE.json').read_text())
        if signature(metadata['protocol'])!=metadata['signature'] or metadata['signature']!=done['signature']: raise ValueError('Training signature changed')
        for name in ('metadata.json','checkpoint_final.pt'):
            if sha256(folder/name)!=done['files'][name]: raise ValueError('Training artifact changed: '+arm)
        if metadata['protocol']['workflow']!=receipt['signature'] or metadata['protocol']['arm']!=arm: raise ValueError('Wrong model')
        checkpoints[arm] = folder/'checkpoint_final.pt'; provenance[arm] = done
    panel = {k:np.asarray(v,dtype=np.int64) for k,v in old['panel'].items()}
    if smoke:
        panel['fit'] = panel['fit'].reshape(365,16)[:4,:4].flatten()
        panel['test'] = panel['test'].reshape(365,4)[:4,:2].flatten()
    if set(panel['fit']//2)&set(panel['test']//2): raise ValueError('Original-image leakage')
    for rows in panel.values():
        if len(set(rows//2))!=len(rows): raise ValueError('Duplicate original image')
    names = set(old['sources'])|{str(Path(__file__).relative_to(ROOT))}
    cfg = dict(schema=1,smoke=smoke,prior_signature=receipt['signature'],provenance=provenance,
               panel={k:v.tolist() for k,v in panel.items()},paired=core['paired'],teacher=core['teacher'],
               times=[.5] if smoke else [.1,.5,.9],layers=list(LAYERS),conditions=list(serial.CONDITIONS),
               arms=list(ARMS),ridge=1.,classes=4 if smoke else 365,noise_streams=[0,1,2],
               cfg_scale=1.5,cfg_channels=3,tf32=False,cleanup=False,teacher_source=core['teacher_source'],
               sources={n:sha256(ROOT/n) for n in sorted(names)},
               scope='A and B1 only; raw frozen weights; no training, perturbation, sampling or FID',
               note='class labels used in probe centering even for unconditional inputs; finite linear probes, not information amounts')
    return arrays,panel,repo,weights,checkpoints,cfg


def write_cell(path, sig, value):
    json.dumps(value, allow_nan=False)
    atomic_json(path, dict(signature=sig, **value))
    atomic_json(path.with_suffix('.DONE.json'), dict(signature=sig,digest=sha256(path)))


def collect(run,cfg,sig):
    results = {}
    for tau in cfg['times']:
        names = [f'B_t{tau:.1f}']+[f'A_{arm}_t{tau:.1f}_{c}' for arm in ARMS for c in serial.CONDITIONS]
        for name in names:
            path = run/'cells'/(name+'.json')
            if not obs.completed(path,sig): raise ValueError('Incomplete cell: '+name)
            results[name] = json.loads(path.read_text())['summary']
    comparisons = {}
    for tau in cfg['times']:
        velocity = json.loads((run/'cells'/f'B_t{tau:.1f}.json').read_text())
        for condition in serial.CONDITIONS:
            pair = [json.loads((run/'cells'/f'A_{arm}_t{tau:.1f}_{condition}.json').read_text()) for arm in ARMS]
            if pair[0]['rows'] != pair[1]['rows'] or pair[0]['rows'] != velocity['rows']:
                raise ValueError('A/B image alignment mismatch')
            benefit = np.mean(velocity['per_stream'][condition]['benefit'], axis=0)
            item = {}
            for layer in ('8','11','latent'):
                item[layer] = {}
                for group in ('spatial','global_mean'):
                    gain = np.asarray(pair[0]['scores'][layer][group]['matched'])-pair[1]['scores'][layer][group]['matched']
                    # Exploratory image association, not mediation; same noise stream0 for A,
                    # mean of three independent-of-model noise streams for B1.
                    association = None
                    if np.std(gain)>1e-15 and np.std(benefit)>1e-15:
                        association = float(np.corrcoef(gain,benefit)[0,1])
                    item[layer][group] = dict(baseline_minus_full_readout_mse=ci(gain),
                                             correlation_with_velocity_benefit_exploratory=association)
            comparisons[f't{tau:.1f}_{condition}'] = item
    atomic_json(run/'SUMMARY.json',dict(signature=sig,cells=results,paired_comparisons=comparisons,
                warning='single training seed; image-bootstrap only; no causal use or FID conclusion'))
    files = {str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    for name in cfg['sources']: files['source/'+name.replace('\\','/')] = ROOT/name
    target = run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(target,files)
    print('[download]',target,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','collect'),default='all')
    args = parser.parse_args()
    arrays,panel,repo,weights,checkpoints,cfg = prepare(args.stage=='smoke'); sig = signature(cfg)
    if args.stage=='precheck': print('[ready] baseline/full only; offline; no weights written'); return
    run = ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else '')); reject_links(run); run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p = run/'PROTOCOL.json'
        if p.exists():
            saved=json.loads(p.read_text())
            if saved['signature']!=sig or signature(saved['protocol'])!=sig: raise ValueError('Inputs/code changed; do not reuse outputs')
        elif any(x.name!='LOCK' for x in run.iterdir()): raise ValueError('Unowned output directory')
        atomic_json(p,dict(signature=sig,protocol=cfg))
        if args.stage=='collect': collect(run,cfg,sig); return
        if not torch.cuda.is_available(): raise RuntimeError('Submit on GPU')
        device=torch.device('cuda'); torch.manual_seed(0); np.random.seed(0)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),tf32=False))
        (run/'cells').mkdir(exist_ok=True)
        teacher=DinoTeacher(repo,weights,device); targets=teacher_targets(teacher,arrays,panel,device)
        del teacher; torch.cuda.empty_cache()
        labels={k:torch.as_tensor(np.array(arrays['labels'][v])).long() for k,v in panel.items()}
        models={}
        for arm in ARMS:
            model=serial.build_model(device); ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model'],strict=True); del ck
            models[arm]=model.eval().requires_grad_(False)
            for tau in cfg['times']:
                for condition in serial.CONDITIONS:
                    path=run/'cells'/f'A_{arm}_t{tau:.1f}_{condition}.json'
                    if obs.completed(path,sig): continue
                    print('[A]',arm,tau,condition,flush=True)
                    hs={s:features(model,arrays,r,tau,condition,device) for s,r in panel.items()}
                    scores={}
                    for layer in ('8','11','latent'):
                        a,b=hs['fit'][layer],hs['test'][layer]
                        scores[layer]=dict(spatial=score_content(a['patch'],b['patch'],targets['fit']['patch'],targets['test']['patch'],labels['fit'],labels['test'],cfg['classes']),
                            global_mean=score_mean(a['mean'],b['mean'],targets['fit']['mean'],targets['test']['mean'],labels['fit'],labels['test'],cfg['classes']))
                    summaries={}
                    for layer,groups in scores.items():
                        summaries[layer]={}
                        for group,values in groups.items():
                            summaries[layer][group]={k:ci(v) for k,v in values.items()}
                            summaries[layer][group]['mismatch_minus_matched']=ci(np.array(values['mismatched_fit'])-values['matched'])
                            summaries[layer][group]['wrong_target_minus_matched']=ci(np.array(values['wrong_image_target'])-values['matched'])
                    write_cell(path,sig,dict(rows=panel['test'].tolist(),scores=scores,summary=summaries))
                    del hs,scores
        for tau in cfg['times']:
            path=run/'cells'/f'B_t{tau:.1f}.json'
            if obs.completed(path,sig): continue
            print('[B1]',tau,flush=True)
            result=paired_velocity(models,arrays,panel['test'],tau,device,cfg['noise_streams'],cfg['cfg_scale'])
            write_cell(path,sig,result)
        collect(run,cfg,sig)


if __name__=='__main__': main()
