"""C: four sequential matched 10K sampling/evaluation arms, no training or cleanup."""
from __future__ import annotations
import argparse
import datetime
import json
import math
from pathlib import Path
import sys
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit.geometry_pilot import atomic_json,sha256,signature
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive
from scripts.places365_official_sit import run_places365_geometry_pilot as evaluation
from scripts.places365_official_sit.window_sampling import ARMS

RUN='places365_window_sampling_v1'


def check_space(root,smoke):
    # Not a quota check. Fail early for obvious filesystem exhaustion only.
    required=(1 if smoke else 8)*2**30
    if shutil.disk_usage(root).free < required:
        raise RuntimeError(f'Need at least {required/2**30:.0f} GiB filesystem free for a fresh attempt; retain all existing files')


def prepare(smoke=False):
    prior=ROOT/'results/places365_teacher_mechanism_serial_v1'
    receipt=json.loads((prior/'PROTOCOL.json').read_text())
    if signature(receipt['protocol'])!=receipt['signature'] or receipt['protocol']['smoke']:
        raise ValueError('Need formal parent training protocol')
    checkpoints={}; provenance={}
    for arm in ('baseline','full'):
        folder=prior/'train'/arm; reject_links(folder)
        meta=json.loads((folder/'metadata.json').read_text()); done=json.loads((folder/'TRAIN_DONE.json').read_text())
        if signature(meta['protocol'])!=meta['signature'] or meta['signature']!=done['signature']:
            raise ValueError('Training signature changed')
        if meta['protocol']['workflow']!=receipt['signature'] or meta['protocol']['arm']!=arm:
            raise ValueError('Wrong parent model')
        for name in ('metadata.json','checkpoint_final.pt'):
            if sha256(folder/name)!=done['files'][name]: raise ValueError('Changed checkpoint/metadata')
        checkpoints[arm]=folder/'checkpoint_final.pt'; provenance[arm]=dict(metadata=meta,done=done)
    config=ROOT/'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml'
    settings=evaluation.yaml.safe_load(config.read_text())
    for key,value in dict(name='SiT-B/2',input_size=32,in_channels=4,num_classes=365,learn_sigma=True).items():
        if settings['model'][key]!=value: raise ValueError('Changed model configuration: '+key)
    vae=Path(settings['vae']['pretrained'])
    if not vae.is_absolute(): vae=ROOT/vae
    if not vae.is_dir() or not any(p.suffix in ('.bin','.safetensors','.pt','.pth') for p in vae.rglob('*')):
        raise FileNotFoundError('Missing local VAE')
    ref=ROOT/'data/adm/places365_val256_adm_reference.npz'
    graph=ROOT/'data/adm/classify_image_graph_def.pb'
    sources=set(receipt['protocol']['sources'])|{
        'scripts/places365_official_sit/window_sampling.py',str(Path(__file__).relative_to(ROOT)),
        'scripts/disploss_paper_repro/sample_adm_npz.py','scripts/disploss_official_sit/eval_adm_fid_official.py',
        'scripts/places365_official_sit/run_places365_geometry_pilot.py','vae_utils.py','models/dit.py'}
    sources.update(str(p.relative_to(ROOT)) for p in (ROOT/'utils').glob('*.py'))
    for name,h in receipt['protocol']['sources'].items():
        if sha256(ROOT/name)!=h: raise ValueError('Changed inherited source: '+name)
    protocol=dict(schema=1,smoke=smoke,prior_signature=receipt['signature'],provenance=provenance,
        arms=list(ARMS),samples=8 if smoke else 10000,steps=10 if smoke else 250,seed=42,batch_size=8,
        weights='model',sampler='heun',cfg=1.5,cfg_channels=3,time_scale=1.,forward_time=True,
        high_window=[0.,.3],switch_step=3 if smoke else 75,boundary='interval-held left-hand endpoint corrector',
        label_mode='cycle',vae_batch=1,vae_dtype='fp16',model_autocast='bf16',cleanup=False,
        config=sha256(config),reference=sha256(ref),graph=sha256(graph),
        vae={str(p.relative_to(vae)):sha256(p) for p in sorted(vae.rglob('*')) if p.is_file()},
        sources={n:sha256(ROOT/n) for n in sorted(sources)},
        scope='Sampling-stage localization, not training-window selection or content mediation; four fresh endpoints')
    return checkpoints,config,ref,graph,protocol


def checked_done(folder,sig,samples):
    p=folder/'DONE.json'
    if not p.exists(): return None
    r=json.loads(p.read_text())
    if r['signature']!=sig: raise ValueError('Changed evaluation protocol')
    for name,h in r['files'].items():
        f=folder/name; f.resolve().relative_to(folder.resolve())
        if sha256(f)!=h: raise ValueError('Changed completed artifact: '+name)
    if r['num_samples']!=samples: raise ValueError('Sample count mismatch')
    return r


def collect(run,cfg,sig):
    metrics={}; initial_noise=None
    for arm in ARMS:
        done=checked_done(run/arm,sig,cfg['samples'])
        if done is None: raise ValueError('Incomplete arm '+arm)
        metrics[arm]=done['metrics']
        routing=[name for name in done['files'] if Path(name).name=='routing.json']
        if len(routing)!=1: raise ValueError('Missing routing receipt')
        r=json.loads((run/arm/routing[0]).read_text())
        if r['arm']!=arm or sum(v['shape'][0] for v in r['initial_noise'])!=cfg['samples']:
            raise ValueError('Routing/sample identity mismatch')
        if initial_noise is None: initial_noise=r['initial_noise']
        elif initial_noise!=r['initial_noise']: raise ValueError('Arms did not use identical initial noise/labels')
    atomic_json(run/'SUMMARY.json',dict(signature=sig,smoke=cfg['smoke'],metrics=metrics,
        note='smoke only, no FID' if cfg['smoke'] else
        'single seed 10K FID primary, sFID/IS secondary; hybrid switch interactions prevent additive causal decomposition'))
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    for name in cfg['sources']: files['source/'+name.replace('\\','/')]=ROOT/name
    target=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(target,files)
    print('[download]',target,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('precheck','smoke','all','collect'),default='all')
    args=p.parse_args(); smoke=args.stage=='smoke'
    checkpoints,config,ref,graph,cfg=prepare(smoke); sig=signature(cfg)
    run=ROOT/'results'/(RUN+('_smoke' if smoke else '')); reject_links(run)
    print('[storage] filesystem free GiB=',round(shutil.disk_usage(ROOT).free/2**30,1),
          '; not personal quota; reserve 25 GiB plus margin, no automatic deletion',flush=True)
    if args.stage=='precheck': evaluation.preflight_evaluation(ROOT); print('[ready] two checkpoints + local VAE/ADM'); return
    run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=run/'PROTOCOL.json'
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['signature']!=sig or signature(old['protocol'])!=sig: raise ValueError('Inputs/code changed')
        elif any(x.name!='LOCK' for x in run.iterdir()): raise ValueError('Unowned output directory')
        atomic_json(receipt,dict(signature=sig,protocol=cfg))
        if args.stage=='collect': collect(run,cfg,sig); return
        evaluation.preflight_evaluation(ROOT)
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('Submit on GPU')
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
        for arm in ARMS:
            folder=run/arm; folder.mkdir(exist_ok=True)
            if checked_done(folder,sig,cfg['samples']): print('[skip]',arm,flush=True); continue
            check_space(ROOT,smoke)
            # Never resume partial PNG output: the original sampler does not save RNG.
            attempt=folder/datetime.datetime.now().strftime('attempt_%Y%m%d_%H%M%S_%f')
            attempt.mkdir(); atomic_json(attempt/'protocol.json',dict(signature=sig,arm=arm))
            tag='window_'+arm
            evaluation.call([sys.executable,'scripts/places365_official_sit/window_sampling.py',
                '--window-arm',arm,'--full-checkpoint',checkpoints['full'],
                '--routing-receipt',attempt/'routing.json',
                '--config',config,'--ckpt',checkpoints['baseline'],'--out_root',attempt,'--tag',tag,
                '--num_samples',cfg['samples'],'--batch_size',8,'--vae_batch_size',1,'--vae_dtype','fp16',
                '--seed',42,'--label_mode','cycle','--sampler','heun','--num_steps',cfg['steps'],
                '--cfg_scale',1.5,'--cfg_channels',3,'--official_time','--forward_time','--skip_fid','--strict'],ROOT)
            npz=attempt/f'samples_{tag}.npz'
            with np.load(npz) as samples:
                images=samples['arr_0']
                if images.shape!=(cfg['samples'],256,256,3) or images.dtype!=np.uint8:
                    raise ValueError('Bad sample archive')
                del images
            metrics={}
            if not smoke:
                out=attempt/'adm_metrics.json'
                evaluation.call([sys.executable,'scripts/disploss_official_sit/eval_adm_fid_official.py',
                    '--sample_npz',npz,'--ref_npz',ref,'--inception_graph',graph,'--out_json',out,'--batch_size',1],ROOT)
                metrics=json.loads(out.read_text())
                if metrics['num_samples']!=cfg['samples'] or not all(math.isfinite(metrics[k]) for k in ('fid','sfid','inception_score')):
                    raise ValueError('Invalid ADM metrics')
            evidence=[npz,*attempt.glob('*.json')]
            atomic_json(folder/'DONE.json',dict(signature=sig,num_samples=cfg['samples'],metrics=metrics,
                files={str(f.relative_to(folder)):sha256(f) for f in evidence}))
            print('[done]',arm,metrics,flush=True)
        collect(run,cfg,sig)


if __name__=='__main__': main()
