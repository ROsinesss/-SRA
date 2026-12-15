"""Single-seed full-dimensional ZCA target control; reuse matched serial training."""
from __future__ import annotations
import argparse
import gc
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import noise_content_readout as prior
from scripts.places365_official_sit.geometry_pilot import DinoTeacher,atomic_json,signature,sha256
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive
serial=prior.serial
evaluation=serial.content.evaluation
RUN='places365_whiten_full_v1'
FLOOR=1e-4

def zca(count,total,cross,floor=FLOOR):
    if count<2: raise ValueError('Insufficient calibration tokens')
    mean=total.double()/count
    cov=cross.double()/count-mean[:,None]*mean[None,:]
    cov=(cov+cov.T)/2
    eig,u=torch.linalg.eigh(cov)
    if not torch.isfinite(eig).all() or eig[-1]<=0: raise ValueError('Invalid covariance')
    threshold=eig[-1]*floor
    matrix=(u*eig.clamp_min(threshold).rsqrt()[None,:])@u.T
    return dict(mean=mean.float().cpu(),matrix=matrix.float().cpu(),eigenvalues=eig.cpu(),
                floor=float(threshold),count=count,regularized_dimensions=int((eig<threshold).sum()))

class WhitenTeacher(torch.nn.Module):
    def __init__(self,teacher,stats,device):
        super().__init__(); self.teacher=teacher
        self.register_buffer('mean',stats['mean'].to(device))
        self.register_buffer('matrix',stats['matrix'].to(device))
        self.requires_grad_(False).eval()
    @torch.no_grad()
    def forward(self,rgb):
        # Same raw final LayerNorm patch features as full; no PCA or spatial norm.
        return (self.teacher(rgb).float()-self.mean)@self.matrix

def prepare(smoke):
    arrays,panel,repo,weights,_,checked=prior.prepare(smoke)
    original=json.loads((ROOT/'results'/serial.RUN/'PROTOCOL.json').read_text())
    old=original['protocol']
    expected=dict(steps=1000,accum=32,micro_batch=8,seed=0,lr=2e-5,coefficient=.5,layer=8,final_samples=10000,sampling_seed=42,final_weights='raw model')
    for k,v in expected.items():
        if old[k]!=v: raise ValueError('Unexpected baseline setting '+k)
    init=ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt'
    if sha256(init)!=old['init']: raise ValueError('Shared initialization changed')
    train=set(serial.base.split_rows(arrays)['train'].tolist())
    if not set(panel['fit']).issubset(train): raise ValueError('Calibration leaks outside training split')
    cfg=dict(old,workflow=RUN,smoke=smoke,steps=2 if smoke else 1000,accum=1 if smoke else 32,
             fork_step=1 if smoke else 500,panel={k:v.tolist() for k,v in panel.items()},
             whitening=dict(method='full-dimensional ZCA',dimension=768,eigenvalue_floor_relative=FLOOR,
                 calibration_rows=panel['fit'].tolist(),tokens='all 256 per image',frozen=True),
             reused_protocol_signature=original['signature'],scope='single whitened-full control, not full RARE',cleanup=False)
    cfg['sources']=dict(checked['sources'])
    for name in ('whiten_full.py','slurm_whiten_full.sh','README_whiten_full_zh.md'):
        rel='scripts/places365_official_sit/'+name; cfg['sources'][rel]=sha256(ROOT/rel)
    return arrays,panel,repo,weights,cfg

@torch.no_grad()
def calibrate(run,inputs):
    arrays,panel,repo,weights,cfg=inputs; sig=signature(cfg)
    path=run/'whitening.pt'; receipt=run/'whitening.DONE.json'
    if receipt.exists():
        done=json.loads(receipt.read_text())
        if done['signature']!=sig or sha256(path)!=done['digest']: raise ValueError('Whitening identity changed')
        return torch.load(path,map_location='cpu',weights_only=False)
    device=torch.device('cuda'); teacher=DinoTeacher(repo,weights,device)
    total=torch.zeros(768,device=device,dtype=torch.float64)
    cross=torch.zeros(768,768,device=device,dtype=torch.float64); count=0
    for start in range(0,len(panel['fit']),8):
        ids=panel['fit'][start:start+8]; _,_,rgb=serial.base.batch(arrays,ids,device)
        z=teacher(rgb).flatten(0,1).double()
        total+=z.sum(0); cross+=z.T@z; count+=len(z)
        if start%256==0: print('[calibrate]',start,'/',len(panel['fit']),flush=True)
    stats=zca(count,total,cross)
    serial.base.save(path,stats)
    atomic_json(run/'whitening.json',dict(signature=sig,calibration_images=len(panel['fit']),
        count=count,dimension=768,floor=stats['floor'],regularized_dimensions=stats['regularized_dimensions'],
        eigenvalues=stats['eigenvalues'].tolist(),note='Small eigenvalues floored; regularized ZCA, not exact identity covariance in those directions.'))
    atomic_json(receipt,dict(signature=sig,digest=sha256(path)))
    del teacher; torch.cuda.empty_cache(); return stats

@contextmanager
def teacher_override(stats):
    original=serial.DinoTeacher
    serial.DinoTeacher=lambda repo,weights,device:WhitenTeacher(original(repo,weights,device),stats,device)
    try: yield
    finally: serial.DinoTeacher=original

def train(run,inputs,stats):
    arrays,panel,repo,weights,cfg=inputs
    # Exact old trainer, including RNG restore, optimizer, data sampler and head init.
    with teacher_override(stats):
        serial.train(run,'full',(arrays,panel,repo,weights,{},None,cfg))

def options(run):
    return SimpleNamespace(root=ROOT,run_key=run.name,samples=10000,sample_seed=42,eval_weights='model')

def release_training_memory():
    # Child sampling processes must not compete with the parent's CUDA cache.
    gc.collect()
    torch.cuda.empty_cache()

def metrics(run,arm):
    opts=options(run); contract=serial.contract(opts,arm)[-1]
    done=json.loads((run/'eval'/arm/'DONE.json').read_text())
    path=Path(done['metrics']); path.resolve().relative_to((run/'eval'/arm).resolve())
    if done['signature']!=signature(contract) or sha256(path)!=done['metrics_sha256']: raise ValueError('Evaluation identity mismatch')
    value=json.loads(path.read_text())
    if value['num_samples']!=10000: raise ValueError('Wrong sample count')
    return value,contract

def collect(run,inputs):
    cfg=inputs[-1]; white,wcontract=metrics(run,'full')
    receipt=json.loads((run/'whitening.DONE.json').read_text())
    if receipt['signature']!=signature(cfg) or sha256(run/'whitening.pt')!=receipt['digest']:
        raise ValueError('Whitening changed before collection')
    old=ROOT/'results'/serial.RUN
    base,bcontract=metrics(old,'baseline'); full,fcontract=metrics(old,'full')
    ignored={'train_signature','checkpoint'}
    common=lambda c:{k:v for k,v in c.items() if k not in ignored}
    if common(wcontract)!=common(bcontract) or common(wcontract)!=common(fcontract): raise ValueError('Unmatched evaluation protocol')
    summary=dict(metrics=dict(baseline=base,full=full,whiten_full=white),
        deltas={name:{k:white[k]-ref[k] for k in ('fid','sfid','inception_score')} for name,ref in [('vs_baseline',base),('vs_full',full)]},
        note='Single seed, 10K samples; baseline/full reused, only whitening arm newly trained. No RARE reproduction claim.')
    atomic_json(run/'SUMMARY.json',summary)
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    files['whitening.pt']=run/'whitening.pt'
    for arm in ('baseline','full'):
        for name in ('metadata.json','TRAIN_DONE.json'): files['reference/'+arm+'/'+name]=old/'train'/arm/name
        done=old/'eval'/arm/'DONE.json'; files['reference/'+arm+'/eval_DONE.json']=done
        files['reference/'+arm+'/metrics.json']=Path(json.loads(done.read_text())['metrics'])
    for name in cfg['sources']: files['source/'+name.replace('\\','/')]=ROOT/name
    out=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(out,files); print('[download]',out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('all','smoke','precheck','train','eval','collect'),default='all');a=p.parse_args()
    inputs=prepare(a.stage=='smoke'); cfg=inputs[-1];sig=signature(cfg)
    run=ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else ''));reject_links(run);run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            old=json.loads(path.read_text())
            if old['signature']!=sig or signature(old['protocol'])!=sig: raise ValueError('Changed workflow')
        elif any(p.name!='LOCK' for p in run.iterdir()):raise ValueError('Unowned directory')
        atomic_json(path,dict(signature=sig,protocol=cfg))
        evaluation.preflight_evaluation(ROOT)
        # Fail before training if reused endpoint metrics are missing or stale.
        for arm in ('baseline','full'): metrics(ROOT/'results'/serial.RUN,arm)
        if a.stage=='precheck':print('[ready] one new arm; old metrics verified');return
        if a.stage in ('all','smoke','train'):
            if not torch.cuda.is_available():raise RuntimeError('Submit on GPU')
            stats=calibrate(run,inputs);train(run,inputs,stats)
        if a.stage=='smoke':print('[done] smoke training; no FID');return
        if a.stage in ('all','eval'):
            release_training_memory()
            previous=evaluation.evaluation_contract
            try:
                evaluation.evaluation_contract=serial.contract
                evaluation.evaluate(options(run),('full',))
            finally:evaluation.evaluation_contract=previous
        if a.stage in ('all','collect'):collect(run,inputs)

if __name__=='__main__':main()
