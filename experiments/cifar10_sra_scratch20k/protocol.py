"""Fixed private CIFAR-10 scratch experiment; no assets, GPU or network at import."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY = 'cifar10_sra_scratch20k_v1'
PREFIX = 'cifar10_sra_scratch20k_evidence'
CONDITIONS = ('baseline', 'sra', 'residual_top64')
STEPS = 20000
MILESTONES = (5000,10000,20000)
MODEL = dict(hidden=384,size=32,classes=10,heads=6,depth=12)
TRAIN = dict(steps=STEPS,seed=0,lr=1e-4,head_lr=1e-4,betas=[.9,.999],eps=1e-8,
    weight_decay=0.,clip=1.,global_batch=256,micro_batch=32,
    alignment_max=.2,cold_steps=1000,ramp_steps=1000,
    teacher_ema_decay=.99,eval_ema_decay=.99,
    horizontal_flip=False,precision='FP32; TF32 off; math SDPA',
    student_h=2,sra_teacher_h=7,residual_deep_h=10,residual_shallow_h=2,
    smooth_l1_beta=.05,cosine_dim=1,
    residual=dict(mode='top64',top_k=64,moment_decay=.95,refresh=50,ridge=.01,epsilon=.05))
EVALUATION = dict(samples=10000,sample_seed=42,batch=32,steps=250,cfg=1.5,
    label_mode='cycle',reference='data/cifar10_sra_scratch20k/reference_train_50k.npz',
    graph='data/adm/classify_image_graph_def.pb',
    sampler='Heun ODE native noise-to-data time 0->1',precision='FP32; math SDPA',
    conversion='round((clamp(x,-1,1)+1)*127.5) RGB uint8; no VAE')


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path,value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


def inside(path,parent):
    path,parent = Path(path),Path(parent).resolve()
    path.resolve().relative_to(parent)
    current = path
    while current != current.parent:
        if current.is_symlink():
            raise ValueError('Symlink destination is not allowed: '+str(current))
        if current.resolve() == parent:
            break
        current = current.parent
    return path


def evaluation_cases(step=None):
    cases = [(s,c,w) for s in MILESTONES for c in CONDITIONS
             for w in (('ema',) if s<STEPS else ('model','ema'))]
    return cases if step is None else [case for case in cases if case[0]==step]
