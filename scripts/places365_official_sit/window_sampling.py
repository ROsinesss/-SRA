"""Frozen baseline/full time-window routing, preserving the existing sampler protocol."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.disploss_paper_repro import sample_adm_npz as sampler

ARMS=('baseline','full','full_high','full_rest')


def route(arm, step, steps):
    if arm not in ARMS or steps % 10 or not 0<=step<steps:
        raise ValueError('Invalid fixed-window routing')
    high=step < 3*steps//10
    return 'full' if arm=='full' or (arm=='full_high' and high) or (arm=='full_rest' and not high) else 'baseline'


@torch.no_grad()
def integrate(models,arm,shape,labels,num_classes,device,method,num_steps,cfg_scale,
              time_scale,time_max,forward_time,cfg_channels,trace=None,noise_records=None):
    if method!='heun' or not forward_time or time_scale!=1. or time_max is not None:
        raise ValueError('Window experiment requires forward-time official Heun')
    x=torch.randn(shape,device=device)
    if noise_records is not None:
        noise_records.append(dict(shape=list(shape),labels=labels.detach().cpu().tolist(),
            digest=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()))
    dt=1./num_steps
    for step,t in enumerate(torch.linspace(0.,1.-dt,num_steps,device=device)):
        key=route(arm,step,num_steps); model=models[key]
        t0=float(t.item()); t1=min(t0+dt,1.)
        # Select one model for the WHOLE integration interval. The endpoint
        # corrector at the switch uses the left-hand model, avoiding cross-window
        # half-steps across a discontinuous vector field.
        def velocity(tau,state):
            if trace is not None: trace.append((step,key,tau))
            return sampler.model_velocity(model,state,tau,labels,num_classes,cfg_scale,
                                          time_scale,time_max,cfg_channels)
        v1=velocity(t0,x); predicted=x+dt*v1
        x=x+.5*dt*(v1+velocity(t1,predicted)) if t1<1. else predicted
    if not torch.isfinite(x).all(): raise ValueError('Nonfinite sampled latents')
    return x


def load_raw(model,path):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    state=payload['model']  # Explicitly NEVER select EMA by key precedence.
    if not all(torch.isfinite(v).all() for v in state.values()): raise ValueError('Nonfinite weights')
    model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False)
    return dict(step=payload.get('step',-1),epoch=payload.get('epoch',-1))


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--window-arm',choices=ARMS,required=True)
    parser.add_argument('--full-checkpoint',required=True)
    parser.add_argument('--routing-receipt',required=True)
    args,remaining=parser.parse_known_args()
    original_load,original_ode=sampler.load_weights,sampler.sample_ode
    models={}; noise_records=[]; identities={}
    def load(model,path,device,strict):
        if not strict: raise ValueError('Strict loading required')
        metadata=load_raw(model,path); models['baseline']=model
        identities.update(baseline_checkpoint=str(path),full_checkpoint=args.full_checkpoint)
        # Building the second network must not shift initial-noise RNG relative
        # to the existing single-model sampler or between experimental arms.
        devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            from copy import deepcopy
            models['full']=deepcopy(model)
            load_raw(models['full'],args.full_checkpoint)
        return metadata
    def ode(model,**kwargs): return integrate(models,args.window_arm,noise_records=noise_records,**kwargs)
    old_argv=sys.argv
    try:
        sampler.load_weights=load; sampler.sample_ode=ode
        sys.argv=[sys.argv[0],*remaining]
        sampler.main()
        from scripts.places365_official_sit.geometry_pilot import atomic_json
        # The old sampler's ckpt field denotes only its loader argument, not
        # the selected vector field. Make every standalone summary unambiguous.
        annotation=dict(window_arm=args.window_arm,weights='model',**identities,
                        routing_receipt=args.routing_receipt,
                        legacy_ckpt_note='ckpt is baseline loader path; see window_arm and both checkpoints')
        output=Path(args.routing_receipt).parent
        for path in output.glob('summary_*.json'):
            record=json.loads(path.read_text()); record.update(annotation); atomic_json(path,record)
        results=output/'results.json'
        if results.exists():
            records=json.loads(results.read_text())
            for record in records.values(): record.update(annotation)
            atomic_json(results,records)
        atomic_json(Path(args.routing_receipt),dict(arm=args.window_arm,initial_noise=noise_records,
                    boundary='interval-held',high_fraction=.3,weights='model',**identities))
    finally:
        sampler.load_weights=original_load; sampler.sample_ode=original_ode; sys.argv=old_argv


if __name__=='__main__': main()
