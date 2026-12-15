"""Bounded diagnosis of job282293; never starts training or relaxes its gate."""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONHASHSEED','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

import argparse
import copy
import datetime
import gc
import json
from pathlib import Path
import re
import sys
import tarfile
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.sra_warm50k_1k import source50k as source
from experiments.sra_official_pilot import run as oldrun
from experiments.sra_official_pilot import evaluate as ev
from experiments.sra_warm50k_mapping_diagnostic import diagnostics as d

base = source.base
HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_warm50k_mapping_diagnostic_v1'
FAILED_KEY = 'places365_sra_warm50k_1k_v1'
PREFIX = 'places365_sra_warm50k_mapping_diagnostic_evidence'
NEW_FILES = (
    'experiments/sra_warm50k_mapping_diagnostic/run.py',
    'experiments/sra_warm50k_mapping_diagnostic/diagnostics.py',
    'experiments/sra_warm50k_mapping_diagnostic/README.md',
    'experiments/sra_warm50k_mapping_diagnostic/requirements.txt',
    'experiments/sra_warm50k_mapping_diagnostic/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_warm50k_mapping_diagnostic.sh',
    'scripts/build_sra_warm50k_mapping_diagnostic_upload.py',
    'tests/test_sra_warm50k_mapping_diagnostic.py',
)


def sources():
    deps = json.loads((HERE/'PROJECT_SOURCES.json').read_bytes())['project_sources']
    for name,digest in deps.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Existing dependency changed: '+name)
    return {name:base.sha256(ROOT/name) for name in sorted(set(deps)|set(NEW_FILES))}


def configure(failed_key):
    if failed_key != FAILED_KEY:
        raise ValueError('This diagnostic is specifically bound to the failed warm50K protocol')
    failed = ev._inside(ROOT/'results'/failed_key,ROOT/'results')
    prior = json.loads((failed/'PROTOCOL.json').read_bytes())
    summary = json.loads((failed/'SUMMARY.json').read_bytes())
    if (prior.get('version') != 'sra_warm50k_1k_v1' or prior.get('origin_step') != 50000
            or summary.get('workflow_signature') != base.signature(prior)
            or summary.get('status') != 'FAILED_RETAINED'):
        raise ValueError('Expected the preserved FAILED_RETAINED warm50K run, not another experiment')
    for name,digest in prior['sources'].items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Original failed run source changed: '+name)
    cfg = dict(version='sra_warm50k_mapping_diagnostic_v1', seed=0,
        failed_run=failed.relative_to(ROOT).as_posix(), failed_workflow=base.signature(prior),
        failed_protocol_sha256=base.sha256(failed/'PROTOCOL.json'),
        failed_summary_sha256=base.sha256(failed/'SUMMARY.json'),
        source_receipt=prior['source_receipt'], sources=sources(),
        times=[.1,.5,.9], batch=2, rows=[0,1],
        original_thresholds=dict(atol=1e-4,rtol=1e-4,relative_l2_max=2e-5),
        adam_thresholds=dict(atol=1e-6,rtol=1e-5,relative_l2_max=2e-5),
        isolation='legacy instance uses official CPU-generated timestep frequencies ONLY in the paired diagnostic control',
        policy='No training/sampling/FID, no original source or threshold changes, no automatic training release',
        environment=oldrun.environment())
    return cfg,prior


def _summary_rows(rows):
    return dict(status='MATCH' if all(v['status']=='MATCH' for v in rows.values()) else 'MISMATCH',
        checks=len(rows),failed=sum(v['status']!='MATCH' for v in rows.values()),rows=rows)


def _compare_states(old,native,atol,rtol):
    other = native.state_dict()
    return _summary_rows({name:d.tensor_metrics(source.velocity_rows(value,name),other[name],atol=atol,rtol=rtol)
        for name,value in old.state_dict().items()})


def _adam_check(old,native,oldopt,opt,x0,noise,labels):
    """Actual FM gradient, replayed identically; isolate mapping from backward drift."""
    old.eval();native.eval()
    before = {name:value.detach().cpu().clone() for name,value in old.state_dict().items()}
    oldopt.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True)
    t = torch.full((len(x0),),.5,device=x0.device)
    with base.attention_context(x0.device):
        prediction,_,_ = native(.5*noise+.5*x0,t,labels,ad=3)
        loss = torch.nn.functional.mse_loss(prediction,x0-noise)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(native.parameters(),1.,error_if_nonfinite=True)
        old_named = dict(old.named_parameters())
        for name,param in native.named_parameters():
            if name.startswith('ap_head.'):
                if param.grad is not None:raise ValueError('PureFM unexpectedly reached the auxiliary head')
                continue
            if name not in old_named:
                if name!='pos_embed' or param.requires_grad or param.grad is not None:
                    raise ValueError('Unexpected unmapped native parameter')
                continue
            old_named[name].grad = None if param.grad is None else (
                source.expand_velocity(param.grad,old_named[name].shape)
                if name in source.FINAL_NAMES else param.grad.detach().clone())
        opt.step();oldopt.step()
    rows = {}
    current = dict(native.named_parameters())
    native_state = native.state_dict()
    for name,value in old.state_dict().items():
        mapped = source.velocity_rows(value,name)
        initial = source.velocity_rows(before[name],name).to(mapped.device)
        rows[name+'.parameter'] = d.tensor_metrics(mapped,native_state[name],atol=1e-6,rtol=1e-5)
        rows[name+'.update_delta'] = d.tensor_metrics(mapped-initial,native_state[name]-initial,atol=1e-6,rtol=1e-5)
    for name,param in old.named_parameters():
        a,b = oldopt.state.get(param,{}),opt.state.get(current[name],{})
        if a.keys()!=b.keys():raise ValueError('MappedAdam state keys differ: '+name)
        for field,value in a.items():
            if field=='step':
                rows[name+'.adam_step'] = dict(status='MATCH' if float(value)==float(b[field])==50001 else 'MISMATCH',
                    legacy=float(value),native=float(b[field]),expected=50001)
            else:
                rows[name+'.'+field] = d.tensor_metrics(source.velocity_rows(value,name),b[field],atol=1e-6,rtol=1e-5)
    result = _summary_rows(rows)
    result.update(fm=float(loss.detach()),preclip_grad_norm=float(norm),
        scope='One discarded common-gradient update from real50000-step Adam history; not independent backward parity or production training')
    return result


def diagnose(root,cfg):
    native,teacher,opt,receipt = source.initialize(root/source.SOURCE,'cuda')
    if receipt != cfg['source_receipt']:raise ValueError('Actual source differs from the preserved failed run')
    del teacher
    checkpoint,_,arrays = source._read_source(root)
    old = source.legacy_model('cuda')
    old.load_state_dict(checkpoint['model'],strict=True)
    group = source.validate_payload(checkpoint)
    kwargs = {name:copy.deepcopy(group[name]) for name in
        ('lr','betas','eps','weight_decay','amsgrad','maximize','foreach','capturable','differentiable','fused') if name in group}
    oldopt = torch.optim.AdamW(old.parameters(),**kwargs)
    oldopt.load_state_dict(copy.deepcopy(checkpoint['opt']))
    del checkpoint
    old.eval();native.eval()
    before_old, before_native = base.state_digest(old.state_dict()),base.state_digest(native.state_dict())
    state = _compare_states(old,native,0.,0.)
    base.seed_all(cfg['seed'])
    x0 = torch.from_numpy(np.array(arrays['latents'][cfg['rows']],copy=True)).cuda().float()
    labels = torch.from_numpy(np.array(arrays['labels'][cfg['rows']],copy=True)).cuda().long()
    noise = torch.randn_like(x0)
    original,matched,frequency = {},{},{}
    with base.attention_context('cuda'),torch.no_grad():
        for time in cfg['times']:
            t = torch.full((len(x0),),time,device='cuda')
            x = (1-time)*noise+time*x0
            # Compare real embedding functions, not an alternative formula.
            a = old.t_embedder.timestep_embedding(t,old.t_embedder.frequency_embed_size)
            b = native.t_embedder.positional_embedding(t,native.t_embedder.frequency_embedding_size)
            frequency[str(time)] = d.tensor_metrics(a,b,atol=1e-4,rtol=1e-4)
            a_trace = d.capture_forward(old,x,t,labels,legacy=True)
            b_trace = d.capture_forward(native,x,t,labels,legacy=False)
            original[str(time)] = d.compare_forward(a_trace,b_trace)
            print('[original]',time,original[str(time)]['status'],flush=True)
            with d.common_frequency(old,native):
                aligned = d.capture_forward(old,x,t,labels,legacy=True)
            matched[str(time)] = d.compare_forward(aligned,b_trace)
            print('[frequency-matched control]',time,matched[str(time)]['status'],flush=True)
    no_parameter_change = (base.state_digest(old.state_dict())==before_old
        and base.state_digest(native.state_dict())==before_native)
    if not no_parameter_change:raise ValueError('Forward isolation changed model state')
    adam = _adam_check(old,native,oldopt,opt,x0,noise,labels)
    strict = all(row['status']=='MATCH' for row in original.values())
    isolated = all(row['status']=='MATCH' for row in matched.values())
    decision = ('SOURCE_OR_ADAM_MISMATCH' if state['status']!='MATCH' or adam['status']!='MATCH'
        else 'ORIGINAL_MISMATCH_NOT_REPRODUCED' if strict
        else 'FREQUENCY_PATH_ISOLATED_IN_TESTED_FIXTURES' if isolated
        else 'REMAINING_FORWARD_MISMATCH')
    result = dict(status='DIAGNOSTIC_COMPLETE',decision=decision,training_authorized=False,
        strict_original_status='MATCH' if strict else 'MISMATCH',
        frequency_control_status='MATCH' if isolated else 'MISMATCH',
        exact_mapped_state=state,timestep_sincos=frequency,original=original,frequency_matched=matched,
        forward_state_unchanged=no_parameter_change,common_gradient_adam=adam,
        source_receipt=receipt,scope='Actual source, first2 cache rows, three fixed times, all12 layers; not a training or generation result')
    del old,native,oldopt,opt,arrays,x0,noise,labels
    gc.collect();torch.cuda.empty_cache()
    return result


def collect(run,cfg,result):
    base.atomic_json(run/'SUMMARY.json',dict(workflow_signature=base.signature(cfg),**result))
    target = ROOT/'results'/(PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for path in sorted(run.glob('*.json')):
            ev._inside(path,run)
            archive.add(path,arcname='run/'+path.name)
        reference = ROOT/cfg['failed_run']
        for name,digest in (('PROTOCOL.json',cfg['failed_protocol_sha256']),('SUMMARY.json',cfg['failed_summary_sha256'])):
            if base.sha256(reference/name)!=digest:raise ValueError('Preserved failed evidence changed')
            archive.add(reference/name,arcname='failed_reference/'+name)
        for name,digest in cfg['sources'].items():
            if base.sha256(ROOT/name)!=digest:raise ValueError('Diagnostic source changed')
            archive.add(ROOT/name,arcname='source/'+name)
    temp.replace(target)
    latest = ROOT/'results'/(PREFIX+'_LATEST.json')
    base.atomic_json(latest,dict(status=result['status'],decision=result.get('decision'),archive=str(target),
        run=str(run),training_authorized=False,policy='Only diagnostics; all original code, weights and failed evidence retained'))
    print('[decision]',result.get('decision',result['status']),flush=True)
    print('[download]',target,flush=True)
    print('[download]',latest,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-key',default=KEY)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}',args.run_key) or args.run_key==FAILED_KEY:
        raise ValueError('Unsafe or colliding diagnostic run key')
    base.seed_all(0)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    if not torch.cuda.is_available():raise RuntimeError('Submit the diagnostic on the server GPU')
    cfg,_ = configure(FAILED_KEY)
    run = ev._inside(ROOT/'results'/args.run_key,ROOT/'results')
    run.mkdir(parents=True,exist_ok=True)
    with oldrun.lock(run):
        oldrun.check_cfg(run,cfg)
        try:
            result = diagnose(ROOT,cfg)
            collect(run,cfg,result)
        except Exception:
            error = traceback.format_exc()
            try:collect(run,cfg,dict(status='FAILED_RETAINED',error=error,training_authorized=False))
            except Exception:base.atomic_json(run/'FAILURE.json',dict(error=error,collection_error=traceback.format_exc()))
            raise
    return 0


if __name__=='__main__':raise SystemExit(main())
