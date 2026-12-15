"""Read-only auxiliary-strength diagnostics; no training, sampling or FID."""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONHASHSEED','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse
import csv
import datetime
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys
import tarfile
import traceback
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.sra_aux_strength import core, inputs, fixtures
from experiments.sra_official_pilot import core as base, run as original

HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_aux_strength_v1'
PREFIX = 'places365_sra_aux_strength_evidence'
NEW_FILES = (
    'experiments/sra_aux_strength/core.py',
    'experiments/sra_aux_strength/inputs.py',
    'experiments/sra_aux_strength/fixtures.py',
    'experiments/sra_aux_strength/run.py',
    'experiments/sra_aux_strength/README.md',
    'experiments/sra_aux_strength/requirements.txt',
    'experiments/sra_aux_strength/PROJECT_SOURCES.json',
    'experiments/sra_aux_strength/REFERENCE_EXPECTED.json',
    'experiments/sra_aux_strength/CACHE_LAYOUT.json',
    'scripts/places365_official_sit/slurm_sra_aux_strength.sh',
    'scripts/build_sra_aux_strength_upload.py',
    'tests/test_sra_aux_strength_core.py',
    'tests/test_sra_aux_strength_workflow.py',
)


def sources():
    old = json.loads((HERE/'PROJECT_SOURCES.json').read_bytes())['project_sources']
    for name,digest in old.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Immutable old source changed: '+name)
    return {name:base.sha256(ROOT/name) for name in sorted(set(old)|set(NEW_FILES))}


def cells():
    return [(state,bin_name,repeat) for state in inputs.STATES for bin_name in fixtures.BINS
            for repeat in range(fixtures.REPEATS)]


def cell_name(state,bin_name,repeat):
    if (state not in inputs.STATES or bin_name not in fixtures.BINS or repeat not in range(fixtures.REPEATS)):
        raise ValueError('Unknown diagnostic cell')
    return f'{state}__{bin_name}__r{repeat}.json'


def validate_run_key(key):
    if not isinstance(key,str) or not re.fullmatch(re.escape(KEY)+r'(?:_[A-Za-z0-9_-]+)?',key) or len(key)>96:
        raise ValueError('Use a new path-safe auxiliary-strength run namespace')


def environment():
    return dict(python=sys.version,cuda=torch.version.cuda,
        packages={name:importlib.metadata.version(name) for name in ('torch','torchvision','timm','numpy')})


def configure(root=ROOT):
    receipt,arrays = inputs.inspect(root)
    if dict(core.BINS) != fixtures.BINS or tuple(core.LAMBDAS) != (0.,.2,.5):
        raise ValueError('Core diagnostic bins/coefficients differ from the protocol')
    cfg = dict(version='sra_aux_strength_v1',seed=fixtures.SEED,states=list(inputs.STATES),
        lambdas=[0.,.2,.5],bins={name:list(value) for name,value in fixtures.BINS.items()},
        repeats=fixtures.REPEATS,global_batch=fixtures.GLOBAL_BATCH,micro_batch=fixtures.MICRO_BATCH,
        inputs=receipt,sources=sources(),environment=environment(),
        objective='official cosine dim1 at studenth2/teacherh7; paired noise and actual fixed dropped labels',
        coefficient_scope='counterfactual fixed lambda0/.2/.5 on each frozen state; common50K is NOT warmup replay',
        probe_scope='independent original images from full TRAINING cache, not unseen validation',
        optimizer='full inherited Adam moments and per-group LR; each shadow starts at same state; no EMA update',
        policy='read-only sources; no training continuation, no samples/FID, no saved weights or cleanup',
        limits='local gradients and one-step probe changes do not establish finalFID causation or significance')
    return cfg,arrays


def finite_tree(value):
    if isinstance(value,float) and not math.isfinite(value):
        raise ValueError('Nonfinite diagnostic result')
    if isinstance(value,dict):
        for item in value.values():finite_tree(item)
    elif isinstance(value,(list,tuple)):
        for item in value:finite_tree(item)


def validate_result(result):
    if not isinstance(result,dict) or not {'sanity','gradients','shadow','losses'}.issubset(result):
        raise ValueError('Incomplete diagnostic result')
    if not all(result['sanity'].get(name) is True for name in
               ('restored','teacher_unchanged','optimizer_restored','rng_restored')):
        raise ValueError('Read-only state/RNG restoration did not pass')
    if set(result['shadow']) != {'0','0.2','0.5'}:
        raise ValueError('Missing lambda shadow diagnostic')
    if set(result['gradients']) != {'0','0.2','0.5'}:
        raise ValueError('Missing lambda gradient diagnostic')
    for coefficient in ('0','0.2','0.5'):
        if not {'early_shared','late_backbone','projector','backbone_all'}.issubset(result['gradients'][coefficient]):
            raise ValueError('Missing model-role gradient diagnostic')
        if not {'probe_fm','preclip_grad_norm','updates'}.issubset(result['shadow'][coefficient]):
            raise ValueError('Missing one-step shadow measurements')
    if not {'fm','alignment'}.issubset(result['losses']):
        raise ValueError('Missing separated objective values')
    finite_tree(result)
    return result


def cell_protocol(cfg,state,bin_name,repeat,update_receipt,probe_receipt):
    return dict(workflow=base.signature(cfg),state=state,bin=bin_name,repeat=repeat,
        update=update_receipt,probe=probe_receipt)


def verify_cell(path,protocol):
    if not Path(path).exists():return None
    item = json.loads(Path(path).read_bytes())
    if (item.get('status') != 'COMPLETE' or item.get('protocol') != protocol
            or item.get('signature') != base.signature(protocol)
            or item.get('result_sha256') != base.signature(item.get('result'))):
        raise ValueError('Stale or changed diagnostic cell: '+str(path))
    validate_result(item['result'])
    return item


def fixture_pair(arrays,bin_name,repeat):
    update,ur = fixtures.make_batches(arrays,bin_name,repeat,'update')
    probe,pr = fixtures.make_batches(arrays,bin_name,repeat,'probe')
    if set(ur['original_ids']) & set(pr['original_ids']):
        raise ValueError('Update and probe share original images')
    return update,probe,ur,pr


def execute(root,run,cfg,arrays,device='cuda'):
    directory = run/'cells'
    directory.mkdir(exist_ok=True)
    model = teacher = opt = None
    current = None
    try:
        for state,bin_name,repeat in cells():
            update,probe,ur,pr = fixture_pair(arrays,bin_name,repeat)
            protocol = cell_protocol(cfg,state,bin_name,repeat,ur,pr)
            path = directory/cell_name(state,bin_name,repeat)
            if verify_cell(path,protocol):
                print('[skip] verified',path.name,flush=True)
                continue
            if state != current:
                model=teacher=opt=None
                gc.collect()
                if str(device).startswith('cuda'):torch.cuda.empty_cache()
                print('[load]',state,flush=True)
                model,teacher,opt = inputs.load_state(root,state,cfg['inputs'],device)
                current = state
            print('[diagnostic]',state,bin_name,'batch',repeat,flush=True)
            with base.attention_context(device):
                result = validate_result(core.diagnose(model,teacher,opt,update,probe))
            inputs.verify_unchanged(root,cfg['inputs'])
            base.atomic_json(path,dict(status='COMPLETE',protocol=protocol,signature=base.signature(protocol),
                result_sha256=base.signature(result),result=result))
            print('[done]',path.name,flush=True)
    finally:
        model=teacher=opt=None
        gc.collect()
        if str(device).startswith('cuda'):torch.cuda.empty_cache()


def flatten(value,prefix=''):
    if isinstance(value,dict):
        for name,item in value.items():yield from flatten(item,prefix+'.'+name if prefix else name)
    elif isinstance(value,(int,float)) and not isinstance(value,bool):
        yield prefix,value


def summary(root,run,cfg,arrays,status,error=None):
    rows=[];records=[]
    for state,bin_name,repeat in cells():
        _,_,ur,pr = fixture_pair(arrays,bin_name,repeat)
        protocol = cell_protocol(cfg,state,bin_name,repeat,ur,pr)
        path = run/'cells'/cell_name(state,bin_name,repeat)
        item = verify_cell(path,protocol)
        if item:
            records.append(dict(path=path.relative_to(run).as_posix(),sha256=base.sha256(path),
                state=state,bin=bin_name,repeat=repeat))
            rows.extend(dict(state=state,bin=bin_name,repeat=repeat,quantity=k,value=v)
                        for k,v in flatten(item['result']))
    if status == 'COMPLETE' and len(records) != len(cells()):
        raise ValueError('Cannot claim completion with missing diagnostic cells')
    csv_path = run/'summary.csv'
    temp = csv_path.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=('state','bin','repeat','quantity','value'))
        writer.writeheader();writer.writerows(rows)
    temp.replace(csv_path)
    return dict(status=status,error=error,workflow_signature=base.signature(cfg),completed_cells=len(records),
        expected_cells=len(cells()),cells=records,csv_sha256=base.sha256(csv_path),
        scope=cfg['policy'],probe_scope=cfg['probe_scope'],limits=cfg['limits'])


def collect(root,run,cfg,arrays,status,error=None):
    value=summary(root,run,cfg,arrays,status,error)
    base.atomic_json(run/'SUMMARY.json',value)
    target=root/'results'/(PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    temp=target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as tar:
        for path in sorted(run.rglob('*')):
            if path.is_file() and path.suffix in ('.json','.csv'):
                inputs.source50k._inside(path,run)
                tar.add(path,arcname='run/'+path.relative_to(run).as_posix())
        bound=inputs.expected()
        for name,digest in bound['files'].items():
            path=inputs.source50k._safe(root,name)
            if base.sha256(path)!=digest:raise ValueError('Reference changed during collection')
            tar.add(path,arcname='reference/'+name)
        for name,digest in cfg['sources'].items():
            path=inputs.source50k._safe(root,name)
            if base.sha256(path)!=digest:raise ValueError('Code changed during collection')
            tar.add(path,arcname='source/'+name)
    temp.replace(target)
    latest=root/'results'/(PREFIX+'_LATEST.json')
    base.atomic_json(latest,dict(status=status,archive=str(target),run=str(run),
        policy='Download evidence only; source weights/Adam/cache untouched; no new large weights or samples'))
    print('[status]',status,flush=True)
    print('[download]',target,flush=True)
    print('[download]',latest,flush=True)
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('precheck','run','collect'),default='run')
    parser.add_argument('--run-key',default=KEY)
    args=parser.parse_args()
    validate_run_key(args.run_key)
    run=inputs.source50k._inside(ROOT/'results'/args.run_key,ROOT/'results')
    run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    base.seed_all(fixtures.SEED)
    with original.lock(run):
        cfg,arrays=configure()
        original.check_cfg(run,cfg)
        try:
            if args.phase=='run':
                if not torch.cuda.is_available():raise RuntimeError('Server GPU required; use CPU tests locally')
                execute(ROOT,run,cfg,arrays)
            inputs.verify_unchanged(ROOT,cfg['inputs'],full=True)
            if sources()!=cfg['sources']:raise ValueError('Code changed during diagnostics')
            count=sum((run/'cells'/cell_name(*cell)).exists() for cell in cells())
            status='COMPLETE' if count==len(cells()) else 'PRECHECK_COMPLETE' if args.phase=='precheck' else 'INCOMPLETE'
            collect(ROOT,run,cfg,arrays,status)
        except Exception:
            error=traceback.format_exc()
            try:collect(ROOT,run,cfg,arrays,'FAILED_RETAINED',error)
            except Exception:
                base.atomic_json(run/'FAILURE.json',dict(status='FAILED_RETAINED',error=error,
                    collection_error=traceback.format_exc(),source_policy='all original files retained'))
            raise
    return 0


if __name__=='__main__':
    raise SystemExit(main())
