"""Offline three-arm CIFAR-10 scratch20K workflow with fixed milestone evaluation."""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONHASHSEED','0')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import copy
import datetime
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.cifar10_sra_scratch20k import protocol as p, data, core, training, evaluate as ev
from experiments.sra_official_pilot import run as helpers

HERE = Path(__file__).resolve().parent
NEW_FILES = (
    'experiments/cifar10_sra_scratch20k/protocol.py',
    'experiments/cifar10_sra_scratch20k/core.py',
    'experiments/cifar10_sra_scratch20k/training.py',
    'experiments/cifar10_sra_scratch20k/data.py',
    'experiments/cifar10_sra_scratch20k/evaluate.py',
    'experiments/cifar10_sra_scratch20k/run.py',
    'experiments/cifar10_sra_scratch20k/README.md',
    'experiments/cifar10_sra_scratch20k/requirements.txt',
    'experiments/cifar10_sra_scratch20k/PROJECT_SOURCES.json',
    'scripts/prepare_cifar10_sra_scratch20k_data.py',
    'scripts/build_cifar10_sra_scratch20k_upload.py',
    'scripts/cifar10_sra_scratch20k/slurm_cifar10_sra_scratch20k.sh',
    'scripts/cifar10_sra_scratch20k/submit_cifar10_sra_scratch20k.sh',
    'tests/test_cifar10_sra_scratch20k_core.py',
    'tests/test_cifar10_sra_scratch20k_data.py',
    'tests/test_cifar10_sra_scratch20k_evaluate.py',
    'tests/test_cifar10_sra_scratch20k_workflow.py',
)


def sources():
    old = json.loads((HERE/'PROJECT_SOURCES.json').read_bytes())['project_sources']
    for name,digest in old.items():
        if p.sha256(ROOT/name) != digest:
            raise ValueError('Immutable existing source changed: '+name)
    return {name:p.sha256(ROOT/name) for name in sorted(set(old)|set(NEW_FILES))}


def make_config(receipt,assets,source_files):
    return dict(version=p.KEY,origin_step=0,steps=p.STEPS,seed=0,
        conditions=list(p.CONDITIONS),milestones=list(p.MILESTONES),model=copy.deepcopy(p.MODEL),
        training=copy.deepcopy(p.TRAIN),evaluation=copy.deepcopy(p.EVALUATION),
        data=copy.deepcopy(receipt),evaluation_inputs=copy.deepcopy(assets),sources=copy.deepcopy(source_files),
        initialization='same random seed0 for all three native RGB SiT-S/2 students; no pretrained weights or inherited Adam',
        scope='CIFAR10 RGB pixel-space scratch comparison, not original ImageNet SRA reproduction',
        comparison='Same initialization/data/global updates/backbone and headLR; SRA cosine versus residual Smooth-L1 differs in target AND criterion',
        primary='Same-progress raw FID at20K; EMA curves5K/10K/20K and all FID/sFID/IS retained',
        reference='All50000 training RGB images, not CIFAR test set or Places365 reference',
        storage='Keep5K/10K/20K checkpoints, complete latest/Adam/RNG/matrices, samples and reference statistics; no cleanup')


def configure():
    _,_,receipt = data.inspect(ROOT)
    _,_,assets = ev.inputs(ROOT)
    return make_config(receipt,assets,sources())


def validate_key(key):
    if not isinstance(key,str) or len(key)>96 or not re.fullmatch(re.escape(p.KEY)+r'(?:_[A-Za-z0-9_-]+)?',key):
        raise ValueError('Use the new CIFAR scratch run key or a path-safe _suffix')


def check_config(run,cfg):
    path = run/'PROTOCOL.json'
    if path.exists() and json.loads(path.read_bytes()) != cfg:
        raise ValueError('Existing scratch run has different protocol; no overwrite or silent reuse')
    p.atomic_json(path,cfg)


def call(command):
    print('[command]',subprocess.list2cmdline([str(x) for x in command]),flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    subprocess.run([str(x) for x in command],cwd=ROOT,env=env,check=True)


def smoke(run,cfg,images,labels):
    folder = p.inside(run/'smoke',run)
    folder.mkdir(exist_ok=True)
    for condition in p.CONDITIONS:
        path = folder/(condition+'.json')
        if path.exists():
            value = json.loads(path.read_bytes())
            if (value.get('status') != 'PASS' or value.get('workflow') != p.signature(cfg)
                    or value.get('condition') != condition):
                raise ValueError('Stale or invalid scratch GPU smoke')
            continue
        # Each disposable full-size probe is a separate process. Production
        # reinitializes all model/Adam/RNG/sampler state and never loads a probe.
        call([sys.executable,HERE/'run.py','--phase','smoke-worker','--run-key',run.name,'--condition',condition])
        value = json.loads(path.read_bytes())
        if (value.get('status') != 'PASS' or value.get('workflow') != p.signature(cfg)
                or value.get('condition') != condition):
            raise ValueError('Scratch smoke did not create its signed receipt')
    ev.smoke_metrics(ROOT,cfg)
    p.atomic_json(folder/'COMPLETE.json',dict(status='PASS',workflow=p.signature(cfg),
        receipts={c:p.sha256(folder/(c+'.json')) for c in p.CONDITIONS},
        note='Three disposable two-update RGB/aux-gradient probes plus offline Inception smoke; no timing benchmark'))


def require_smoke(run,cfg):
    value = json.loads((run/'smoke/COMPLETE.json').read_bytes())
    if value.get('status') != 'PASS' or value.get('workflow') != p.signature(cfg):
        raise ValueError('Missing or changed scratch GPU smoke; do not copy old PASS')
    receipts = value.get('receipts')
    if not isinstance(receipts,dict) or set(receipts)!=set(p.CONDITIONS):
        raise ValueError('Missing or changed per-condition smoke bindings')
    for condition in p.CONDITIONS:
        path = run/'smoke'/(condition+'.json')
        child = json.loads(path.read_bytes())
        if (child.get('condition')!=condition or child.get('status')!='PASS'
                or child.get('workflow')!=p.signature(cfg) or p.sha256(path)!=receipts[condition]):
            raise ValueError('Missing or changed per-condition smoke receipt')


def execute(run,cfg,step,phase,images,labels):
    if step not in p.MILESTONES or phase not in ('train','eval'):
        raise ValueError('Choose a fixed milestone and train/eval phase')
    if phase == 'train':
        ev.preflight(ROOT,cfg)
        smoke(run,cfg,images,labels)
        require_smoke(run,cfg)
        os.environ['CIFAR_SCRATCH_PARENT'] = str(os.getpid())
        for condition in p.CONDITIONS:
            call([sys.executable,HERE/'run.py','--phase','train-worker','--run-key',run.name,
                  '--step',step,'--condition',condition])
    else:
        require_smoke(run,cfg)
    # An evaluation milestone is meaningful only after all three matched arms
    # have exported their corresponding complete checkpoint.
    for condition in p.CONDITIONS:
        training.verify_checkpoint(run,cfg,condition,step)
    if phase == 'eval':
        for _,condition,weights in p.evaluation_cases(step):
            ev.evaluate(ROOT,run,cfg,condition,step,weights)


def summary(run,cfg,error=None):
    metrics,deltas,complete,trained = {},{},[],[]
    for step in p.MILESTONES:
        for condition in p.CONDITIONS:
            sidecar = run/condition/'train'/f'checkpoint_{step:07d}.json'
            if sidecar.exists():
                training.verify_checkpoint(run,cfg,condition,step)
                trained.append([step,condition])
        for _,condition,weights in p.evaluation_cases(step):
            path = ev.done_path(run,condition,step,weights)
            if not path.exists():
                continue
            done = ev.verified(ROOT,run,cfg,condition,step,weights)
            if done is None:
                raise ValueError('An existing evaluation receipt failed validation')
            value = json.loads(Path(done['metrics']).read_bytes())
            metrics[f'{step}/{condition}/{weights}'] = value
            complete.append([step,condition,weights])
        for weights in (('ema',) if step<p.STEPS else ('model','ema')):
            baseline = metrics.get(f'{step}/baseline/{weights}')
            if baseline is None:
                continue
            for condition in ('sra','residual_top64'):
                value = metrics.get(f'{step}/{condition}/{weights}')
                if value is not None:
                    deltas[f'{step}/{condition}_minus_baseline/{weights}'] = {
                        m:value[m]-baseline[m] for m in ('fid','sfid','inception_score')}
    status = ('FAILED_RETAINED' if error else 'COMPLETE' if len(complete)==12
              else 'TRAINING_COMPLETE' if len(trained)==9 else 'INCOMPLETE')
    return dict(status=status,error=error,workflow=p.signature(cfg),steps=p.STEPS,
        milestones=list(p.MILESTONES),trained=trained,completed_evaluations=complete,
        evaluation_plan=p.evaluation_cases(),metrics=metrics,deltas=deltas,
        data=cfg['data'],evaluation_inputs=cfg['evaluation_inputs'],
        scope=cfg['scope'],comparison=cfg['comparison'],primary=cfg['primary'])


def collect(run,cfg,error=None):
    value = summary(run,cfg,error)
    p.atomic_json(run/'SUMMARY.json',value)
    target = ROOT/'results'/(p.PREFIX+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.tar.gz')
    included = set()
    with tarfile.open(target.with_suffix('.tmp'),'w:gz') as archive:
        for path in sorted(run.rglob('*.json')):
            p.inside(path,run)
            name = 'run/'+path.relative_to(run).as_posix()
            if name in included:
                raise ValueError('Duplicate evidence file')
            archive.add(path,arcname=name)
            included.add(name)
        for name,digest in cfg['sources'].items():
            if p.sha256(ROOT/name) != digest:
                raise ValueError('Source changed during collection: '+name)
            archive.add(ROOT/name,arcname='source/'+name)
    target.with_suffix('.tmp').replace(target)
    p.atomic_json(ROOT/'results'/(p.PREFIX+'_LATEST.json'),dict(status=value['status'],archive=str(target),
        run=str(run),policy='All weights, optimizer/RNG, matrices, samples and reference cache retained; no cleanup'))
    print('[status]',value['status'],flush=True)
    print('[download]',target,flush=True)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('precheck','train','eval','collect','all','train-worker','smoke-worker'),default='precheck')
    parser.add_argument('--run-key',default=p.KEY)
    parser.add_argument('--step',type=int,choices=p.MILESTONES,default=5000)
    parser.add_argument('--condition',choices=p.CONDITIONS)
    args = parser.parse_args()
    validate_key(args.run_key)
    worker = args.phase in ('train-worker','smoke-worker')
    if worker and (args.condition is None or os.environ.get('CIFAR_SCRATCH_PARENT') != str(os.getppid())):
        raise ValueError('Worker requires its locked parent and a condition')
    if not worker and args.condition is not None:
        raise ValueError('--condition is reserved for a worker')
    if args.phase == 'precheck':
        data.prepare(ROOT)
        cfg = configure()
        ev.preflight(ROOT,cfg)
        print(json.dumps(dict(status='READY_FOR_SLURM',model=cfg['model'],training=cfg['training'],
            evaluation_plan=p.evaluation_cases(),data=cfg['data']),indent=2),flush=True)
        return 0
    if not core.torch.cuda.is_available():
        raise RuntimeError('Training/evaluation phases require the server GPU; use CPU tests locally')
    core.torch.set_num_threads(min(4,os.cpu_count() or 1))
    run = p.inside(ROOT/'results'/args.run_key,ROOT/'results')
    run.mkdir(parents=True,exist_ok=True)
    with (helpers.null_lock() if worker else helpers.lock(run)):
        cfg = configure()
        check_config(run,cfg)
        p.atomic_json(run/f'ENV_{args.phase}_{args.step}_{args.condition or "parent"}.json',helpers.environment())
        images,labels,receipt = data.inspect(ROOT)
        if receipt != cfg['data']:
            raise ValueError('CIFAR data identity changed')
        if worker:
            if args.phase == 'smoke-worker':
                value = core.smoke(args.condition,images,labels,device='cuda',model_config=cfg['model'])
                value.update(workflow=p.signature(cfg))
                p.atomic_json(run/'smoke'/(args.condition+'.json'),value)
            else:
                require_smoke(run,cfg)
                training.train(run,cfg,args.condition,images,labels,args.step,device='cuda')
            if configure() != cfg:
                raise ValueError('Inputs or code changed during scratch worker')
            return 0
        os.environ['CIFAR_SCRATCH_PARENT'] = str(os.getpid())
        try:
            if args.phase == 'all':
                for step in p.MILESTONES:
                    execute(run,cfg,step,'train',images,labels)
                    execute(run,cfg,step,'eval',images,labels)
            elif args.phase in ('train','eval'):
                execute(run,cfg,args.step,args.phase,images,labels)
            if configure() != cfg:
                raise ValueError('Scratch workflow inputs or code changed')
            collect(run,cfg)
        except Exception:
            error = traceback.format_exc()
            try:
                collect(run,cfg,error)
            except Exception:
                p.atomic_json(run/'FAILURE.json',dict(status='FAILED_RETAINED',error=error,
                    collection_error=traceback.format_exc(),policy='All states retained; no cleanup'))
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
