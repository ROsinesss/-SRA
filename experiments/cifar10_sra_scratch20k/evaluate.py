"""Offline RGB Heun sampling and ADM metrics; no VAE or Places reference.

TensorFlow is imported only by the isolated metrics worker. Reference moments
are computed from the actual CIFAR training images, never from sample features.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.cifar10_sra_scratch20k import protocol as p

EVALUATOR = 'scripts/disploss_official_sit/eval_adm_fid_official.py'
ENTRY = 'experiments/cifar10_sra_scratch20k/evaluate.py'
METRICS = ('fid', 'sfid', 'inception_score')


def validate_case(condition, step, weights):
    if (condition not in p.CONDITIONS or isinstance(step, bool)
            or not isinstance(step, int) or (step,condition,weights) not in p.evaluation_cases()):
        raise ValueError('Only EMA5K/10K and explicit raw/EMA20K evaluation are allowed')


def inputs(root, cfg=None):
    root = Path(root).resolve()
    options = copy.deepcopy(p.EVALUATION if cfg is None else cfg.get('evaluation'))
    if options != p.EVALUATION:
        raise ValueError('CIFAR sampling/evaluation configuration changed')
    paths = {key:p.inside(root/options[key],root) for key in ('graph','reference')}
    for key,path in paths.items():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError('Missing offline CIFAR evaluation '+key+': '+str(path))
    receipts = {key:dict(path=str(path),bytes=path.stat().st_size,sha256=p.sha256(path))
                for key,path in paths.items()}
    return options,paths,receipts


def preflight(root, cfg=None):
    options,paths,receipts = inputs(root,cfg)
    sample_info(paths['reference'],50000)
    # Do not import TensorFlow or allocate GPU state in the training process.
    return dict(status='OFFLINE_INPUTS_OK',evaluation=options,input_receipts=receipts)


def smoke_metrics(root,cfg=None):
    """Two synthetic RGB images exercise real offline TF graph in a child.

    This is an import/API/feature-shape check, not a timing benchmark or FID.
    """
    _,paths,receipts = inputs(root,cfg)
    program = '''import sys,numpy as np
from experiments.cifar10_sra_scratch20k.evaluate import _load_adm
adm=_load_adm(sys.argv[1]); adm.tf.disable_eager_execution()
config=adm.tf.ConfigProto(allow_soft_placement=True)
config.gpu_options.allow_growth=True
with adm.tf.Session(config=config) as session:
    evaluator=adm.Evaluator(session,__import__('pathlib').Path(sys.argv[2]),batch_size=2)
    images=np.stack([np.zeros((32,32,3),dtype=np.uint8),np.full((32,32,3),255,dtype=np.uint8)])
    acts=evaluator.compute_activations([images])
    assert acts[0].shape==(2,2048) and acts[1].shape[0]==2
    assert all(np.isfinite(a).all() for a in acts)
print('[metrics smoke] actual offline RGB32 feature extraction PASS; no FID or throughput measurement')
'''
    _call(root,[sys.executable,'-c',program,Path(root).resolve(),paths['graph']])
    return dict(status='PASS',scope='Two-image offline TF feature smoke, not FID/timing',input_receipts=receipts)


def contract(root, run, cfg, condition, step, weights):
    from experiments.cifar10_sra_scratch20k import data,training
    validate_case(condition,step,weights)
    root,run = Path(root).resolve(),Path(run).resolve()
    p.inside(run,root/'results')
    options,paths,receipts = inputs(root,cfg)
    if cfg.get('evaluation_inputs') != receipts:
        raise ValueError('CIFAR reference or offline Inception graph changed')
    if data.inspect(root)[2] != cfg.get('data'):
        raise ValueError('CIFAR training data identity changed')
    sources = cfg.get('sources')
    if not isinstance(sources,dict) or ENTRY not in sources or EVALUATOR not in sources:
        raise ValueError('Missing sampling or metric implementation identity')
    for name,digest in sources.items():
        if p.sha256(p.inside(root/name,root)) != digest:
            raise ValueError('Evaluation source changed: '+name)
    sidecar,checkpoint = training.verify_checkpoint(run,cfg,condition,step)
    metadata_path = p.inside(run/condition/'train/metadata.json',run)
    metadata = json.loads(metadata_path.read_bytes())
    train_sig = p.signature(training.training_protocol(cfg,condition))
    if metadata['signature'] != train_sig or sidecar['signature'] != train_sig:
        raise ValueError('CIFAR snapshot training signature changed')
    value = dict(version=1,workflow_signature=p.signature(cfg),train_signature=train_sig,
        condition=condition,step=step,weights=weights,model=copy.deepcopy(cfg['model']),
        initialization=metadata['initialization'],
        checkpoint=dict(path=str(checkpoint),bytes=checkpoint.stat().st_size,sha256=p.sha256(checkpoint)),
        metadata=dict(path=str(metadata_path),sha256=p.sha256(metadata_path)),
        evaluation=options,input_receipts=receipts,data=cfg['data'],sources=copy.deepcopy(sources),
        clock='native r=0 Gaussian noise -> r=1 RGB data; positive native velocity',
        reference_policy='Actual CIFAR10 train50000 moments, computed independently of generated samples')
    return checkpoint,options,paths,value


def sample_info(path, samples):
    """Check full NPZ shape/size metadata; SHA is bound separately by DONE."""
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ['arr_0.npy']:
            raise ValueError('Expected exactly one ADM arr_0 sample array')
        item = archive.getinfo('arr_0.npy')
        with archive.open(item) as stream:
            version = np.lib.format.read_magic(stream)
            reader = {(1,0):np.lib.format.read_array_header_1_0,
                      (2,0):np.lib.format.read_array_header_2_0}.get(version)
            if reader is None:
                raise ValueError('Unsupported NPZ array header')
            shape,fortran,dtype = reader(stream)
            header = stream.tell()
        if shape != (samples,32,32,3) or fortran or dtype != np.dtype('uint8'):
            raise ValueError('Expected CIFAR RGB uint8[N,32,32,3], not latent/VAE images')
        if item.file_size != header+math.prod(shape):
            raise ValueError('Sample payload length differs from NPY header')
        return dict(shape=list(shape),dtype=str(dtype),bytes=path.stat().st_size,
                    npy_bytes=item.file_size,crc32=item.CRC)


def velocity(model,x,r,labels,cfg_scale=1.5,classes=10):
    import torch
    time = torch.full((len(x),),float(r),dtype=torch.float32,device=x.device)
    if cfg_scale == 1.:
        value = model(x,time,labels,ad=3)[0]
    else:
        null = torch.full_like(labels,classes)
        value = model(torch.cat((x,x)),torch.cat((time,time)),torch.cat((labels,null)),ad=3)[0]
        cond,uncond = value.chunk(2)
        value = uncond+cfg_scale*(cond-uncond)
    if value.shape != x.shape or x.shape[1] != 3 or not bool(torch.isfinite(value).all()):
        raise ValueError('CIFAR velocity must be finite three-channel RGB')
    return value


def heun(model,noise,labels,steps=250,cfg_scale=1.5):
    """All intervals use Heun, including the well-defined terminal r=1 point."""
    import torch
    if isinstance(steps,bool) or not isinstance(steps,int) or steps<1:
        raise ValueError('Positive integer ODE steps required')
    x = noise.clone()
    with torch.no_grad():
        for i in range(steps):
            left,right = i/steps,(i+1)/steps
            dt = right-left
            a = velocity(model,x,left,labels,cfg_scale)
            proposal = x+dt*a
            b = velocity(model,proposal,right,labels,cfg_scale)
            x = x+(.5*dt)*(a+b)
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError('Nonfinite RGB ODE endpoint')
    return x


def rgb_uint8(image):
    if image.ndim != 4 or image.shape[1:] != (3,32,32):
        raise ValueError('Expected NCHW RGB32 output')
    return ((image.detach().float().clamp(-1,1)+1)*127.5).round().to(
        dtype=__import__('torch').uint8).permute(0,2,3,1).contiguous().cpu().numpy()


def generate(model,options,device):
    """One dedicated RNG stream, stable across conditions and snapshots."""
    import torch
    count,batch = options['samples'],options['batch']
    generator = torch.Generator(device=device).manual_seed(options['sample_seed'])
    images,labels_all = [],[]
    for start in range(0,count,batch):
        n = min(batch,count-start)
        labels = torch.arange(start,start+n,device=device,dtype=torch.int64)%10
        noise = torch.randn((n,3,32,32),device=device,dtype=torch.float32,generator=generator)
        image = heun(model,noise,labels,options['steps'],options['cfg'])
        images.append(rgb_uint8(image))
        labels_all.extend(labels.cpu().tolist())
        print('[sample]',start+n,'/',count,flush=True)
    return np.concatenate(images),np.bincount(labels_all,minlength=10).tolist()


def sample_worker(root,protocol_path,out):
    import torch
    from experiments.cifar10_sra_scratch20k import core
    root = Path(root).resolve()
    value = json.loads(Path(protocol_path).read_bytes())
    validate_case(value['condition'],value['step'],value['weights'])
    if value['evaluation'] != p.EVALUATION:
        raise ValueError('Worker evaluation settings changed')
    checkpoint = p.inside(Path(value['checkpoint']['path']),root/'results')
    if p.sha256(checkpoint) != value['checkpoint']['sha256']:
        raise ValueError('Selected milestone checkpoint changed')
    if not torch.cuda.is_available():
        raise RuntimeError('Production RGB sampling requires server CUDA')
    core.base.seed_all(0)
    model = core.make_model('cuda',**core.model_kwargs(value['model'])).eval().requires_grad_(False)
    payload = torch.load(checkpoint,map_location='cpu',weights_only=False)
    if (payload.get('training_signature') != value['train_signature']
            or payload.get('step') != value['step'] or payload.get('condition') != value['condition']
            or payload.get('initialization') != value['initialization']):
        raise ValueError('Snapshot payload does not match selected training contract')
    state = payload[value['weights']]
    if not state or not all(torch.is_tensor(v) and bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError('Missing/nonfinite explicit raw or EMA weights')
    model.load_state_dict(state,strict=True)
    del state,payload
    gc.collect()
    with core.base.attention_context('cuda'):
        images,counts = generate(model,value['evaluation'],'cuda')
    out = p.inside(Path(out),root/'results')
    with out.open('wb') as stream:
        np.savez(stream,images)
    p.atomic_json(out.with_suffix('.json'),dict(protocol_signature=p.signature(value),
        samples=len(images),shape=list(images.shape),dtype=str(images.dtype),
        label_counts=counts,clock=value['clock'],evaluation=value['evaluation']))


def _load_adm(root):
    spec = importlib.util.spec_from_file_location('cifar_scratch_offline_adm',Path(root)/EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_contract(root,receipts):
    root = Path(root)
    return dict(version=1,reference=receipts['reference'],graph=receipts['graph'],
        evaluator_sha256=p.sha256(root/EVALUATOR),adapter_sha256=p.sha256(root/ENTRY),
        count=50000,shape=[50000,32,32,3],dtype='uint8',
        scope='Moments extracted from actual train50000 RGB reference, never sample activations')


def _statistics_arrays(evaluator,activations):
    pool,spatial = (evaluator.compute_statistics(a) for a in activations)
    return dict(mu=pool.mu,sigma=pool.sigma,mu_s=spatial.mu,sigma_s=spatial.sigma)


def _validate_moments(values):
    if set(values) != {'mu','sigma','mu_s','sigma_s'}:
        raise ValueError('Reference statistics keys changed')
    for suffix in ('','_s'):
        mu,cov = values['mu'+suffix],values['sigma'+suffix]
        if (mu.ndim!=1 or cov.shape!=(len(mu),len(mu))
                or not np.isfinite(mu).all() or not np.isfinite(cov).all()):
            raise ValueError('Nonfinite or wrong-shape reference moments')


def reference_statistics(root,receipts,evaluator):
    """Cache real-reference moments with strict source and asset binding."""
    root = Path(root)
    value = reference_contract(root,receipts)
    identity = p.signature(value)
    folder = p.inside(root/'data/cifar10_sra_scratch20k',root/'data')
    cache = folder/('adm_reference_stats_'+identity[:20]+'.npz')
    done_path = cache.with_suffix('.json')
    if cache.exists() or done_path.exists():
        if not cache.is_file() or not done_path.is_file():
            raise ValueError('Incomplete reference cache; preserve it for inspection before retrying')
        done = json.loads(done_path.read_bytes())
        if done['protocol'] != value or done['signature'] != identity or done['sha256'] != p.sha256(cache):
            raise ValueError('Reference statistics cache identity changed')
        with np.load(cache,allow_pickle=False) as obj:
            values = {k:obj[k] for k in obj.files}
        _validate_moments(values)
        return values,dict(path=str(cache),sha256=done['sha256'],signature=identity,protocol=value)
    sample_info(Path(receipts['reference']['path']),50000)
    # Important: the legacy ADM CLI assumes a precomputed reference. Calling
    # read_statistics(raw_reference, sample_acts) would yield self-FID≈0.
    acts = evaluator.read_activations(receipts['reference']['path'])
    if acts[0].shape[0] != 50000 or acts[1].shape[0] != 50000:
        raise ValueError('Actual training reference features must contain50000 images')
    values = _statistics_arrays(evaluator,acts)
    _validate_moments(values)
    del acts
    temp = cache.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez(stream,**values)
    temp.replace(cache)
    digest = p.sha256(cache)
    p.atomic_json(done_path,dict(signature=identity,protocol=value,sha256=digest))
    return values,dict(path=str(cache),sha256=digest,signature=identity,protocol=value)


def metrics_worker(root,sample,out,protocol_path):
    root = Path(root).resolve()
    value = json.loads(Path(protocol_path).read_bytes())
    validate_case(value['condition'],value['step'],value['weights'])
    cfg = dict(evaluation=value['evaluation'])
    options,paths,receipts = inputs(root,cfg)
    if receipts != value['input_receipts']:
        raise ValueError('Metrics worker reference or graph changed')
    sample_info(sample,options['samples'])
    sample_digest = p.sha256(sample)
    adm = _load_adm(root)
    adm.tf.disable_eager_execution()
    config = adm.tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    with adm.tf.Session(config=config) as session:
        evaluator = adm.Evaluator(session,paths['graph'],batch_size=32)
        evaluator.warmup()
        reference,cache = reference_statistics(root,receipts,evaluator)
        acts = evaluator.read_activations(str(sample))
        if acts[0].shape[0] != options['samples']:
            raise ValueError('Incorrect generated Inception feature count')
        generated = _statistics_arrays(evaluator,acts)
        result = dict(sample_npz=str(Path(sample).resolve()),sample_sha256=sample_digest,ref_npz=str(paths['reference']),
            inception_graph=str(paths['graph']),num_samples=options['samples'],
            fid=adm.FIDStatistics(generated['mu'],generated['sigma']).frechet_distance(
                adm.FIDStatistics(reference['mu'],reference['sigma'])),
            sfid=adm.FIDStatistics(generated['mu_s'],generated['sigma_s']).frechet_distance(
                adm.FIDStatistics(reference['mu_s'],reference['sigma_s'])),
            inception_score=evaluator.compute_inception_score(acts[0]),fid_note=None,
            reference_cache=cache,evaluation_signature=p.signature(value))
    if not all(math.isfinite(result[k]) for k in METRICS):
        raise ValueError('Nonfinite final CIFAR metrics')
    # Detect changes to assets after feature extraction and sqrtm computation.
    if (inputs(root,cfg)[2] != receipts or p.sha256(sample) != sample_digest
            or p.sha256(Path(cache['path'])) != cache['sha256']):
        raise ValueError('Metrics assets changed during evaluation')
    p.atomic_json(out,result)
    print(json.dumps(result,indent=2),flush=True)


def _call(root,command):
    env = dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
    env['PYTHONPATH'] = str(root)+os.pathsep+env.get('PYTHONPATH','')
    print('[command]',subprocess.list2cmdline([str(v) for v in command]),flush=True)
    subprocess.run([str(v) for v in command],cwd=root,env=env,check=True)


def verified_done(folder,expected):
    path = Path(folder)/'DONE.json'
    if not path.exists():
        return None
    done = json.loads(path.read_bytes())
    if done['signature'] != p.signature(expected) or done['protocol'] != expected:
        raise ValueError('Completed CIFAR evaluation contract changed; no silent reuse')
    sample = p.inside(Path(done['sample_npz']),folder)
    metrics_path = p.inside(Path(done['metrics']),folder)
    if (p.sha256(sample) != done['sample_sha256'] or sample_info(sample,expected['evaluation']['samples']) != done['sample_info']
            or p.sha256(metrics_path) != done['metrics_sha256']):
        raise ValueError('Completed CIFAR evaluation payload changed')
    metrics = json.loads(metrics_path.read_bytes())
    if (metrics['evaluation_signature'] != done['signature']
            or metrics['num_samples'] != expected['evaluation']['samples']
            or metrics['sample_npz'] != str(sample) or metrics.get('fid_note') is not None
            or metrics['sample_sha256'] != done['sample_sha256']
            or not all(math.isfinite(metrics[k]) for k in METRICS)):
        raise ValueError('Missing or invalid completed CIFAR metrics')
    return done


def done_path(run,condition,step,weights):
    validate_case(condition,step,weights)
    return p.inside(Path(run)/condition/'eval'/f'step_{step:07d}'/weights/'DONE.json',run)


def verified(root,run,cfg,condition,step,weights):
    """Read-only completion check; never launches sampling or TF extraction."""
    value = contract(root,run,cfg,condition,step,weights)[-1]
    return verified_done(done_path(run,condition,step,weights).parent,value)


def evaluate(root,run,cfg,condition,step,weights):
    root,run = Path(root).resolve(),Path(run).resolve()
    _,options,_,value = contract(root,run,cfg,condition,step,weights)
    folder = p.inside(run/condition/'eval'/f'step_{step:07d}'/weights,run)
    folder.mkdir(parents=True,exist_ok=True)
    previous = verified_done(folder,value)
    if previous is not None:
        return previous
    attempt = folder/datetime.datetime.now().strftime('attempt_%Y%m%d_%H%M%S_%f')
    attempt.mkdir(exist_ok=False)
    protocol_path = attempt/'evaluation_protocol.json'
    p.atomic_json(protocol_path,value)
    sample,metrics = attempt/'samples.npz',attempt/'adm_metrics.json'
    # Torch model sampling and TensorFlow feature extraction never coexist in
    # one worker's GPU lifetime. Failed attempts remain untouched on retry.
    _call(root,[sys.executable,root/ENTRY,'--sample-worker','--root',root,
        '--protocol',protocol_path,'--sample',sample])
    info = sample_info(sample,options['samples'])
    sample_digest = p.sha256(sample)
    _call(root,[sys.executable,root/ENTRY,'--metrics-worker','--root',root,
        '--protocol',protocol_path,'--sample',sample,'--out-json',metrics])
    if contract(root,run,cfg,condition,step,weights)[-1] != value:
        raise ValueError('CIFAR evaluation inputs changed while sampling')
    result = json.loads(metrics.read_bytes())
    if (result['evaluation_signature'] != p.signature(value)
            or result.get('sample_sha256') != sample_digest or p.sha256(sample) != sample_digest):
        raise ValueError('Worker metrics belong to another evaluation')
    done = dict(signature=p.signature(value),protocol=value,sample_npz=str(sample),
        sample_sha256=sample_digest,sample_info=info,metrics=str(metrics),metrics_sha256=p.sha256(metrics))
    p.atomic_json(folder/'DONE.json',done)
    print('[done]',condition,step,weights,{k:result[k] for k in METRICS},flush=True)
    return verified_done(folder,value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--sample-worker',action='store_true')
    mode.add_argument('--metrics-worker',action='store_true')
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--sample',type=Path,required=True)
    parser.add_argument('--out-json',type=Path)
    args = parser.parse_args()
    if args.sample_worker:
        sample_worker(args.root,args.protocol,args.sample)
    else:
        if args.out_json is None:
            parser.error('--metrics-worker requires --out-json')
        metrics_worker(args.root,args.sample,args.out_json,args.protocol)


if __name__ == '__main__':
    main()
