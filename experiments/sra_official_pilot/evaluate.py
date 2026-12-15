"""Explicit raw/EMA evaluation contracts for the offline official-SRA pilot."""
from __future__ import annotations

import datetime
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit.geometry_pilot import atomic_json, sha256, signature

DEFAULTS = dict(samples=10000, sample_seed=42, batch=8, vae_batch=1,
    vae_dtype='fp16', steps=250, cfg=1.5, cfg_channels=3, label_mode='cycle',
    config='scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml',
    reference='data/adm/places365_val256_adm_reference.npz',
    graph='data/adm/classify_image_graph_def.pb')
SAMPLE = 'experiments/sra_official_pilot/sample.py'
EVALUATOR = 'scripts/disploss_official_sit/eval_adm_fid_official.py'


def _path(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root)/path


def _inside(path, parent):
    """Reject symlink/escape destinations before writing evidence or weights."""
    path, parent = Path(path), Path(parent).resolve()
    path.resolve().relative_to(parent)
    current = path
    while current != current.parent:
        if current.is_symlink():
            raise ValueError('Symlink path is not allowed: '+str(current))
        if current.resolve() == parent:
            break
        current = current.parent
    return path


def _call(root, command):
    print('[command]', subprocess.list2cmdline([str(v) for v in command]), flush=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root)+os.pathsep+env.get('PYTHONPATH', '')
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    subprocess.run([str(v) for v in command], cwd=root, env=env, check=True)


def inputs(root, config=None):
    """Resolve and receipt every external evaluation asset (no network)."""
    root = Path(root).resolve()
    options = dict(DEFAULTS, **(config or {}))
    paths = {k: _path(root, options[k]) for k in ('config', 'reference', 'graph')}
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError('Missing evaluation '+key+': '+str(path))
    specification = yaml.safe_load(paths['config'].read_text(encoding='utf-8'))
    vae = _path(root, specification['vae']['pretrained'])
    if not vae.is_dir():
        raise FileNotFoundError('Missing local VAE: '+str(vae))
    files = sorted(p for p in vae.rglob('*') if p.is_file()
        and p.suffix in ('.json', '.bin', '.safetensors', '.pt', '.pth'))
    if not any(p.suffix in ('.bin', '.safetensors', '.pt', '.pth') for p in files):
        raise FileNotFoundError('VAE has no local weight files: '+str(vae))
    receipts = {k: dict(path=str(p), bytes=p.stat().st_size, sha256=sha256(p))
                for k, p in paths.items()}
    receipts['vae'] = dict(path=str(vae), files={p.relative_to(vae).as_posix():
        dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in files})
    return options, paths, receipts


def preflight(root, config=None, decode=False):
    """Check evaluation assets and CLI imports before spending training budget."""
    options, paths, receipts = inputs(root, config)
    for entry in (SAMPLE, EVALUATOR):
        _call(root, [sys.executable, entry, '--help'])
    if decode:
        # A separate process releases the VAE/CUDA allocations before training.
        # Use exactly the same local resolver and dtype as the actual sampler.
        program = '''import json, sys, torch
from vae_utils import load_autoencoder_kl
if not torch.cuda.is_available():
    raise RuntimeError('VAE GPU smoke requires CUDA')
device = torch.device('cuda')
vae, resolved = load_autoencoder_kl(sys.argv[1], device=device)
dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[sys.argv[2]]
vae = vae.to(dtype=dtype).eval().requires_grad_(False)
if hasattr(vae, 'enable_slicing'):
    vae.enable_slicing()
with torch.inference_mode():
    image = vae.decode(torch.zeros(1, 4, 32, 32, device=device, dtype=dtype)).sample
if tuple(image.shape) != (1, 3, 256, 256) or not bool(torch.isfinite(image).all()):
    raise RuntimeError('VAE decode shape/nonfinite failure: '+str(image.shape))
print('[vae smoke] '+json.dumps({'resolved': str(resolved), 'dtype': sys.argv[2], 'shape': list(image.shape), 'finite': True}))
'''
        _call(root, [sys.executable, '-c', program, receipts['vae']['path'], options['vae_dtype']])
    return dict(options=options, paths={k: str(p) for k, p in paths.items()},
                input_receipts=receipts, vae_decode_smoke=bool(decode))


def _training(run, arm):
    if arm not in ('baseline', 'sra'):
        raise ValueError('Unknown arm: '+str(arm))
    folder = _inside(Path(run)/'train'/arm, run)
    metadata = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    done = json.loads((folder/'TRAIN_DONE.json').read_text(encoding='utf-8'))
    if signature(metadata['protocol']) != metadata['signature'] or done['signature'] != metadata['signature']:
        raise ValueError('Invalid training completion identity: '+arm)
    checkpoint = folder/'checkpoint_final.pt'
    for name in ('metadata.json', 'checkpoint_final.pt'):
        if name not in done['files'] or sha256(folder/name) != done['files'][name]:
            raise ValueError('Changed/missing completed training artifact: '+name)
    return metadata, checkpoint


def contract(root, run, cfg, arm, weights):
    """Return the full, stable identity used to skip only matching evaluations."""
    if weights not in ('model', 'ema'):
        raise ValueError('Explicit weights must be model or ema')
    metadata, checkpoint = _training(run, arm)
    options, paths, receipts = inputs(root, cfg.get('evaluation'))
    sources = {name: sha256(Path(root)/name) for name in (
        SAMPLE, 'experiments/sra_official_pilot/evaluate.py',
        'experiments/sra_official_pilot/core.py',
        'experiments/sra_numeric_parity/vendor/sit.py',
        'experiments/sra_numeric_parity/vendor/loss.py',
        'experiments/sra_numeric_parity/vendor/train.py',
        'scripts/disploss_paper_repro/sample_adm_npz.py', EVALUATOR,
        'vae_utils.py', 'sitecustomize.py', 'models/__init__.py', 'models/dit.py',
        'utils/__init__.py', 'utils/setup.py', 'utils/metrics.py', 'utils/logger.py')}
    value = dict(workflow_signature=signature(cfg), train_signature=metadata['signature'],
        arm=arm, weights=weights, checkpoint=dict(path=str(checkpoint),
        sha256=sha256(checkpoint), bytes=checkpoint.stat().st_size),
        evaluation=options, input_receipts=receipts, sources=sources,
        time='r noise_to_data, unit unclamped; native official output4',
        sampler='legacy Heun; official native model; first3channel CFG',
        precision='legacy sampler bf16 autocast; VAE '+options['vae_dtype'])
    return checkpoint, options, paths, value


def _sample_info(path, samples):
    """Read NPZ/NPY header metadata only; never materialize a 2GB image array.

    This is a structural existence/size check, not a streamed payload checksum.
    The stored ZIP CRC is compared as metadata; no claim of full re-hashing.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ['arr_0.npy']:
            raise ValueError('Expected one ADM arr_0 array in sample NPZ')
        member = archive.getinfo('arr_0.npy')
        with archive.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            readers = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}
            if version not in readers:
                raise ValueError('Unsupported sample NPY header version')
            shape, fortran, dtype = readers[version](stream)
            header_bytes = stream.tell()
        if shape != (samples, 256, 256, 3) or fortran or dtype != np.dtype('uint8'):
            raise ValueError('Invalid ADM sample shape/order/dtype')
        expected_bytes = header_bytes+math.prod(shape)*dtype.itemsize
        if member.file_size != expected_bytes:
            raise ValueError('Sample NPY payload size does not match header')
        return dict(archive_bytes=path.stat().st_size, shape=list(shape), dtype=str(dtype),
                    npy_bytes=member.file_size, zip_entry_crc32=member.CRC)


def _verified_done(base, expected):
    path = base/'DONE.json'
    if not path.exists():
        return None
    done = json.loads(path.read_text(encoding='utf-8'))
    if done['signature'] != signature(expected) or done['protocol'] != expected:
        raise ValueError('Evaluation contract changed; use another run key')
    sampling = _inside(Path(done['sampling_checkpoint']), base)
    if sha256(sampling) != done['sampling_checkpoint_sha256']:
        raise ValueError('Selected sampling checkpoint changed or is missing')
    sample_npz = _inside(Path(done['sample_npz']), base)
    if _sample_info(sample_npz, expected['evaluation']['samples']) != done['sample_info']:
        raise ValueError('Sample NPZ header/size metadata changed')
    metrics_path = _inside(Path(done['metrics']), base)
    if sha256(metrics_path) != done['metrics_sha256']:
        raise ValueError('Completed evaluation metrics changed')
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    if metrics['num_samples'] != expected['evaluation']['samples'] or not all(
            math.isfinite(metrics[k]) for k in ('fid', 'sfid', 'inception_score')):
        raise ValueError('Invalid completed metrics')
    return done


def evaluate(root, run, cfg, arm, weights):
    """Evaluate one arm/weight pair and return verified DONE (not metric dict).

    DONE contains absolute ``metrics``, its hash, and the full protocol. Each
    failed/interrupted attempt is retained; retry starts sampling from scratch.
    """
    root, run = Path(root).resolve(), Path(run).resolve()
    _inside(run, root/'results')
    checkpoint, options, paths, value = contract(root, run, cfg, arm, weights)
    base = _inside(run/'eval'/arm/weights, run)
    base.mkdir(parents=True, exist_ok=True)
    verified = _verified_done(base, value)
    if verified is not None:
        print('[skip] verified evaluation', arm, weights, flush=True)
        return verified
    attempt = base/datetime.datetime.now().strftime('attempt_%Y%m%d_%H%M%S_%f')
    attempt.mkdir(exist_ok=False)
    atomic_json(attempt/'evaluation_protocol.json', value)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload.get('signature') != value['train_signature']:
        raise ValueError('Checkpoint signature differs from training receipt')
    state = payload[weights]
    if not state or not all(torch.is_tensor(v) and bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError('Invalid/nonfinite selected sampling weights')
    sampling = attempt/('sampling_'+weights+'.pt')
    temp = sampling.with_suffix('.tmp')
    torch.save(dict(model=state), temp)
    temp.replace(sampling)  # ONLY model; old loader cannot silently choose ema.
    del state, payload
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tag = f'{arm}_{weights}_n{options["samples"]}_s{options["sample_seed"]}'
    _call(root, [sys.executable, SAMPLE, '--config', paths['config'], '--ckpt', sampling,
        '--out_root', attempt, '--tag', tag, '--num_samples', options['samples'],
        '--batch_size', options['batch'], '--vae_batch_size', options['vae_batch'],
        '--vae_dtype', options['vae_dtype'], '--seed', options['sample_seed'],
        '--label_mode', options['label_mode'], '--sampler', 'heun', '--num_steps', options['steps'],
        '--cfg_scale', options['cfg'], '--cfg_channels', options['cfg_channels'],
        '--official_time', '--forward_time', '--skip_fid', '--strict'])
    sample_npz = attempt/f'samples_{tag}.npz'
    sample_info = _sample_info(sample_npz, options['samples'])
    metrics_path = attempt/'adm_metrics.json'
    _call(root, [sys.executable, EVALUATOR, '--sample_npz', sample_npz,
        '--ref_npz', paths['reference'], '--inception_graph', paths['graph'],
        '--out_json', metrics_path, '--batch_size', 1])
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    if metrics['num_samples'] != options['samples'] or not all(
            math.isfinite(metrics[k]) for k in ('fid', 'sfid', 'inception_score')):
        raise ValueError('Nonfinite metrics or incorrect ADM sample count')
    # Detect mid-run file/state changes before issuing a reusable completion mark.
    if contract(root, run, cfg, arm, weights)[-1] != value:
        raise ValueError('Evaluation sources or inputs changed while sampling')
    done = dict(signature=signature(value), protocol=value, metrics=str(metrics_path),
        metrics_sha256=sha256(metrics_path), sample_npz=str(sample_npz),
        sample_info=sample_info,
        sampling_checkpoint=str(sampling), sampling_checkpoint_sha256=sha256(sampling),
        labels='sample i has Places365 label i % 365; --label_mode cycle')
    atomic_json(base/'DONE.json', done)
    print('[done] evaluation', arm, weights, metrics, flush=True)
    return _verified_done(base, value)
