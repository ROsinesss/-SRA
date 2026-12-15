"""Sequential single-GPU pilot stages. Invoked by the Slurm script."""
from __future__ import annotations
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tarfile
import yaml
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit.geometry_pilot import atomic_json, load_paired, sha256, signature


def call(cmd, root):
    print('[command]', subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
    subprocess.run([str(x) for x in cmd], cwd=root, env=env, check=True)


def export_sampling_weights(checkpoint, output, weights):
    """Legacy sampler prefers EMA. Export ONLY the explicitly chosen state."""
    if weights not in ('model', 'ema'):
        raise ValueError('Unknown sampling weights')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload[weights]
    if not state or not all(torch.is_tensor(v) and torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid/nonfinite sampling state')
    temp = output.with_suffix('.tmp')
    torch.save({'model': state}, temp)
    temp.replace(output)


def preflight_evaluation(root):
    """Fail on missing downstream dependencies BEFORE spending hours training."""
    config = root / 'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml'
    vae = Path(yaml.safe_load(config.read_text())['vae']['pretrained'])
    if not vae.is_absolute():
        vae = root / vae
    for rel in ('data/adm/places365_val256_adm_reference.npz', 'data/adm/classify_image_graph_def.pb'):
        if not (root / rel).is_file():
            raise FileNotFoundError(root / rel)
    if not vae.is_dir() or not any(p.is_file() and p.suffix in ('.bin', '.safetensors', '.pt', '.pth') for p in vae.rglob('*')):
        raise FileNotFoundError('Missing VAE weights: ' + str(vae))
    for entry in ('scripts/disploss_official_sit/sample_official_sit_npz.py',
                  'scripts/disploss_official_sit/eval_adm_fid_official.py'):
        call([sys.executable, entry, '--help'], root)


def train_command(a, method, smoke=False):
    coeff = a.repa_coeff if method == 'repa' else a.relation_coeff
    run = f'{method}_layer{a.layer}_seed{a.seed}'
    out = a.root / 'results' / a.run_key / ('smoke' if smoke else 'train') / run
    cmd = [sys.executable, 'scripts/places365_official_sit/train_places365_geometry_pilot.py',
        '--paired-dir', a.paired_dir, '--init-ckpt', a.init_ckpt, '--out-dir', out,
        '--teacher-repo', a.teacher_repo, '--teacher-weights', a.teacher_weights,
        '--method', method, '--layer', a.layer, '--seed', a.seed, '--coeff', coeff,
        '--max-steps', 2 if smoke else a.steps, '--micro-batch-size', a.micro_batch,
        '--grad-accum-steps', 1 if smoke else a.accum, '--amp-dtype', a.amp,
        '--ckpt-every', 1 if smoke else getattr(a, 'ckpt_every', 250), '--log-every', 1 if smoke else 100, '--resume']
    return cmd, out


def evaluation_contract(a, method):
    cmd, training = train_command(a, method)
    # Precheck compares requested training flags, current data/code and payload.
    call(cmd + ['--precheck-only'], a.root)
    ckpt = training / 'checkpoint_final.pt'
    meta = json.loads((training / 'run_metadata.json').read_text())
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    config = a.root / 'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml'
    ref = a.root / 'data/adm/places365_val256_adm_reference.npz'
    graph = a.root / 'data/adm/classify_image_graph_def.pb'
    vae_dir = Path(yaml.safe_load(config.read_text())['vae']['pretrained'])
    if not vae_dir.is_absolute():
        vae_dir = a.root / vae_dir
    vae_files = sorted(p for p in vae_dir.rglob('*') if p.is_file()
                       and p.suffix in ('.json', '.bin', '.safetensors', '.pt', '.pth'))
    if not vae_dir.is_dir() or not any(p.suffix in ('.bin', '.safetensors', '.pt', '.pth') for p in vae_files):
        raise FileNotFoundError(f'Local VAE weights not found: {vae_dir}')
    contract = dict(checkpoint_sha256=sha256(ckpt), train_signature=meta['config_signature'],
            weights=a.eval_weights,
            config_sha256=sha256(config), ref_sha256=sha256(ref), graph_sha256=sha256(graph),
            samples=a.samples, sample_seed=a.sample_seed, batch_size=8, label_mode='cycle',
            sampler='heun', steps=250, cfg=1.5, cfg_channels=3, time_direction='noise_to_data',
            sampler_sha256=sha256(a.root / 'scripts/disploss_paper_repro/sample_adm_npz.py'),
            vae_files={str(p.relative_to(vae_dir)): sha256(p) for p in vae_files},
            evaluator_sha256=sha256(a.root / 'scripts/disploss_official_sit/eval_adm_fid_official.py'))
    return training, ckpt, config, ref, graph, contract


def evaluate(a, methods):
    for method in methods:
        training, ckpt, config, ref, graph, contract = evaluation_contract(a, method)
        eval_base = a.root / 'results' / a.run_key / 'eval' / training.name
        sig = signature(contract)
        done = eval_base / 'DONE.json'
        if done.exists():
            prior = json.loads(done.read_text())
            if prior['signature'] != sig:
                raise ValueError('Evaluation protocol changed; use another --run-key')
            if sha256(prior['metrics']) != prior['metrics_sha256']:
                raise ValueError('Saved metric checksum changed')
            print('[skip] verified evaluation', method)
            continue
        # An interrupted PNG sampler does not restore RNG exactly. Never resume it.
        attempt = eval_base / datetime.datetime.now().strftime('attempt_%Y%m%d_%H%M%S_%f')
        attempt.mkdir(parents=True, exist_ok=False)
        atomic_json(attempt / 'evaluation_protocol.json', contract)
        sampling_ckpt = attempt / ('sampling_' + a.eval_weights + '.pt')
        export_sampling_weights(ckpt, sampling_ckpt, a.eval_weights)
        tag = f'{training.name}_pilot_n{a.samples}_s{a.sample_seed}'
        call([sys.executable, 'scripts/disploss_official_sit/sample_official_sit_npz.py',
            '--config', config, '--ckpt', sampling_ckpt, '--out_root', attempt, '--tag', tag,
            '--num_samples', a.samples, '--batch_size', 8, '--vae_batch_size', 1,
            '--vae_dtype', 'fp16', '--seed', a.sample_seed, '--label_mode', 'cycle',
            '--sampler', 'heun', '--num_steps', 250, '--cfg_scale', 1.5,
            '--cfg_channels', 3, '--official_time', '--forward_time', '--skip_fid', '--strict'], a.root)
        npz = attempt / f'samples_{tag}.npz'
        metrics = attempt / 'adm_metrics.json'
        call([sys.executable, 'scripts/disploss_official_sit/eval_adm_fid_official.py',
            '--sample_npz', npz, '--ref_npz', ref, '--inception_graph', graph,
            '--out_json', metrics, '--batch_size', 1], a.root)
        value = json.loads(metrics.read_text())
        if value['num_samples'] != a.samples:
            raise ValueError('ADM sample count mismatch')
        import math
        if not all(math.isfinite(value[k]) for k in ('fid', 'sfid', 'inception_score')):
            raise ValueError('Nonfinite ADM result')
        atomic_json(done, dict(signature=sig, protocol=contract, metrics=str(metrics),
            metrics_sha256=sha256(metrics), sample_npz=str(npz),
            labels='sample i has Places365 label i % 365; --label_mode cycle'))
        print('[done] evaluation', method, value)


def collect(a, methods):
    result = a.root / 'results' / a.run_key
    files = []
    for method in methods:
        training, _, _, _, _, contract = evaluation_contract(a, method)
        done = result / 'eval' / training.name / 'DONE.json'
        item = json.loads(done.read_text())
        if item['signature'] != signature(contract):
            raise ValueError('Requested evaluation protocol differs from completed results')
        metric = Path(item['metrics'])
        if sha256(metric) != item['metrics_sha256']:
            raise ValueError('Metric hash mismatch before collection')
        files += [training / 'run_metadata.json', training / 'train.jsonl', done, metric]
    target = a.root / 'results' / f'{a.run_key}_evidence_{datetime.datetime.now():%Y%m%d_%H%M%S}.tar.gz'
    with tarfile.open(target, 'w:gz') as tar:
        for f in files:
            tar.add(f, arcname=str(f.relative_to(a.root)), recursive=False)
        tar.add(a.paired_dir / 'DONE.json', arcname='data/paired_cache_manifest.json', recursive=False)
    latest = a.root / 'results' / f'{a.run_key}_evidence_LATEST.json'
    atomic_json(latest, dict(archive=str(target), bytes=target.stat().st_size))
    print('[download]', target, latest, sep='\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['prepare', 'precheck', 'smoke', 'train', 'eval', 'collect'], required=True)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--run-key', default='places365_geometry_pilot_v2')
    p.add_argument('--methods', default='baseline,repa,relation')
    p.add_argument('--paired-dir', type=Path)
    p.add_argument('--teacher-repo', type=Path)
    p.add_argument('--teacher-weights', type=Path)
    p.add_argument('--init-ckpt', type=Path)
    p.add_argument('--layer', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--ckpt-every', type=int, default=250)
    p.add_argument('--micro-batch', type=int, default=8)
    p.add_argument('--accum', type=int, default=32)
    p.add_argument('--amp', choices=['none', 'bf16'], default='none')
    p.add_argument('--samples-per-class', type=int, default=64)
    p.add_argument('--samples', type=int, default=10000)
    p.add_argument('--sample-seed', type=int, default=42)
    p.add_argument('--eval-weights', choices=['model', 'ema'], default='model',
                   help='Pilot primary protocol: raw model; EMA .9999 retains ~90.5%% initial weight at step 1000')
    p.add_argument('--repa-coeff', type=float, default=.5)
    p.add_argument('--relation-coeff', type=float, default=1.)
    a = p.parse_args()
    a.root = a.root.resolve()
    if not re.fullmatch('[A-Za-z0-9_-]+', a.run_key):
        p.error('run-key must be path-safe')
    a.paired_dir = (a.paired_dir or a.root / 'data/places365_geometry_pilot_spc64').resolve()
    a.teacher_repo = (a.teacher_repo or a.root / 'pretrained/dinov2').resolve()
    a.teacher_weights = (a.teacher_weights or a.root / 'pretrained/dinov2_vitb14_pretrain.pth').resolve()
    a.init_ckpt = (a.init_ckpt or a.root / 'pretrained/disploss_checkpoints/sit_b2_disploss.pt').resolve()
    methods = a.methods.split(',')
    if len(set(methods)) != len(methods) or not set(methods) <= {'baseline','repa','relation','relation_shuffle','latent_relation'}:
        p.error('Invalid/duplicate method list')
    if a.samples < 2048:
        p.error('samples must be >=2048 for this ADM FID/sFID evaluation')
    if a.stage != 'prepare':
        # Once per stage, before any arm: do not trust same-size modified data.
        load_paired(a.paired_dir, verify_hashes=True)
    if a.stage == 'prepare':
        call([sys.executable, 'scripts/places365_official_sit/prepare_places365_geometry_pilot.py',
              '--latent-dir', a.root / 'data/places365_train_latents_official_hflip',
              '--out-dir', a.paired_dir, '--samples-per-class', a.samples_per_class], a.root)
    elif a.stage in ('precheck', 'smoke', 'train'):
        preflight_evaluation(a.root)
        # Validate ALL arms before allocating hours to the first one.
        for method in methods:
            cmd, _ = train_command(a, method, smoke=a.stage == 'smoke')
            call(cmd + ['--precheck-only'], a.root)
        if a.stage != 'precheck':
            for method in methods:
                cmd, _ = train_command(a, method, smoke=a.stage == 'smoke')
                call(cmd, a.root)
    elif a.stage == 'eval':
        evaluate(a, methods)
    else:
        collect(a, methods)


if __name__ == '__main__':
    main()
