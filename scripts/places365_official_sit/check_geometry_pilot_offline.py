"""Offline environment/teacher inventory. No network, pip install or training."""
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def runtime_environment(root):
    """Match the Slurm PYTHONPATH so existing project compatibility hooks load."""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    return env


def main():
    root = Path(__file__).resolve().parents[2]
    versions, missing = {}, []
    packages = {'torch':'torch','torchvision':'torchvision','timm':'timm','numpy':'numpy',
                'PIL':'Pillow','yaml':'PyYAML','pyarrow':'pyarrow','diffusers':'diffusers',
                'tensorflow':'tensorflow','scipy':'scipy','einops':'einops','tqdm':'tqdm'}
    for module, package in packages.items():
        if importlib.util.find_spec(module) is None:
            missing.append(package)
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'distribution metadata unavailable'
    issues = []
    if sys.version_info < (3,9):
        issues.append('Existing project helpers require Python >=3.9')
    if versions.get('pyarrow') == '19.0.0':
        issues.append('Existing parquet helper rejects pyarrow 19.0.0')
    teacher = root/'pretrained/dinov2'
    weights = root/'pretrained/dinov2_vitb14_pretrain.pth'
    try:
        metadata = json.loads((teacher/'OFFLINE_TEACHER.json').read_text(encoding='utf-8'))
        if metadata['commit'] != '7764ea0f912e53c92e82eb78a2a1631e92725fc8':
            issues.append('Wrong teacher source version')
        if not (teacher/'hubconf.py').is_file() or weights.stat().st_size != metadata['weights_bytes']:
            issues.append('Teacher files missing/incomplete')
    except (OSError, ValueError, KeyError) as exc:
        issues.append('Teacher offline manifest/files: '+str(exc))
    # Import in a separate CPU-only process: detect ABI/API errors without
    # leaving TensorFlow GPU state in a future training process.
    if not missing:
        env = runtime_environment(root)
        check = subprocess.run([sys.executable, '-c',
            'import sitecustomize; import torch,torchvision,numpy,timm,PIL,yaml,pyarrow,diffusers,scipy,einops,tqdm; '
            'from timm.layers.pos_embed import resample_abs_pos_embed; '
            'from diffusers import AutoencoderKL; import tensorflow.compat.v1; print("imports OK")'],
            cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if check.returncode:
            issues.append('Import/API check failed: '+check.stderr[-6000:])
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                  machine=platform.machine(), libc=platform.libc_ver(), packages=versions,
                  missing=missing, issues=issues,
                  status='READY_FOR_PREPARE_AND_GPU_SMOKE' if not missing and not issues else 'STOP_FIX_OFFLINE_ENV')
    out = root/'results/geometry_pilot_offline_environment.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print('[report]', out)
    if missing or issues:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
