"""Local-generator paired fixtures; update and probe use distinct original images."""
from __future__ import annotations
import hashlib
import numpy as np
import torch

SEED = 43127
GLOBAL_BATCH = 256
MICRO_BATCH = 8
REPEATS = 2
BINS = dict(uniform=(0., 1.), low=(0., .25), mid=(.25, .75), high=(.75, 1.))


def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode()+value.numpy().tobytes()).hexdigest()


def make_batches(arrays, bin_name, repeat, role, batch_size=GLOBAL_BATCH, micro_batch=MICRO_BATCH):
    if (bin_name not in BINS or repeat not in range(REPEATS) or role not in ('update', 'probe')
            or not isinstance(batch_size, int) or batch_size <= 0
            or not isinstance(micro_batch, int) or micro_batch <= 0 or batch_size % micro_batch):
        raise ValueError('Invalid fixed diagnostic fixture request')
    count = len(arrays['labels'])
    if count % 2 or count//2 < 2*batch_size:
        raise ValueError('Expected adjacent original/hflip pairs and enough distinct originals')
    # Source preparation appends original, then flip for each image. The cache
    # metadata and source code are bound by the input receipt. Select BOTH roles
    # together so rows from one original cannot straddle update and probe.
    rng = np.random.default_rng(SEED+repeat*1009)
    originals = rng.choice(count//2, 2*batch_size, replace=False)
    variants = rng.integers(0, 2, size=2*batch_size)
    start = 0 if role == 'update' else batch_size
    originals = originals[start:start+batch_size]
    rows = 2*originals+variants[start:start+batch_size]
    x = torch.from_numpy(np.array(arrays['latents'][rows], dtype=np.float32, copy=True))
    y = torch.from_numpy(np.array(arrays['labels'][rows], dtype=np.int64, copy=True))
    # Same images/noise/uniform draws across bins, only the affine sigma range
    # differs. No global NumPy/Torch/Python RNG state is consumed.
    seed = SEED+repeat*1009+(0 if role == 'update' else 500009)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    low, high = BINS[bin_name]
    sigma = low+(high-low)*torch.rand(batch_size, generator=generator)
    teacher_u = torch.rand(batch_size, generator=generator)
    teacher_sigma = (sigma-.2*teacher_u).clamp(0, 1)
    noise = torch.randn(x.shape, generator=generator, dtype=torch.float32)
    drop_mask = torch.rand(batch_size, generator=generator) < .1
    if not bool(torch.isfinite(x).all()):
        raise ValueError('Selected latent contains nonfinite values')
    full = dict(x=x, y=y, sigma=sigma, teacher_sigma=teacher_sigma, teacher_u=teacher_u,
                noise=noise, drop_mask=drop_mask)
    receipt = dict(role=role, bin=bin_name, repeat=repeat, seed=seed,
        original_ids=originals.tolist(), row_ids=rows.tolist(), batch_size=batch_size, micro_batch=micro_batch,
        sigma_range=[low, high], tensors={name:tensor_sha(value) for name,value in full.items()},
        scope='Distinct update/probe original images from the existing TRAINING cache; not unseen validation')
    return [{name:value[i:i+micro_batch] for name,value in full.items()}
            for i in range(0, batch_size, micro_batch)], receipt
