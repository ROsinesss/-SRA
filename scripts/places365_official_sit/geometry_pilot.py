"""Shared components for the matched RGB/latent geometry pilot (no downloads)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def balanced_rows(labels, variants, samples_per_class, seed, num_classes=365):
    """Select original IDs before expansion; original/hflip remain adjacent."""
    if variants not in (1, 2) or len(labels) % variants:
        raise ValueError('Only original or interleaved original/hflip cache supported')
    grouped = np.asarray(labels).reshape(-1, variants)
    if not np.all(grouped == grouped[:, :1]):
        raise ValueError('Adjacent variant labels disagree')
    rng = np.random.default_rng(seed)
    ids = []
    for c in range(num_classes):
        choices = np.flatnonzero(grouped[:, 0] == c)
        if len(choices) < samples_per_class:
            raise ValueError(f'class {c}: only {len(choices)} originals')
        ids.extend(rng.choice(choices, samples_per_class, replace=False).tolist())
    originals = np.array(sorted(ids), dtype=np.int64)
    rows = (originals[:, None] * variants + np.arange(variants)).reshape(-1)
    return originals, rows


def load_paired(root, verify_hashes=False):
    root = Path(root)
    if not (root / 'DONE.json').is_file():
        raise ValueError(f'Incomplete paired cache: {root}; run prepare stage')
    meta = json.loads((root / 'DONE.json').read_text(encoding='utf-8'))
    arrays = {}
    for name, record in meta['files'].items():
        path = root / name
        if path.stat().st_size != record['bytes']:
            raise ValueError(f'Cache size mismatch: {name}')
        if verify_hashes and sha256(path) != record['sha256']:
            raise ValueError(f'Cache SHA256 mismatch: {name}')
        arrays[name[:-4]] = np.load(path, mmap_mode='r', allow_pickle=False)
    n = meta['num_rows']
    expected = {'rgb': (n, 256, 256, 3), 'latents': (n, 4, 32, 32),
                'labels': (n,), 'source_rows': (n,)}
    for key, shape in expected.items():
        if arrays[key].shape != shape:
            raise ValueError(f'Cache shape mismatch: {key}')
    if arrays['rgb'].dtype != np.uint8 or arrays['latents'].dtype != np.float16:
        raise ValueError('RGB must be uint8 and latents float16')
    if arrays['labels'].min() < 0 or arrays['labels'].max() >= 365:
        raise ValueError('Invalid Places365 labels')
    return arrays, meta


def local_pair_mask(side):
    """All horizontal/vertical neighbours, each once; no diagonal/self pairs."""
    yy, xx = torch.meshgrid(torch.arange(side), torch.arange(side), indexing='ij')
    xy = torch.stack([yy.flatten(), xx.flatten()], -1)
    distance = (xy[:, None] - xy[None]).abs().sum(-1)
    return torch.triu(distance == 1, diagonal=1)


class Auxiliary(nn.Module):
    def __init__(self, method, student_dim=768, teacher_dim=768, projector_dim=2048, side=16):
        super().__init__()
        if method not in ('baseline', 'repa', 'relation', 'relation_shuffle', 'latent_relation'):
            raise ValueError(method)
        self.method = method
        self.register_buffer('pairs', local_pair_mask(side), persistent=True)
        self.projector = (nn.Sequential(nn.Linear(student_dim, projector_dim), nn.SiLU(),
                          nn.Linear(projector_dim, projector_dim), nn.SiLU(),
                          nn.Linear(projector_dim, teacher_dim)) if method == 'repa' else nn.Identity())

    def forward(self, student, teacher):
        if self.method == 'baseline':
            return student.sum() * 0
        if student.shape[:2] != teacher.shape[:2]:
            raise ValueError('Teacher/student spatial token grids disagree')
        target = F.normalize(teacher.detach().float(), dim=-1)
        if self.method == 'repa':
            pred = F.normalize(self.projector(student.float()), dim=-1)
            return -(pred * target).sum(-1).mean()
        pred = F.normalize(student.float(), dim=-1)
        if self.method == 'relation_shuffle':
            if len(target) < 2:
                raise ValueError('Shuffle control requires microbatch >= 2')
            # Fixed derangement: never use a sample's own teacher target.
            target = target.roll(1, 0)
        a = pred @ pred.transpose(1, 2)
        b = target @ target.transpose(1, 2)
        return (a[:, self.pairs] - b[:, self.pairs]).square().mean()


class DinoTeacher(nn.Module):
    """Local official DINOv2 ViT-B/14. No torch.hub network access."""
    def __init__(self, repo, weights, device):
        super().__init__()
        if not (Path(repo) / 'hubconf.py').is_file() or not Path(weights).is_file():
            raise FileNotFoundError('Provide local DINOv2 source and pretrained weights; see README')
        self.encoder = torch.hub.load(str(Path(repo).resolve()), 'dinov2_vitb14',
                                      source='local', pretrained=False)
        payload = torch.load(weights, map_location='cpu', weights_only=True)
        self.encoder.load_state_dict(payload, strict=True)
        # Match REPA's fixed 16x16 DINOv2 positional embedding preprocessing.
        from timm.layers.pos_embed import resample_abs_pos_embed
        self.encoder.pos_embed.data = resample_abs_pos_embed(self.encoder.pos_embed.data, [16, 16])
        self.encoder.requires_grad_(False).eval().to(device)
        self.register_buffer('mean', torch.tensor([.485, .456, .406], device=device)[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225], device=device)[None, :, None, None])

    @torch.no_grad()
    def forward(self, rgb):
        x = (rgb.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False)
        z = self.encoder.forward_features(x)['x_norm_patchtokens']
        if z.shape[1:] != (256, 768):
            raise ValueError(f'Unexpected DINOv2 patch grid: {z.shape}')
        return z
