"""
UNet for diffusion (DDPM/SiT) — CIFAR-scale
===========================================

Drop-in replacement for DiT with identical forward signature.
forward(x, t, y, return_features=False, feature_layer_idx=None) -> (out, feat)
where feat is (B, H*W, C) at the block indexed by feature_layer_idx.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond_proj(F.silu(cond))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.num_heads = num_heads

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        hd = C // self.num_heads
        q = q.reshape(B, self.num_heads, hd, H * W)
        k = k.reshape(B, self.num_heads, hd, H * W)
        v = v.reshape(B, self.num_heads, hd, H * W)
        attn = torch.einsum("bhdn,bhdm->bhnm", q, k) / math.sqrt(hd)
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bhnm,bhdm->bhdn", attn, v).reshape(B, C, H, W)
        return x + self.proj(out)


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x):
        return self.op(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """
    ADM-style UNet with encoder/middle/decoder.
    For 32x32, ch_mult=(1,2,2), num_res_blocks=2 -> total 17 ResBlocks.
    """

    def __init__(
        self,
        input_size: int = 32,
        in_channels: int = 3,
        num_classes: int = 10,
        class_dropout_prob: float = 0.1,
        learn_sigma: bool = False,
        ch: int = 128,
        ch_mult=(1, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions=(16, 8),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.class_dropout_prob = class_dropout_prob
        self.out_channels = in_channels * (2 if learn_sigma else 1)
        self.ch_mult = ch_mult
        self.num_res_blocks = num_res_blocks

        cond_dim = ch * 4
        self.time_ch = ch
        self.time_mlp = nn.Sequential(
            nn.Linear(ch, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.label_emb = nn.Embedding(num_classes + 1, cond_dim)

        self.conv_in = nn.Conv2d(in_channels, ch, 3, padding=1)

        self.blocks = nn.ModuleList()
        self.attns = nn.ModuleList()
        self.block_types = []  # "enc"/"mid"/"dec"
        self.downsamples = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        cur = ch
        res = input_size
        enc_channels = [ch]  # track channels for skip connections

        # Encoder
        for i, m in enumerate(ch_mult):
            out = ch * m
            for _ in range(num_res_blocks):
                self.blocks.append(ResBlock(cur, out, cond_dim, dropout))
                self.attns.append(AttnBlock(out) if res in attn_resolutions else nn.Identity())
                self.block_types.append("enc")
                cur = out
                enc_channels.append(cur)
            if i < len(ch_mult) - 1:
                self.downsamples.append(Down(cur))
                res //= 2
                enc_channels.append(cur)

        # Middle (2 ResBlocks, attn on the first)
        self.blocks.append(ResBlock(cur, cur, cond_dim, dropout))
        self.attns.append(AttnBlock(cur))
        self.block_types.append("mid")
        self.blocks.append(ResBlock(cur, cur, cond_dim, dropout))
        self.attns.append(nn.Identity())
        self.block_types.append("mid")

        # Decoder
        for i, m in enumerate(reversed(ch_mult)):
            out = ch * m
            for _ in range(num_res_blocks + 1):
                skip_c = enc_channels.pop()
                self.blocks.append(ResBlock(cur + skip_c, out, cond_dim, dropout))
                self.attns.append(AttnBlock(out) if res in attn_resolutions else nn.Identity())
                self.block_types.append("dec")
                cur = out
            if i < len(ch_mult) - 1:
                self.upsamples.append(Up(cur))
                res *= 2

        self.norm_out = nn.GroupNorm(32, cur)
        self.conv_out = nn.Conv2d(cur, self.out_channels, 3, padding=1)

        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    @property
    def depth(self) -> int:
        return len(self.blocks)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        return_features: bool = False,
        feature_layer_idx: int | None = None,
    ):
        if feature_layer_idx is None:
            feature_layer_idx = self.depth // 4 - 1

        t_emb = sinusoidal_embedding(t, self.time_ch)
        t_emb = self.time_mlp(t_emb)
        if self.training and self.class_dropout_prob > 0:
            drop_mask = torch.rand(y.shape[0], device=y.device) < self.class_dropout_prob
            y = torch.where(drop_mask, torch.full_like(y, self.num_classes), y)
        cond = t_emb + self.label_emb(y)

        h = self.conv_in(x)
        skips = [h]
        block_i = 0
        features = None

        def _maybe_capture(h, bi):
            nonlocal features
            if return_features and bi == feature_layer_idx:
                features = h.flatten(2).transpose(1, 2).contiguous()

        # Encoder
        for i, m in enumerate(self.ch_mult):
            for _ in range(self.num_res_blocks):
                h = self.blocks[block_i](h, cond)
                h = self.attns[block_i](h)
                _maybe_capture(h, block_i)
                skips.append(h)
                block_i += 1
            if i < len(self.ch_mult) - 1:
                h = self.downsamples[i](h)
                skips.append(h)

        # Middle
        for _ in range(2):
            h = self.blocks[block_i](h, cond)
            h = self.attns[block_i](h)
            _maybe_capture(h, block_i)
            block_i += 1

        # Decoder
        for i, m in enumerate(reversed(self.ch_mult)):
            for j in range(self.num_res_blocks + 1):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = self.blocks[block_i](h, cond)
                h = self.attns[block_i](h)
                _maybe_capture(h, block_i)
                block_i += 1
            if i < len(self.ch_mult) - 1:
                h = self.upsamples[i](h)

        h = F.silu(self.norm_out(h))
        out = self.conv_out(h)
        return out, features


def UNet_CIFAR(input_size=32, in_channels=3, num_classes=10,
               class_dropout_prob=0.1, learn_sigma=False):
    return UNet(
        input_size=input_size, in_channels=in_channels, num_classes=num_classes,
        class_dropout_prob=class_dropout_prob, learn_sigma=learn_sigma,
        ch=128, ch_mult=(1, 2, 2), num_res_blocks=2, attn_resolutions=(16, 8),
        dropout=0.1,
    )


def UNet_Latent(input_size=32, in_channels=4, num_classes=50,
                class_dropout_prob=0.1, learn_sigma=False):
    return UNet(
        input_size=input_size, in_channels=in_channels, num_classes=num_classes,
        class_dropout_prob=class_dropout_prob, learn_sigma=learn_sigma,
        ch=128, ch_mult=(1, 2, 2), num_res_blocks=2, attn_resolutions=(16, 8),
        dropout=0.1,
    )
