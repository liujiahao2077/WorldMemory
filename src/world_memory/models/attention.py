"""Wan attention, adaptive normalization and video patch interfaces."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def sinusoid(width, position):
    phase = position.float()[..., None] * 10000 ** (
        -torch.arange(width // 2, device=position.device).float() / (width // 2)
    )
    return torch.cat([phase.cos(), phase.sin()], -1)


def rope(x, positions, heads):
    batch, count, width = x.shape
    hd = width // heads
    if positions.shape[-1] not in (1, 3):
        raise ValueError("RoPE uses one action-step axis or three video axes")
    sizes = [hd] if positions.shape[-1] == 1 else [hd - 4 * (hd // 6), 2 * (hd // 6), 2 * (hd // 6)]
    angles = []
    for axis, size in enumerate(sizes):
        frequency = 10000 ** (-torch.arange(0, size, 2, device=x.device).float() / max(size, 1))
        angles.append(positions[..., axis : axis + 1].float() * frequency)
    angle = torch.cat(angles, -1).unsqueeze(2)
    real, imag = x.float().reshape(batch, count, heads, hd // 2, 2).unbind(-1)
    result = torch.stack(
        [real * angle.cos() - imag * angle.sin(), imag * angle.cos() + real * angle.sin()], -1
    )
    return result.reshape_as(x).to(x.dtype)


def attend(q, k, v, heads, mask):
    b, n, d = q.shape

    def shape(x):
        return x.reshape(b, -1, heads, d // heads).transpose(1, 2)

    if mask.ndim == 2:
        mask = mask[:, None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    y = F.scaled_dot_product_attention(shape(q), shape(k), shape(v), attn_mask=mask)
    return y.transpose(1, 2).reshape(b, n, d)


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        ).to(x.dtype)


class Projection(nn.Module):
    def __init__(self, width, heads, head_dim):
        super().__init__()
        output = heads * head_dim
        self.q, self.k, self.v = (nn.Linear(width, output) for _ in range(3))
        self.o = nn.Linear(output, width)
        self.norm_q, self.norm_k = RMSNorm(output), RMSNorm(output)

    def qkv(self, x):
        return self.norm_q(self.q(x)), self.norm_k(self.k(x)), self.v(x)


class Block(nn.Module):
    def __init__(self, width, ffn, heads, head_dim):
        super().__init__()
        self.heads = heads
        self.self_attn = Projection(width, heads, head_dim)
        self.cross_attn = Projection(width, heads, head_dim)
        self.norm1 = LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.norm2 = LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.norm3 = LayerNorm(width, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn), nn.GELU(approximate="tanh"), nn.Linear(ffn, width)
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, width) / width**0.5)

    def prepare(self, x, modulation, positions):
        shift, scale, gate, fshift, fscale, fgate = (
            modulation.float() + self.modulation.float()[:, None]
        ).unbind(2)
        y = (self.norm1(x).float() * (1 + scale) + shift).to(x.dtype)
        q, k, v = self.self_attn.qkv(y)
        return (
            rope(q, positions, self.heads),
            rope(k, positions, self.heads),
            v,
            (gate, fshift, fscale, fgate),
        )

    def finish(self, x, attended, gates, context, valid):
        gate, shift, scale, fgate = gates
        x = (x.float() + gate * self.self_attn.o(attended).float()).to(x.dtype)
        cross = self.cross_attn
        q = cross.norm_q(cross.q(self.norm3(x)))
        k, v = cross.norm_k(cross.k(context)), cross.v(context)
        x = x + cross.o(attend(q, k, v, self.heads, valid))
        y = (self.norm2(x).float() * (1 + scale) + shift).to(x.dtype)
        return (x.float() + fgate * self.ffn(y).float()).to(x.dtype)


class Head(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        self.norm = LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.randn(1, 2, width) / width**0.5)
        self.head = nn.Linear(width, output)

    def forward(self, x, time):
        shift, scale = (time.float()[:, :, None] + self.modulation.float()[:, None]).unbind(2)
        return self.head((self.norm(x).float() * (1 + scale) + shift).to(x.dtype))


class Expert(nn.Module):
    def __init__(self, width, ffn, config, output, *, action=False):
        super().__init__()
        self.width, self.time_dim = width, config.time_dim
        self.text_embedding = nn.Sequential(
            nn.Linear(config.text_dim, width), nn.GELU(approximate="tanh"), nn.Linear(width, width)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(config.time_dim, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 6))
        self.blocks = nn.ModuleList(
            [Block(width, ffn, config.heads, config.head_dim) for _ in range(config.layers)]
        )
        self.head = nn.Linear(width, output) if action else Head(width, output)

    def noise_embedding(self, sigma):
        dtype = self.time_embedding[0].weight.dtype
        emb = self.time_embedding(sinusoid(self.time_dim, sigma * 1000).to(dtype))
        modulation = self.time_projection(emb).unflatten(-1, (6, self.width))
        return emb, modulation


def patchify(value):
    b, channels, time, height, width = value.shape
    return (
        value.reshape(b, channels, time, height // 2, 2, width // 2, 2)
        .permute(0, 2, 3, 5, 4, 6, 1)
        .reshape(b, time * height * width // 4, channels * 4)
    )


def unpatchify(value, shape):
    b, channels, time, height, width = shape
    return (
        value.reshape(b, time, height // 2, width // 2, 2, 2, channels)
        .permute(0, 6, 1, 2, 4, 3, 5)
        .reshape(shape)
    )
