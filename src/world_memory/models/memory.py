"""Token-wise recurrent memory updates."""

import math

import torch
from torch import nn

from .attention import LayerNorm


class GatedMemoryUpdate(nn.Module):
    """Blend observed memory candidates with the preceding persistent state."""

    def __init__(self, width):
        super().__init__()
        self.norm = LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.gate = nn.Sequential(
            nn.Linear(2 * width, min(width, 256)),
            nn.SiLU(),
            nn.Linear(min(width, 256), 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, math.log(0.1 / 0.9))

    def forward(self, candidate, previous=None, reset=None):
        if previous is None:
            previous = torch.zeros_like(candidate)
            reset = torch.ones(candidate.shape[0], dtype=torch.bool, device=candidate.device)
        else:
            previous = previous.to(candidate.dtype)
            if reset is not None:
                previous = previous.masked_fill(reset[:, None, None], 0)
        features = torch.cat([self.norm(previous), self.norm(candidate)], dim=-1)
        gate = self.gate(features).float().sigmoid()
        blended = ((1 - gate) * previous.float() + gate * candidate.float()).to(candidate.dtype)
        if reset is not None:
            return torch.where(reset[:, None, None], candidate, blended)
        return blended
