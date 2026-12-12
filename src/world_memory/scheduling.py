"""Continuous flow-matching schedules and noise-time loss weights."""

from functools import lru_cache

import torch


def shift_sigma(sigma, shift):
    return shift * sigma / (1 + (shift - 1) * sigma)


def sample_noise_levels(batch_size, config, device):
    """Draw independent visual and action noise levels in FP32."""
    video = shift_sigma(torch.rand(batch_size, device=device), config.video_shift)
    action = shift_sigma(torch.rand(batch_size, device=device), config.action_shift)
    return video, action


@lru_cache(maxsize=32)
def _weight_statistics(shift):
    grid = torch.linspace(1, 0, 1001, dtype=torch.float64)[:-1]
    sigma = shift_sigma(grid, shift)
    weight = torch.exp(-2 * (sigma - 0.5).square())
    minimum = weight.min().item()
    return minimum, (weight - minimum).mean().item()


def training_weight(sigma, shift):
    minimum, mean = _weight_statistics(float(shift))
    return (torch.exp(-2 * (sigma.float() - 0.5).square()) - minimum) / (mean + 1e-10)


def inference_schedule(steps, shift, device):
    return shift_sigma(torch.linspace(1, 0, steps + 1, device=device), shift)
