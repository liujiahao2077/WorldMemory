"""Flow matching with global valid-label normalization."""

import torch
import torch.distributed as dist

from .camera_masks import valid_columns
from .scheduling import training_weight


def noisy_target(clean, sigma, noise=None):
    noise = torch.randn_like(clean, dtype=torch.float32) if noise is None else noise.float()
    weight = sigma.float().reshape(-1, *([1] * (clean.ndim - 1)))
    value = clean.float()
    return ((1 - weight) * value + weight * noise).to(clean.dtype), noise - value


def masked_mse(prediction, target, valid, sample_weight=None):
    error = (prediction.float() - target.float()).square()
    mask = valid.reshape(*valid.shape, *([1] * (error.ndim - valid.ndim))).expand_as(error)
    weighted = (
        error
        if sample_weight is None
        else error * sample_weight.float().reshape(-1, *([1] * (error.ndim - 1)))
    )
    numerator = (weighted * mask).sum()
    denominator = mask.sum().to(numerator.dtype)
    totals = torch.stack([numerator.detach(), denominator])
    world = 1
    if dist.is_initialized():
        dist.all_reduce(totals)
        world = dist.get_world_size()
    loss = numerator * world / totals[1].clamp_min(1)
    return loss, totals[0] / totals[1].clamp_min(1), totals[1]


def flow_loss(outputs, targets, batch, config, sigma_video, sigma_action):
    columns = valid_columns(
        len(config.data.views),
        outputs["future"].shape[-1],
        outputs["future"].device,
        batch.get("camera_valid"),
    )
    if columns.ndim == 2:
        columns = columns[:, None, None, None, :]
    masks = {
        "history": batch["history_valid"],
        "future": batch["future_valid"][..., None, None] & columns,
        "actions": batch["action_valid"],
    }
    visual_weight = training_weight(sigma_video, config.video_shift)
    action_weight = training_weight(sigma_action, config.action_shift)

    loss, metrics = 0, {}
    for key, valid in masks.items():
        weight = action_weight if key == "actions" else visual_weight
        term, mean, _ = masked_mse(outputs[key], targets[key], valid, weight)
        loss = loss + term
        metrics[key] = mean.item()
    return loss, metrics
