"""Three ordered camera slots with independently encoded latent grids."""

import torch

CAMERA_SLOTS = 3


def canvas_shape(size, *, main=False):
    """Spatial extent before the VAE's 16-fold spatial compression."""
    return size, size if main else CAMERA_SLOTS * size


def valid_columns(views, width, device):
    """Real-camera columns in the main/left/right latent or patch grid."""
    if not 1 <= views <= CAMERA_SLOTS or width % CAMERA_SLOTS:
        raise ValueError("Camera grids contain three equally sized slots and one to three views")
    return torch.arange(width, device=device) < views * (width // CAMERA_SLOTS)


def mask_latents(value, views):
    return value.masked_fill(~valid_columns(views, value.shape[-1], value.device), 0)


def token_valid(value, views):
    """Validity of each (1, 2, 2) video patch in temporal-row-column order."""
    batch, _, frames, height, width = value.shape
    columns = valid_columns(views, width // 2, value.device)
    return columns.expand(batch, frames, height // 2, -1).flatten(1)
