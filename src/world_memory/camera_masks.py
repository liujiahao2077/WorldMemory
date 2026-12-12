"""Per-example validity for ordered camera slots."""

import torch

CAMERA_SLOTS = 3


def canvas_shape(size, *, main=False):
    """Spatial extent before the VAE's 16-fold spatial compression."""
    return size, size if main else CAMERA_SLOTS * size


def valid_columns(views, width, device, camera_valid=None):
    """Real-camera columns in the main/left/right latent or patch grid."""
    if not 1 <= views <= CAMERA_SLOTS or width % CAMERA_SLOTS:
        raise ValueError("Camera grids contain three equally sized slots and one to three views")
    if camera_valid is not None:
        valid = torch.as_tensor(camera_valid, dtype=torch.bool, device=device)
        if valid.shape[-1] != CAMERA_SLOTS:
            raise ValueError("Camera validity has three ordered slots")
        return valid.repeat_interleave(width // CAMERA_SLOTS, dim=-1)
    return torch.arange(width, device=device) < views * (width // CAMERA_SLOTS)


def mask_latents(value, views, camera_valid=None):
    valid = valid_columns(views, value.shape[-1], value.device, camera_valid)
    if valid.ndim == 2:
        valid = valid[:, None, None, None, :]
    return value.masked_fill(~valid, 0)


def token_valid(value, views, camera_valid=None):
    """Validity of each (1, 2, 2) video patch in temporal-row-column order."""
    batch, _, frames, height, width = value.shape
    columns = valid_columns(views, width // 2, value.device, camera_valid)
    if columns.ndim == 2:
        columns = columns[:, None, None, :]
    return columns.expand(batch, frames, height // 2, -1).flatten(1)
