"""Optional placement of real-camera latents into pretrained camera slots."""

import torch


def place_cameras(value, slots, *, main=False):
    if main or not slots:
        return value
    if value.shape[-1] % 3:
        raise ValueError("Camera latents must contain three equal-width slots")
    source = value.chunk(3, dim=-1)
    target = [torch.zeros_like(source[0]) for _ in range(3)]
    for index, slot in enumerate(slots):
        target[slot] = source[index]
    return torch.cat(target, dim=-1)


def camera_validity(data, device, source=None):
    if not data.camera_slots:
        return None if source is None else torch.as_tensor(source, device=device, dtype=torch.bool)
    valid = torch.zeros(3, device=device, dtype=torch.bool)
    for index, slot in enumerate(data.camera_slots):
        valid[slot] = True if source is None else bool(source[index])
    return valid
