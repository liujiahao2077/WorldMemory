"""RGB transforms shared by cached targets and online observations."""

import torch
from torch.nn import functional as F

from .codec import resize_rgb


def resize_for_config(image, data):
    """Transform CHW uint8 RGB into the configured encoder input range."""
    mode = data.image_resize
    if mode == "bilinear_antialias":
        return resize_rgb(image, data.image_size)
    if mode != "phoenix_bicubic":
        raise ValueError(f"Unknown RGB resize mode: {mode}")
    value = F.interpolate(
        image[None].float().div(255),
        (data.image_size, data.image_size),
        mode="bicubic",
        align_corners=False,
    )[0]
    return value.clamp(0, 1).mul(2).sub(1)


def load_clip(store, data, episode, indices, main=False):
    """Stack RGB views as [view, channel, time, height, width]."""
    views = [data.main_view] if main else data.views
    clips = []
    for view in views:
        frames = {
            i: resize_for_config(store.frame(episode, i, view), data)
            for i in dict.fromkeys(indices)
        }
        clips.append(torch.stack([frames[i] for i in indices], dim=1))
    return torch.stack(clips)
