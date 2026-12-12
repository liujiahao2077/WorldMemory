"""Frozen Wan VAE with deterministic latent means and native scaling."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .cameras import CAMERA_SLOTS

WAN_VAE_MEAN = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)
WAN_VAE_STD = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)


def resize_rgb(image, size):
    """Resize uint8 CHW RGB with the same transform for training and rollout."""
    return (
        F.interpolate(
            image[None].float(), (size, size), mode="bilinear", align_corners=False, antialias=True
        )[0]
        .div(127.5)
        .sub(1)
    )


def encode_views(codec, clips, *, main=False):
    """Encode VCTHW clips independently, then concatenate camera latents in width."""
    slots = 1 if main else CAMERA_SLOTS
    if clips.ndim != 5 or clips.shape[1] != 3 or not 1 <= clips.shape[0] <= slots:
        raise ValueError("Camera clips use VCTHW with one to three real RGB views")
    views = [codec.encode(clip[None])[0] for clip in clips]
    views.extend(torch.zeros_like(views[0]) for _ in range(slots - len(views)))
    return torch.cat(views, dim=-1)


class VideoCodec(nn.Module):
    """Frozen causal Wan VAE; each independent clip has its own temporal cache."""

    def __init__(self, config):
        super().__init__()
        from .vendor.wan_vae2_2 import WanVAE_

        with torch.device("meta"):
            self.backbone = WanVAE_(
                dim=160,
                dec_dim=256,
                z_dim=48,
                dim_mult=[1, 2, 4, 4],
                num_res_blocks=2,
                temperal_downsample=[False, True, True],
            )
        path = Path(config.checkpoint)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if set(state) == {"model_state"}:
            state = state["model_state"]
        state = {k.removeprefix("model."): v for k, v in state.items()}
        self.backbone.load_state_dict(state, strict=True, assign=True)
        self.backbone.to(torch.bfloat16 if config.precision == "bf16" else torch.float32)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def transform(self, value, decode=False):
        if value.ndim != 5 or value.shape[1] != (48 if decode else 3):
            raise ValueError("Codec input is BCTHW, with 3 RGB or 48 latent channels")
        if not decode and (
            (value.shape[2] - 1) % 4 or value.shape[-1] % 16 or value.shape[-2] % 16
        ):
            raise ValueError("RGB clips use 1+4k frames and spatial dimensions divisible by 16")
        parameter = next(self.backbone.parameters())
        scale = [
            torch.tensor(WAN_VAE_MEAN, device=parameter.device, dtype=parameter.dtype),
            torch.tensor(WAN_VAE_STD, device=parameter.device, dtype=parameter.dtype).reciprocal(),
        ]
        outputs = []
        with torch.autocast(parameter.device.type, enabled=False):
            for sample in value:
                self.backbone.clear_cache()
                try:
                    sample = sample[None].to(parameter)
                    fn = self.backbone.decode if decode else self.backbone.encode
                    outputs.append(fn(sample, scale))
                finally:
                    self.backbone.clear_cache()
        result = torch.cat(outputs)
        return result.clamp(-1, 1) if decode else result

    def encode(self, value):
        return self.transform(value)

    def decode(self, value):
        return self.transform(value, decode=True)
