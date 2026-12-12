"""Frozen Wan and Phoenix semantic latents on a shared causal video grid."""

import hashlib
import pickle
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec import VideoCodec
from .vendor.phoenix.csvae import CSVAE, FORMAT_VERSION, MODEL_TYPE
from .vendor.phoenix.vision_transformer import DinoVisionTransformer


@contextmanager
def numpy_checkpoint_globals():
    """Temporarily allow NumPy RNG containers while preserving the caller's scope."""
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    previous = list(torch.serialization.get_safe_globals())
    try:
        torch.serialization.add_safe_globals(allowed)
        yield
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(previous)


def checkpoint_payload(path):
    """Read tensor checkpoints, including NumPy RNG containers used by trainers."""
    def load():
        return torch.load(Path(path), map_location="cpu", mmap=True, weights_only=True)

    try:
        payload = load()
    except pickle.UnpicklingError:
        with numpy_checkpoint_globals():
            payload = load()
    if not isinstance(payload, dict):
        raise ValueError("Phoenix checkpoints contain a dictionary")
    return payload


def encoder_state(payload):
    """Extract the distilled EMA backbone from a Phoenix encoder checkpoint."""
    training = payload.get("training_model", {})
    state = training.get("ema_student") if isinstance(training, dict) else None
    if state is None:
        state = payload.get("ema_student", payload.get("state_dict"))
    if not isinstance(state, dict) or not state:
        raise ValueError("Phoenix encoder checkpoint requires an ema_student state")
    cleaned = {}
    for key, value in state.items():
        key = key.removeprefix("module.").removeprefix("student.").removeprefix("ema_student.")
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Phoenix encoder state is not a tensor: {key}")
        if key.startswith("dino."):
            cleaned[key.removeprefix("dino.")] = value
        elif not key.startswith("adapter."):
            raise ValueError(f"Unknown Phoenix encoder module: {key}")
    if not cleaned:
        raise ValueError("Phoenix encoder checkpoint has no DINO backbone")
    return cleaned


def make_encoder():
    """Construct the released Phoenix ViT-L/16 backbone architecture."""
    return DinoVisionTransformer(
        img_size=224, patch_size=16, in_chans=3,
        pos_embed_rope_base=100, pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2, pos_embed_rope_dtype="fp32",
        embed_dim=1024, depth=24, num_heads=16, ffn_ratio=4,
        qkv_bias=True, drop_path_rate=0.0, layerscale_init=1e-5,
        norm_layer="layernormbf16", ffn_layer="mlp", ffn_bias=True,
        proj_bias=True, n_storage_tokens=4, mask_k_bias=True,
    )


def verify_teacher_identity(encoder_payload, encoder_path, csvae_payload):
    """Match the CS-VAE teacher to a training checkpoint or its official export."""
    provenance = csvae_payload.get("provenance")
    expected = provenance.get("teacher_sha256") if isinstance(provenance, dict) else None
    if expected is None:
        return
    export = encoder_payload.get("release_export")
    if (
        encoder_payload.get("format") == "phoenix.dino_inference.v1"
        and isinstance(export, dict) and export.get("selected_state") == "ema_student"
        and export.get("source_sha256") == expected
    ):
        return
    digest = hashlib.sha256()
    with Path(encoder_path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("Phoenix encoder does not match the CS-VAE teacher identity")


def load_semantic_models(encoder_path, csvae_path):
    """Load the frozen Phoenix Encoder and the CS-VAE posterior-mean encoder."""
    encoder_payload = checkpoint_payload(encoder_path)
    payload = checkpoint_payload(csvae_path)
    verify_teacher_identity(encoder_payload, encoder_path, payload)
    state = encoder_state(encoder_payload)
    with torch.device("meta"):
        encoder = make_encoder()
    encoder.load_state_dict(state, strict=True, assign=True)
    encoder.to(dtype=torch.bfloat16).eval().requires_grad_(False)

    if payload.get("model_type") != MODEL_TYPE or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Phoenix requires a causal semantic VAE checkpoint")
    config = payload.get("model_config")
    expected = {
        "input_dim", "latent_dim", "num_heads", "num_layers", "intermediate_size",
        "dropout", "temporal_hidden_dim", "gradient_checkpointing",
    }
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError("CS-VAE model_config does not describe the supported architecture")
    if config["input_dim"] != 1024 or config["latent_dim"] != 48:
        raise ValueError("Phoenix CS-VAE maps 1024 feature channels to 48 latent channels")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("CS-VAE checkpoint requires a state_dict")
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ValueError(f"CS-VAE parameters and statistics must be FP32: {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite CS-VAE tensor: {key}")
    if "input_std" not in state or not (state["input_std"] > 0).all():
        raise ValueError("CS-VAE feature standard deviations must be positive")
    with torch.device("meta"):
        csvae = CSVAE(**config)
    csvae.load_state_dict(state, strict=True, assign=True)
    csvae.float().eval().requires_grad_(False)
    return encoder, csvae


class PhoenixVideoCodec(nn.Module):
    """Encode one RGB camera as Wan48 followed by CS-VAE48 channels.

    RGB decoding uses the Wan half. Semantic latents represent Phoenix features
    and are supervised in their own latent space.
    """

    def __init__(self, config):
        super().__init__()
        self.wan = VideoCodec(config)
        self.encoder, self.csvae = load_semantic_models(
            config.phoenix_encoder, config.csvae_checkpoint
        )
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.bfloat16)[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.bfloat16)[None, :, None, None],
            persistent=False,
        )
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def _apply(self, fn, recurse=True):
        """Move modules while retaining each frozen encoder's numerical precision."""
        self.wan._apply(fn, recurse=recurse)
        for module, dtype in ((self.encoder, torch.bfloat16), (self.csvae, torch.float32)):
            def preserve(value, target=dtype):
                probe = fn(torch.empty(0, device=value.device, dtype=value.dtype))
                return value.to(
                    device=probe.device, dtype=target if value.is_floating_point() else value.dtype
                )
            module._apply(preserve, recurse=recurse)
        for name in ("image_mean", "image_std"):
            value = self._buffers[name]
            probe = fn(torch.empty(0, device=value.device, dtype=value.dtype))
            self._buffers[name] = value.to(device=probe.device, dtype=torch.bfloat16)
        return self

    def features(self, value):
        """Return unpooled 1024-channel Phoenix patch features for one window."""
        rgb = value.to(device=self.image_mean.device, dtype=torch.bfloat16)
        frames = rgb.float().clamp(-1, 1).mul(0.5).add(0.5).permute(0, 2, 1, 3, 4)
        b, t = frames.shape[:2]
        frames = F.interpolate(
            frames.flatten(0, 1), size=(256, 256), mode="bicubic", align_corners=False
        ).clamp(0, 1).to(torch.bfloat16)
        normalized = ((frames - self.image_mean) / self.image_std).contiguous()
        singleton = b * t == 1
        if singleton:
            normalized = normalized.repeat(2, 1, 1, 1)
        patches = self.encoder.forward_features(normalized)["x_norm_patchtokens"]
        if singleton:
            patches = patches[:1]
        if patches.shape != (b * t, 256, 1024):
            raise ValueError(f"Unexpected Phoenix patch grid: {tuple(patches.shape)}")
        return (
            patches.reshape(b, t, 16, 16, 1024).permute(0, 4, 1, 2, 3)
            .to(torch.bfloat16).contiguous()
        )

    @torch.no_grad()
    def encode(self, value):
        if (
            value.ndim != 5 or value.shape[1] != 3 or min(value.shape) < 1
            or (value.shape[2] - 1) % 4 or value.shape[-2:] != (256, 256)
        ):
            raise ValueError("Phoenix RGB inputs use B3THW, T=1+4k and 256x256 per camera")
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError("Phoenix RGB inputs must be finite floating-point values")
        if value.min() < -1.001 or value.max() > 1.001:
            raise ValueError("Phoenix RGB inputs must lie in [-1,1]")
        device = next(self.csvae.parameters()).device
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        outputs = []
        for sample in value:
            rgb = sample[None]
            wan = self.wan.encode(rgb)
            with autocast:
                features = self.features(rgb)
                semantic = self.csvae.encode_mean(features.float())
                if rgb.shape[2] > 1:
                    current = self.csvae.encode_mean(self.features(rgb[:, :, :1]).float())
                    semantic = torch.cat((current, semantic[:, :, 1:]), dim=2)
            if semantic.shape != wan.shape:
                raise ValueError("Wan and CS-VAE must share temporal and spatial grids")
            output = torch.cat((wan, semantic.to(wan)), dim=1)
            if not torch.isfinite(output).all():
                raise ValueError("Nonfinite Phoenix visual latent")
            outputs.append(output)
        return torch.cat(outputs)

    @torch.no_grad()
    def decode(self, value):
        if value.ndim != 5 or value.shape[1] != 96:
            raise ValueError("Phoenix RGB decoding requires B96THW latents")
        return self.wan.decode(value[:, :48])
