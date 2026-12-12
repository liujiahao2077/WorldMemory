"""Lossless native VAE windows shared by independent training processes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .cache_io import atomic_path, cache_lock
from .camera_layout import place_cameras
from .cameras import canvas_shape
from .codec import encode_views
from .config import digest
from .identity import atomic_json, checkpoint_identity, sha256
from .image_preprocessing import load_clip
from .recall_sampling import recall_windows
from .temporal import observation_grid
from .visual_codec import build_visual_codec


def cache_directory(config):
    return Path(config.data.vae_cache_dir)


def video_identity(config, manifest):
    root = Path(__file__).parent
    result = {
        "format": "world_memory_video_cache",
        "manifest": manifest.identity,
        "split": config.data.split,
        "views": config.data.views,
        "main_view": config.data.main_view,
        "image_size": config.data.image_size,
        "precision": config.codec.precision,
        "channels": config.model.latent_channels,
        "camera_layout": "independent_three_slot_latents",
        "checkpoint": [
            {key: value[key] for key in ("size", "sha256")}
            for value in checkpoint_identity(config.codec.checkpoint)
        ],
        "encoding": {
            name: sha256(root / name)
            for name in (
                "codec.py",
                "cameras.py",
                "data/episodes.py",
                "image_preprocessing.py",
                "camera_layout.py",
                "vendor/wan_vae2_2.py",
                "vendor/image_codec.py",
            )
        },
    }
    if config.data.camera_slots:
        result["camera_slots"] = config.data.camera_slots
    result["image_resize"] = config.data.image_resize
    result["visual_codec"] = "phoenix"
    result["channel_layout"] = ["wan48", "csvae48"]
    result["current_encoding"] = "independent_single_frame"
    for name in ("phoenix_encoder", "csvae_checkpoint"):
        result[name] = [
            {key: value[key] for key in ("size", "sha256")}
            for value in checkpoint_identity(getattr(config.codec, name))
        ]
    files = [root / "phoenix_codec.py", root / "visual_codec.py"]
    files.extend(sorted((root / "vendor" / "phoenix").rglob("*.py")))
    result["encoding"].update({str(path.relative_to(root)): sha256(path) for path in files})
    return result


def episode_windows(config, episode):
    """Cover every rotating decision offset, prefix and recall clip."""
    data = config.data
    length = episode["length"]
    windows = {"future": set(), "observed": set(), "history": set()}
    for first in range(min(data.execute_actions, length)):
        warmup = observation_grid(first, data.execute_actions)
        decisions = list(range(first, length, data.execute_actions))
        windows["observed"].update((index,) for index in warmup)
        windows["future"].update(
            tuple(min(index + delta, length - 1) for delta in data.future_offsets)
            for index in decisions
        )
        timeline = warmup + decisions
        windows["history"].update(
            tuple(indices)
            for indices in recall_windows(timeline[:-1], data.recall_stride, timeline[-1])
        )
    for kind in ("observed", "future", "history"):
        for indices in sorted(windows[kind]):
            yield kind, indices


def tensor_checksum(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class VideoCache:
    """Read frozen visual targets from the training split."""

    def __init__(self, config, store, device, *, identity=None):
        self.config, self.store, self.device = config, store, torch.device(device)
        self.root = cache_directory(config)
        self.identity = identity or video_identity(config, store.manifest)
        self.counts = Counter()
        self._open_index()

    def _open_index(self):
        marker = self.root / "identity.json"
        if not marker.is_file() or json.loads(marker.read_text()) != self.identity:
            raise ValueError(f"VAE cache does not match the dataset and encoder: {marker}")

    def _key(self, episode, indices, main):
        metadata = self.store.manifest.episodes[episode]
        indices = [int(index) for index in indices]
        if not indices or min(indices) < 0 or (len(indices) - 1) % 4:
            raise ValueError("VAE windows contain 1+4k nonnegative source frame indices")
        return {
            "episode": metadata["id"],
            "frames": [min(index, metadata["length"] - 1) for index in indices],
            "main": bool(main),
        }

    def path(self, key):
        value = digest(key)
        episode = digest(key["episode"])
        return self.root / "windows" / episode[:2] / episode / value[:2] / (value + ".safetensors")

    def _shape(self, key):
        data = self.config.data
        height, width = canvas_shape(data.image_size, main=key["main"])
        return (
            self.config.model.latent_channels,
            1 + (len(key["frames"]) - 1) // 4,
            height // 16,
            width // 16,
        )

    def _load(self, path, key):
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            value = handle.get_tensor("latent")
        expected_dtype = torch.bfloat16 if self.config.codec.precision == "bf16" else torch.float32
        if (
            metadata.get("key") != digest(key)
            or tuple(value.shape) != self._shape(key)
            or value.dtype != expected_dtype
            or metadata.get("sha256") != tensor_checksum(value)
        ):
            raise ValueError(f"Invalid VAE cache tensor: {path}")
        return value.to(self.device)

    def get(self, episode, indices, main=False):
        key = self._key(episode, indices, main)
        return self._load(self.path(key), key)


class VideoCacheWriter(VideoCache):
    """Share a single encoding of each clip across workers."""

    def _open_index(self):
        marker = self.root / "identity.json"
        with cache_lock(self.root / ".identity.lock"):
            if not marker.is_file():
                atomic_json(marker, self.identity)
            super()._open_index()
        self.codec = None

    def _encode(self, episode, key):
        if self.codec is None:
            self.codec = build_visual_codec(self.config).to(self.device)
        rgb = load_clip(self.store, self.config.data, episode, key["frames"], key["main"])
        self.counts["encoded"] += 1
        value = encode_views(self.codec, rgb.to(self.device), main=key["main"])
        return place_cameras(value, self.config.data.camera_slots, main=key["main"])

    def get(self, episode, indices, main=False):
        key = self._key(episode, indices, main)
        path = self.path(key)
        if path.is_file():
            self.counts["hits"] += 1
            return self._load(path, key)
        with cache_lock(self.root / "locks" / (digest(key)[:3] + ".lock")):
            if path.is_file():
                self.counts["hits"] += 1
                return self._load(path, key)
            value = self._encode(episode, key)
            cpu = value.detach().cpu().contiguous()
            expected_dtype = (
                torch.bfloat16 if self.config.codec.precision == "bf16" else torch.float32
            )
            if (
                tuple(cpu.shape) != self._shape(key)
                or cpu.dtype != expected_dtype
                or not torch.isfinite(cpu).all()
            ):
                raise ValueError("VAE encoder output differs from its cache specification")
            with atomic_path(path) as temporary:
                save_file(
                    {"latent": cpu},
                    temporary,
                    metadata={"key": digest(key), "sha256": tensor_checksum(cpu)},
                )
            self.counts["writes"] += 1
            return value
