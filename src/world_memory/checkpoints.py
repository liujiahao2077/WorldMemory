"""Model weights and benchmark-specific control statistics."""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .models.world import WorldActionModel
from .normalization import Normalization


def _weights(path):
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "worldmemory":
                raise ValueError("Expected a WorldMemory checkpoint")
            return (
                meta["benchmark"],
                {k: f.get_tensor(k) for k in f.keys()},
                json.loads(meta.get("normalization", "null")),
            )
    policy = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if policy["format"] != "world_memory_policy":
        raise ValueError("Expected a WorldMemory policy export")
    data = policy["architecture"]["data"]
    interface = (data["action_dim"], data["state_dim"])
    benchmark = {(80, 80): "base", (14, 14): "rmbench", (7, 15): "robomemarena"}[interface]
    return benchmark, policy["model"], policy["normalization"]


def load_checkpoint(path, config, device="cpu", *, training=False):
    benchmark, weights, stats = _weights(Path(path))
    if benchmark != config.benchmark and not (training and benchmark == "base"):
        raise ValueError(f"Cannot use {benchmark} weights for {config.benchmark} in this mode")
    normalizer = None if benchmark == "base" else Normalization(stats).validate(config)
    with torch.device("meta"):
        model = WorldActionModel(config)
    model.load_state_dict(weights, strict=True, assign=True)
    model.to(device=device, dtype=torch.float32 if training else torch.bfloat16)
    return model.train(training), normalizer


def save_checkpoint(path, weights, config, normalization):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["recipe", "methods", "frame_contract"]
    for key, method in [
        ("action", config.data.action_normalization),
        ("state", config.data.state_normalization),
    ]:
        for stat in ("mean", "std") if method == "zscore" else ("min", "max"):
            fields.append(f"{key}_{stat}")
    stats = {k: normalization.value[k] for k in fields if k in normalization.value}
    metadata = {
        "format": "worldmemory",
        "benchmark": config.benchmark,
        "normalization": json.dumps(stats, separators=(",", ":"), allow_nan=False),
    }
    snapshot = {k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in weights.items()}
    tmp = path.with_suffix(".partial")
    save_file(snapshot, str(tmp), metadata=metadata)
    os.replace(tmp, path)
