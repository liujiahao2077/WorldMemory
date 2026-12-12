"""Frozen instruction features shared by training and inference."""

from pathlib import Path

import torch

from .cache_io import atomic_path, cache_lock
from .config import digest
from .identity import atomic_json, checkpoint_identity, sha256


def text_identity(config):
    def portable(path):
        return [
            {key: record[key] for key in ("size", "sha256")} for record in checkpoint_identity(path)
        ]

    return {
        "checkpoint": portable(config.text.checkpoint),
        "tokenizer": portable(config.text.tokenizer),
        "max_length": config.text.max_length,
    }


def encode_prompts(config, prompts, device, output=None):
    device = torch.device(device)
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        return _encode_prompts(config, prompts, device, output)


def _encode_prompts(config, prompts, device, output=None):
    from .text import TextEncoder

    prompts = sorted(set(prompts))
    encoder = TextEncoder(config.text).to(device)
    result, records = {}, {}
    try:
        for prompt in prompts:
            features, valid = encoder([prompt])
            result[prompt] = (features[0].cpu().contiguous(), valid[0].cpu().contiguous())
            if output is not None:
                root = Path(output)
                root.mkdir(parents=True, exist_ok=True)
                name = digest(prompt) + ".pt"
                with atomic_path(root / name) as temporary:
                    with open(temporary, "wb") as handle:
                        torch.save(
                            {"features": result[prompt][0], "valid": result[prompt][1]}, handle
                        )
                records[prompt] = {"file": name, "sha256": sha256(root / name)}
        if output is not None:
            atomic_json(
                Path(output) / "complete.json",
                {
                    "format": "world_memory_text_cache",
                    "identity": text_identity(config),
                    "records": records,
                },
            )
    finally:
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def ensure_prompts(config, prompts, device):
    """Publish a complete instruction cache once across training jobs."""
    import json

    if not config.data.cache_dir:
        return
    root = Path(config.data.cache_dir)
    identity = text_identity(config)
    with cache_lock(root / ".build.lock"):
        marker = root / "complete.json"
        if marker.is_file():
            index = json.loads(marker.read_text())
            if (
                index.get("format") != "world_memory_text_cache"
                or index.get("identity") != identity
            ):
                raise ValueError("Text cache encoding identity differs")
            records = index["records"]
            if set(prompts) <= records.keys() and all(
                (root / records[prompt]["file"]).is_file() for prompt in set(prompts)
            ):
                return identity
            prompts = sorted(set(prompts) | records.keys())
        encode_prompts(config, prompts, device, root)
    return identity


def load_prompts(config, prompts, device, *, identity=None):
    import json

    if not config.data.cache_dir:
        return encode_prompts(config, prompts, device)
    identity = identity or ensure_prompts(config, prompts, device)
    root = Path(config.data.cache_dir)
    index = json.loads((root / "complete.json").read_text())
    if index["format"] != "world_memory_text_cache" or index["identity"] != identity:
        raise ValueError("Text cache encoding identity differs")
    result = {}
    for prompt in set(prompts):
        record = index["records"][prompt]
        path = root / record["file"]
        if path.parent.resolve() != root.resolve() or sha256(path) != record["sha256"]:
            raise ValueError("Text cache entry failed integrity")
        value = torch.load(path, map_location="cpu", weights_only=True)
        result[prompt] = (value["features"], value["valid"])
    return result
