"""Frozen instruction features prepared before parallel policy workers start."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from .cache_io import atomic_path, cache_lock
from .identity import atomic_json, sha256


def instructions(specifications):
    prompts = [item.get("instruction") for item in specifications]
    if not prompts or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        return None
    return sorted(set(prompts))


def encoder_files(config):
    files = []
    for value in (config.text.checkpoint, config.text.tokenizer):
        path = Path(value)
        paths = (
            [path]
            if path.is_file()
            else sorted(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix in {".json", ".safetensors", ".pth", ".model"}
            )
        )
        if not paths:
            raise FileNotFoundError(f"Empty text encoder dependency: {path}")
        for p in paths:
            stat = p.stat()
            files.append(
                {"path": str(p.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            )
    return files


def validate_features(config, values):
    for features, valid in values.values():
        if (
            features.shape != (config.text.max_length, config.model.text_dim)
            or features.dtype != torch.bfloat16
            or valid.dtype != torch.bool
            or valid.shape != (config.text.max_length,)
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Invalid evaluation text tensor")


def load_features(config, root, prompts=None):
    root = Path(root)
    marker = json.loads((root / "complete.json").read_text())
    if (
        marker.get("format") != "world_memory_evaluation_text_v1"
        or marker["text_config"] != asdict(config.text)
        or marker["encoder_files"] != encoder_files(config)
    ):
        raise ValueError("Evaluation text cache encoder differs from the policy")
    path = root / "features.pt"
    if sha256(path) != marker["sha256"]:
        raise ValueError("Evaluation text features failed integrity")
    values = torch.load(path, map_location="cpu", weights_only=True)
    if set(values) != set(marker["instructions"]):
        raise ValueError("Evaluation text cache instruction index differs")
    if prompts is not None and not set(prompts) <= values.keys():
        raise ValueError("Evaluation text cache lacks requested instructions")
    validate_features(config, values)
    return values


def prepare(config, prompts, root, device):
    from .text_cache import encode_prompts, text_identity

    root = Path(root)
    prompts = sorted(set(prompts))
    with cache_lock(root / ".build.lock"):
        if (root / "complete.json").exists():
            load_features(config, root, prompts)
            return {"instructions": len(prompts), "encoded": False, "path": str(root)}
        identity = text_identity(config)
        files = encoder_files(config)
        values = encode_prompts(config, prompts, device)
        validate_features(config, values)
        if files != encoder_files(config):
            raise ValueError("Text encoder files changed during encoding")
        with atomic_path(root / "features.pt") as temporary:
            with open(temporary, "wb") as handle:
                torch.save(values, handle)
        marker = {
            "format": "world_memory_evaluation_text_v1",
            "text_config": asdict(config.text),
            "encoder_identity": identity,
            "encoder_files": files,
            "instructions": prompts,
            "sha256": sha256(root / "features.pt"),
        }
        atomic_json(root / "complete.json", marker)
        load_features(config, root, prompts)
    return {"instructions": len(prompts), "encoded": True, "path": str(root)}
