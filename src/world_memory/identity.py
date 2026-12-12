"""Content identities, safe JSON writes, and immutable dependency checks."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def file_record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha256(path)}


def verify_record(record):
    p = Path(record["path"])
    if not p.is_file() or p.stat().st_size != record["size"] or sha256(p) != record["sha256"]:
        raise ValueError(f"Immutable dependency changed: {p}")


def checkpoint_identity(path):
    root = Path(path)
    if root.is_file():
        return [file_record(root)]
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix in {".json", ".safetensors", ".pth", ".model"}
    )
    if not files:
        raise FileNotFoundError(f"Empty model dependency: {root}")
    return [file_record(p) for p in files]
