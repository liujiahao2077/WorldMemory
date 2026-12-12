"""Episode sources with explicit camera and timestamp mappings."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from ..identity import sha256, verify_record


class EpisodeManifest:
    def __init__(self, path, split="train", verify=True):
        self.path = Path(path).resolve()
        value = json.loads(self.path.read_text())
        if value.get("format") != "episode_manifest" or value.get("schema") != 1:
            raise ValueError("Expected an episode_manifest schema 1")
        self.identity = sha256(self.path)
        self.episodes = [e for e in value["episodes"] if e["split"] == split]
        self.records = value["files"]
        if not self.episodes:
            raise ValueError(f"Manifest contains no {split} episodes")
        ids = [e["id"] for e in value["episodes"]]
        if len(set(ids)) != len(ids):
            raise ValueError("Episode identifiers must be globally unique")
        for e in self.episodes:
            if (
                e["length"] < 1
                or not e.get("views")
                or not isinstance(e.get("instruction", ""), str)
            ):
                raise ValueError("Invalid episode metadata")
        paths = {str(Path(record["path"]).resolve()) for record in self.records}
        for e in value["episodes"]:
            specs = list(e["views"].values()) + [
                e[k] for k in ["actions", "proprio", "timestamps"] if k in e
            ]
            for spec in specs:
                if "path" in spec and str(Path(spec["path"]).resolve()) not in paths:
                    raise ValueError("Every referenced source must have an integrity record")
        if verify:
            for record in self.records:
                verify_record(record)


class EpisodeStore:
    """Bounded read-through cache; the trainer alone advances episode state.

    Array and video sources share the manifest camera and timestamp mapping.
    """

    def __init__(self, manifest: EpisodeManifest, views, *, array_cache=4):
        self.manifest, self.views = manifest, list(views)
        self.arrays = OrderedDict()
        self.numeric_arrays = OrderedDict()
        self._rgb_file = None
        self.array_cache = array_cache
        for episode in manifest.episodes:
            if set(self.views) - set(episode["views"]):
                raise ValueError(f"Episode {episode['id']} lacks a requested camera")

    def _array(self, path):
        if path not in self.arrays:
            self.arrays[path] = np.load(path, allow_pickle=False, mmap_mode="r")
            if len(self.arrays) > self.array_cache:
                _, old = self.arrays.popitem(last=False)
                if hasattr(old, "close"):
                    old.close()
        self.arrays.move_to_end(path)
        return self.arrays[path]

    def _field(self, episode, key):
        spec = episode.get(key)
        if spec is None:
            return None
        if "values" in spec:
            return np.asarray(spec["values"])
        if spec["kind"] == "numpy":
            array = self._array(spec["path"])
            array = array[spec["key"]] if spec.get("key") else array
            start = spec.get("start", 0)
            return array[start : start + episode["length"]]
        if spec["kind"] == "hdf5":
            import h5py

            with h5py.File(spec["path"], "r") as f:
                return np.asarray(f[spec["key"]])
        raise ValueError(f"Unsupported numeric source {spec['kind']}")

    def _numeric_cached(self, episode_index, key):
        identity = (episode_index, key)
        if identity not in self.numeric_arrays:
            self.numeric_arrays[identity] = self._field(self.manifest.episodes[episode_index], key)
            if len(self.numeric_arrays) > 3 * self.array_cache:
                self.numeric_arrays.popitem(last=False)
        self.numeric_arrays.move_to_end(identity)
        return self.numeric_arrays[identity]

    def timestamps(self, episode_index):
        e = self.manifest.episodes[episode_index]
        value = self._numeric_cached(episode_index, "timestamps")
        if value is None:
            fps = e.get("fps")
            if fps is None or fps <= 0:
                raise ValueError("Episodes need real timestamps or an explicit sampling frequency")
            value = np.arange(e["length"], dtype=np.float64) / fps
        value = np.asarray(value, dtype=np.float64)
        if (
            value.shape != (e["length"],)
            or not np.isfinite(value).all()
            or np.any(np.diff(value) <= 0)
        ):
            raise ValueError("Episode timestamps must be finite and strictly increasing")
        return value

    def numeric(self, episode, key):
        value = self._numeric_cached(episode, key)
        if value is None:
            raise ValueError(f"Episode lacks {key}")
        if len(value) != self.manifest.episodes[episode]["length"] or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} length or values")
        return np.asarray(value)

    def frame(self, episode, index, view):
        e = self.manifest.episodes[episode]
        if not 0 <= index < e["length"]:
            raise IndexError("RGB index outside episode")
        spec = e["views"][view]
        if spec["kind"] == "numpy":
            arr = self._array(spec["path"])
            arr = arr[spec["key"]] if spec.get("key") else arr
            rgb = np.asarray(arr[spec.get("start", 0) + index])
        elif spec["kind"] == "hdf5":
            import h5py

            if self._rgb_file is None or self._rgb_file.filename != spec["path"]:
                if self._rgb_file is not None:
                    self._rgb_file.close()
                self._rgb_file = h5py.File(spec["path"], "r")
            rgb = np.asarray(self._rgb_file[spec["key"]][index])
        elif spec["kind"] == "video":
            import av

            source_index = index + spec.get("start_frame", 0)
            with av.open(spec["path"]) as container:
                stream = container.streams.video[0]
                fps = float(stream.average_rate)
                if abs(fps - spec["fps"]) > 1e-4:
                    raise ValueError("Video frequency differs from the manifest")
                target = float(spec.get("start_seconds", 0)) + source_index / fps
                container.seek(max(0, int(target / stream.time_base)), stream=stream, backward=True)
                rgb = None
                for frame in container.decode(stream):
                    if frame.pts is None:
                        raise ValueError("Video frame has no presentation timestamp")
                    time = float(frame.pts * stream.time_base)
                    if time + 0.25 / fps >= target:
                        if abs(time - target) > 0.51 / fps:
                            raise ValueError(
                                "Decoded frame does not match the requested source index"
                            )
                        rgb = frame.to_ndarray(format="rgb24")
                        break
                if rgb is None:
                    raise ValueError("Video ends before its declared episode frames")
        else:
            raise ValueError(f"Unknown RGB source: {spec['kind']}")
        if spec.get("codec") == "xpolicylab":
            from ..vendor.image_codec import decode_image_bit

            rgb = decode_image_bit(rgb)
        elif spec.get("codec") is not None:
            raise ValueError(f"Unknown image codec: {spec['codec']}")
        if spec.get("flip_vertical", False):
            rgb = rgb[::-1]
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Source RGB must be uint8 HWC")
        return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)

    def close(self):
        if self._rgb_file is not None:
            self._rgb_file.close()
            self._rgb_file = None
        for value in self.arrays.values():
            if hasattr(value, "close"):
                value.close()
        self.arrays.clear()
        self.numeric_arrays.clear()
