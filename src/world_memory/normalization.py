"""Checkpoint-bound action transforms and training-split statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .control_encoding import LIBERO_FRAME_CONTRACT, encode_controls
from .identity import atomic_json
from .state_encoding import encode_state


def action_recipe(config):
    d = config.data
    result = {
        "action_dim": d.action_dim,
        "state_dim": d.state_dim,
        "relative_action_dims": d.relative_action_dims,
        "action_horizon": d.action_horizon,
        "hold_last": d.hold_last,
    }
    if d.state_encoding != "native":
        result["state_encoding"] = d.state_encoding
    if d.action_encoding != "native":
        result["action_encoding"] = d.action_encoding
    if d.state_normalization != "zscore":
        result["state_normalization"] = d.state_normalization
    return result


class Normalization:
    def __init__(self, value):
        self.value = value
        self.state_encoding = value.get("recipe", {}).get("state_encoding", "native")
        self.action_encoding = value.get("recipe", {}).get("action_encoding", "native")
        self.action_method = value.get("methods", {}).get("actions", "minmax")
        self.state_method = value.get("methods", {}).get("state", "zscore")
        if {self.action_method, self.state_method} - {"minmax", "zscore"}:
            raise ValueError("Unsupported checkpoint normalization method")

    def validate(self, config):
        if self.action_encoding == "libero_flu_bi" and (
            self.state_encoding != "libero_flu_bi"
            or self.action_method != "minmax"
            or self.state_method != "minmax"
        ):
            raise ValueError("LIBERO FLU controls use matched FLU state and minmax normalization")
        if self.state_encoding != config.data.state_encoding:
            raise ValueError("Checkpoint and configuration state encodings differ")
        if self.action_encoding != config.data.action_encoding:
            raise ValueError("Checkpoint and configuration control encodings differ")
        if self.state_method != config.data.state_normalization:
            raise ValueError("Checkpoint and configuration state normalizations differ")
        if self.action_method != config.data.action_normalization:
            raise ValueError("Checkpoint and configuration normalization methods differ")
        if "recipe" in self.value and self.value["recipe"] != action_recipe(config):
            raise ValueError("Normalization action convention differs")
        keys = (
            ("action_min", "action_max")
            if self.action_method == "minmax"
            else ("action_mean", "action_std")
        )
        state_keys = (
            ("state_mean", "state_std")
            if self.state_method == "zscore"
            else ("state_min", "state_max")
        )
        for key in (*keys, *state_keys):
            array = np.asarray(self.value[key])
            width = (
                config.data.encoded_state_dim if key.startswith("state") else config.data.action_dim
            )
            if array.shape != (width,) or not np.isfinite(array).all():
                raise ValueError(f"Invalid normalization statistic: {key}")
            if key.endswith("std") and np.any(array <= 0):
                raise ValueError(f"Normalization scales must be positive: {key}")
        if self.action_method == "minmax" and np.any(
            np.asarray(self.value["action_max"]) < np.asarray(self.value["action_min"])
        ):
            raise ValueError("Action ranges must be ordered")
        if self.state_method == "minmax" and np.any(
            np.asarray(self.value["state_max"]) < np.asarray(self.value["state_min"])
        ):
            raise ValueError("State ranges must be ordered")
        if self.action_encoding == "libero_flu_bi" and self.value.get(
            "frame_contract"
        ) != json.loads(json.dumps(LIBERO_FRAME_CONTRACT)):
            raise ValueError("LIBERO physical coordinate contract differs")
        return self

    @classmethod
    def load(cls, path, config, manifest=None):
        value = json.loads(Path(path).read_text())
        if value["format"] != "world_memory_normalization" or value["recipe"] != action_recipe(
            config
        ):
            raise ValueError("Normalization action convention differs")
        if manifest is not None and value["manifest"] != manifest:
            raise ValueError("Normalization belongs to a different training manifest")
        return cls(value).validate(config)

    def _tensor(self, key, target):
        return torch.as_tensor(self.value[key], device=target.device, dtype=target.dtype)

    def state(self, value):
        value = encode_state(value, self.state_encoding)
        if self.state_method == "zscore":
            result = (value - self._tensor("state_mean", value)) / self._tensor("state_std", value)
        else:
            scale, offset = self._minmax_parameters("state", value)
            result = value * scale + offset
        if self.state_encoding == "libero_flu_bi":
            result[..., 10:16] = value[..., 10:16]
            result = result.clamp(-5, 5)
        return result

    def _minmax_parameters(self, kind, value):
        low = self._tensor(kind + "_min", value)
        span = self._tensor(kind + "_max", value) - low
        constant = span < 1e-4
        scale = 2 / torch.where(constant, torch.full_like(span, 2), span)
        offset = torch.where(constant, -low, -1 - scale * low)
        return scale, offset

    def actions(self, value, state=None):
        value = encode_controls(value, state, self.action_encoding)
        if self.action_encoding == "libero_flu_bi":
            scale, offset = self._minmax_parameters("action", value)
            return (value * scale + offset).clamp(-5, 5)
        if self.action_method == "zscore":
            return (value - self._tensor("action_mean", value)) / self._tensor("action_std", value)
        low, high = self._tensor("action_min", value), self._tensor("action_max", value)
        scale = high - low
        return torch.where(scale > 1e-8, 2 * (value - low) / scale.clamp_min(1e-8) - 1, 0)

    def inverse_actions(self, value, state, relative_dims):
        if self.action_encoding == "libero_flu_bi":
            scale, offset = self._minmax_parameters("action", value)
            return (value - offset) / scale
        if self.action_method == "zscore":
            result = value * self._tensor("action_std", value) + self._tensor("action_mean", value)
        else:
            low, high = self._tensor("action_min", value), self._tensor("action_max", value)
            result = low + (value.clamp(-1, 1) + 1) * (high - low) / 2
        if relative_dims:
            result[..., :relative_dims] += state[..., None, :relative_dims]
        return result


def prepare_normalization(store, config, output):
    d = config.data
    low, high = np.full(d.action_dim, np.inf), np.full(d.action_dim, -np.inf)
    total, squared, count = np.zeros(d.encoded_state_dim), np.zeros(d.encoded_state_dim), 0
    state_low, state_high = (
        np.full(d.encoded_state_dim, np.inf),
        np.full(d.encoded_state_dim, -np.inf),
    )
    action_total, action_squared, action_count = np.zeros(d.action_dim), np.zeros(d.action_dim), 0
    for index, episode in enumerate(store.manifest.episodes):
        start = int(episode.get("policy_start", 0))
        state = store.numeric(index, "proprio").astype(np.float64)
        action = store.numeric(index, "actions").astype(np.float64)
        if state.shape[1] != d.state_dim or action.shape[1] != d.action_dim:
            raise ValueError(f"Numeric dimensions differ in {episode['id']}")
        encoded = encode_state(torch.from_numpy(state), d.state_encoding).numpy()
        total += encoded.sum(0)
        squared += np.square(encoded).sum(0)
        count += len(state)
        state_low = np.minimum(state_low, encoded.min(0))
        state_high = np.maximum(state_high, encoded.max(0))
        if d.action_encoding == "libero_flu_bi":
            values = encode_controls(
                torch.from_numpy(action), torch.from_numpy(state), d.action_encoding
            ).numpy()[start:]
            low = np.minimum(low, values.min(0))
            high = np.maximum(high, values.max(0))
            action_total += values.sum(0)
            action_squared += np.square(values).sum(0)
            action_count += len(values)
            continue
        origin = np.arange(start, len(state))
        for offset in range(d.action_horizon):
            requested = origin + offset
            keep = np.ones(len(origin), dtype=bool) if d.hold_last else requested < len(state)
            value = action[requested[keep].clip(max=len(state) - 1)].copy()
            if d.relative_action_dims:
                value[:, : d.relative_action_dims] -= state[origin[keep], : d.relative_action_dims]
            if len(value):
                low = np.minimum(low, value.min(0))
                high = np.maximum(high, value.max(0))
                if d.action_normalization == "zscore":
                    action_total += value.sum(0)
                    action_squared += np.square(value).sum(0)
                    action_count += len(value)
    if not count or not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Training split has no finite policy targets")
    mean = total / count
    value = {
        "format": "world_memory_normalization",
        "schema": 1,
        "manifest": store.manifest.identity,
        "recipe": action_recipe(config),
        "methods": {"actions": d.action_normalization, "state": d.state_normalization},
        "action_min": low.tolist(),
        "action_max": high.tolist(),
        "state_mean": mean.tolist(),
        "state_std": np.sqrt(np.maximum(squared / count - mean**2, 1e-8)).tolist(),
        "state_count": count,
    }
    if d.state_normalization == "minmax":
        value.update(state_min=state_low.tolist(), state_max=state_high.tolist())
    if d.action_encoding == "libero_flu_bi":
        value.update(
            frame_contract=json.loads(json.dumps(LIBERO_FRAME_CONTRACT)),
            stats_scope="all_source_rows_global_minmax_no_stepwise",
            state_passthrough=list(range(10, 16)),
            action_count=action_count,
        )
    if d.action_normalization == "zscore":
        action_mean = action_total / action_count
        value.update(
            action_mean=action_mean.tolist(),
            action_std=np.sqrt(
                np.maximum(action_squared / action_count - action_mean**2, 1e-8)
            ).tolist(),
            action_count=action_count,
        )
    Normalization(value).validate(config)
    atomic_json(output, value)
    return value
