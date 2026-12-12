"""Time-aligned executed controls shared by memory, world and action prediction."""

from __future__ import annotations

import numpy as np
import torch


def executed_action_condition(
    config, normalization, actions, states, times, current_time, *, device, coordinate_valid=None
):
    """Encode recent commands relative to their measured pre-execution states.

    Times identify command submission, strictly before the current observation.
    Padding has no semantic value and is excluded by the condition mask.
    """
    d = config.data
    actions = np.asarray(actions, dtype=np.float32).reshape(-1, d.action_dim)
    states = np.asarray(states, dtype=np.float32).reshape(-1, d.state_dim)
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (len(actions),) or len(states) != len(actions):
        raise ValueError("Executed controls, measured states and timestamps must align")
    if (
        not np.isfinite(actions).all()
        or not np.isfinite(states).all()
        or not np.isfinite(times).all()
        or not np.isfinite(current_time)
        or np.any(np.diff(times) <= 0)
        or np.any(times >= current_time)
    ):
        raise ValueError("Executed controls must be finite and strictly precede observation time")

    capacity = d.execute_actions
    actions, states, times = actions[-capacity:], states[-capacity:], times[-capacity:]
    count = len(times)
    values = torch.zeros(capacity, d.action_dim, device=device, dtype=torch.float32)
    metadata = torch.zeros(capacity, 4, device=device, dtype=torch.float32)
    valid = torch.arange(capacity, device=device) < count
    if count:
        relative = actions.copy()
        relative[:, : d.relative_action_dims] -= states[:, : d.relative_action_dims]
        if d.action_encoding == "libero_flu_bi":
            values[:count] = normalization.actions(
                torch.as_tensor(relative, device=device), torch.as_tensor(states, device=device)
            )
        else:
            values[:count] = normalization.actions(torch.as_tensor(relative, device=device))
        if coordinate_valid is not None:
            coordinates = torch.as_tensor(coordinate_valid[-capacity:], device=device)
            values[:count] = values[:count].masked_fill(~coordinates, 0)
            valid[:count] &= coordinates.any(-1)
        metadata[:count] = torch.as_tensor(
            np.stack(
                [
                    times,
                    current_time - times,
                    np.arange(count),
                    np.r_[0.0, np.diff(times)],
                ],
                axis=-1,
            ),
            device=device,
            dtype=torch.float32,
        )
    return {
        "executed_actions": values,
        "executed_action_meta": metadata,
        "executed_action_valid": valid,
    }
