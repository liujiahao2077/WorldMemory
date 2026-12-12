"""Observed-memory grids and temporally grounded reconstruction queries."""

from __future__ import annotations

import numpy as np
import torch


def select_history(count, queries, generator=None):
    """Sample one past window per temporal stratum."""
    starts = count
    if starts <= 0:
        return [None] * queries
    bounds = np.linspace(0, starts, queries + 1).astype(int)
    chosen = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi <= lo:
            chosen.append(min(lo, starts - 1))
        else:
            chosen.append(int(torch.randint(lo, hi, (), generator=generator)))
    return chosen


def observation_grid(first_decision, stride):
    """Build memory before the first supervised decision."""
    return list(range(0, first_decision, stride))


def query_metadata(
    current_time,
    current_count,
    previous_time,
    future_times,
    history_times,
    history_counts,
    action_times,
    interval,
):
    """Four scalars: episode time, preceding interval, observation index, index interval."""
    current = [current_time, current_time - previous_time, current_count, 1 if current_count else 0]
    future = [
        [
            t,
            t - (current_time if i == 0 else future_times[i - 1]),
            current_count + (t - current_time) / interval,
            (t - (current_time if i == 0 else future_times[i - 1])) / interval,
        ]
        for i, t in enumerate(future_times)
    ]
    history = []
    for times, indices in zip(history_times, history_counts):
        history.append(
            [
                [times[0], 0, indices[0], 0],
                [times[-1], times[-1] - times[0], indices[-1], indices[-1] - indices[0]],
            ]
        )
    action = [
        [
            t,
            0 if i == 0 else t - action_times[i - 1],
            current_count + (t - current_time) / interval,
            0 if i == 0 else (t - action_times[i - 1]) / interval,
        ]
        for i, t in enumerate(action_times)
    ]
    return {
        "time": torch.tensor(current, dtype=torch.float32),
        "future_meta": torch.tensor(future, dtype=torch.float32),
        "history_meta": torch.tensor(history, dtype=torch.float32).reshape(-1, 2, 4),
        "action_meta": torch.tensor(action, dtype=torch.float32),
    }
