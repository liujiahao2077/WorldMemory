"""Chronological observations, frozen latent targets and recurrent batch state."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .camera_layout import camera_validity
from .conditioning import executed_action_condition
from .recall_sampling import recall_windows
from .temporal import observation_grid, query_metadata, select_history
from .video_cache import VideoCache


@dataclass
class EpisodeState:
    memory: torch.Tensor | None = None
    frames: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    first_frame: torch.Tensor | None = None
    first_frame_time: float | None = None


class BatchBuilder:
    def __init__(self, config, store, text, normalization, device):
        self.config, self.store, self.text = config, store, text
        self.normalization, self.device = normalization, device
        self.video = VideoCache(config, store, device)

    def encode(self, episode, indices, main=False):
        return self.video.get(episode, indices, main)

    def timestamp(self, episode, index):
        times = self.store.timestamps(episode)
        if index < len(times):
            return float(times[index])
        interval = (
            float(np.median(np.diff(times)))
            if len(times) > 1
            else 1 / self.store.manifest.episodes[episode]["fps"]
        )
        return float(times[-1] + (index - len(times) + 1) * interval)

    def context(self, episode, frame, state):
        data = self.store.manifest.episodes[episode]
        timestamp = self.timestamp(episode, frame)
        previous = state.times[-1] if state.times else timestamp
        count = len(state.frames)
        time = torch.tensor(
            [timestamp, timestamp - previous, count, int(bool(count))], dtype=torch.float32
        )
        text, valid = self.text[data["instruction"]]
        normalization = self.normalization
        proprio = torch.from_numpy(self.store.numeric(episode, "proprio")[frame].copy()).float()
        observed = self.encode(episode, [frame])
        return {
            "observed": observed[None],
            "memory": None if state.memory is None else state.memory[None],
            "time": time[None].to(self.device),
            "text": text[None].to(self.device),
            "text_valid": valid[None].to(self.device),
            "state": normalization.state(proprio)[None].to(self.device),
            **self.camera_metadata(context=True),
            **{
                key: value[None]
                for key, value in self.anchor_inputs(episode, frame, state, observed).items()
            },
            **{
                key: value[None]
                for key, value in self.executed_condition(episode, frame, state).items()
            },
        }

    def anchor_inputs(self, episode, frame, state, observed):
        anchor_time = self.timestamp(episode, 0)
        if state.first_frame is None:
            latent = observed if frame == 0 else self.encode(episode, [0])
            state.first_frame = latent[:, :1, :, : latent.shape[-2]].detach().clone()
            state.first_frame_time = anchor_time
        return {
            "first_frame": state.first_frame,
            "first_frame_meta": torch.tensor(
                [state.first_frame_time, 0.0, 0.0, 0.0],
                dtype=torch.float32,
                device=self.device,
            ),
            "first_frame_valid": torch.tensor(True, device=self.device),
        }

    def executed_condition(self, episode, frame, state):
        data = self.store.manifest.episodes[episode]
        start = max(
            state.frames[-1] if state.frames else frame,
            int(data.get("policy_start", 0)),
            frame - self.config.data.execute_actions,
        )
        indices = np.arange(start, frame)
        return executed_action_condition(
            self.config,
            self.normalization,
            self.store.numeric(episode, "actions")[indices],
            self.store.numeric(episode, "proprio")[indices],
            self.store.timestamps(episode)[indices],
            self.timestamp(episode, frame),
            device=self.device,
        )

    def camera_metadata(self, *, context=False):
        valid = camera_validity(self.config.data, self.device)
        return {} if valid is None else {"camera_valid": valid[None] if context else valid}

    @torch.no_grad()
    def prefill(self, model, episode, first_decision):
        state = EpisodeState()
        for frame in observation_grid(first_decision, self.config.data.execute_actions):
            cache = model.prepare_context(**self.context(episode, frame, state))
            state.memory = cache.memory[0].detach()
            state.frames.append(frame)
            state.times.append(self.timestamp(episode, frame))
        return state

    def build(self, frames, states, model):
        d, m = self.config.data, self.config.model
        rows, next_states = [], []
        for frame, state in zip(frames, states, strict=True):
            e = self.store.manifest.episodes[frame.episode]
            index = frame.index
            if frame.reset:
                state = self.prefill(model, frame.episode, index)
            if state is None or (state.frames and index <= state.frames[-1]):
                raise ValueError("Episode observations must advance chronologically")
            times = state.times + [self.timestamp(frame.episode, index)]
            observed_frames = state.frames + [index]
            previous = times[-2] if len(times) > 1 else times[-1]
            fps_interval = self.timestamp(frame.episode, index + 1) - times[-1]
            interval = d.execute_actions * fps_interval
            future_indices = [index + offset for offset in d.future_offsets]

            clip = self.encode(frame.episode, future_indices)
            histories, history_times, history_counts, history_valid = [], [], [], []
            windows = recall_windows(state.frames, d.recall_stride, index)
            for start in select_history(len(windows), m.history_queries):
                valid = start is not None
                if valid:
                    ids = windows[start]
                    target_times = [self.timestamp(frame.episode, i) for i in ids]
                    target_counts = np.interp(target_times, times, np.arange(len(times))).tolist()
                    latent = self.encode(frame.episode, ids, main=True)
                else:
                    target_times = [0.0] * 5
                    target_counts = [0] * 5
                    latent = clip.new_zeros(
                        m.latent_channels, 2, d.image_size // 16, d.image_size // 16
                    )
                history_times.append(target_times)
                history_counts.append(target_counts)
                histories.append(latent)
                history_valid.append(valid)
            action_ids = np.arange(index, index + d.action_horizon)

            action_valid = np.ones(d.action_horizon, dtype=bool)
            action = self.store.numeric(frame.episode, "actions")[
                action_ids.clip(max=e["length"] - 1)
            ].copy()
            proprio = self.store.numeric(frame.episode, "proprio")[index].copy()
            normalization = self.normalization
            if d.action_encoding == "libero_flu_bi":
                paired_states = self.store.numeric(frame.episode, "proprio")[
                    action_ids.clip(max=e["length"] - 1)
                ].copy()
                action = normalization.actions(
                    torch.from_numpy(action).float(), torch.from_numpy(paired_states).float()
                ).to(self.device)
            else:
                action = normalization.actions(torch.from_numpy(action).float()).to(self.device)
            text, text_valid = self.text[e["instruction"]]
            row = {
                "observed": clip[:, :1],
                "future": clip[:, 1:],
                "history": torch.stack(histories),
                "actions": action,
                "history_valid": torch.tensor(history_valid, device=self.device, dtype=torch.bool),
                "future_valid": torch.ones(1, 2, device=self.device, dtype=torch.bool),
                "action_valid": torch.from_numpy(action_valid).to(self.device),
                "text": text.to(self.device),
                "text_valid": text_valid.to(self.device),
                "state": normalization.state(torch.from_numpy(proprio).float()).to(self.device),
                **self.anchor_inputs(frame.episode, index, state, clip[:, :1]),
                **self.executed_condition(frame.episode, index, state),
                **self.camera_metadata(),
                **{
                    k: v.to(self.device)
                    for k, v in query_metadata(
                        times[-1],
                        len(times) - 1,
                        previous,
                        [self.timestamp(frame.episode, future_indices[j]) for j in [4, 8]],
                        history_times,
                        history_counts,
                        [self.timestamp(frame.episode, i) for i in action_ids],
                        interval,
                    ).items()
                },
            }

            row["memory"] = (
                torch.zeros_like(model.memory_seed) if state.memory is None else state.memory
            )
            row["memory_reset"] = torch.tensor(state.memory is None, device=self.device)
            rows.append(row)
            next_states.append(
                EpisodeState(
                    None, observed_frames, times, state.first_frame, state.first_frame_time
                )
            )
        return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}, next_states
