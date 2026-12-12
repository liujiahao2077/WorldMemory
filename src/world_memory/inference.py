"""Recurrent policy rollout with one clean-context write per decision."""

from __future__ import annotations

import numpy as np
import torch

from .camera_layout import camera_validity, place_cameras
from .camera_masks import canvas_shape, mask_latents
from .codec import encode_views
from .conditioning import executed_action_condition
from .image_preprocessing import resize_for_config
from .scheduling import inference_schedule
from .temporal import query_metadata


class Policy:
    def __init__(self, model, codec, text, normalization, config, device):
        self.model, self.codec, self.text = model.eval(), codec, text
        self.normalization, self.config, self.device = normalization, config, device
        self.reset()

    def reset(self, *, control_frequency=None):
        frequency = (
            self.config.data.control_frequency if control_frequency is None else control_frequency
        )
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError("Policy control frequency must be finite and positive")
        self.control_frequency = float(frequency)
        self.memory = None
        self.times = []
        self.pending = None
        self.executed = []
        self.first_frame = None
        self.first_frame_time = None

    def observation_state(self, observation):
        """Assemble the measured state required by the exported policy interface."""
        state = np.asarray(observation["proprio"], dtype=np.float32)
        if self.config.data.state_encoding == "libero_flu_bi":
            joint = np.asarray(observation["joint_state"], dtype=np.float32)
            if state.shape != (8,) or joint.shape != (7,):
                raise ValueError("LIBERO requires joint7 and EE/finger8 observations")
            state = np.concatenate((joint, state))
        return state

    def environment_action(self, action, proprio):
        """Decode a predicted command using the state immediately before submission."""
        if self.config.data.action_encoding == "native":
            return action
        from .control_encoding import decode_controls

        value = decode_controls(
            torch.as_tensor(action, dtype=torch.float32),
            torch.as_tensor(proprio, dtype=torch.float32),
            self.config.data.action_encoding,
        ).numpy()
        return np.clip(value, -1, 1)

    def record_action(self, action, proprio, timestamp):
        """Record one submitted control and the measured state before execution."""
        d = self.config.data
        action = np.asarray(action, dtype=np.float32)
        proprio = np.asarray(proprio, dtype=np.float32)
        timestamp = float(timestamp)
        if (
            action.shape != (d.action_dim,)
            or proprio.shape != (d.state_dim,)
            or not np.isfinite(action).all()
            or not np.isfinite(proprio).all()
            or not np.isfinite(timestamp)
        ):
            raise ValueError("Executed controls require finite action, measured state and time")
        if not self.times or timestamp < self.times[-1]:
            raise ValueError("Executed controls must follow the committed observation")
        if self.executed and timestamp <= self.executed[-1][2]:
            raise ValueError("Executed controls must advance in time")
        self.executed.append((action.copy(), proprio.copy(), timestamp))
        self.executed = self.executed[-d.execute_actions :]

    def observe(self, rgb, timestamp):
        timestamp = float(timestamp)
        if self.times and timestamp <= self.times[-1]:
            raise ValueError("New observations must follow the committed memory time")
        self.pending = rgb, timestamp

    def _context(self, rgb, timestamp, instruction, proprio):
        d = self.config.data
        images = []
        for view in d.views:
            image = torch.as_tensor(np.asarray(rgb[view]).copy())
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError("Policy RGB cameras use HWC layout")
            images.append(image.permute(2, 0, 1))
        clips = torch.stack([resize_for_config(image, d) for image in images])[:, :, None]
        observed = place_cameras(encode_views(self.codec, clips.to(self.device)), d.camera_slots)[
            None
        ]
        if instruction not in self.text:
            raise KeyError(f"Instruction has no frozen text features: {instruction!r}")
        text, valid = self.text[instruction]
        state = torch.as_tensor(proprio, device=self.device, dtype=torch.float32)[None]
        previous = self.times[-1] if self.times else timestamp
        time = torch.tensor(
            [[timestamp, timestamp - previous, len(self.times), int(bool(self.times))]],
            dtype=torch.float32,
            device=self.device,
        )
        executed = executed_action_condition(
            self.config,
            self.normalization,
            [row[0] for row in self.executed],
            [row[1] for row in self.executed],
            [row[2] for row in self.executed],
            timestamp,
            device=self.device,
        )
        anchor = {}
        cameras = camera_validity(d, self.device)
        if cameras is not None:
            anchor["camera_valid"] = cameras[None]
        if self.first_frame is None:
            with torch.autocast(observed.device.type, enabled=False):
                latent = encode_views(self.codec, clips[:1].to(self.device), main=True)
            self.first_frame = latent[None].detach().clone()
            self.first_frame_time = timestamp
        anchor.update(
            {
                "first_frame": self.first_frame,
                "first_frame_meta": torch.tensor(
                    [[self.first_frame_time, 0.0, 0.0, 0.0]],
                    dtype=torch.float32,
                    device=self.device,
                ),
                "first_frame_valid": torch.tensor([True], device=self.device),
            }
        )
        context = self.model.prepare_context(
            observed,
            self.memory,
            time,
            text[None].to(self.device),
            valid[None].to(self.device),
            self.normalization.state(state),
            **{key: value[None] for key, value in executed.items()},
            **anchor,
        )
        return context

    @torch.no_grad()
    def act(self, instruction, proprio):
        if self.pending is None:
            raise RuntimeError("A policy decision needs a new observation")
        rgb, timestamp = self.pending
        self.pending = None
        c, d, m = self.config, self.config.data, self.config.model
        cache = self._context(rgb, timestamp, instruction, proprio)
        times = self.times + [timestamp]
        previous = self.times[-1] if self.times else timestamp
        interval = d.execute_actions / self.control_frequency
        seeds = torch.randint(0, 2**31 - 1, (3,)).tolist()
        generators = [torch.Generator(device=self.device).manual_seed(seed) for seed in seeds]
        metadata = query_metadata(
            timestamp,
            len(times) - 1,
            previous,
            [timestamp + d.future_offsets[i] / self.control_frequency for i in [4, 8]],
            [],
            [],
            [timestamp + i / self.control_frequency for i in range(d.action_horizon)],
            interval,
        )
        metadata.pop("time")
        metadata = {key: value[None].to(self.device) for key, value in metadata.items()}
        height, width = canvas_shape(d.image_size)
        dtype = next(self.model.parameters()).dtype
        future = torch.randn(
            1,
            m.latent_channels,
            2,
            height // 16,
            width // 16,
            device=self.device,
            dtype=dtype,
            generator=generators[0],
        )
        future = mask_latents(future, len(d.views), camera_validity(d, self.device))
        actions = torch.randn(
            1,
            d.action_horizon,
            d.action_dim,
            device=self.device,
            dtype=dtype,
            generator=generators[1],
        )
        history = torch.empty(
            1,
            0,
            m.latent_channels,
            2,
            d.image_size // 16,
            d.image_size // 16,
            device=self.device,
            dtype=dtype,
        )
        history_valid = torch.empty(1, 0, device=self.device, dtype=torch.bool)
        video_schedule = inference_schedule(c.denoising_steps, c.video_shift, self.device)
        action_schedule = inference_schedule(c.denoising_steps, c.action_shift, self.device)
        for sv, next_sv, sa, next_sa in zip(
            video_schedule[:-1], video_schedule[1:], action_schedule[:-1], action_schedule[1:]
        ):
            output = self.model.denoise(
                cache,
                future,
                history,
                actions,
                sv[None],
                sa[None],
                **metadata,
                history_valid=history_valid,
            )
            video_delta, action_delta = next_sv - sv, next_sa - sa
            future = mask_latents(
                (future.float() + video_delta * output["future"].float()).to(dtype),
                len(d.views),
                camera_validity(d, self.device),
            )
            actions = (actions.float() + action_delta * output["actions"].float()).to(dtype)
        self.memory = cache.memory
        self.times = times
        self.executed.clear()
        state = torch.as_tensor(proprio, device=self.device, dtype=torch.float32)[None]
        decoded = self.normalization.inverse_actions(
            actions.float(), state, d.relative_action_dims
        )[0]
        return {"actions": decoded, "execute": decoded[: d.execute_actions]}
