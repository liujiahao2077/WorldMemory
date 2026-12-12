"""Shared historical generation, future generation and recurrent memory writing."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..camera_masks import mask_latents, token_valid
from .action_space import CoordinateAdapter, EmbodimentPrompt
from .attention import Expert, LayerNorm, attend, sinusoid, unpatchify
from .memory import GatedMemoryUpdate


@dataclass
class ContextCache:
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    valid: torch.Tensor
    memory: torch.Tensor
    world_context: torch.Tensor
    action_context: torch.Tensor
    text_valid: tuple[torch.Tensor, torch.Tensor]
    camera_valid: torch.Tensor | None = None
    history_context_valid: torch.Tensor | None = None


class TimeEncoding(nn.Module):
    """Embed four physical-time and sequence coordinates."""

    def __init__(self, width, frequencies=32):
        super().__init__()
        self.frequencies = frequencies
        self.projection = nn.Sequential(
            nn.Linear(4 * frequencies, width), nn.SiLU(), nn.Linear(width, width)
        )
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, metadata):
        emb = sinusoid(self.frequencies, metadata).flatten(-2)
        return self.projection(emb.to(self.projection[0].weight.dtype))


def spatial_positions(shape, times):
    """Positions follow latent time, image row and image column."""
    _, _, length, height, width = shape
    rows, cols = torch.meshgrid(
        torch.arange(height // 2, device=times.device),
        torch.arange(width // 2, device=times.device),
        indexing="ij",
    )
    count = rows.numel()
    result = times.new_zeros(times.shape[0], length, count, 3)
    result[..., 0] = times[:, :, None]
    result[..., 1] = rows.flatten()
    result[..., 2] = cols.flatten()
    return result.flatten(1, 2)


def generated_mask(
    history_valid,
    future_count,
    action_count,
    future_valid=None,
):
    """Isolate recall clips and allow actions to attend to future vision."""
    b, queries, count = history_valid.shape
    history_count = queries * count
    total = history_count + future_count + action_count
    mask = torch.zeros(b, total, total, dtype=torch.bool, device=history_valid.device)
    for q in range(queries):
        a, z = q * count, (q + 1) * count
        mask[:, a:z, a:z] = history_valid[:, q, None, :]
    valid = torch.cat(
        [
            history_valid.flatten(1),
            future_valid
            if future_valid is not None
            else torch.ones(b, future_count, dtype=torch.bool, device=mask.device),
            torch.ones(b, action_count, dtype=torch.bool, device=mask.device),
        ],
        1,
    )
    mask[:, history_count:] = valid[:, None]
    mask[:, history_count:, :history_count] = False
    mask[:, history_count : history_count + future_count, history_count + future_count :] = False
    return mask


class WorldActionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        m, d = config.model, config.data
        self.world = Expert(m.width, m.ffn, m, m.latent_channels * 4)
        self.world.patch_embedding = nn.Conv3d(
            m.latent_channels, m.width, (1, 2, 2), stride=(1, 2, 2)
        )
        self.action_coordinates = CoordinateAdapter(d.action_dim, d.action_indices)
        self.state_coordinates = CoordinateAdapter(d.encoded_state_dim, d.state_indices)
        self.action = Expert(
            m.action_width, m.action_ffn, m, self.action_coordinates.model_dim, action=True
        )
        self.action.input = nn.Linear(self.action_coordinates.model_dim, m.action_width)
        self.memory_seed = nn.Parameter(
            torch.randn(m.memory_tokens, m.width) / m.width**0.5,
        )
        self.memory_norm = LayerNorm(m.width, eps=1e-6)
        self.world_time = TimeEncoding(m.width)
        self.action_time = TimeEncoding(m.action_width)
        self.types = nn.Parameter(torch.zeros(4, m.width))
        self.executed_action_embedding = nn.Linear(self.action_coordinates.model_dim, m.text_dim)
        self.executed_action_time = TimeEncoding(m.text_dim)
        self.condition_types = nn.Parameter(torch.zeros(3, m.text_dim))
        self.state_embedding = nn.Linear(self.state_coordinates.model_dim, m.text_dim)
        self.memory_update = GatedMemoryUpdate(m.width)
        self.anchor_type = nn.Parameter(torch.zeros(m.width))
        self.embodiment_prompt = EmbodimentPrompt(
            m.embodiment_count, m.embodiment_tokens, m.action_width
        )

    def generation_mask(self, history_valid, future_count, action_count, future_valid=None):
        return generated_mask(
            history_valid,
            future_count,
            action_count,
            future_valid,
        )

    def initial_memory(self, batch):
        return self.memory_seed[None].expand(batch, -1, -1)

    def write_memory(self, hidden, previous, reset=None):
        """Finalize the persistent state before the last prediction block reads it."""
        candidate = self.memory_norm(hidden)
        return self.memory_update(candidate, previous, reset)

    def embed_video(self, x):
        return (
            self.world.patch_embedding(x.to(self.world.patch_embedding.weight.dtype))
            .flatten(2)
            .transpose(1, 2)
        )

    @staticmethod
    def embed_count(x):
        return x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2)

    def contexts(
        self,
        text,
        valid,
        state,
        executed_actions,
        executed_action_meta,
        executed_action_valid,
    ):
        """Language, measured state and executed controls condition both experts."""
        text = text.to(self.world.text_embedding[0].weight.dtype)
        text = text + self.condition_types[0].to(text.dtype)
        state = self.state_coordinates.encode(state).to(self.state_embedding.weight.dtype)
        state = self.state_embedding(state) + self.condition_types[1].to(text.dtype)
        text = torch.cat([text, state[:, None]], 1)
        valid = torch.cat([valid, torch.ones_like(valid[:, :1])], 1)
        mask = executed_action_valid[..., None]
        controls = torch.where(mask, executed_actions, 0).to(
            self.executed_action_embedding.weight.dtype
        )
        metadata = torch.where(mask, executed_action_meta, 0)
        controls = (
            self.executed_action_embedding(self.action_coordinates.encode(controls))
            + self.executed_action_time(metadata)
            + self.condition_types[2].to(text.dtype)
        )
        text = torch.cat([text, controls.to(text.dtype)], 1)
        valid = torch.cat([valid, executed_action_valid], 1)
        world, action = self.world.text_embedding(text), self.action.text_embedding(text)
        action, action_valid = self.embodiment_prompt(
            action,
            valid,
            self.config.data.embodiment_id,
        )
        return world, action, (valid, action_valid)

    def context_inputs(
        self,
        observed,
        memory,
        time,
        memory_reset=None,
        camera_valid=None,
        first_frame=None,
        first_frame_meta=None,
        first_frame_valid=None,
    ):
        b = observed.shape[0]
        observed = mask_latents(observed, len(self.config.data.views), camera_valid)
        current = self.embed_video(observed)
        current = current + self.types[0].to(current.dtype)
        current = current + self.world_time(time)[:, None]
        if memory is None:
            memory = self.initial_memory(b)
        elif memory_reset is not None:
            memory = torch.where(memory_reset[:, None, None], self.initial_memory(b), memory)
        else:
            memory = memory + self.memory_seed[None] * 0
        memory = memory.to(current.dtype) + self.types[1].to(current.dtype)
        memory = memory + self.world_time(time)[:, None]
        count = current.shape[1]
        if first_frame is None or first_frame_meta is None or first_frame_valid is None:
            raise ValueError("First-frame conditioning requires latent, metadata and validity")
        expected = (b, observed.shape[1], 1, observed.shape[-2], observed.shape[-2])
        if (
            tuple(first_frame.shape) != expected
            or tuple(first_frame_meta.shape) != (b, 4)
            or tuple(first_frame_valid.shape) != (b,)
            or first_frame_valid.dtype != torch.bool
        ):
            raise ValueError("First-frame conditioning uses one square main-camera frame")
        anchor = self.embed_video(
            first_frame.masked_fill(~first_frame_valid[:, None, None, None, None], 0)
        )
        anchor = anchor + self.anchor_type.to(anchor.dtype)
        anchor = anchor + self.world_time(first_frame_meta)[:, None]
        anchor_count = anchor.shape[1]
        current = torch.cat([current, anchor], 1)
        x = torch.cat([current, memory], 1)
        positions = spatial_positions(observed.shape, time.new_zeros(b, 1))
        positions = torch.cat(
            [positions, spatial_positions(first_frame.shape, time.new_zeros(b, 1))], 1
        )
        mp = positions.new_zeros(b, memory.shape[1], 3)
        mp[..., 1] = -1
        mp[..., 2] = torch.arange(memory.shape[1], device=x.device)
        positions = torch.cat([positions, mp], 1)
        _, modulation = self.world.noise_embedding(x.new_zeros(b, 1))
        mask = torch.ones(b, x.shape[1], x.shape[1], dtype=torch.bool, device=x.device)
        mask[:, :count, count:] = False
        mask[:, :, :count] &= token_valid(observed, len(self.config.data.views), camera_valid)[
            :, None
        ]
        stop = count + anchor_count
        mask[:, count:stop] = False
        mask[:, count:stop, count:stop] = True
        mask[:, stop:, count:stop] = True
        mask[:, :, count:stop] &= first_frame_valid[:, None, None]
        mask[:, count:stop, count:stop] = True
        return x, positions, modulation, mask, count + anchor_count

    def context_visibility(
        self, mask, clean_count, anchor_count, first_frame_valid=None, recall_context=None
    ):
        """Select valid clean-context keys for generation and historical recall."""
        if recall_context is not None and (
            recall_context.dtype != torch.bool or recall_context.shape != (mask.shape[0], 2)
        ):
            raise ValueError("Recall context must contain anchor/current booleans for each sample")
        valid = mask.any(dim=1)
        valid[:, clean_count - anchor_count : clean_count] &= first_frame_valid[:, None]
        history_valid = valid.clone()
        if recall_context is None:
            history_valid[:, : clean_count - anchor_count] = False
            history_valid[:, clean_count - anchor_count : clean_count] = False
        else:
            history_valid[:, : clean_count - anchor_count] &= recall_context[:, 1, None]
            history_valid[:, clean_count - anchor_count : clean_count] &= recall_context[:, 0, None]
        return valid, history_valid

    def finish_context(
        self,
        block,
        x,
        attended,
        gates,
        context,
        valid,
        clean_count,
        anchor_count,
        text_count,
    ):
        """Anchor features use their own image and the episode instruction."""
        valid, _ = valid
        valid = valid[:, None].expand(-1, x.shape[1], -1).clone()
        valid[:, clean_count - anchor_count : clean_count, text_count:] = False
        return block.finish(x, attended, gates, context, valid)

    def generation_inputs(
        self,
        future,
        history,
        actions,
        sigma_video,
        sigma_action,
        future_meta,
        history_meta,
        action_meta,
        camera_valid=None,
    ):
        b, q, c, t, h, w = history.shape
        history_count = t * (h // 2) * (w // 2)
        future = mask_latents(future, len(self.config.data.views), camera_valid)
        ftok = self.embed_video(future)
        if q:
            htok = self.embed_video(history.flatten(0, 1)).unflatten(0, (b, q))
            htok = (
                htok
                + self.types[2].to(htok.dtype)
                + self.world_time(history_meta).repeat_interleave(history_count // t, dim=2)
            )
        else:
            htok = ftok.new_empty(b, 0, history_count, self.config.model.width)
        ftok = ftok + self.types[3].to(ftok.dtype)
        ftok = ftok + self.world_time(future_meta).repeat_interleave(
            ftok.shape[1] // future.shape[2], dim=1
        )
        world = torch.cat([htok.flatten(1, 2), ftok], 1)
        act = self.action.input(
            self.action_coordinates.encode(actions).to(self.action.input.weight.dtype)
        ) + self.action_time(action_meta)
        # Native video temporal positions are relative to the current observation.
        origin = action_meta[:, :1, 0]
        interval = (future_meta[:, -1:, 0] - origin).clamp_min(1e-6) / future.shape[2]
        ht = (history_meta[..., 0] - origin[:, :, None]) / interval[:, :, None]
        hp = spatial_positions((b * q, c, t, h, w), ht.flatten(0, 1)).unflatten(0, (b, q))
        fp = spatial_positions(future.shape, (future_meta[..., 0] - origin) / interval)
        wp = torch.cat([hp.flatten(1, 2), fp], 1)
        ap = torch.arange(act.shape[1], device=act.device).expand(b, -1)[..., None]
        we, wm = self.world.noise_embedding(sigma_video[:, None])
        _, am = self.action.noise_embedding(sigma_action[:, None])
        return world, act, wp, ap, we, wm, am, history_count

    def _generate_layer(
        self,
        wb,
        ab,
        world,
        action,
        wp,
        ap,
        wm,
        am,
        ck,
        cv,
        context_valid,
        mask,
        wc,
        ac,
        valid,
        history_count,
        history_context_valid=None,
    ):
        aq, ak, av, ag = ab.prepare(action, am, ap)
        history, future = world[:, :history_count], world[:, history_count:]
        fq, fk, fv, fg = wb.prepare(future, wm, wp[:, history_count:])
        queries = torch.cat([fq, aq], 1)
        prefix = context_valid[:, None].expand(-1, queries.shape[1], -1)
        allowed = torch.cat([prefix, mask[:, history_count:, history_count:]], -1)
        merged = attend(
            queries,
            torch.cat([ck, fk, ak], 1),
            torch.cat([cv, fv, av], 1),
            wb.heads,
            allowed,
        )
        n = future.shape[1]
        world_valid, action_valid = valid
        future = wb.finish(future, merged[:, :n], fg, wc, world_valid)
        action = ab.finish(action, merged[:, n:], ag, ac, action_valid)
        if history_count:
            hq, hk, hv, hg = wb.prepare(history, wm, wp[:, :history_count])
            readable = context_valid if history_context_valid is None else history_context_valid
            prefix = readable[:, None].expand(-1, history_count, -1)
            allowed = torch.cat([prefix, mask[:, :history_count, :history_count]], -1)
            read = attend(
                hq,
                torch.cat([ck, hk], 1),
                torch.cat([cv, hv], 1),
                wb.heads,
                allowed,
            )
            history = wb.finish(history, read, hg, wc, world_valid)
        return torch.cat([history, future], 1), action

    def _world_prediction(self, world, time, history_count):
        if history_count:
            return torch.cat(
                [
                    self.world.head(world[:, :history_count], time),
                    self.world.head(world[:, history_count:], time),
                ],
                1,
            )
        return self.world.head(world, time)

    def _layer(
        self,
        index,
        condition,
        world,
        action,
        cp,
        wp,
        ap,
        cm,
        wm,
        am,
        context_mask,
        generation_mask,
        wc,
        ac,
        valid,
        clean_count,
        history_count,
        previous_memory,
        memory_reset,
        anchor_count=0,
        text_count=0,
        first_frame_valid=None,
        recall_context=None,
    ):
        wb, ab = self.world.blocks[index], self.action.blocks[index]
        cq, ck, cv, cg = wb.prepare(condition, cm, cp)
        context_valid, history_context_valid = self.context_visibility(
            context_mask, clean_count, anchor_count, first_frame_valid, recall_context
        )
        world, action = self._generate_layer(
            wb,
            ab,
            world,
            action,
            wp,
            ap,
            wm,
            am,
            ck,
            cv,
            context_valid,
            generation_mask,
            wc,
            ac,
            valid,
            history_count,
            history_context_valid,
        )
        if index < len(self.world.blocks) - 1:
            condition = self.finish_context(
                wb,
                condition,
                attend(cq, ck, cv, wb.heads, context_mask),
                cg,
                wc,
                valid,
                clean_count,
                anchor_count,
                text_count,
            )
            if index == len(self.world.blocks) - 2:
                condition = torch.cat(
                    [
                        condition[:, :clean_count],
                        self.write_memory(
                            condition[:, clean_count:], previous_memory, memory_reset
                        ),
                    ],
                    1,
                )
        return condition, world, action

    def forward(
        self,
        observed,
        memory,
        time,
        text,
        text_valid,
        state,
        future,
        history,
        actions,
        sigma_video,
        sigma_action,
        future_meta,
        history_meta,
        action_meta,
        history_valid,
        executed_actions,
        executed_action_meta,
        executed_action_valid,
        memory_reset=None,
        camera_valid=None,
        first_frame=None,
        first_frame_meta=None,
        first_frame_valid=None,
        recall_context=None,
    ):
        wc, ac, valid = self.contexts(
            text,
            text_valid,
            state,
            executed_actions,
            executed_action_meta,
            executed_action_valid,
        )
        cond, cp, cm, context_mask, clean_count = self.context_inputs(
            observed,
            memory,
            time,
            memory_reset,
            camera_valid,
            first_frame,
            first_frame_meta,
            first_frame_valid,
        )
        anchor_count = clean_count - self.embed_count(observed)
        world, action, wp, ap, we, wm, am, hc = self.generation_inputs(
            future,
            history,
            actions,
            sigma_video,
            sigma_action,
            future_meta,
            history_meta,
            action_meta,
            camera_valid,
        )
        mask = self.generation_mask(
            history_valid[:, :, None].expand(-1, -1, hc),
            world.shape[1] - hc * history_meta.shape[1],
            action.shape[1],
            future_valid=token_valid(future, len(self.config.data.views), camera_valid),
        )
        for index in range(len(self.world.blocks)):

            def layer(c, w, a, i=index):
                return self._layer(
                    i,
                    c,
                    w,
                    a,
                    cp,
                    wp,
                    ap,
                    cm,
                    wm,
                    am,
                    context_mask,
                    mask,
                    wc,
                    ac,
                    valid,
                    clean_count,
                    hc * history_meta.shape[1],
                    memory,
                    memory_reset,
                    anchor_count,
                    text.shape[1],
                    first_frame_valid,
                    recall_context,
                )

            if self.training and self.config.model.checkpoint_blocks:
                cond, world, action = checkpoint(layer, cond, world, action, use_reentrant=False)
            else:
                cond, world, action = layer(cond, world, action)
        return self.predictions(
            world,
            action,
            we,
            future,
            history,
            history_meta.shape[1],
            hc,
            cond[:, clean_count:],
            camera_valid,
        )

    def predictions(
        self, world, action, time, future, history, queries, slots, memory, camera_valid
    ):
        """Decode the historical, future and action velocities."""
        split = slots * queries
        prediction = self._world_prediction(world, time, split)
        predicted_history = unpatchify(
            prediction[:, :split].reshape(history.shape[0] * queries, slots, prediction.shape[-1]),
            (history.shape[0] * queries, *history.shape[2:]),
        ).reshape_as(history)
        prediction = prediction[:, split:]
        return {
            "future": mask_latents(
                unpatchify(prediction, future.shape),
                len(self.config.data.views),
                camera_valid,
            ),
            "history": predicted_history,
            "actions": self.action_coordinates.decode(self.action.head(action)),
            "memory": memory,
        }

    def prepare_context(
        self,
        observed,
        memory,
        time,
        text,
        text_valid,
        state,
        executed_actions,
        executed_action_meta,
        executed_action_valid,
        camera_valid=None,
        first_frame=None,
        first_frame_meta=None,
        first_frame_valid=None,
        memory_reset=None,
        recall_context=None,
    ):
        """Write one memory state and cache the clean context at each layer."""
        wc, ac, valid = self.contexts(
            text,
            text_valid,
            state,
            executed_actions,
            executed_action_meta,
            executed_action_valid,
        )
        x, positions, mod, mask, count = self.context_inputs(
            observed,
            memory,
            time,
            memory_reset=memory_reset,
            camera_valid=camera_valid,
            first_frame=first_frame,
            first_frame_meta=first_frame_meta,
            first_frame_valid=first_frame_valid,
        )
        anchor_count = count - self.embed_count(observed)
        keys, values = [], []
        for index, block in enumerate(self.world.blocks):
            q, k, v, gates = block.prepare(x, mod, positions)
            keys.append(k)
            values.append(v)
            if index < len(self.world.blocks) - 1:
                x = self.finish_context(
                    block,
                    x,
                    attend(q, k, v, block.heads, mask),
                    gates,
                    wc,
                    valid,
                    count,
                    anchor_count,
                    text.shape[1],
                )
                if index == len(self.world.blocks) - 2:
                    x = torch.cat(
                        [x[:, :count], self.write_memory(x[:, count:], memory, memory_reset)], 1
                    )
        context_valid, history_context_valid = self.context_visibility(
            mask, count, anchor_count, first_frame_valid, recall_context
        )
        return ContextCache(
            keys,
            values,
            context_valid,
            x[:, count:],
            wc,
            ac,
            valid,
            camera_valid,
            history_context_valid,
        )

    def denoise(
        self,
        cache,
        future,
        history,
        actions,
        sigma_video,
        sigma_action,
        future_meta,
        history_meta,
        action_meta,
        history_valid,
    ):
        camera_valid = cache.camera_valid
        world, action, wp, ap, we, wm, am, hc = self.generation_inputs(
            future,
            history,
            actions,
            sigma_video,
            sigma_action,
            future_meta,
            history_meta,
            action_meta,
            camera_valid,
        )
        mask = self.generation_mask(
            history_valid[:, :, None].expand(-1, -1, hc),
            world.shape[1] - hc * history_meta.shape[1],
            action.shape[1],
            future_valid=token_valid(future, len(self.config.data.views), camera_valid),
        )
        for index, (wb, ab) in enumerate(zip(self.world.blocks, self.action.blocks)):
            world, action = self._generate_layer(
                wb,
                ab,
                world,
                action,
                wp,
                ap,
                wm,
                am,
                cache.keys[index],
                cache.values[index],
                cache.valid,
                mask,
                cache.world_context,
                cache.action_context,
                cache.text_valid,
                hc * history_meta.shape[1],
                cache.history_context_valid,
            )
        return self.predictions(
            world,
            action,
            we,
            future,
            history,
            history_meta.shape[1],
            hc,
            cache.memory,
            camera_valid,
        )
