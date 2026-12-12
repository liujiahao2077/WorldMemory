import json
import math
from datetime import timedelta
from pathlib import Path

import torch

from .batching import BatchBuilder
from .checkpoints import load_checkpoint, save_checkpoint
from .data.episodes import EpisodeManifest, EpisodeStore
from .data.streams import EpisodeStreams
from .data.task_streams import TaskBalancedStreams
from .distributed import rank_zero
from .losses import flow_loss, noisy_target
from .normalization import Normalization
from .recall_conditioning import sample_recall_context
from .scheduling import sample_noise_levels
from .text_cache import ensure_prompts, load_prompts


def accelerator_for(config):
    from accelerate import Accelerator, DeepSpeedPlugin
    from accelerate.utils import (
        DistributedDataParallelKwargs,
        GradientAccumulationPlugin,
        InitProcessGroupKwargs,
    )

    c = config.train
    plugin = DeepSpeedPlugin(
        hf_ds_config={
            "train_micro_batch_size_per_gpu": c.batch_size,
            "gradient_accumulation_steps": 1,
            "gradient_clipping": c.max_grad_norm,
            "zero_optimization": {
                "stage": 1,
                "overlap_comm": False,
                "contiguous_gradients": False,
                "reduce_bucket_size": 200000000,
                "allgather_bucket_size": 200000000,
            },
            "bf16": {"enabled": True},
            "fp16": {"enabled": False},
            "steps_per_print": 1000000000,
        }
    )
    return Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=1,
            sync_with_dataloader=False,
            sync_each_batch=True,
        ),
        deepspeed_plugin=plugin,
        step_scheduler_with_optimizer=False,
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=False),
            InitProcessGroupKwargs(timeout=timedelta(seconds=1800)),
        ],
    )


def optimizer_and_scheduler(model, config):
    c = config.train
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=c.learning_rate,
        betas=tuple(c.adam_betas),
        weight_decay=c.weight_decay,
    )
    warmup_steps = round(c.max_steps * c.warmup_ratio)

    def schedule(step):
        if step < warmup_steps:
            start = 1.0 / warmup_steps
            return start + (1 - start) * step / warmup_steps
        fraction = min(1.0, (step - warmup_steps) / max(1, c.max_steps - warmup_steps))
        return c.min_lr_ratio + (1 - c.min_lr_ratio) * (1 + math.cos(math.pi * fraction)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def make_streams(config, episodes, rank, world_size):
    lengths = [ep["length"] for ep in episodes]
    t = config.train
    args = t.batch_size, config.data.execute_actions, 1, t.seed, rank, world_size
    if config.benchmark == "robomemarena":
        tasks = [ep["task"] for ep in episodes]
        if t.batch_size * world_size >= len(set(tasks)):
            return TaskBalancedStreams(lengths, tasks, *args)
    return EpisodeStreams(lengths, *args)


def training_step(model, batch, config):
    size = batch["actions"].shape[0]
    device = batch["actions"].device
    video, action = sample_noise_levels(size, config, device)
    inputs = {k: v for k, v in batch.items() if k not in ("future_valid", "action_valid")}
    targets = {}
    for key in ("future", "history", "actions"):
        sigma = action if key == "actions" else video
        inputs[key], targets[key] = noisy_target(batch[key], sigma)
    inputs["recall_context"] = sample_recall_context(
        config.train.recall_condition_probabilities, size, device
    )
    outputs = model(**inputs, sigma_video=video, sigma_action=action)
    loss, metrics = flow_loss(outputs, targets, batch, config, video, action)
    return loss, metrics, outputs["memory"].detach().to(torch.bfloat16)


def train(config, checkpoint, output, save_every):
    from accelerate.utils import set_seed

    accelerator = accelerator_for(config)
    device = accelerator.device
    t = config.train
    set_seed(t.seed)
    out = Path(output)
    rank_zero(lambda: out.mkdir(parents=True, exist_ok=False))
    manifest = EpisodeManifest(config.data.manifest, verify=False)
    store = EpisodeStore(manifest, config.data.views)
    norm = Normalization.load(config.data.normalization, config, manifest.identity)
    prompts = sorted({ep["instruction"] for ep in manifest.episodes})
    identity = rank_zero(lambda: ensure_prompts(config, prompts, device))
    text = load_prompts(config, prompts, device, identity=identity)
    builder = BatchBuilder(config, store, text, norm, device)
    streams = make_streams(
        config, manifest.episodes, accelerator.process_index, accelerator.num_processes
    )
    states = [None] * t.batch_size
    model, _ = load_checkpoint(checkpoint, config, training=True)
    optimizer, scheduler = optimizer_and_scheduler(model, config)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    raw = accelerator.unwrap_model(model)
    set_seed(t.seed + accelerator.process_index)
    try:
        for step in range(1, t.max_steps + 1):
            with accelerator.autocast():
                batch, states = builder.build(streams.propose()[0], states, raw)
                loss, metrics, memory = training_step(model, batch, config)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), t.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            for state, value in zip(states, memory, strict=True):
                state.memory = value
            streams.commit()
            if accelerator.is_main_process and (step == 1 or step % 10 == 0):
                print(
                    json.dumps(
                        dict(
                            step=step,
                            lr=scheduler.get_last_lr()[0],
                            loss=sum(metrics.values()),
                            **metrics,
                        )
                    ),
                    flush=True,
                )
            if step % save_every == 0 or step == t.max_steps:
                weights = accelerator.get_state_dict(model)
                path = out / f"step_{step:08d}.safetensors"
                rank_zero(lambda: save_checkpoint(path, weights, config, norm))
                del weights
    finally:
        store.close()
        accelerator.end_training()
