"""Distributed, resumable precomputation of training VAE windows."""

from __future__ import annotations

import heapq
import json
import os
import time
from collections import Counter

import torch
import torch.distributed as dist

from .cameras import canvas_shape
from .data.episodes import EpisodeManifest, EpisodeStore
from .distributed import rank_zero
from .identity import atomic_json
from .video_cache import (
    VideoCacheWriter,
    cache_directory,
    episode_windows,
    video_identity,
)


def episode_shards(config, episodes, world_size, scope="all"):
    """Balance independent episodes by the VAE latent volume they produce."""
    costs = []
    for index, episode in enumerate(episodes):
        cost = 0
        for kind, indices in episode_windows(config, episode):
            if scope != "all" and kind != scope:
                continue
            views = 1 if kind == "history" else len(config.data.views)
            cost += (1 + (len(indices) - 1) // 4) * views * (config.data.image_size // 16) ** 2
        costs.append((cost, index))
    loads = [(0, rank) for rank in range(world_size)]
    heapq.heapify(loads)
    shards = [[] for _ in range(world_size)]
    for cost, index in sorted(costs, key=lambda item: (-item[0], item[1])):
        load, rank = heapq.heappop(loads)
        shards[rank].append(index)
        heapq.heappush(loads, (load + cost, rank))
    return [sorted(shard) for shard in shards]


class CacheCompletion:
    """Coordinate finished workers while other workers keep making progress."""

    def __init__(self, world_size, interval=60.0):
        self.world_size = world_size
        self.interval = interval
        self.deadline = time.monotonic() + interval

    def poll(self, *, finished=False):
        if self.world_size == 1:
            return finished
        if not finished and time.monotonic() < self.deadline:
            return False
        completed = torch.tensor(int(finished), dtype=torch.int64)
        dist.all_reduce(completed)
        self.deadline = time.monotonic() + self.interval
        return completed.item() == self.world_size


def window_plan(config, manifest, scope="all", limit=None):
    counts = Counter()
    total_bytes = 0
    episodes = [
        manifest.episodes[i]
        for i in range(min(limit or len(manifest.episodes), len(manifest.episodes)))
    ]
    for episode in episodes:
        for kind, indices in episode_windows(config, episode):
            if scope != "all" and kind != scope:
                continue
            counts[kind] += 1
            height, width = canvas_shape(config.data.image_size, main=kind == "history")
            size = 2 if config.codec.precision == "bf16" else 4
            total_bytes += (
                config.model.latent_channels
                * (1 + (len(indices) - 1) // 4)
                * (height // 16)
                * (width // 16)
                * size
            )
    return {
        "episodes": len(episodes),
        "windows": dict(counts),
        "tensor_bytes": total_bytes,
        "scope": scope,
        "output": str(cache_directory(config).resolve()),
    }


def run(config, *, output=None, scope="all", limit=None, plan=False):
    if output:
        config.data.vae_cache_dir = output
    manifest = EpisodeManifest(config.data.manifest, config.data.split, verify=False)
    if limit is not None and limit < 1:
        raise ValueError("Episode limit must be positive")
    if plan:
        print(json.dumps(window_plan(config, manifest, scope, limit)), flush=True)
        return
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    store = EpisodeStore(manifest, config.data.views)
    try:
        identity = rank_zero(lambda: video_identity(config, manifest))
        cache = VideoCacheWriter(config, store, device, identity=identity)
        episodes = episode_shards(
            config,
            [
                manifest.episodes[i]
                for i in range(min(limit or len(manifest.episodes), len(manifest.episodes)))
            ],
            world,
            scope,
        )[rank]
        started = time.perf_counter()
        completion = CacheCompletion(world)
        completed = 0
        for episode in episodes:
            for kind, indices in episode_windows(config, manifest.episodes[episode]):
                if scope != "all" and kind != scope:
                    continue
                cache.get(episode, indices, main=kind == "history")
                completed += 1
                completion.poll()
            elapsed = time.perf_counter() - started
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "episode": manifest.episodes[episode]["id"],
                        "windows": completed,
                        "seconds": elapsed,
                        "windows_per_second": completed / max(elapsed, 1e-9),
                        **cache.counts,
                    }
                ),
                flush=True,
            )
        receipt = {
            "rank": rank,
            "world_size": world,
            "scope": scope,
            "episode_indices": episodes,
            "windows": completed,
            **cache.counts,
            "seconds": time.perf_counter() - started,
            "identity": identity,
        }
        atomic_json(cache.root / "progress" / f"{scope}_rank_{rank:05d}.json", receipt)
        while not completion.poll(finished=True):
            pass
        if rank == 0:
            atomic_json(
                cache.root / f"complete_{scope}.json",
                {
                    "identity": identity,
                    "scope": scope,
                    "episodes": min(limit or len(manifest.episodes), len(manifest.episodes)),
                    "full_split": limit is None or limit >= len(manifest.episodes),
                },
            )
    finally:
        store.close()
        if dist.is_initialized():
            dist.destroy_process_group()
