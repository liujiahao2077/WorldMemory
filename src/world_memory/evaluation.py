"""Episode evaluation through a small, simulator-independent observation contract."""

from __future__ import annotations

import fcntl
import importlib
import json
import math
import random
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import digest
from .identity import atomic_json
from .video import RolloutVideo


class Environment(Protocol):
    """A benchmark adapter owns control semantics, initial states and success tests.

    reset/step observations contain RGB cameras, measured proprioception, a
    monotonic timestamp in seconds, and the task instruction. step returns
    (observation, done, info), with a Boolean `success` and the submitted control
    `executed_action` in info. The control uses the adapter's canonical command
    space, including any clipping or conversion performed before submission.
    """

    def reset(self, specification: dict) -> dict: ...
    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]: ...
    def close(self) -> None: ...


def load_factory(name):
    module, separator, attribute = name.partition(":")
    if not separator:
        raise ValueError("Environment factories use module:function syntax")
    return getattr(importlib.import_module(module), attribute)


def rollout(policy, environment: Environment, specification, *, max_steps, recorder=None):
    max_steps = max_steps if max_steps is not None else specification.get("max_steps", 1000)
    success_mode = specification.get("success_mode", "any")
    if success_mode not in {"any", "final"}:
        raise ValueError("Unknown rollout success rule")
    if max_steps < 1:
        raise ValueError("Episode step budget must be positive")
    if "control_frequency" in specification:
        policy.reset(control_frequency=specification["control_frequency"])
    else:
        policy.reset()
    observation = environment.reset(specification)
    steps, budget_steps, success, done = 0, 0, False, False
    info = {}
    policy.observe(observation["rgb"], observation["timestamp"])
    if recorder is not None:
        recorder.append(observation, steps, info)
    while budget_steps < max_steps and not done:
        state = (
            policy.observation_state(observation)
            if hasattr(policy, "observation_state")
            else observation["proprio"]
        )
        result = policy.act(observation["instruction"], state)
        actions = result["execute"].detach().float().cpu().numpy()
        if not len(actions) or not np.isfinite(actions).all():
            raise ValueError("Policy produced an empty or nonfinite action chunk")
        for action in actions:
            if budget_steps >= max_steps or done:
                break
            previous = observation
            state = (
                policy.observation_state(previous)
                if hasattr(policy, "observation_state")
                else previous["proprio"]
            )
            submitted = (
                policy.environment_action(action, state)
                if hasattr(policy, "environment_action")
                else action
            )
            observation, done, info = environment.step(submitted)
            policy.record_action(info["executed_action"], state, previous["timestamp"])
            steps += 1
            budget_steps = int(info.get("budget_steps", steps))
            observed_success = bool(info.get("success", False))
            success = observed_success if success_mode == "final" else success or observed_success
            # Observations replace the pending input; act commits one memory write.
            policy.observe(observation["rgb"], observation["timestamp"])
            if recorder is not None:
                recorder.append(observation, steps, info)
            done = bool(done) or (success and success_mode == "any")
            if info.get("replan", False):
                break
    result = {"success": success, "steps": steps, "terminated": done}
    for key in (
        "subgoals_completed",
        "subgoals_total",
        "subgoal_completion",
        "reward",
        "status",
        "trial_index",
        "execution_total_control_steps",
        "TSR",
        "CSR",
        "stage_done",
        "extra_pour_detected",
        "failure_reason",
        "pour_1_step",
        "pour_2_step",
        "extra_monitor_end_step",
    ):
        if key in info:
            result[key] = info[key]
    return result


def validate_recording_options(
    specifications,
    save_video,
    record_missing_videos,
    resume,
    video_fps,
    video_views,
    episode_indices,
):
    """Reject invalid recording requests before loading a policy or simulator."""
    if record_missing_videos and not (resume and save_video):
        raise ValueError("Recording missing videos requires --resume and --save-video")
    if not math.isfinite(video_fps) or video_fps <= 0:
        raise ValueError("Video FPS must be finite and positive")
    if video_views is not None and (not video_views or len(set(video_views)) != len(video_views)):
        raise ValueError("Video views must be nonempty and unique")
    if episode_indices is not None and (
        not episode_indices
        or len(set(episode_indices)) != len(episode_indices)
        or any(type(i) is not int or not 0 <= i < len(specifications) for i in episode_indices)
    ):
        raise ValueError("Episode indices must be unique indices in the full episode list")


def evaluate(
    policy,
    factory,
    specifications,
    output,
    *,
    identity,
    rank=0,
    world_size=1,
    max_steps=None,
    resume=False,
    save_video=False,
    video_fps=20.0,
    video_views=None,
    record_missing_videos=False,
    episode_indices=None,
):
    if not 0 <= rank < world_size:
        raise ValueError("Invalid evaluation shard")
    validate_recording_options(
        specifications,
        save_video,
        record_missing_videos,
        resume,
        video_fps,
        video_views,
        episode_indices,
    )
    selected = set(episode_indices) if episode_indices is not None else None
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    results = []
    environment = factory()
    try:
        environment_identity = getattr(environment, "identity", type(environment).__module__)
        run_identity = {
            "policy": identity,
            "episodes": digest(specifications),
            "max_steps": max_steps,
            "environment": environment_identity,
        }
        with (root / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            marker = root / "run.json"
            if marker.exists() and json.loads(marker.read_text()) != run_identity:
                raise ValueError("Evaluation directory belongs to a different run")
            if not marker.exists():
                if any(root.glob("episode_*.json")):
                    raise ValueError("Episode files lack an evaluation identity")
                atomic_json(marker, run_identity)
        for index, specification in enumerate(specifications):
            if index % world_size != rank or (selected is not None and index not in selected):
                continue
            key = digest([index, specification])
            path = root / f"episode_{key}.json"
            contract = {
                "policy": identity,
                "specification": specification,
                "index": index,
                "max_steps": max_steps
                if max_steps is not None
                else specification.get("max_steps", 1000),
                "environment": environment_identity,
            }
            existing = path.exists()
            if existing:
                value = json.loads(path.read_text())
                if not resume or value["contract"] != contract:
                    raise ValueError("Existing evaluation result has an incompatible identity")
                if not record_missing_videos:
                    results.append(value)
                    continue
            recorder = (
                RolloutVideo(
                    root,
                    key,
                    contract,
                    fps=specification.get("control_frequency", video_fps),
                    views=video_views,
                )
                if save_video
                else None
            )
            try:
                if existing and recorder.complete(value["result"]):
                    results.append(value)
                    continue
                if environment is None:
                    environment = factory()
                    if (
                        getattr(environment, "identity", type(environment).__module__)
                        != environment_identity
                    ):
                        raise ValueError("Simulator identity changed between episodes")
                import torch

                seed = int(specification.get("seed", index))
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                try:
                    result = rollout(
                        policy, environment, specification, max_steps=max_steps, recorder=recorder
                    )
                except Exception as error:
                    if specification.get("error_policy") != "score":
                        raise
                    result = {
                        "success": False,
                        "steps": max(0, recorder.frames - 1) if recorder else 0,
                        "terminated": False,
                        "status": "error",
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }
                    environment.close()
                    environment = None
                if existing and result != value["result"]:
                    raise ValueError(
                        f"Video replay for episode {index} differs from its stored result; "
                        "the original result is preserved"
                    )
                if recorder is not None and recorder.frames:
                    recorder.finish(result)
                if not existing:
                    value = {"contract": contract, "result": result}
                    atomic_json(path, value)
            finally:
                if recorder is not None:
                    recorder.close()
            results.append(value)
    finally:
        if environment is not None:
            environment.close()
    return results


def summarize(results, specifications=None):
    """Report per-task and equal-task macro rates, retaining partial completion."""
    groups = {}
    for value in results:
        task = value["contract"]["specification"].get("task", "all")
        groups.setdefault(task, []).append(value["result"])
    tasks = {}
    for task, rows in sorted(groups.items()):
        entry = {"completed": len(rows), "successes": sum(bool(r["success"]) for r in rows)}
        entry["success_rate"] = entry["successes"] / entry["completed"]
        if all("subgoal_completion" in r for r in rows):
            entry["subgoal_completion_rate"] = sum(r["subgoal_completion"] for r in rows) / len(
                rows
            )
        if all("reward" in r for r in rows):
            entry["mean_reward"] = sum(float(r["reward"]) for r in rows) / len(rows)
        tasks[task] = entry
    output = {"completed": len(results), "tasks": tasks}
    for metric in ("success_rate", "subgoal_completion_rate"):
        if tasks and all(metric in t for t in tasks.values()):
            output["macro_" + metric] = sum(t[metric] for t in tasks.values()) / len(tasks)
    for key in ("category", "difficulty_level"):
        partitions = {}
        for value in results:
            specification = value["contract"]["specification"]
            if key in specification:
                partitions.setdefault(str(specification[key]), []).append(value["result"])
        if partitions:
            output[key] = {
                name: {
                    "completed": len(rows),
                    "successes": sum(bool(r["success"]) for r in rows),
                    "success_rate": sum(bool(r["success"]) for r in rows) / len(rows),
                }
                for name, rows in sorted(partitions.items())
            }
    if specifications is not None:
        requested = len(specifications)
        output.update(
            requested=requested,
            pending=requested - len(results),
            complete=len(results) == requested,
            success_rate=sum(bool(v["result"]["success"]) for v in results) / requested
            if requested
            else None,
        )
        for name in {spec["task"] for spec in specifications}:
            count = sum(s["task"] == name for s in specifications)
            entry = tasks.setdefault(name, {"completed": 0, "successes": 0})
            entry.update(requested=count, success_rate=entry["successes"] / count)
        output["macro_success_rate"] = (
            sum(t["success_rate"] for t in tasks.values()) / len(tasks) if tasks else None
        )
    suites = {}
    entries = (
        specifications
        if specifications is not None
        else [value["contract"]["specification"] for value in results]
    )
    for specification in entries:
        if "suite" in specification:
            suites.setdefault(specification["suite"], set()).add(specification["task"])
    if suites:
        output["suites"] = {
            suite: {
                "completed": sum(tasks[t]["completed"] for t in names),
                "successes": sum(tasks[t]["successes"] for t in names),
                "macro_success_rate": sum(tasks[t]["success_rate"] for t in names) / len(names),
                **(
                    {"requested": sum(tasks[t]["requested"] for t in names)}
                    if specifications is not None
                    else {}
                ),
            }
            for suite, names in sorted(suites.items())
        }
    arena_specs = specifications or [v["contract"]["specification"] for v in results]
    if arena_specs and all(s.get("benchmark") == "robomemarena" for s in arena_specs):
        for name, entry in tasks.items():
            rows = groups.get(name, [])
            count = entry.get("requested", len(rows))
            entry["TSR"] = 100 * entry["successes"] / count if count else None
            entry["CSR"] = sum(float(r.get("CSR", 0)) for r in rows) / count if count else None
        output["TSR"] = sum(t["TSR"] for t in tasks.values()) / len(tasks) if tasks else None
        output["CSR"] = sum(t["CSR"] for t in tasks.values()) / len(tasks) if tasks else None
        output["errors"] = sum(r.get("status") == "error" for rows in groups.values() for r in rows)
    return output
