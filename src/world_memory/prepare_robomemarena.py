"""RoboMemArena training and evaluation episodes."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .benchmarks.robomemarena import PROTOCOL, source_identity, task_catalog
from .identity import atomic_json, file_record


def evaluation_manifest(source, output):
    identity = source_identity(source)
    episodes = []
    for task_id, task in task_catalog(source).items():
        for seed in range(50, 100):
            episodes.append(
                {
                    **{k: v for k, v in task.items() if k != "bddl"},
                    "benchmark": "robomemarena",
                    "protocol": PROTOCOL,
                    "source_sha256": identity,
                    "seed": seed,
                    "environment_seed": seed,
                    "trial": seed - 50,
                    "settle_steps": 10,
                    "max_steps": 2500,
                    "post_goal_steps": 200,
                    "extra_pour_monitor_steps": 30,
                    "control_frequency": 20,
                    "success_mode": "final",
                    "error_policy": "score",
                }
            )
    value = {
        "benchmark": "robomemarena",
        "schema": 1,
        "protocol": PROTOCOL,
        "source_sha256": identity,
        "episodes": episodes,
    }
    atomic_json(output, value)
    return {"episodes": len(episodes), "tasks": 26, "seeds": [50, 99]}


def _hdf5(root, output):
    import h5py

    from .benchmarks.robomemarena import source_root

    root, output = Path(root).resolve(), Path(output).resolve()
    catalog = task_catalog(source_root())
    paths = sorted(root.glob("**/full_trajectory/*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No complete RoboMemArena trajectories in {root}")
    episodes, records, seen = [], [], set()

    def ordering(path):
        match = re.search(r"_seed(\d+)_task(\d+)\.hdf5$", path.name)
        if not match:
            raise ValueError(f"Unexpected trajectory filename: {path.name}")
        return int(match[2]), int(match[1])

    for path in sorted(paths, key=ordering):
        task_id, seed = ordering(path)
        if 50 <= seed < 100:
            raise ValueError(f"Training file overlaps held-out evaluation seeds: {path}")
        if task_id not in catalog or (task_id, seed) in seen:
            raise ValueError(f"Duplicate or unknown trajectory: {path}")
        seen.add((task_id, seed))
        records.append(file_record(path))
        task = catalog[task_id]
        with h5py.File(path, "r") as handle:
            demos = list(handle["data"])
            if len(demos) != 1:
                raise ValueError(f"Expected one full trajectory per seed: {path}")
            demo = demos[0]
            g = handle[f"data/{demo}"]
            actions = np.asarray(g["actions"], dtype=np.float32)
            ee = np.asarray(g["obs/ee_states"], dtype=np.float32)
            fingers = np.asarray(g["obs/gripper_states"], dtype=np.float32)
            joints = np.asarray(g["obs/joint_states"], dtype=np.float32)
            length = len(actions)
            if (
                actions.shape != (length, 7)
                or ee.shape != (length, 6)
                or fingers.shape != (length, 2)
                or joints.shape != (length, 7)
                or any(not np.isfinite(x).all() for x in (actions, ee, fingers, joints))
                or length < 1
            ):
                raise ValueError(f"Invalid native actions or measured states: {path}")
            if "ee_pos" in g["obs"] and not np.allclose(ee[:, :3], g["obs/ee_pos"], atol=1e-6):
                raise ValueError(f"Measured position fields disagree: {path}")
            # The official evaluator uses the shortest axis-angle representation.
            angle = np.linalg.norm(ee[:, 3:], axis=-1, keepdims=True)
            wrapped = np.remainder(angle, 2 * np.pi)
            wrapped = np.where(wrapped > np.pi, wrapped - 2 * np.pi, wrapped)
            ee[:, 3:] *= np.divide(wrapped, angle, out=np.ones_like(angle), where=angle > 0)
            identifier = f"task{task_id:02d}/seed{seed:05d}"
            numeric = output.parent / "numeric" / f"{identifier}.npz"
            numeric.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                numeric,
                actions=actions,
                proprio=np.concatenate((joints, ee, fingers), axis=-1),
                timestamps=np.arange(length, dtype=np.float64) / 20,
            )
            records.append(file_record(numeric))
            views = {}
            for name, key in (("front", "agentview_rgb"), ("wrist", "eye_in_hand_rgb")):
                rgb = g[f"obs/{key}"]
                if rgb.shape != (length, 256, 256, 3) or rgb.dtype != np.uint8:
                    raise ValueError(f"Invalid source camera stream: {path}/{key}")
                views[name] = {"path": str(path), "kind": "hdf5", "key": f"data/{demo}/obs/{key}"}
            fields = {
                key: {"path": str(numeric), "kind": "numpy", "key": key}
                for key in ("actions", "proprio", "timestamps")
            }
            episodes.append(
                {
                    "id": identifier,
                    "split": "train",
                    "task": task["task"],
                    "task_id": task_id,
                    "instruction": task["instruction"],
                    "seed": seed,
                    "length": length,
                    "fps": 20,
                    "views": views,
                    **fields,
                }
            )
    counts = Counter(e["task_id"] for e in episodes)
    if set(counts) != set(catalog) or set(counts.values()) != {100}:
        raise ValueError(
            f"Complete training data needs 100 episodes in each of 26 tasks, found {dict(counts)}"
        )
    value = {
        "format": "episode_manifest",
        "schema": 1,
        "benchmark": "robomemarena",
        "source_root": str(root),
        "source_format": "official_full_trajectory_hdf5",
        "action_convention": "native_delta_eef_gripper_minus_open_plus_close",
        "state_convention": "joint7_ee6_fingers2",
        "episodes": episodes,
        "files": records,
    }
    atomic_json(output, value)
    return {
        "episodes": len(episodes),
        "frames": sum(e["length"] for e in episodes),
        "tasks": dict(counts),
    }


def training_manifest(root, output):
    if not (Path(root) / "meta/info.json").is_file():
        return _hdf5(root, output)

    """Map LeRobot v3 metadata to chronological WorldMemory episodes."""
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    root, output = Path(root).resolve(), Path(output).resolve()
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != 20:
        raise ValueError("Expected RoboMemArena LeRobot v3 at 20 Hz")
    if info.get("action_convention") != "native_delta_eef_gripper_minus_open_plus_close":
        raise ValueError("RoboMemArena native control convention differs")
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    metadata_paths = sorted((root / "meta/episodes").glob("**/*.parquet"))
    metadata = sorted(
        [row for path in metadata_paths for row in pq.read_table(path).to_pylist()],
        key=lambda row: row["episode_index"],
    )
    if len(metadata) != info["total_episodes"] or (len(metadata) != 2600):
        raise ValueError("Incomplete RoboMemArena LeRobot metadata")
    records = {
        root / "meta/info.json",
        root / "meta/stats.json",
        root / "meta/tasks.parquet",
        *metadata_paths,
    }
    episodes = []
    for row in metadata:
        index, length = row["episode_index"], row["length"]
        data_path = root / info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        table = pq.read_table(data_path)
        table = table.filter(pc.equal(table["episode_index"], index))
        task_indices = set(table["task_index"].to_pylist())
        if len(table) != length or len(task_indices) != 1:
            raise ValueError("Episode frame or task mapping differs")
        task_index = task_indices.pop()
        instruction = str(tasks.index[tasks["task_index"] == task_index][0])
        if row["tasks"] != [instruction] or table["frame_index"].to_pylist() != list(range(length)):
            raise ValueError("Episode instruction or frame sequence differs")
        timestamps = np.arange(length, dtype=np.float64) / 20
        if not np.allclose(table["timestamp"].to_numpy(), timestamps, atol=1e-5, rtol=0):
            raise ValueError("Video and control timestamps differ")
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)

        joints = np.asarray(table["observation.states.joint_state"].to_pylist(), dtype=np.float32)
        if joints.shape != (length, 7) or not np.isfinite(joints).all():
            raise ValueError(f"Invalid joint sequence: {index}")
        if actions.shape != (length, 7) or state.shape != (length, 8):
            raise ValueError("RoboMemArena requires action7 and state8")
        if not np.isfinite(actions).all() or not np.isfinite(state).all():
            raise ValueError("Non-finite RoboMemArena numeric labels")
        identifier = f"task{task_index + 1:02d}/episode{index:06d}"
        numeric = output.parent / "numeric" / f"{identifier}.npz"
        numeric.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            numeric,
            actions=actions,
            proprio=np.concatenate([joints, state], axis=-1),
            timestamps=timestamps,
        )
        records.update((numeric, data_path))
        views = {}
        for name, key in (
            ("front", "observation.images.image"),
            ("wrist", "observation.images.wrist_image"),
        ):
            path = root / info["video_path"].format(
                video_key=key,
                chunk_index=row[f"videos/{key}/chunk_index"],
                file_index=row[f"videos/{key}/file_index"],
            )
            start = row[f"videos/{key}/from_timestamp"]
            if abs(row[f"videos/{key}/to_timestamp"] - start - length / 20) > 1e-5:
                raise ValueError("Video segment duration differs from episode")
            records.add(path)
            views[name] = {"kind": "video", "path": str(path), "fps": 20, "start_seconds": start}
        episodes.append(
            {
                "id": identifier,
                "split": "train",
                "task": f"task{task_index + 1:02d}",
                "task_id": task_index + 1,
                "instruction": instruction,
                "length": length,
                "fps": 20,
                "views": views,
                **{
                    key: {"kind": "numpy", "path": str(numeric), "key": key}
                    for key in ("actions", "proprio", "timestamps")
                },
            }
        )
    counts = Counter(e["task_id"] for e in episodes)
    if set(counts) != set(range(1, 27)) or set(counts.values()) != {100}:
        raise ValueError("Expected 100 complete episodes per task")
    atomic_json(
        output,
        {
            "format": "episode_manifest",
            "schema": 1,
            "benchmark": "robomemarena",
            "source_format": "lerobot_v3",
            "source_root": str(root),
            "episodes": episodes,
            "files": [file_record(path) for path in sorted(records)],
        },
    )
    return {"episodes": len(episodes), "frames": sum(e["length"] for e in episodes)}
