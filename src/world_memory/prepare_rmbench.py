"""Nine tasks with 50 joint-space demonstrations per task."""

import json
from pathlib import Path

import h5py
import numpy as np

from .benchmarks.rmbench import CAMERAS, FPS, TASKS
from .identity import atomic_json, file_record


def training_manifest(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    episodes, records = [], []
    for task in TASKS:
        folder = root / "data" / task / "demo_clean"
        for i in range(50):
            source = folder / "data" / f"episode{i}.hdf5"
            language = folder / "instructions" / f"episode{i}.json"
            instruction = json.loads(language.read_text())["seen"][0]
            with h5py.File(source, "r") as file:
                state = np.asarray(file["joint_action/vector"], dtype=np.float32)
                if state.shape[1:] != (14,) or len(state) < 2 or not np.isfinite(state).all():
                    raise ValueError(f"Invalid joint data in {source}")
                views = {}
                for view, camera in CAMERAS.items():
                    key = f"observation/{camera}/rgb"
                    if len(file[key]) != len(state):
                        raise ValueError(f"Unaligned camera {camera} in {source}")
                    views[view] = dict(kind="hdf5", path=str(source), key=key, codec="xpolicylab")
            numeric = output.parent / "numeric" / task / f"episode{i}.npz"
            numeric.parent.mkdir(parents=True, exist_ok=True)
            actions = np.concatenate((state[1:], state[-1:]))
            np.savez(numeric, proprio=state, actions=actions)
            records.extend(file_record(file) for file in (source, language, numeric))
            episodes.append(
                dict(
                    id=f"{task}/{i}",
                    task=task,
                    split="train",
                    length=len(state),
                    fps=FPS,
                    instruction=instruction,
                    views=views,
                    **{
                        k: dict(kind="numpy", path=str(numeric), key=k)
                        for k in ("actions", "proprio")
                    },
                )
            )
    atomic_json(output, dict(format="episode_manifest", schema=1, episodes=episodes, files=records))
