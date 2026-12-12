"""RMBench observations and the official expert-screened evaluation protocol."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np

REVISION = "7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7"
SUITES = {
    "M(1)": ("observe_and_pickup", "rearrange_blocks", "put_back_block", "swap_blocks", "swap_T"),
    "M(n)": ("battery_try", "blocks_ranking_try", "cover_blocks", "press_button"),
}
TASKS = tuple(task for tasks in SUITES.values() for task in tasks)
CAMERAS = {"head": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}
FPS = 250 / 15


def benchmark_identity(root):
    from ..config import digest
    from ..identity import sha256

    root = Path(root).resolve()
    files = [
        p
        for folder in ("envs", "env_cfg", "description", "scripts")
        for p in (root / folder).rglob("*")
        if p.is_file() and p.suffix in {".py", ".json", ".yml", ".yaml"} and "curobo" not in p.parts
    ]
    if not (root / "env_cfg/task_config/demo_clean.yml").is_file():
        raise ValueError("RMBENCH_ROOT must identify the official benchmark checkout")
    return {
        "benchmark": "rmbench",
        "source_sha256": digest({str(p.relative_to(root)): sha256(p) for p in sorted(files)}),
    }


def task_configuration(root, task):
    """Load the official clean-table, dual-arm, three-camera configuration."""
    import yaml

    root = Path(root).resolve()
    if task not in TASKS:
        raise ValueError("Unknown RMBench task")
    config_root = root / "env_cfg/task_config"
    args = yaml.safe_load((config_root / "demo_clean.yml").read_text())
    embodiments = yaml.safe_load((config_root / "_embodiment_config.yml").read_text())
    cameras = yaml.safe_load((config_root / "_camera_config.yml").read_text())
    if args["embodiment"] != ["aloha-agilex"]:
        raise ValueError("The standard RMBench recipe requires ALOHA-AgileX")
    robot = Path(embodiments["aloha-agilex"]["file_path"])
    robot = robot if robot.is_absolute() else root / robot
    robot_config = yaml.safe_load((robot / "config.yml").read_text())
    head = cameras[args["camera"]["head_camera_type"]]
    args.update(
        task_name=task,
        task_config="demo_clean",
        eval_mode=True,
        left_robot_file=str(robot),
        right_robot_file=str(robot),
        dual_arm_embodied=True,
        left_embodiment_config=robot_config,
        right_embodiment_config=robot_config,
        head_camera_h=head["h"],
        head_camera_w=head["w"],
        render_freq=0,
        save_data=False,
        eval_video_log=False,
        eval_video_save_dir=None,
    )
    return args


def open_task(root, task):
    root = Path(root).resolve()
    os.chdir(root)
    for folder in (root, root / "description/utils"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return getattr(importlib.import_module(f"envs.{task}"), task)()


def observation(raw, index, instruction):
    rgb = {name: np.asarray(raw["observation"][camera]["rgb"]) for name, camera in CAMERAS.items()}
    if any(v.ndim != 3 or v.shape[-1] != 3 or v.dtype != np.uint8 for v in rgb.values()):
        raise ValueError("Expected decoded RGB from every RMBench camera")
    state = np.asarray(raw["joint_action"]["vector"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected [left joints, left gripper, right joints, right gripper]")
    return {"rgb": rgb, "proprio": state, "instruction": instruction, "timestamp": index / FPS}


class RMBenchEnvironment:
    def __init__(self):
        from ..identity import sha256

        self.root = Path(os.environ["RMBENCH_ROOT"]).resolve()
        self.source_identity = benchmark_identity(self.root)
        self.identity = self.source_identity | {"adapter_sha256": sha256(__file__)}
        self.env = None

    def reset(self, specification):
        self.close()
        if specification["benchmark_identity"] != self.source_identity or not specification.get(
            "expert_verified"
        ):
            raise ValueError("RMBench requires a matching expert-screened evaluation manifest")
        self.env = open_task(self.root, specification["task"])
        args = task_configuration(self.root, specification["task"])
        self.env.setup_demo(
            now_ep_num=specification["episode"],
            seed=specification["environment_seed"],
            is_test=True,
            **args,
        )
        if self.env.step_lim != specification["max_steps"]:
            raise ValueError("Official task step limit differs from evaluation manifest")
        self.instruction = specification["instruction"]
        self.env.set_instruction(instruction=self.instruction)
        self.index = 0
        return observation(self.env.get_obs(), self.index, self.instruction)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("Expected fourteen finite absolute joint/gripper targets")
        self.env.take_action(action, action_type="qpos")
        self.index += 1
        success = bool(self.env.eval_success)
        done = success or self.env.take_action_cnt >= self.env.step_lim
        reward = float(self.env.max_reward)
        return (
            observation(self.env.get_obs(), self.index, self.instruction),
            done,
            {"success": success, "reward": reward, "executed_action": action.copy()},
        )

    def close(self):
        if self.env is not None:
            self.env.close_env(clear_cache=True)
            self.env = None


def make_environment():
    from .process import ProcessEnvironment

    if not os.environ.get("WORLD_MEMORY_SIM_CHILD"):
        return ProcessEnvironment(
            os.environ.get("RMBENCH_PYTHON", sys.executable),
            "world_memory.benchmarks.rmbench:make_environment",
        )
    return RMBenchEnvironment()
