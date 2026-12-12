"""RoboMemArena's official stage-scoring protocol and continuous policy interface."""

from __future__ import annotations

import ast
import importlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..config import digest
from ..identity import sha256

UPSTREAM_COMMIT = "830a31ae7c08fb99f514843275cd264a2bf36f16"
PROTOCOL = "robomemarena_task1_26_20260620"
CATEGORIES = {
    "sequence": (1, 2, 3, 22),
    "occlusion": (4, 5, 11, 12, 13, 14, 17, 20, 21, 23, 24),
    "transferring": (18, 19, 25, 26),
    "counting": (6, 7, 8, 9, 10, 15, 16),
}
_CONFIG = None
_ROOT = None


def source_root():
    return Path(os.environ["WORLD_MEMORY_ROBOMEMARENA_ROOT"]).resolve()


def source_identity(root):
    root = Path(root).resolve()
    base = root / "evaluation_benchmark"
    files = sorted(
        p
        for p in base.rglob("*")
        if p.is_file() and p.suffix in {".py", ".xml", ".bddl"} and not p.name.startswith("._")
    )
    if not files:
        raise FileNotFoundError(base)
    return digest({str(p.relative_to(root)): sha256(p) for p in files})


def task_catalog(root):
    """Read canonical language and task files without importing a simulator."""
    base = Path(root) / "evaluation_benchmark"
    tree = ast.parse((base / "scripts/eval_common.py").read_text())
    prompts = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "TASK_PROMPTS" for t in n.targets)
    )
    result = {}
    for task_id in range(1, 27):
        matches = list((base / "bddl").glob(f"{task_id}_*.bddl"))
        if len(matches) != 1:
            raise ValueError(f"Expected one official BDDL for task {task_id}: {matches}")
        result[task_id] = {
            "task": f"task{task_id:02d}",
            "task_id": task_id,
            "task_name": matches[0].stem,
            "category": next(k for k, ids in CATEGORIES.items() if task_id in ids),
            "instruction": prompts[f"task{task_id}"],
            "bddl": matches[0],
            "bddl_sha256": sha256(matches[0]),
        }
    return result


def configure_source(root):
    global _CONFIG, _ROOT
    root = Path(root).resolve()
    if _ROOT is not None:
        if _ROOT != root:
            raise ValueError("RoboMemArena sources require separate simulator processes")
        return importlib.import_module("eval_common")
    package = root / "evaluation_benchmark/libero_fork/libero"
    if not (package / "assets").is_dir():
        raise FileNotFoundError(package)
    if "libero" in sys.modules:
        raise RuntimeError("RoboMemArena requires its own simulator process")
    import yaml

    _CONFIG = tempfile.TemporaryDirectory(prefix="world-memory-robomemarena-")
    settings = {
        "benchmark_root": str(package),
        "bddl_files": str(package / "bddl_files"),
        "init_states": str(package / "init_files"),
        "assets": str(package / "assets"),
        "datasets": str(root),
    }
    Path(_CONFIG.name, "config.yaml").write_text(yaml.safe_dump(settings))
    os.environ["LIBERO_CONFIG_PATH"] = _CONFIG.name
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    sys.path.insert(0, str(root / "evaluation_benchmark/libero_fork"))
    sys.path.insert(0, str(root / "evaluation_benchmark/scripts"))
    ec = importlib.import_module("eval_common")
    if not Path(ec.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Imported a different RoboMemArena evaluator")
    _ROOT = root
    return ec


class StageScorer:
    """Apply the official predicates after each executed control."""

    def __init__(
        self, task_id, environment, rules, *, settle_steps=10, post_goal_steps=200, monitor_steps=30
    ):
        self.task_id, self.env, self.rules = task_id, environment, rules
        self.specs = rules._task_specs(task_id)
        self.stages = {spec.name: False for spec in self.specs}
        self.state = rules._build_initial_state(environment) if task_id != 1 else {}
        self.stage_index = 0
        self.stage_start = self.state.get("step_idx", 0)
        self.settle_steps, self.post_goal_steps = settle_steps, post_goal_steps
        self.monitor_steps = monitor_steps
        self.counting = rules._is_counting_pour_task(task_id)
        self.extra_check = rules._extra_pour_check(task_id)
        self.goal_at = self.pour_one = self.pour_two = self.deadline = self.monitor_start = None
        self.extra = False
        self.controls = 0
        self.last_t = -1

    def update(self, observation, native_done=False):
        t = self.settle_steps + self.controls
        self.last_t = t
        self.controls += 1
        if self.task_id == 1:
            for index, spec in enumerate(self.specs):
                if (
                    not self.stages[spec.name]
                    and all(self.stages[s.name] for s in self.specs[:index])
                    and spec.check_fn(self.env, {}, 0)
                ):
                    self.stages[spec.name] = True
        else:
            self.rules._update_state(observation, self.state)
            if self.stage_index < len(self.specs):
                spec = self.specs[self.stage_index]
                if spec.check_fn(self.env, self.state, self.stage_start):
                    self.stages[spec.name] = True
                    if spec.name.endswith("_Pour_One"):
                        self.pour_one = t
                    elif spec.name.endswith("_Pour_Two"):
                        self.pour_two = t
                        if self.counting:
                            self.monitor_start = int(self.state["step_idx"])
                            self.deadline = t + self.monitor_steps
                    self.stage_index += 1
                    self.stage_start = self.state["step_idx"]
            if (
                self.counting
                and self.extra_check is not None
                and self.deadline is not None
                and self.pour_two < t
                and (self.task_id == 22 or t <= self.deadline)
                and self.extra_check(self.env, self.state, self.monitor_start)
            ):
                self.extra = True
        required = self.required_complete()
        if not self.counting and required and self.goal_at is None:
            self.goal_at = t
        monitor_done = self.deadline is not None and t >= self.deadline
        return bool(
            native_done
            or (self.counting and (self.extra or (required and monitor_done)))
            or (
                not self.counting
                and self.goal_at is not None
                and t - self.goal_at >= self.post_goal_steps
            )
        )

    def required_complete(self):
        return self.rules._stage_success_from_stage_done(self.task_id, self.stages)

    def metrics(self):
        monitor_done = self.deadline is not None and self.last_t >= self.deadline
        success = self.required_complete() and (
            not self.counting or (monitor_done and not self.extra)
        )
        names = self.rules._counted_stage_names(self.task_id, self.stages)
        score = self.rules._stage_score_pct(self.task_id, self.stages)
        reason = (
            "extra_pour"
            if self.extra
            else "incomplete_stage"
            if not self.required_complete()
            else "monitor_incomplete"
            if self.counting and not monitor_done
            else None
        )
        return {
            "success": bool(success),
            "TSR": 100.0 if success else 0.0,
            "CSR": float(score),
            "subgoals_completed": sum(self.stages[n] for n in names),
            "subgoals_total": len(names),
            "subgoal_completion": score / 100,
            "stage_done": dict(self.stages),
            "extra_pour_detected": self.extra,
            "pour_1_step": self.pour_one,
            "pour_2_step": self.pour_two,
            "extra_monitor_end_step": self.deadline if monitor_done else None,
            "failure_reason": reason,
        }


def construct_environment(factory, *, attempts=8, **kwargs):
    """Retry placement during construction, before the official seeded reset."""
    from robosuite.utils.errors import RandomizationError

    for attempt in range(attempts):
        try:
            return factory(**kwargs)
        except RandomizationError:
            if attempt + 1 == attempts:
                raise
            print(f"RoboMemArena construction placement retry {attempt + 1}/{attempts}", flush=True)


class RoboMemArenaEnvironment:
    def __init__(self, root=None):
        import importlib.metadata

        self.root = source_root() if root is None else Path(root).resolve()
        self.ec = configure_source(self.root)
        self.rules = importlib.import_module("task2_26_reference_stage")
        self.adapter = importlib.import_module("policy_adapter")
        self.catalog = task_catalog(self.root)
        self.identity = {
            "benchmark": "robomemarena",
            "protocol": PROTOCOL,
            "source_sha256": source_identity(self.root),
            "mujoco": importlib.metadata.version("mujoco"),
            "robosuite": importlib.metadata.version("robosuite"),
        }
        self.env = None
        self.task_id = None

    def reset(self, specification):
        task_id = int(specification["task_id"])
        task = self.catalog[task_id]
        if (
            specification["protocol"] != PROTOCOL
            or specification["source_sha256"] != self.identity["source_sha256"]
            or specification["bddl_sha256"] != task["bddl_sha256"]
        ):
            raise ValueError("Evaluation manifest and RoboMemArena source differ")
        self.specification = specification
        if self.task_id != task_id:
            self.close()
            self.env = construct_environment(
                self.ec._get_env_class(),
                bddl_file_name=str(task["bddl"]),
                camera_heights=480,
                camera_widths=640,
                ignore_done=True,
                reward_shaping=True,
                control_freq=20,
                initialization_noise=None,
            )
            self.task_id = task_id
        seed = int(specification["environment_seed"])
        np.random.seed(seed)
        self.env.seed(seed)
        self.obs = self.env.reset()
        for _ in range(specification["settle_steps"]):
            self.obs, _, _, _ = self.env.step(self.ec.LIBERO_DUMMY_ACTION)
        self.controls = 0
        self.scorer = StageScorer(
            task_id,
            self.env,
            self.rules,
            settle_steps=specification["settle_steps"],
            post_goal_steps=specification["post_goal_steps"],
            monitor_steps=specification["extra_pour_monitor_steps"],
        )
        return self.observation()

    def observation(self):
        main, wrist = self.adapter._extract_images(self.obs, 256)
        state = self.adapter._extract_state(self.obs)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("RoboMemArena observations require finite measured state8")
        result = {
            "rgb": {"front": main.copy(), "wrist": wrist.copy()},
            "proprio": state,
            "timestamp": self.controls / 20,
            "instruction": self.specification["instruction"],
        }
        if "robot0_joint_pos" in self.obs:
            result["joint_state"] = np.asarray(self.obs["robot0_joint_pos"], dtype=np.float32)
        return result

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("RoboMemArena requires finite native delta EEF controls7")
        self.obs, reward, native_done, _ = self.env.step(action.tolist())
        self.controls += 1
        done = self.scorer.update(self.obs, native_done)
        done = done or self.controls >= self.specification["max_steps"]
        info = self.scorer.metrics()
        info.update(executed_action=action, reward=float(reward))
        return self.observation(), done, info

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
        self.task_id = None


def make_environment():
    if os.environ.get("WORLD_MEMORY_SIM_CHILD") == "1":
        return RoboMemArenaEnvironment()
    from .process import ProcessEnvironment

    python = os.environ.get("ROBOMEMARENA_PYTHON", sys.executable)
    return ProcessEnvironment(python, "world_memory.benchmarks.robomemarena:make_environment")
