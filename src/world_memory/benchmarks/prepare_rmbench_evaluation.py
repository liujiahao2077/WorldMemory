"""Materialize the official expert-screened RMBench evaluation episodes."""

from __future__ import annotations

import argparse
import fcntl
import json
import random
from pathlib import Path

import numpy as np

from ..identity import atomic_json
from .rmbench import SUITES, TASKS, benchmark_identity, open_task, task_configuration


def screen_task(root, output, task, *, trial_seed=0, count=100, max_attempts=10000):
    """Select the first successful expert seeds, independently of policy outcomes."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if trial_seed < 0 or count < 1 or max_attempts < count:
        raise ValueError("Invalid trial seed, episode count or attempt limit")
    output.mkdir(parents=True, exist_ok=True)
    identity = benchmark_identity(root)
    contract = {
        "benchmark_identity": identity,
        "task": task,
        "trial_seed": trial_seed,
        "count": count,
    }
    path = output / f"{task}.json"
    with (output / f".{task}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = {
            "contract": contract,
            "next_seed": 100000 * (1 + trial_seed),
            "episodes": [],
            "rejected": [],
        }
        if path.exists():
            progress = json.loads(path.read_text())
            if progress["contract"] != contract:
                raise ValueError("Evaluation seed selection belongs to another contract")
        env = open_task(root, task)
        args = task_configuration(root, task)
        from generate_episode_instructions import generate_episode_descriptions

        while len(progress["episodes"]) < count:
            seed = progress["next_seed"]
            if seed - 100000 * (1 + trial_seed) >= max_attempts:
                raise RuntimeError(
                    "Expert screening exceeded its attempt limit; inspect rejected seeds"
                )
            ordinal = len(progress["episodes"])
            random.seed(seed)
            try:
                env.setup_demo(now_ep_num=ordinal, seed=seed, is_test=True, **args)
                details = env.play_once()
                # Match the official harness, including its cleanup before checking.
                env.close_env()
                valid = bool(env.plan_success and env.check_success())
            except Exception as exc:
                env.close_env()
                valid = False
                reason = f"{type(exc).__name__}: {exc}"
            else:
                reason = "expert did not complete"
            if valid:
                try:
                    env.setup_demo(now_ep_num=ordinal, seed=seed, is_test=True, **args)
                    descriptions = generate_episode_descriptions(task, [details["info"]], count)
                    instruction = str(np.random.choice(descriptions[0]["seen"]))
                    policy_seed = int(
                        np.random.SeedSequence(
                            [trial_seed, TASKS.index(task), ordinal]
                        ).generate_state(1, dtype=np.uint32)[0]
                    )
                    progress["episodes"].append(
                        {
                            "task": task,
                            "episode": ordinal,
                            "environment_seed": seed,
                            "seed": policy_seed,
                            "trial_seed": trial_seed,
                            "suite": next(s for s, tasks in SUITES.items() if task in tasks),
                            "max_steps": int(env.step_lim),
                            "instruction": instruction,
                            "success_mode": "any",
                            "expert_verified": True,
                            "benchmark_identity": identity,
                        }
                    )
                finally:
                    env.close_env(clear_cache=True)
            else:
                progress["rejected"].append({"seed": seed, "reason": reason})
            progress["next_seed"] += 1
            atomic_json(path, progress)
            print(
                json.dumps(
                    {
                        "task": task,
                        "accepted": len(progress["episodes"]),
                        "rejected": len(progress["rejected"]),
                    }
                ),
                flush=True,
            )
    return progress["episodes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trial-seed", type=int, default=0)
    parser.add_argument("--episodes-per-task", type=int, default=100)
    parser.add_argument("--task", action="append", choices=TASKS)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    for task in args.task or TASKS:
        screen_task(
            args.benchmark_root,
            output,
            task,
            trial_seed=args.trial_seed,
            count=args.episodes_per_task,
        )
    if all((output / f"{t}.json").exists() for t in TASKS):
        rows = [json.loads((output / f"{t}.json").read_text()) for t in TASKS]
        expected = benchmark_identity(args.benchmark_root)
        if all(
            row["contract"]
            == {
                "benchmark_identity": expected,
                "task": task,
                "trial_seed": args.trial_seed,
                "count": args.episodes_per_task,
            }
            and len(row["episodes"]) == args.episodes_per_task
            for task, row in zip(TASKS, rows)
        ):
            atomic_json(output / "evaluation.json", [e for row in rows for e in row["episodes"]])


if __name__ == "__main__":
    main()
