"""Process-local simulation kernels and node-local extension preparation."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

EXTENSIONS = {
    "kinematics": "kinematics_fused_cu",
    "geom": "geom_cu",
    "tensor_step": "tensor_step_cu",
    "opt": "lbfgs_step_cu",
    "ls": "line_search_cu",
}
_warp_cache = None


def copy_extensions(source, destination):
    """Seed an owned build directory with reusable compilation artifacts."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if not source:
        return
    for name in EXTENSIONS.values():
        path = Path(source) / name
        if path.is_dir():
            shutil.copytree(path, destination / name, ignore=shutil.ignore_patterns("lock"))


@contextmanager
def simulation_runtime(benchmark, environment=None):
    """Prepare CUDA extensions once before launching concurrent simulators."""
    environment = dict(os.environ if environment is None else environment)
    if benchmark == "robomemarena":
        from .libero_runtime import environment as libero_environment

        yield libero_environment(environment)
        return
    if benchmark != "rmbench" or environment.get("WORLD_MEMORY_SIM_CACHE"):
        yield environment
        return
    import torch

    capabilities = {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
    if not capabilities:
        raise RuntimeError("RMBench simulation requires a CUDA device")
    with tempfile.TemporaryDirectory(prefix="world-memory-simulation-") as folder:
        extensions = Path(folder) / "extensions"
        copy_extensions(environment.get("TORCH_EXTENSIONS_DIR"), extensions)
        environment.update(
            WORLD_MEMORY_SIM_CACHE=folder,
            TORCH_EXTENSIONS_DIR=str(extensions),
        )
        environment.setdefault(
            "TORCH_CUDA_ARCH_LIST",
            ";".join(f"{major}.{minor}+PTX" for major, minor in sorted(capabilities)),
        )
        environment.setdefault("MAX_JOBS", "2")
        command = [
            environment.get("RMBENCH_PYTHON", sys.executable),
            "-m",
            "world_memory.benchmarks.simulator_runtime",
        ]
        process = subprocess.Popen(
            command,
            env=environment,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=1800)
            if code:
                raise subprocess.CalledProcessError(code, command)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        yield environment


def configure_warp_cache():
    """Give each simulator and spawned planner its own generated Warp modules."""
    global _warp_cache
    folder = os.environ.get("WORLD_MEMORY_SIM_CACHE")
    if folder and _warp_cache is None:
        import warp

        _warp_cache = tempfile.TemporaryDirectory(prefix="warp-", dir=folder)
        warp.config.kernel_cache_dir = _warp_cache.name


def prepare():
    started = time.monotonic()
    configure_warp_cache()
    for name in EXTENSIONS:
        importlib.import_module(f"curobo.curobolib.{name}")
    print(
        json.dumps({"simulator_kernels": "ready", "seconds": time.monotonic() - started}),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
