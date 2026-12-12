"""Private local IPC for simulators requiring a separate Python environment."""

from __future__ import annotations

import os
import pickle
import socket
import struct
import subprocess
import sys


def simulator_environment():
    """Give CUDA planners and Vulkan rendering the policy worker's device."""
    environment = os.environ | {"WORLD_MEMORY_SIM_CHILD": "1"}
    root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [root, environment.get("PYTHONPATH")]))
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        index = torch.cuda.current_device()
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            device = str(index)
        else:
            devices = [value.strip() for value in visible.split(",")]
            if index >= len(devices) or not devices[index] or devices[index] == "-1":
                raise ValueError("Policy CUDA device is outside CUDA_VISIBLE_DEVICES")
            device = devices[index]
        environment["CUDA_VISIBLE_DEVICES"] = device
    return environment


def send(channel, value):
    data = pickle.dumps(value, protocol=5)
    channel.sendall(struct.pack("!Q", len(data)) + data)


def receive(channel):
    def read(size):
        chunks = bytearray()
        while len(chunks) < size:
            data = channel.recv(min(size - len(chunks), 1024 * 1024))
            if not data:
                raise EOFError("Simulator process closed its private connection")
            chunks.extend(data)
        return chunks

    size = struct.unpack("!Q", read(8))[0]
    if size > 2 * 1024**3:
        raise ValueError("Simulator response exceeds its size limit")
    return pickle.loads(read(size))


class ProcessEnvironment:
    def __init__(self, python, factory):
        from .simulator_runtime import simulation_runtime

        benchmark = "rmbench" if factory.startswith("world_memory.benchmarks.rmbench:") else None
        if factory == "world_memory.benchmarks.robomemarena:make_environment":
            benchmark = "robomemarena"
        self.runtime = simulation_runtime(benchmark, simulator_environment())
        environment = self.runtime.__enter__()
        self.channel, child = socket.socketpair()
        self.channel.settimeout(600)
        try:
            self.child = subprocess.Popen(
                [python, "-m", "world_memory.benchmarks.process", str(child.fileno()), factory],
                pass_fds=(child.fileno(),),
                env=environment,
            )
        except BaseException:
            self.channel.close()
            self.runtime.__exit__(*sys.exc_info())
            raise
        finally:
            child.close()
        try:
            self.identity = self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        value = receive(self.channel)
        if value["error"] is not None:
            raise RuntimeError(value["error"])
        return value["result"]

    def _call(self, name, argument):
        send(self.channel, (name, argument))
        return self._receive()

    def reset(self, specification):
        return self._call("reset", specification)

    def step(self, action):
        return self._call("step", action)

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.child.poll() is None:
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                try:
                    self.child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait()
        if self.runtime is not None:
            self.runtime.__exit__(None, None, None)
            self.runtime = None


def main():
    import importlib
    import traceback

    fd, factory = sys.argv[1:]
    channel = socket.socket(fileno=int(fd))
    environment = None
    try:
        module, attribute = factory.split(":")
        environment = getattr(importlib.import_module(module), attribute)()
        send(channel, {"result": environment.identity, "error": None})
        while True:
            name, argument = receive(channel)
            if name not in {"reset", "step"}:
                raise ValueError("Unknown simulator operation")
            result = getattr(environment, name)(argument)
            send(channel, {"result": result, "error": None})
    except EOFError:
        pass
    except BaseException:
        try:
            send(channel, {"result": None, "error": traceback.format_exc()})
        except OSError:
            pass
        raise
    finally:
        if environment is not None:
            environment.close()
        channel.close()


if __name__ in {"__main__", "__mp_main__"}:
    from world_memory.benchmarks.simulator_runtime import configure_warp_cache

    configure_warp_cache()

if __name__ == "__main__":
    main()
