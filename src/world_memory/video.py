"""Streaming, identity-bound rollout recordings from policy-visible RGB views."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .identity import atomic_json, sha256


class RolloutVideo:
    """Encode without retaining an episode's frames or changing its observations."""

    def __init__(self, root, key, contract, *, fps=20.0, views=None):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS must be finite and positive")
        if views is not None and (not views or len(set(views)) != len(views)):
            raise ValueError("Video views must be nonempty and unique")
        stem = f"episode_{contract['index']:04d}_{key[:12]}"
        self.path = Path(root) / "videos" / f"{stem}.mp4"
        self.metadata_path = self.path.with_suffix(".json")
        self.contract, self.fps = contract, float(fps)
        self.views = list(views) if views is not None else None
        self.writer = None
        self.temporary = None
        self.frames = 0
        self.first_timestamp = self.last_timestamp = None
        self.shape = None
        self.view_shapes = None

    def complete(self, result):
        """Only a committed video with the same episode result can be resumed."""
        if not self.metadata_path.is_file():
            return False
        metadata = json.loads(self.metadata_path.read_text())
        if metadata["contract"] != self.contract or metadata["result"] != result:
            raise ValueError("Rollout video belongs to a different episode result")
        if metadata["fps"] != self.fps or (
            self.views is not None and metadata["views"] != self.views
        ):
            raise ValueError("Rollout video settings differ from the existing recording")
        return self.path.is_file() and sha256(self.path) == metadata["sha256"]

    def append(self, observation, step, info):
        rgb = observation["rgb"]
        if self.views is None:
            self.views = list(rgb)
        if not self.views or any(view not in rgb for view in self.views):
            raise ValueError("Requested video cameras are missing from the observation")
        images = [np.asarray(rgb[view]) for view in self.views]
        if any(
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) < 1
            for image in images
        ):
            raise ValueError("Rollout video requires nonempty uint8 HWC RGB images")
        shapes = [list(image.shape) for image in images]
        if self.view_shapes is not None and shapes != self.view_shapes:
            raise ValueError("Rollout video camera dimensions changed within an episode")
        timestamp = float(observation["timestamp"])
        if not math.isfinite(timestamp) or (
            self.last_timestamp is not None and timestamp <= self.last_timestamp
        ):
            raise ValueError("Rollout video timestamps must be finite and increasing")
        if step != self.frames:
            raise ValueError("Rollout video must include every control step in order")
        self.view_shapes = shapes
        width = sum(image.shape[1] for image in images)
        height = max(image.shape[0] for image in images) + 48
        canvas = Image.new("RGB", (width + width % 2, height + height % 2), "white")
        draw = ImageDraw.Draw(canvas)
        x = 0
        for view, image in zip(self.views, images):
            canvas.paste(Image.fromarray(image), (x, 48))
            draw.text((x + 6, 30), view.encode("ascii", "replace").decode(), fill="black")
            x += image.shape[1]
        spec = self.contract["specification"]
        task = spec.get("task_id", self.contract["index"])
        description = f"Task {task} | {spec.get('demo', '')} | step {step} | {timestamp:.2f}s"
        if "subgoals_completed" in info:
            description += f" | goals {info['subgoals_completed']}/{info['subgoals_total']}"
        draw.text((6, 6), description.encode("ascii", "replace").decode(), fill="black")
        frame = np.asarray(canvas)
        if self.writer is None:
            import imageio.v2 as imageio

            self.temporary = tempfile.TemporaryDirectory(prefix="worldmemory-rollout-")
            self.writer = imageio.get_writer(
                str(Path(self.temporary.name) / "rollout.mp4"),
                format="FFMPEG",
                fps=self.fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=2,
                ffmpeg_log_level="error",
                ffmpeg_params=["-crf", "20", "-preset", "veryfast", "-threads", "1"],
            )
            self.shape = list(frame.shape)
            self.first_timestamp = timestamp
        self.writer.append_data(frame)
        self.frames += 1
        self.last_timestamp = timestamp

    def finish(self, result):
        """Commit the MP4 first, then its identity and completion receipt."""
        if self.writer is None or self.frames != result["steps"] + 1:
            raise ValueError("Rollout video is missing observations")
        self.writer.close()
        self.writer = None
        source = Path(self.temporary.name) / "rollout.mp4"
        if not source.is_file() or source.stat().st_size == 0:
            raise RuntimeError("Video encoder did not produce an MP4")
        metadata = {
            "contract": self.contract,
            "result": result,
            "fps": self.fps,
            "frames": self.frames,
            "views": self.views,
            "shape": self.shape,
            "first_timestamp": self.first_timestamp,
            "last_timestamp": self.last_timestamp,
            "sha256": sha256(source),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".video_", dir=self.path.parent)
        os.close(descriptor)
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, self.path)
            atomic_json(self.metadata_path, metadata)
        finally:
            Path(temporary).unlink(missing_ok=True)
            self.close()

    def close(self):
        """Release encoder resources and remove uncommitted local frames."""
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            self.writer = None
            if self.temporary is not None:
                self.temporary.cleanup()
                self.temporary = None
