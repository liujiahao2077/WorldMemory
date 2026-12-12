"""Task-balanced slots with chronological, independently shuffled episode visits."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .streams import EpisodeStreams, _dimensions


class TaskBalancedStreams:
    """Assign each global slot a task and refill it from that task's visit queue.

    Global slot g owns task g % task_count. Within each task, slots shard one
    deterministic shuffled visit sequence. Each task rotates its decision-grid
    offset independently.
    """

    def __init__(self, lengths, tasks, batch_size, stride, unroll, seed, rank=0, world_size=1):
        _dimensions(batch_size, unroll, rank, world_size)
        if (
            len(tasks) != len(lengths)
            or not tasks
            or any(not isinstance(task, str) or not task.strip() for task in tasks)
        ):
            raise ValueError("Task balancing requires a nonempty task name for every episode")
        self.task_names = tuple(dict.fromkeys(tasks))
        total_slots = batch_size * world_size
        if total_slots < len(self.task_names):
            raise ValueError("Task balancing requires global batch size >= number of tasks")
        self.batch_size, self.stride, self.unroll = batch_size, stride, unroll
        self.rank, self.world_size = rank, world_size
        self.task_slots = tuple(
            (total_slots - 1 - task) // len(self.task_names) + 1
            for task in range(len(self.task_names))
        )
        self.episode_groups = {
            task: [i for i, label in enumerate(tasks) if label == task] for task in self.task_names
        }
        self.slot_tasks, self.children = [], []
        for slot in range(batch_size):
            global_slot = rank * batch_size + slot
            task_index = global_slot % len(self.task_names)
            task = self.task_names[task_index]
            episodes = self.episode_groups[task]
            task_seed = int(np.random.SeedSequence([seed, task_index]).generate_state(1)[0])
            arguments = (
                1,
                stride,
                unroll,
                task_seed,
                global_slot // len(self.task_names),
                self.task_slots[task_index],
            )
            subset = [lengths[i] for i in episodes]
            child = EpisodeStreams(subset, *arguments)
            self.slot_tasks.append(task)
            self.children.append(child)
        self._pending = None

    def _merge(self, batches):
        return [
            [
                replace(batch[row][0], episode=self.episode_groups[task][batch[row][0].episode])
                for task, batch in zip(self.slot_tasks, batches)
            ]
            for row in range(len(batches[0]))
        ]

    def propose(self):
        if self._pending is None:
            self._pending = self._merge([child.propose() for child in self.children])
        return self._pending

    def commit(self):
        if self._pending is None:
            raise RuntimeError("No proposed batch to commit")
        for child in self.children:
            child.commit()
        self._pending = None
