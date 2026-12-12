"""Chronological decisions from shuffled episodes."""

from __future__ import annotations

import copy
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    episode: int
    index: int
    reset: bool
    epoch: int = 0


def _dimensions(batch_size, unroll, rank, world_size):
    if min(batch_size, unroll, world_size) < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid stream dimensions or rank")


class EpisodeStreams:
    """Rotate the decision grid on each pass while keeping each visit on one worker."""

    def __init__(self, lengths, batch_size, stride, unroll, seed, rank=0, world_size=1):
        _dimensions(batch_size, unroll, rank, world_size)
        if stride < 1 or not lengths or any(n < 1 for n in lengths):
            raise ValueError("Every episode must contain at least one frame")
        self.lengths = list(lengths)
        self.batch_size, self.stride, self.unroll = batch_size, stride, unroll
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.position = 0
        self.slots = [None] * batch_size
        self._ends = []
        self._orders = OrderedDict()
        self._pending = None

    def _offset(self, epoch):
        return epoch % self.stride

    def _order(self, epoch):
        if epoch not in self._orders:
            order = np.random.default_rng([self.seed, epoch]).permutation(len(self.lengths))
            self._orders[epoch] = [int(e) for e in order if self.lengths[e] > self._offset(epoch)]
            if len(self._orders) > self.batch_size + 2:
                self._orders.popitem(last=False)
        self._orders.move_to_end(epoch)
        return self._orders[epoch]

    def _visit(self, ticket):
        while not self._ends or self._ends[-1] <= ticket:
            epoch = len(self._ends)
            self._ends.append((self._ends[-1] if self._ends else 0) + len(self._order(epoch)))
        epoch = bisect_right(self._ends, ticket)
        begin = self._ends[epoch - 1] if epoch else 0
        return self._order(epoch)[ticket - begin], epoch

    def propose(self):
        if self._pending is not None:
            return self._pending[0]
        position, slots = self.position, copy.deepcopy(self.slots)
        batch = []
        for _ in range(self.unroll):
            row = []
            for i in range(self.batch_size):
                reset = slots[i] is None
                if reset:
                    ticket = self.rank + position * self.world_size
                    _, epoch = self._visit(ticket)
                    slots[i] = [ticket, self._offset(epoch)]
                    position += 1
                ticket, index = slots[i]
                episode, epoch = self._visit(ticket)
                row.append(Frame(episode, index, reset, epoch))
                following = index + self.stride
                slots[i] = [ticket, following] if following < self.lengths[episode] else None
            batch.append(row)
        self._pending = batch, position, slots
        return batch

    def commit(self):
        if self._pending is None:
            raise RuntimeError("No proposed batch to commit")
        _, self.position, self.slots = self._pending
        self._pending = None
