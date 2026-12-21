"""Deterministic global batches. The cursor counts completed optimizer updates."""
from math import ceil
import numpy as np
import torch


class GlobalBatches:
    def __init__(self, index, batch, seed, *, rank=0, world=1, accumulation=1,
                 shuffle=True, start=0, stop=None):
        if (not len(index) or not 0 <= rank < world or start < 0 or batch < 1
                or accumulation < 1 or batch % (world * accumulation)):
            raise ValueError("global_batch_size must divide evenly across ranks and accumulation")
        self.index, self.batch, self.seed = index, batch, seed
        self.rank, self.world, self.accumulation = rank, world, accumulation
        self.local = batch // (world * accumulation)
        self.per_epoch = ceil(len(index) / batch)
        self.start, self.stop = start, self.per_epoch if stop is None else stop
        self.shuffle = shuffle

    def __len__(self):
        return (self.stop - self.start) * self.accumulation

    def __iter__(self):
        n = len(self.index)
        epoch = None
        for step in range(self.start, self.stop):
            current, offset = divmod(step, self.per_epoch)
            if current != epoch:
                epoch = current
                generator = torch.Generator().manual_seed(self.seed + epoch)
                order = torch.randperm(n, generator=generator).numpy() if self.shuffle else np.arange(n)
            ids = order[offset*self.batch:(offset+1)*self.batch]
            totals = tuple(map(int, self.index[ids, 4:7].sum(0)))
            valid = np.arange(self.batch) < len(ids)
            if len(ids) < self.batch:
                ids = np.pad(ids, (0, self.batch-len(ids)), constant_values=int(order[0]))
            for micro in range(self.accumulation):
                at = (micro*self.world + self.rank)*self.local
                yield ids[at:at+self.local].copy(), valid[at:at+self.local], totals
