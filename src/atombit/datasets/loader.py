"""DataLoader fetches complete local microbatches, including global label counts."""
import copy
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from ..data import collate_graphs
from ..runtime.bucket_training import masked_batch
from ..runtime.buckets import fit
from .sampler import GlobalBatches


@dataclass
class Entry:
    batch: object
    totals: tuple

    def pin_memory(self):
        b = copy.copy(self.batch)
        for name, value in vars(self.batch).items():
            if torch.is_tensor(value):
                setattr(b, name, value.pin_memory())
        return Entry(b, self.totals)


class Fetch:
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, ticket):
        ids, valid, totals = ticket
        b = collate_graphs([self.dataset[int(i)] for i in ids])
        if not valid.all():
            b = masked_batch(b, valid)
        return Entry(b, totals)


def make_loader(dataset, sampler, options):
    settings = dict(options)
    if not settings.get("num_workers", 0):
        settings.pop("prefetch_factor", None)
        settings["persistent_workers"] = False
    else:
        # Do not fork a parent with an initialized NCCL or CUDA context.
        settings["multiprocessing_context"] = "spawn"
    return DataLoader(Fetch(dataset), sampler=sampler, batch_size=None,
                      generator=torch.Generator().manual_seed(sampler.seed), **settings)


def plan_for(dataset, sampler, acceleration):
    if not acceleration.get("cuda_graph", False):
        return None
    # Use the same first-epoch shape plan after resume, independently per rank.
    initial = GlobalBatches(dataset.index, sampler.batch, sampler.seed, rank=sampler.rank,
                            world=sampler.world, accumulation=sampler.accumulation,
                            shuffle=sampler.shuffle)
    shapes = [dataset.index[ids, 2:4].sum(0) for ids, _, _ in initial]
    return fit(shapes, sampler.local, acceleration.get("buckets", 2),
               acceleration.get("coverage", 0.99))
