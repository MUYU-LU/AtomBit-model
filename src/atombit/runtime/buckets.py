"""Dataset-independent shape planning. No padding is applied to training graphs."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def counts(values):
    """Rows are [number of atoms, number of directed edges], including periodic images."""
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0 or a.dtype.kind not in "iu":
        raise ValueError("expected a non-empty integer array of shape [N, 2] (atoms, edges)")
    if a.max() > np.iinfo(np.int32).max or (a[:, 0] < 1).any() or (a[:, 1] < 0).any():
        raise ValueError("require atoms > 0 and edges >= 0 within signed 32-bit limits")
    return a.astype(np.int64, copy=False)


def graph_counts(graphs, size=lambda g: (len(g.z), g.edge_index.shape[1])):
    """Use an accessor for a custom dataset, or pass an iterable of AtomicGraph objects."""
    return counts([size(g) for g in graphs])


def read_counts(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return counts(np.load(path, allow_pickle=False))
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not {"atoms","edges"}.issubset(rows.fieldnames or []):
            raise ValueError("CSV needs atoms,edges columns")
        return counts([(int(r["atoms"]),int(r["edges"])) for r in rows])


def shard(sizes, ids, valid, world, balance=False):
    """Return [step, rank, slot] ids and matching validity, without changing any global step."""
    a = counts(sizes)
    ids, valid = np.asarray(ids), np.asarray(valid)
    if (ids.ndim != 2 or not ids.size or ids.dtype.kind not in "iu" or ids.max() >= len(a)
            or ids.min() < 0 or valid.shape != ids.shape or valid.dtype.kind != "b"):
        raise ValueError("expected valid graph indices and boolean validity of shape [steps, global_batch]")
    if not isinstance(world, int) or world < 1 or ids.shape[1] % world:
        raise ValueError("world must divide the global batch")
    shape = (len(ids), world, ids.shape[1] // world)
    if not balance or world == 1:
        return ids.reshape(shape), valid.reshape(shape)
    # Deal one item to each rank per round, largest remaining edge count to lightest rank.
    edges = a[ids, 1]
    order = np.argsort(-edges, axis=1, kind="stable")
    loads = np.zeros(shape[:2], dtype=np.int64)
    assignment = np.empty(shape, dtype=np.int64)
    steps = np.arange(len(ids))[:, None]
    for slot in range(shape[2]):
        ranks = np.argsort(loads, axis=1, kind="stable")
        ix = order[:, slot*world:(slot+1)*world]
        assignment[steps, ranks, slot] = ix
        loads[steps, ranks] += edges[steps, ix]
    return ids[steps[:, :, None], assignment], valid[steps[:, :, None], assignment]


def batch_shapes(sizes, *, local_batch, world=1, seed=0, start=0, steps=None, balance=False):
    """Follow epoch_batches ordering, including zero-weight repeated slots in the last batch."""
    import torch
    a = counts(sizes)
    if any(type(v) is not int or v <= 0 for v in (local_batch, world)) or start < 0:
        raise ValueError("local_batch and world must be positive and start nonnegative")
    width = local_batch * world
    per = (len(a)+width-1)//width
    if steps is None:
        steps = per
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be positive")
    blocks = []
    while steps:
        epoch, offset = divmod(start, per)
        take = min(steps, per-offset)
        order = torch.randperm(len(a), generator=torch.Generator().manual_seed(seed+epoch)).numpy()
        ids = np.full(per*width, order[0], dtype=np.int64)
        ids[:len(a)] = order
        sl = slice(offset, offset+take)
        valid = (np.arange(len(ids)) < len(a)).reshape(per,width)[sl]
        ranks, _ = shard(a, ids.reshape(per,width)[sl], valid, world, balance)
        blocks.append(a[ranks].sum(axis=2))
        steps -= take
        start += take
    return np.concatenate(blocks)


@dataclass(frozen=True)
class BucketPlan:
    """A shape plan for one fixed graph count and one execution signature."""
    slots: int
    capacities: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("slots must be a positive integer")
        checked = counts(self.capacities)
        object.__setattr__(self, "capacities", tuple(map(tuple, checked.tolist())))

    def as_dict(self):
        return {"slots": self.slots, "capacities": [list(r) for r in self.capacities]}

    def assign(self, shapes):
        """First fitting rectangle, or -1 for eager fallback. Never truncate an input."""
        a = counts(shapes)
        ids = np.full(len(a), -1, dtype=np.int64)
        for i, (n,e) in enumerate(self.capacities):
            ids[(ids < 0) & (a[:,0] <= n) & (a[:,1] <= e)] = i
        return ids

    def select(self, slots, atoms, edges):
        if slots != self.slots:
            return None
        i = self.assign([[atoms, edges]])[0]
        return None if i < 0 else self.capacities[i]


def fit(shapes, slots, buckets=8, coverage=0.99, alignment=(1,1)):
    """Greedy rectangular splits along both axes. Optimize relative slack, prioritizing edges."""
    a = counts(shapes)
    if type(buckets) is not int or buckets < 1 or not 0 < coverage <= 1:
        raise ValueError("buckets must be positive and coverage must be in (0, 1]")
    grid = np.asarray(alignment)
    if grid.shape != (2,) or grid.dtype.kind not in "iu" or grid.min() < 1:
        raise ValueError("alignment requires two positive integers")
    grid = grid.astype(np.int64)
    scale = np.maximum(a.mean(0), 1)
    score = (a / scale).max(1)
    cutoff = np.partition(score, int(np.ceil(len(a)*coverage))-1)[int(np.ceil(len(a)*coverage))-1]
    kept = a[score <= cutoff]
    weights = np.array([0.25, 0.75])/scale

    def segment(rows):
        cap = ((rows.max(0)+grid-1)//grid)*grid
        slack = float((len(rows)*cap - rows.sum(0)) @ weights)
        return rows, cap, slack

    groups = [segment(kept)]
    while len(groups) < buckets:
        i = max(range(len(groups)), key=lambda k: groups[k][2])
        rows, cap, slack = groups[i]
        if slack <= 0:
            break
        best = None
        for axis in (0,1):
            v = rows[:,axis]
            for limit in np.unique(np.quantile(v, [0.25,0.5,0.75], method="lower")):
                left = v <= limit
                if left.all():
                    continue
                pair = segment(rows[left]), segment(rows[~left])
                cost = pair[0][2] + pair[1][2]
                if best is None or cost < best[0]:
                    best = cost, pair
        if best is None or best[0] >= slack:
            groups[i] = rows, cap, 0.
        else:
            groups[i:i+1] = best[1]
    caps = sorted({tuple(g[1].tolist()) for g in groups}, key=lambda c:(c @ weights, c))
    return BucketPlan(slots, tuple(caps))


def simulate(plan, batches):
    """Per-rank cold caches with no eviction. Count only successful reuses as hits."""
    shape = np.asarray(batches)
    if shape.ndim != 3 or shape.shape[-1] != 2:
        raise ValueError("need [steps, ranks, 2] atom and edge counts")
    flat = counts(shape.reshape(-1,2))
    caps = counts(plan.capacities)
    ids = plan.assign(flat)
    hit = ids >= 0
    allocated = flat.copy()
    allocated[hit] = caps[ids[hit]]
    extra = (allocated-flat).sum(0)
    used = allocated.sum(0)
    keys = ids.reshape(shape.shape[:-1])
    per_rank = [int(np.unique(v[v>=0]).size) for v in keys.T]
    raw = flat.reshape(shape.shape)
    padded = allocated.reshape(shape.shape)
    return dict(plan=plan.as_dict(), coverage=float(hit.mean()),
                all_rank_coverage=float((keys>=0).all(1).mean()),
                reuse=float((hit.sum()-sum(per_rank))/len(flat)),
                captures_per_rank=per_rank, hits_per_bucket=np.bincount(ids[hit],minlength=len(caps)).tolist(),
                padding_fraction=(extra/np.maximum(used,1)).tolist(),
                extra_over_real=(extra/np.maximum(flat.sum(0),1)).tolist(),
                mean_max_edges=float(raw[:,:,1].max(1).mean()),
                mean_max_padded_edges=float(padded[:,:,1].max(1).mean()),
                edge_load_ratio=float(raw[:,:,1].max(1).mean()/max(raw[:,:,1].mean(),1e-12)),
                input_capacity_sum=caps.sum(0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", help="CSV with atoms,edges or N×2 .npy")
    parser.add_argument("--local-batch", type=int, required=True)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--buckets", type=int, nargs="+", default=[4,8,16])
    parser.add_argument("--coverage", type=float, default=0.99)
    parser.add_argument("--alignment", type=int, nargs=2, default=(1,1))
    args = parser.parse_args()
    sizes = read_counts(args.counts)
    kw = dict(local_batch=args.local_batch, world=args.world, seed=args.seed, balance=args.balance)
    train = batch_shapes(sizes, **kw)
    test = batch_shapes(sizes, **kw, start=len(train))
    results = [simulate(fit(train.reshape(-1,2), args.local_batch, k, args.coverage, args.alignment), test)
               for k in args.buckets]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
