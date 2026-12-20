"""Tiny graphs generated in memory for the unit tests."""
from pathlib import Path

import torch

from atombit.data import AtomicGraph, collate_graphs

ROOT = Path(__file__).resolve().parents[1]


def graph(index=0, dtype=torch.float64):
    positions = [[0.21, 0.12, 0.32], [1.43, 0.57, 0.83], [0.66, 1.64, 1.29]]
    count = 2 if index == 0 else 3
    z = torch.tensor([1, 6, 8][:count], dtype=torch.long)
    pos = torch.tensor(positions[:count], dtype=dtype) + index * 0.13
    edges = [[i, j] for i in range(count) for j in range(count) if i != j]
    # Explicit periodic partners keep nonzero shifts and nonzero cutoff derivatives.
    shifts = [[0, 0, 0] for _ in edges]
    edges += [[0, 1], [1, 0]]
    shifts += [[-1, 0, 0], [1, 0, 0]]
    cell = torch.tensor([[4.7 + index * 0.2, 0.3, 0.1], [0.2, 5.2, 0.4], [0.1, 0.2, 5.8 + index]], dtype=dtype)
    return AtomicGraph(z=z, pos=pos, edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
                       shifts_int=torch.tensor(shifts, dtype=torch.long), cell=cell,
                       sample_id=f"geometry-{index}", group_id="small-molecule" if index else "pair")


def batch(dtype=torch.float64, mixed=True):
    return collate_graphs([graph(0, dtype), graph(1, dtype)] if mixed else [graph(0, dtype)])
