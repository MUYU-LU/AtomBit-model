"""Directed topology only. Distances and angles are recomputed by AtomBit."""
import numpy as np
import torch

from ..data import AtomicGraph


def topology(z, pos, cell, cutoff, backend):
    if backend == "legacy":
        backend = "dense" if cell is None else "ase"
    if backend == "dense":
        if cell is not None:
            raise ValueError("dense does not support periodic cells")
        x = torch.as_tensor(pos, dtype=torch.float32)
        d2 = (x[:, None, :] - x[None, :, :]).square().sum(-1)
        edges = ((d2 < cutoff**2) & ~torch.eye(len(x), dtype=torch.bool)).nonzero().T
        return edges.contiguous(), torch.zeros((edges.shape[1], 3), dtype=torch.long)

    from ase import Atoms
    atoms = Atoms(numbers=z, positions=pos, cell=cell, pbc=cell is not None)
    if backend == "ase":
        from ase.neighborlist import neighbor_list
        i, j, s = neighbor_list("ijS", atoms, cutoff, self_interaction=False, max_nbins=100000)
    elif backend == "matscipy":
        from matscipy.neighbours import neighbour_list
        if cell is None:
            atoms.center(vacuum=cutoff + 1)
        i, j, s = neighbour_list("ijS", atoms, cutoff=cutoff)
    else:
        raise ValueError(f"unknown graph backend: {backend}")
    rows = np.column_stack((i, j, s)).astype(np.int64).reshape(-1, 5)
    rows = rows[np.lexsort(rows.T[::-1])]
    unique = set(map(tuple, rows.tolist()))
    if len(unique) != len(rows) or any(
        (a == b and x == y == w == 0) or (b, a, -x, -y, -w) not in unique
        for a, b, x, y, w in unique
    ):
        raise ValueError("expected unique directed edges with reverse images")
    return torch.from_numpy(rows[:, :2].T.copy()), torch.from_numpy(rows[:, 2:].copy())


def build(row, spec, graph):
    z = np.asarray(row["z"])
    if z.ndim != 1 or z.dtype.kind not in "iu" or not len(z) or z.min() < 1 or z.max() > 118:
        raise ValueError("expected integer atomic numbers in 1..118")
    pos = np.asarray(row["pos"], dtype=float)
    cell = row.get("cell")
    if (cell is not None) != spec["periodic"]:
        raise ValueError("structure PBC disagrees with dataset declaration")
    if pos.shape != (len(z), 3) or not np.isfinite(pos).all():
        raise ValueError("invalid positions")
    if cell is not None:
        cell = np.asarray(cell, dtype=float)
        if cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
            raise ValueError("expected finite right-handed cell")
    edges, shifts = topology(z, pos, cell, graph["cutoff"], graph["backend"])
    labels = {}
    for key in spec["targets"]:
        value = row.get(key)
        mask = row.get(key + "_mask")
        if value is not None:
            value = torch.as_tensor(np.array(value, copy=True), dtype=torch.float64)
            if key == "energy":
                value = value.reshape(())
        if mask is not None:
            mask = torch.as_tensor(np.array(mask, copy=True))
            if mask.dtype != torch.bool:
                raise ValueError(f"{key}_mask must be boolean")
            if mask.ndim == 0:
                mask = bool(mask)
        elif key == "stress" and value is not None:
            mask = True
        labels[key] = value
        labels[key + "_mask"] = mask
    # Subtract elemental offsets before rounding potentially large totals to FP32.
    return AtomicGraph(z=torch.tensor(z, dtype=torch.long), pos=torch.tensor(pos, dtype=torch.float64),
                       edge_index=edges, shifts_int=shifts,
                       cell=None if cell is None else torch.tensor(cell, dtype=torch.float64),
                       sample_id=str(row["id"]), group_id=row.get("group"), **labels)
