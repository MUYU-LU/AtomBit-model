"""Fixed standard ZBL with Cordero, global, or partition C2 cutoff.

Units are eV and angstrom. This is a physical additive energy, independent of
learned scale/shift and E0. Callers supply complete, duplicate-free directed
neighbor lists: (i,j,s) and (j,i,-s) each occur once. Nonzero periodic self images
are valid. Neighbor coverage must extend through the configured ML cutoff.
"""

from math import isfinite

import torch

from .zbl_radii import COVALENT_RADII


def validate_zbl_config(atomic_numbers, cutoff, cutoff_mode="cordero", partition_alpha=0.4, partition_beta=0.3):
    """Legacy radius coverage or explicit global cutoff, with separate bounds."""
    if cutoff_mode not in {"cordero", "global", "partition"}:
        raise ValueError("unknown ZBL cutoff mode")
    maximum = 96
    if any(not 1 <= z <= maximum for z in atomic_numbers):
        raise ValueError(f"ZBL {cutoff_mode} supports atomic numbers 1..{maximum}")
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("ZBL cutoff must be finite and positive")
    if cutoff_mode == "cordero" and cutoff < 2 * max(COVALENT_RADII[z] for z in atomic_numbers):
        raise ValueError("model cutoff must cover every ZBL pair radius sum")
    if cutoff_mode == "partition":
        validate_partition(partition_alpha, partition_beta)
        if cutoff < (partition_alpha + partition_beta) * 2 * max(COVALENT_RADII[z] for z in atomic_numbers):
            raise ValueError("model cutoff must cover every partition outer radius")


def validate_partition(alpha, beta):
    for value in (alpha, beta):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError("partition alpha/beta must be finite positive scalars")


def pair_energy(distance, z_i, z_j, *, cutoff=None, partition=None):
    """Energy per undirected pair; true positive distance, with no soft core.

    cutoff=None preserves the legacy Cordero radius-sum branch. An explicit
    scalar cutoff uses the same p6 envelope at that global distance.
    partition=(alpha,beta) uses Cordero length ell with a bare core through
    alpha*ell and a quintic switch to zero at (alpha+beta)*ell. The parameters
    are fixed scalars; autograd retains all switch position/strain derivatives.

    Standard constants follow LAMMPS stable_22Jul2025 (pinned in sources.json).
    Global mode follows NequIP's p6 normalized-distance cutoff. Legacy mode
    keeps the MACE-inspired Cordero radius-sum cutoff and standard screening.
    Both use the same p6 polynomial. The factored envelope avoids
    cancellation near the cutoff: (1-u)^3*(1+3u+6u²+10u³+15u⁴+21u⁵).
    """
    if z_i.dtype not in (torch.int32, torch.int64) or z_j.dtype not in (torch.int32, torch.int64):
        raise TypeError("ZBL nuclear charges must be integer atomic numbers")
    if not bool(torch.isfinite(distance).all()) or bool((distance <= 0).any()):
        raise ValueError("ZBL requires finite strictly positive true distances")
    maximum = 96
    if bool(((z_i < 1) | (z_i > maximum) | (z_j < 1) | (z_j > maximum)).any()):
        raise ValueError(f"ZBL atomic numbers must be in 1..{maximum}")
    if cutoff is None:
        radii = distance.new_tensor(COVALENT_RADII)
        radius = radii[z_i.long()] + radii[z_j.long()]
    else:
        if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not isfinite(cutoff) or cutoff <= 0:
            raise ValueError("global ZBL cutoff must be a finite positive scalar")
        radius = distance.new_tensor(cutoff)
    zi, zj = z_i.to(distance), z_j.to(distance)
    screening = 0.46850 / (zi.pow(0.23) + zj.pow(0.23))
    x = distance / screening
    phi = (0.18175 * torch.exp(-3.19980*x)
           + 0.50986 * torch.exp(-0.94229*x)
           + 0.28022 * torch.exp(-0.40290*x)
           + 0.02817 * torch.exp(-0.20162*x))
    if partition is None:
        u = (distance / radius).clamp(max=1.0)
        polynomial = 1 + u*(3 + u*(6 + u*(10 + u*(15 + 21*u))))
        envelope = (1-u).pow(3) * polynomial
    else:
        if cutoff is not None:
            raise ValueError("partition uses Cordero radii, not a global cutoff")
        alpha, beta = partition
        validate_partition(alpha, beta)
        t = ((distance / radius - alpha) / beta).clamp(min=0.0, max=1.0)
        envelope = (1-t).pow(3) * (1 + 3*t + 6*t.square())
    return 14.399645 * zi * zj * phi / distance * envelope


def graph_energy(vectors, atomic_numbers, edge_index, batch, num_graphs, *, cutoff=None, partition=None):
    """Half-sum over reciprocal directed edges, retaining position/cell graph."""
    center, neighbor = edge_index
    distance = torch.linalg.vector_norm(vectors, dim=-1)
    values = 0.5 * pair_energy(distance, atomic_numbers[center], atomic_numbers[neighbor], cutoff=cutoff, partition=partition)
    return vectors.new_zeros((num_graphs, 1)).index_add(0, batch[center], values[:, None])


def validate_neighbor_contract(graph):
    """One-time CPU input preflight; no per-training-step synchronization.

    Completeness inside the declared cutoff remains the neighbor builder's
    responsibility. This verifies multiplicity, reversibility, and self edges.
    Run on every source graph before ZBL training or external inference.
    """
    edges = graph.edge_index.detach().cpu().T.tolist()
    shifts = graph.shifts_int.detach().cpu().tolist()
    keys = [(i, j, *s) for (i, j), s in zip(edges, shifts)]
    unique = set(keys)
    if len(unique) != len(keys):
        raise ValueError("ZBL graph contains duplicate directed edges")
    for i, j, x, y, z in keys:
        if i == j and (x, y, z) == (0, 0, 0):
            raise ValueError("ZBL zero-image self edge is invalid")
        if (j, i, -x, -y, -z) not in unique:
            raise ValueError("ZBL requires exactly one reciprocal edge per image")
