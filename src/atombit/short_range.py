"""Fixed mg033 short-range adapters, with no parameters, buffers, or RNG.

R is the same Cordero pair radius used by the existing ZBL kernel. Only the
Bessel input is warped. Environmental mixing uses a C2-weighted normalized
soft nearest distance and differentiates the full atomic-energy mixture.
"""
import torch
from .zbl_radii import COVALENT_RADII
from .zbl import pair_energy

INNER = 0.25
OUTER = 0.5
SOFT_ALPHA = 0.05


def pair_radius(distance, z_i, z_j):
    radii = distance.new_tensor(COVALENT_RADII)
    return radii[z_i.long()] + radii[z_j.long()]


def radial_transform(distance, z_i, z_j):
    """Positive monotone rho, exactly r above a, matching r through order two."""
    a = OUTER * pair_radius(distance, z_i, z_j)
    u = (distance / a).clamp(max=1.)
    transformed = a * (3./8. + .75*u.square() - .125*u.pow(4))
    return torch.where(distance < a, transformed, distance)


def cutoff_weight(distance, cutoff):
    x = (distance / cutoff).clamp(min=0., max=1.)
    return (1-x).pow(3) * (1+3*x+6*x.square())


def environment_weight(distance, z_i, z_j, center, num_atoms, cutoff):
    """Soft weighted mean in units of R; empty/far environments use zero ZBL.

The C2 cutoff factor makes entering/departing neighbors vanish smoothly.
Underflow protection is reached only far outside the active mixing region.
No hard min, tensor detachment, or random operation is used.
"""
    u = distance / pair_radius(distance, z_i, z_j)
    envelope = cutoff_weight(distance, cutoff)
    weights = envelope * torch.exp(-u/SOFT_ALPHA)
    denominator = distance.new_zeros(num_atoms).index_add(0, center, weights)
    numerator = distance.new_zeros(num_atoms).index_add(0, center, weights*u)
    # If every u is outside the switch, its weighted mean is outside too and
    # the final weight is identically zero. Skip that inactive quotient so its
    # tiny denominator cannot contaminate FP32 higher derivatives. When active,
    # cutoff >= R gives denominator >= .5*exp(-10), including at the boundary.
    active = distance.new_zeros(num_atoms).index_add(0, center, (u <= OUTER).to(distance.dtype)) > 0
    valid = (denominator > 1e-30) & active
    safe_denominator = torch.where(valid, denominator, torch.ones_like(denominator))
    sigma = torch.where(valid, numerator / safe_denominator, torch.ones_like(denominator))
    t = ((sigma-INNER)/(OUTER-INNER)).clamp(min=0., max=1.)
    return (1-t).pow(3) * (1+3*t+6*t.square())


def atomic_zbl(distance, z_i, z_j, center, num_atoms):
    values = .5 * pair_energy(distance, z_i, z_j)
    return distance.new_zeros((num_atoms, 1)).index_add(0, center, values[:, None])


def mixed_correction(vectors, atomic_numbers, edge_index, atomic_ml, scale, cutoff):
    """Correction to the unchanged graph-level scaled ML energy.

Graph mean is shared by both branches and retained outside the mixture.
E0 is always handled outside the model. This is not an additive ZBL path.
"""
    center, neighbor = edge_index
    distance = torch.linalg.vector_norm(vectors, dim=-1)
    zi, zj = atomic_numbers[center], atomic_numbers[neighbor]
    weight = environment_weight(distance, zi, zj, center, atomic_ml.shape[0], cutoff)
    zbl = atomic_zbl(distance, zi, zj, center, atomic_ml.shape[0])
    return weight[:, None] * (zbl - scale*atomic_ml)
