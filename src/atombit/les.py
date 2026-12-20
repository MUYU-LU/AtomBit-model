"""Scalar 3D-periodic LES research adapter; static draft, not numerically validated.

Adapted from Bingqing Cheng / ChengUCB/les, commit
35b971a650cf30adb84fef7138761e81aa47b3a2, Ewald.compute_potential_triclinic
and Atomwise/build_mlp. Upstream license: CC BY-NC 4.0,
https://creativecommons.org/licenses/by-nc/4.0/ . Attribution and explicit
changes: evidence/m031/les-source-notice.md; original sources preserved there.

Only scalar charges, no QEq, multipoles, polarization, charge projection or
extra background correction. Coordinates/cells in Angstrom; energy in eV.
The integer grid and cutoff membership are piecewise constant in strain.
This is not a smooth-cutoff implementation or a convergence certificate.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class ScalarChargeHead(nn.Module):
    """Eager version of Les(use_atomwise=True)'s default MLP plus linear path.

Build after the host model's original modules. A separate CPU seed and restored
CPU RNG preserve shared initialization/sampling state. Random final weights
are intentional: an identically zero q head has a quadratic stationary point.
The fixed 0.1 scale matches the reference; it does not enforce nonzero charges.
"""

    def __init__(self, hidden_dim: int, seed: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            # Unlike torch.manual_seed, this does not seed CUDA generators.
            torch.random.default_generator.manual_seed(seed)
            self.outnet = nn.Sequential(
                nn.Linear(hidden_dim, 32), nn.SiLU(),
                nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1),
            )
            self.linear = nn.Linear(hidden_dim, 1)

    def forward(self, descriptors: torch.Tensor) -> torch.Tensor:
        return 0.1 * (self.outnet(descriptors) + self.linear(descriptors))


def scalar_periodic_energy(q, positions, cell, batch, num_graphs, *,
                           sigma=1.0, dl=2.0, remove_self_interaction=True,
                           max_grid_points=1000000, max_phase_elements=16000000,
                           return_components=False):
    """Reference scalar reciprocal energy [B,1], retaining all q/cell gradients.

Caller explicitly asserts full 3D PBC. Positive right-handed cells are required;
missing/left-handed/singular cells are errors, not a real-space fallback.
Resource limits reject the input before large allocation; never truncate k.
"""
    for name, value in (("sigma", sigma), ("dl", dl)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if type(remove_self_interaction) is not bool:
        raise TypeError("remove_self_interaction must be boolean")
    if any(type(x) is not int or x <= 0 for x in (num_graphs, max_grid_points, max_phase_elements)):
        raise ValueError("graph count and allocation limits must be positive integers")
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.dtype not in (torch.float32, torch.float64):
        raise ValueError("positions must be float32/float64 [N,3]")
    n = positions.shape[0]
    if q.shape != (n, 1) or cell is None or cell.shape != (num_graphs, 3, 3):
        raise ValueError("scalar q must be [N,1] and cell [B,3,3]")
    for value in (q, cell):
        if value.dtype != positions.dtype or value.device != positions.device:
            raise ValueError("q, positions and cell must share dtype/device")
    if batch.shape != (n,) or batch.dtype != torch.long or batch.device != positions.device:
        raise ValueError("batch must be int64 [N] on the geometry device")
    if any(not bool(torch.isfinite(x).all()) for x in (q, positions, cell)):
        raise ValueError("nonfinite LES input")
    if n == 0 or bool(((batch < 0) | (batch >= num_graphs)).any()):
        raise ValueError("invalid LES graph membership")
    norm_factor = 90.4756  # upstream 1/(2 epsilon_0), eV Angstrom / e^2
    twopi = 2 * torch.pi
    outputs, k_counts, reciprocal_terms, self_terms = [], [], [], []
    for graph in range(num_graphs):
        selected = batch == graph
        if not bool(selected.any()):
            raise ValueError("LES does not accept empty graphs")
        r, charges, lattice = positions[selected], q[selected, 0], cell[graph]
        volume = torch.linalg.det(lattice)
        if not bool(torch.isfinite(volume)) or float(volume.detach()) < 1e-6:
            raise ValueError("LES requires a positive periodic cell volume >= 1e-6 Angstrom^3")
        reciprocal = twopi * torch.linalg.inv(lattice).T
        # Same integer bounds as the reference. |n_i| <= |a_i|/dl for
        # any included k, so this also covers skew cells; max(1,...) covers tiny cells.
        bounds = [max(1, int(length / dl)) for length in torch.linalg.vector_norm(lattice.detach(), dim=1).cpu().tolist()]
        if math.prod(2 * bound + 1 for bound in bounds) > max_grid_points:
            raise ValueError("LES integer-grid allocation limit exceeded; no cutoff truncation performed")
        axes = [torch.arange(-b, b + 1, device=r.device) for b in bounds]
        integers = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        # Select one member of each +/- pair; zero is omitted (tinfoil/k=0 convention).
        hemisphere = (integers[:, 0] > 0) | ((integers[:, 0] == 0) & (integers[:, 1] > 0)) | (
            (integers[:, 0] == 0) & (integers[:, 1] == 0) & (integers[:, 2] > 0))
        k = integers[hemisphere].to(r.dtype) @ reciprocal
        k2 = k.square().sum(dim=1)
        keep = (k2 > 0) & (k2 <= (twopi / dl)**2)
        k, k2 = k[keep], k2[keep]
        k_counts.append(int(k.shape[0]))  # hemisphere count, factor two in energy
        if r.shape[0] * k.shape[0] > max_phase_elements:
            raise ValueError("LES phase allocation limit exceeded; no atoms or k vectors dropped")
        phase = r @ k.T
        real = (charges[:, None] * phase.cos()).sum(dim=0)
        imag = (charges[:, None] * phase.sin()).sum(dim=0)
        kernel = torch.exp(-0.5 * sigma**2 * k2) / k2
        energy = (2.0 * kernel * (real.square() + imag.square())).sum() / volume * norm_factor
        reciprocal_terms.append(energy)
        self_term = charges.sum() * 0.0
        if remove_self_interaction:
            self_term = -charges.square().sum() / (sigma * twopi**1.5) * norm_factor
            energy = energy + self_term
        self_terms.append(self_term)
        outputs.append(energy)
    energies = torch.stack(outputs).reshape(num_graphs, 1)
    if return_components:
        return energies, {"k_counts": k_counts,
                          "reciprocal_energy": torch.stack(reciprocal_terms).reshape(num_graphs, 1),
                          "self_energy": torch.stack(self_terms).reshape(num_graphs, 1)}
    return energies


def scalar_nonperiodic_energy(q, positions, cell, batch, num_graphs, *,
                              sigma=1.0, dl=2.0, remove_self_interaction=True,
                              max_grid_points=1000000, max_phase_elements=16000000,
                              return_components=False):
    """Finite scalar erf kernel from LES 35b971a, no charge projection.

    E = (90.4756 / 2pi) sum_{i<j} qi qj erf(rij/(sqrt(2)sigma))/rij.
    The upstream remove_mean option affects BEC, not this energy path.
    ``dl``/grid limit are periodic-only arguments retained for dispatch parity.
    No cell or periodic image is used. Self energy is added only when requested.
    """
    if not isinstance(sigma, (int, float)) or isinstance(sigma, bool) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive')
    if type(remove_self_interaction) is not bool:
        raise TypeError('self-interaction flag must be bool')
    if positions.ndim != 2 or positions.shape[1] != 3 or q.shape != (len(positions), 1):
        raise ValueError('expected positions[N,3] and q[N,1]')
    if q.dtype != positions.dtype or q.device != positions.device or positions.dtype not in (torch.float32, torch.float64):
        raise ValueError('charge/geometry dtype or device mismatch')
    if batch.shape != (len(q),) or batch.dtype != torch.long or batch.device != positions.device:
        raise ValueError('invalid graph membership')
    if num_graphs <= 0 or bool(((batch < 0) | (batch >= num_graphs)).any()):
        raise ValueError('invalid graph count')
    if not bool(torch.isfinite(q).all()) or not bool(torch.isfinite(positions).all()):
        raise ValueError('nonfinite finite-system LES input')
    energies, pair_terms, self_terms = [], [], []
    for graph in range(num_graphs):
        selected = batch == graph
        r, charge = positions[selected], q[selected, 0]
        n = len(charge)
        if n == 0 or n*(n-1)//2 > max_phase_elements:
            raise ValueError('empty graph or finite pair allocation limit exceeded')
        ij = torch.triu_indices(n, n, offset=1, device=r.device)
        d = r[ij[0]]-r[ij[1]]
        d2 = d.square().sum(-1)
        # Analytic small-r expansion avoids norm(0) and preserves higher derivatives.
        a = 1.0/(math.sqrt(2.0)*sigma)
        small = d2 < (1e-3*sigma)**2
        safe_r = torch.sqrt(torch.where(small, torch.ones_like(d2), d2))
        regular = torch.erf(a*safe_r)/safe_r
        series = 2*a/math.sqrt(math.pi)*(1-a*a*d2/3+a**4*d2.square()/10-a**6*d2.pow(3)/42)
        kernel = torch.where(small, series, regular)
        pair = (charge[ij[0]]*charge[ij[1]]*kernel).sum()*(90.4756/(2*math.pi))
        pair = pair + r.sum()*0.0 + charge.sum()*0.0
        self_term = charge.sum()*0.0
        if not remove_self_interaction:
            self_term = charge.square().sum()*90.4756/(sigma*(2*math.pi)**1.5)
        pair_terms.append(pair);self_terms.append(self_term);energies.append(pair+self_term)
    result = torch.stack(energies).reshape(num_graphs, 1)
    if return_components:
        zero = torch.zeros_like(result)
        return result, dict(k_counts=[0]*num_graphs, reciprocal_energy=zero,
                            pair_energy=torch.stack(pair_terms).reshape(num_graphs, 1),
                            self_energy=torch.stack(self_terms).reshape(num_graphs, 1))
    return result
