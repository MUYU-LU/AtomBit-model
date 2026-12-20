"""Radial and Cartesian geometric bases for directed edges.

Positions use angstroms. For center i and neighbor j, the model forms
r_ji = pos[i] - pos[j] - shifts_int @ cell. Edge degree d channels have shape
[E, *([3] * d), F]. The original regularizers and arithmetic order are retained.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from .config import AtomBitConfig
from .tensor_ops import DEFAULT_FLOAT_DTYPE


class BesselBasis(nn.Module):
    def __init__(self, r_max: float, num_basis: int = 8) -> None:
        super().__init__()
        self.register_buffer("r_max", torch.tensor(r_max, dtype=DEFAULT_FLOAT_DTYPE))
        self.register_buffer("prefactor", torch.tensor((2.0 / r_max) ** 0.5, dtype=DEFAULT_FLOAT_DTYPE))
        self.register_buffer("freq", torch.arange(1, num_basis + 1, dtype=DEFAULT_FLOAT_DTYPE) * torch.pi)

    def forward(self, d: torch.Tensor, squared_distance=None) -> torch.Tensor:
        if getattr(self,'stable',False):
            from .numerical_policy import bessel_from_squared_distance
            if squared_distance is None:raise ValueError('stable Bessel requires selected squared distance')
            return bessel_from_squared_distance(squared_distance,self.freq/self.r_max,self.prefactor)
        d_scaled = d / self.r_max
        return self.prefactor * torch.sin(self.freq * d_scaled) / (d + 1e-6)


class PolynomialEnvelope(nn.Module):
    def __init__(self, r_max: float, p: int = 5) -> None:
        super().__init__()
        self.register_buffer("inv_r_max", torch.tensor(1.0 / r_max, dtype=DEFAULT_FLOAT_DTYPE))
        self.p = int(p)

    def forward(self, d_ij: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(d_ij * self.inv_r_max, min=0.0, max=1.0)
        x2 = x * x
        x3 = x2 * x
        return 1.0 - x3 * (10.0 - 15.0 * x + 6.0 * x2)


class GeometricBasis(nn.Module):
    def __init__(self, config: AtomBitConfig) -> None:
        super().__init__()
        self.cfg = config
        self.rbf = BesselBasis(config.cutoff, config.num_rbf)
        self.rbf.stable = config.stable_bessel
        self.envelope = PolynomialEnvelope(r_max=config.cutoff)
        self.rbf_mlp = nn.Sequential(
            nn.Linear(config.num_rbf, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        eye_scaled = torch.eye(3, dtype=DEFAULT_FLOAT_DTYPE) / 3.0
        self.register_buffer("_eye_scaled", eye_scaled.view(1, 3, 3))

    def radial_features(
        self,
        vec_ij: torch.Tensor,
        d_ij: torch.Tensor,
        radial_distance: torch.Tensor | None = None,
        squared_distance: torch.Tensor | None = None,
    ):
        bessel = self.rbf((d_ij if radial_distance is None else radial_distance).unsqueeze(-1), squared_distance.unsqueeze(-1) if squared_distance is not None else None)
        raw_rbf = self.rbf_mlp(bessel)
        env = self.envelope(d_ij)
        rbf_feat = raw_rbf * env.unsqueeze(-1)

        if self.cfg.unit_direction:
            r_hat = torch.nn.functional.normalize(vec_ij,dim=-1,eps=1e-12)
        else:
            direction_d = torch.sqrt((vec_ij*vec_ij).sum(-1)+1e-12) if self.cfg.true_radial_distance else d_ij
            r_hat = vec_ij / (direction_d.unsqueeze(-1) + 1e-6)
        return rbf_feat, r_hat, env, bessel

    def forward(self, vec_ij, d_ij, radial_distance=None, squared_distance=None):
        rbf_feat, r_hat, env, _ = self.radial_features(vec_ij, d_ij, radial_distance, squared_distance)
        safe_eye = self._eye_scaled.to(device=vec_ij.device, dtype=vec_ij.dtype)

        basis: Dict[int, torch.Tensor] = {0: rbf_feat}
        if self.cfg.use_L1 or self.cfg.use_L2:
            basis[1] = torch.einsum("ef,ei->eif", rbf_feat, r_hat)
        if self.cfg.use_L2:
            outer = torch.einsum("ei,ej->eij", r_hat, r_hat)
            basis[2] = torch.einsum("ef,eij->eijf", rbf_feat, outer - safe_eye)
        return basis, r_hat, env
