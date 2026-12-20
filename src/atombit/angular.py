"""Optional first-layer angular moments with matched direction amplitudes.

The l=1 control and l=3 candidate have the same four bias-free channel maps.
Both geometric bases have squared spatial norm ||u||**6, including when the
existing regularized direction u is not unit length. No new cutoff, direction
normalization or norm epsilon is introduced here.
"""

from __future__ import annotations

import torch
from torch import nn

from .tensor_ops import scatter_add


def angular_basis(u: torch.Tensor, order: int) -> torch.Tensor:
    """Return G1 [E,3] or sqrt(5/2) STF3(u^3) [E,3,3,3]."""
    if u.ndim != 2 or u.shape[1] != 3:
        raise ValueError("angular directions must have shape [E,3]")
    if type(order) is not int or order not in {1, 3}:
        raise ValueError("angular basis order must be 1 or 3")
    norm_squared = u.square().sum(dim=-1)
    if order == 1:
        return norm_squared.unsqueeze(-1) * u
    identity = torch.eye(3, dtype=u.dtype, device=u.device)
    cube = u[:, :, None, None] * u[:, None, :, None] * u[:, None, None, :]
    trace_terms = (
        u[:, :, None, None] * identity[None, None, :, :]
        + u[:, None, :, None] * identity[None, :, None, :]
        + u[:, None, None, :] * identity[None, :, :, None]
    )
    stf = cube - (norm_squared[:, None, None, None] / 5.0) * trace_terms
    return u.new_tensor(2.5).sqrt() * stf


class AngularMomentBranch(nn.Module):
    """Chemical/radial weighted moments, squared norm and scalar projection.

For H=64 and C=8 there are 3*H*C+C*H=2048 learned parameters.
nn.Linear's standard initialization is retained for all four maps. The caller
controls the RNG; AtomBit constructs this module within a CPU RNG fork and
the paired study runner initializes the maps under its separate branch seed.
"""

    def __init__(self, hidden_dim: int, channels: int, order: int) -> None:
        super().__init__()
        if type(order) is not int or order not in {1, 3}:
            raise ValueError("angular branch order must be 1 or 3")
        if type(channels) is not int or channels <= 0:
            raise ValueError("angular branch channels must be a positive integer")
        self.order = order
        self.channels = channels
        self.center_linear = nn.Linear(hidden_dim, channels, bias=False)
        self.neighbor_linear = nn.Linear(hidden_dim, channels, bias=False)
        self.radial_linear = nn.Linear(hidden_dim, channels, bias=False)
        self.projection = nn.Linear(channels, hidden_dim, bias=False)

    def invariants(
        self,
        h0_norm: torch.Tensor,
        basis0: torch.Tensor,
        r_hat: torch.Tensor,
        edge_index: torch.Tensor,
        inv_sqrt_deg: torch.Tensor,
    ) -> torch.Tensor:
        """Return p_ic=sum_spatial M_ic^2 [N,C], without detaching its graph."""
        center, neighbor = edge_index
        weights = (
            self.center_linear(h0_norm)[center]
            * self.neighbor_linear(h0_norm)[neighbor]
            * self.radial_linear(basis0)
        )
        basis = angular_basis(r_hat, self.order)
        spatial_rank = basis.ndim - 1
        messages = basis.unsqueeze(-1) * weights.view(
            weights.shape[0], *([1] * spatial_rank), self.channels,
        )
        moment = scatter_add(messages, center, dim_size=h0_norm.shape[0])
        moment = moment * inv_sqrt_deg.view(
            h0_norm.shape[0], *([1] * (spatial_rank + 1)),
        )
        return moment.square().sum(dim=tuple(range(1, spatial_rank + 1)))

    def forward(
        self,
        h0_norm: torch.Tensor,
        basis0: torch.Tensor,
        r_hat: torch.Tensor,
        edge_index: torch.Tensor,
        inv_sqrt_deg: torch.Tensor,
    ) -> torch.Tensor:
        return self.projection(self.invariants(
            h0_norm, basis0, r_hat, edge_index, inv_sqrt_deg,
        ))
