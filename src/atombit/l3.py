"""Optional STF rank-three state, stored as 27 Cartesian entries per channel.

Only 0x3->3, 3x0->3 and 3x3->0 edge couplings are introduced.
Node norm invariants feed every layer's scalar state, including the last layer.
"""
import torch
from torch import nn
from .angular import angular_basis
from .tensor_ops import scatter_add


class L3BackboneLayer(nn.Module):
    def __init__(self, hidden_dim: int, channels: int, *, first: bool):
        super().__init__()
        self.first = first
        self.source = nn.Linear(hidden_dim, channels, bias=False)
        self.radial03 = nn.Linear(hidden_dim, channels, bias=False)
        self.gate = nn.Linear(hidden_dim, channels, bias=False)
        nn.init.zeros_(self.gate.weight)
        self.norm_to_scalar = nn.Linear(channels, hidden_dim, bias=False)
        if not first:
            self.norm_weight = nn.Parameter(torch.ones(channels))
            self.transport = nn.Linear(channels, channels, bias=False)
            self.radial30 = nn.Linear(hidden_dim, channels, bias=False)
            self.radial33 = nn.Linear(hidden_dim, channels, bias=False)
            self.dot_to_scalar = nn.Linear(channels, hidden_dim, bias=False)

    def normalize(self, value):
        # A scalar per node preserves STF/parity and channel amplitudes.
        scale = torch.rsqrt(1e-6 + value.square().sum((1, 2, 3)).mean(-1))
        return value * scale[:, None, None, None, None] * self.norm_weight[None, None, None, None, :]

    def forward(self, h0, h3, basis0, direction, edge_index, inv_sqrt_degree):
        center, neighbor = edge_index
        g3 = angular_basis(direction, 3)
        weights03 = self.source(h0)[neighbor] * self.radial03(basis0)
        message = g3[..., None] * weights03[:, None, None, None, :]
        scalar = None
        if not self.first:
            if h3 is None:
                raise ValueError('later l3 layer requires preceding h3')
            incoming = self.normalize(h3)
            carried = self.transport(incoming)[neighbor]
            message = message + carried * self.radial30(basis0)[:, None, None, None, :]
            contraction = (incoming[neighbor] * g3[..., None]).sum((1, 2, 3))
            scalar = scatter_add(contraction * self.radial33(basis0), center, dim_size=h0.shape[0])
            scalar = self.dot_to_scalar(scalar * inv_sqrt_degree[:, None])
        elif h3 is not None:
            raise ValueError('first l3 layer must start without h3')
        delta = scatter_add(message, center, dim_size=h0.shape[0])
        delta = delta * inv_sqrt_degree[:, None, None, None, None]
        delta = delta * (2.0 * torch.sigmoid(self.gate(h0)))[:, None, None, None, :]
        next_h3 = delta if h3 is None else h3 + delta
        # Same smooth norm epsilon as the existing rank1/2 invariants. This
        # keeps transport, gates, and residual state connected to energy.
        norm2 = next_h3.square().sum((1, 2, 3))
        feedback = self.norm_to_scalar(torch.sqrt(norm2 + 1e-8))
        if scalar is not None:
            feedback = feedback + scalar
        return next_h3, feedback
