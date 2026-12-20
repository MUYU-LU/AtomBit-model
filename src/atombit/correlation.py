"""Fixed K=4 Cartesian density correlations from the accepted m011 design.

Inputs are degree-normalized, gated node densities, not individual edges.
The polynomial numerators have degree <= order; smooth normalization means
the resulting descriptors do not have a finite polynomial/body order.
"""

from itertools import combinations_with_replacement
import math

import torch
from torch import nn
from torch.nn import functional as F


class DensityCorrelation(nn.Module):
    """Trace, vv, QQ, and optional vvQ/QQQ, with independent CPU initialization."""

    channels = 4

    def __init__(self, hidden_dim: int, order: int, seed: int) -> None:
        super().__init__()
        if order not in (2, 3):
            raise ValueError("density correlation order must be 2 or 3")
        self.order = order
        self.P_v = nn.Parameter(torch.empty(4, hidden_dim, device="cpu"))
        self.P_T = nn.Parameter(torch.empty(4, hidden_dim, device="cpu"))
        self.C2 = nn.Parameter(torch.zeros(hidden_dim, 24, device="cpu"))
        # corr2 has no C3 parameter and never computes cubic contractions.
        self.C3 = nn.Parameter(torch.zeros(hidden_dim, 60, device="cpu")) if order == 3 else None
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            self.P_v.uniform_(-0.125, 0.125, generator=generator)
            self.P_T.uniform_(-0.125, 0.125, generator=generator)
        pairs = list(combinations_with_replacement(range(4), 2))
        self.register_buffer("pairs", torch.tensor(pairs, dtype=torch.long, device="cpu").T, persistent=False)
        if order == 3:
            triples = list(combinations_with_replacement(range(4), 3))
            self.register_buffer("triples", torch.tensor(triples, dtype=torch.long, device="cpu").T, persistent=False)

    def normalized(self, vector: torch.Tensor, tensor: torch.Tensor):
        """Return u[N,K,3], Z[N,K,3,3], z[N,K]; retain all trace information."""
        x = F.linear(vector, self.P_v).transpose(1, 2)
        projected = F.linear(tensor, self.P_T).permute(0, 3, 1, 2)
        symmetric = (projected + projected.transpose(-1, -2)) * 0.5
        trace = symmetric.diagonal(dim1=-2, dim2=-1).sum(-1)
        identity = torch.eye(3, dtype=tensor.dtype, device=tensor.device)
        stf = symmetric - trace[..., None, None] * identity / 3.0
        dv = torch.sqrt(1.0 + x.square().sum(-1))
        dt = torch.sqrt(1.0 + symmetric.square().sum((-1, -2)))
        return x / dv[..., None], stf / dt[..., None, None], trace / (math.sqrt(3.0) * dt)

    def features(self, vector: torch.Tensor, tensor: torch.Tensor):
        u, q, z = self.normalized(vector, tensor)
        a, b = self.pairs
        vv = (u[:, a] * u[:, b]).sum(-1)
        qq = (q[:, a] * q[:, b]).sum((-1, -2))
        f2 = torch.cat((z / 2.0, vv / math.sqrt(10.0), qq / math.sqrt(10.0)), dim=-1)
        if self.order == 2:
            return f2, None
        # Pair (a,b) is the outer lexicographic index, c is the inner index.
        qu = torch.einsum("ncij,nbj->nbci", q, u)
        vvq = (u[:, a, None, :] * qu[:, b]).sum(-1).flatten(1)
        a, b, c = self.triples
        qqq = ((q[:, a] @ q[:, b]) * q[:, c].transpose(-1, -2)).sum((-1, -2))
        f3 = torch.cat((vvq / math.sqrt(40.0), qqq / math.sqrt(20.0)), dim=-1)
        return f2, f3

    def forward(self, vector: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        f2, f3 = self.features(vector, tensor)
        result = F.linear(f2, self.C2)
        if self.C3 is not None:
            result = result + F.linear(f3, self.C3)
        return result / math.sqrt(5.0)
