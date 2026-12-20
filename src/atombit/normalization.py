"""Scalar-independent equivariant normalization of rank-one/two features."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

class EquivariantLayerNorm(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self,'policy_fp64',False) or getattr(self,'policy_eps',1e-6)!=1e-6:
            dtype=x.dtype
            y=x.double() if getattr(self,'policy_fp64',False) else x
            weight=self.weight.double() if getattr(self,'policy_fp64',False) else self.weight
            dims=tuple(range(1,y.dim()-1))
            norm_sq=y.square().sum(dims).mean(-1,keepdim=True)
            scale=torch.rsqrt(norm_sq+getattr(self,'policy_eps',1e-6))
            return (y*scale.reshape(-1,*([1]*len(dims)),1)*weight).to(dtype)
        if x.dim() == 3:
            norm_sq = torch.mean(torch.sum(x * x, dim=1), dim=-1, keepdim=True)
            return x * torch.rsqrt(norm_sq + 1e-6).unsqueeze(1) * self.weight.unsqueeze(0).unsqueeze(1)

        norm_sq = torch.mean(torch.sum(x * x, dim=(1, 2)), dim=-1, keepdim=True)
        return x * torch.rsqrt(norm_sq + 1e-6).unsqueeze(1).unsqueeze(1) * self.weight.unsqueeze(0).unsqueeze(1).unsqueeze(1)


class OptionalEquivariantNorm(nn.Module):
    def __init__(self, hidden_dim: int, enabled: bool) -> None:
        super().__init__()
        self.enabled = enabled
        self.norm = EquivariantLayerNorm(hidden_dim) if enabled else None

    def forward(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not self.enabled or x is None:
            return x
        return self.norm(x)


class IdentityNorm(nn.Module):
    def forward(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return x
