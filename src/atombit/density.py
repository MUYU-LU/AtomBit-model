"""Degree-normalized density aggregation, invariants, and node updates."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .config import AtomBitConfig
from .tensor_ops import DEFAULT_FLOAT_DTYPE, scatter_add


def _runtime_device_dtype(*tensors, fallback_dtype=DEFAULT_FLOAT_DTYPE):
    for tensor in tensors:
        if tensor is not None:
            return tensor.device, tensor.dtype
    return torch.device("cpu"), fallback_dtype


class CartesianDensityBlock(nn.Module):
    def __init__(self, config: AtomBitConfig) -> None:
        super().__init__()
        self.F = config.hidden_dim
        self.cfg = config
        self.correlation_branch = None

        in_dim = self.F
        if config.use_L1:
            in_dim += self.F
        if config.use_L2:
            in_dim += self.F

        hidden_width = self.F * 3
        self.scalar_update_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_width),
            nn.LayerNorm(hidden_width),
            nn.SiLU(),
            nn.Linear(hidden_width, self.F),
        )
        if config.use_L1:
            self.L1_linear = nn.Linear(self.F, self.F, bias=False)
        if config.use_L2:
            self.L2_linear = nn.Linear(self.F, self.F, bias=False)

        scale_out_dim = 0
        if config.use_L1:
            scale_out_dim += self.F
        if config.use_L2:
            scale_out_dim += self.F
        self.scale_mlp = nn.Sequential(nn.Linear(self.F, self.F), nn.SiLU(), nn.Linear(self.F, scale_out_dim)) if scale_out_dim > 0 else None

    def forward(
        self,
        msgs: Dict[int, Optional[torch.Tensor]],
        index: torch.Tensor,
        num_nodes: int,
        inv_sqrt_deg: Optional[torch.Tensor] = None,
        scalar_addition: Optional[torch.Tensor] = None,
        return_rho1: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        device, dtype = _runtime_device_dtype(inv_sqrt_deg, msgs.get(0), msgs.get(1), msgs.get(2))
        densities: Dict[int, Optional[torch.Tensor]] = {0: None, 1: None, 2: None}

        if inv_sqrt_deg is None:
            raise ValueError(
                "CartesianDensityBlock requires inv_sqrt_deg from AtomBit"
            )

        for degree in (0, 1, 2):
            if msgs.get(degree) is None:
                continue
            agg = scatter_add(msgs[degree], index, dim=0, dim_size=num_nodes)
            view_shape = (num_nodes,) + (1,) * (agg.dim() - 1) if agg.dim() > 1 else (num_nodes,)
            densities[degree] = agg * inv_sqrt_deg.view(view_shape)

        invariants = [densities[0] if densities[0] is not None else torch.zeros((num_nodes, self.F), device=device, dtype=dtype)]
        if self.cfg.use_L1:
            if densities[1] is not None:
                invariants.append(torch.sqrt(torch.sum(densities[1] * densities[1], dim=1) + 1e-8))
            else:
                invariants.append(torch.zeros((num_nodes, self.F), device=device, dtype=dtype))
        if self.cfg.use_L2:
            if densities[2] is not None:
                invariants.append(torch.sqrt(torch.sum(densities[2] * densities[2], dim=(1, 2)) + 1e-8))
            else:
                invariants.append(torch.zeros((num_nodes, self.F), device=device, dtype=dtype))

        if scalar_addition is not None and self.cfg.angular_branch_fusion == "pre_mlp":
            if scalar_addition.shape != invariants[0].shape:
                raise ValueError("scalar_addition must match the scalar node update")
            invariants[0] = invariants[0] + scalar_addition

        concat = torch.cat(invariants, dim=-1) if invariants else torch.zeros((num_nodes, 0), device=device, dtype=dtype)
        delta_h0 = self.scalar_update_mlp(concat) if concat.numel() > 0 else torch.zeros((num_nodes, self.F), device=device, dtype=dtype)
        if scalar_addition is not None and self.cfg.angular_branch_fusion == "post_mlp":
            if scalar_addition.shape != delta_h0.shape:
                raise ValueError("scalar_addition must match the scalar node update")
            delta_h0 = delta_h0 + scalar_addition

        delta_h1: Optional[torch.Tensor] = None
        delta_h2: Optional[torch.Tensor] = None
        base_scalar_update = delta_h0
        if self.correlation_branch is not None:
            vector = densities[1]
            tensor = densities[2]
            if vector is None:
                vector = torch.zeros((num_nodes, 3, self.F), device=device, dtype=dtype)
            if tensor is None:
                tensor = torch.zeros((num_nodes, 3, 3, self.F), device=device, dtype=dtype)
            delta_h0 = delta_h0 + self.correlation_branch(vector, tensor)
        if self.scale_mlp is not None:
            scale_input = base_scalar_update if self.cfg.correlation_scale_fusion == "scalar_only" else delta_h0
            scales = self.scale_mlp(scale_input)
            curr_dim = 0
            if self.cfg.use_L1:
                alpha1 = scales[:, curr_dim : curr_dim + self.F]
                if densities[1] is not None:
                    delta_h1 = self.L1_linear(densities[1]) * alpha1.unsqueeze(1)
                curr_dim += self.F
            if self.cfg.use_L2:
                alpha2 = scales[:, curr_dim : curr_dim + self.F]
                if densities[2] is not None:
                    delta_h2 = self.L2_linear(densities[2]) * alpha2.unsqueeze(1).unsqueeze(1)

        if return_rho1:
            return delta_h0, delta_h1, delta_h2, densities[1]

        return delta_h0, delta_h1, delta_h2
