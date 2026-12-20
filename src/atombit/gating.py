"""Invariant chemical and geometric gates for scalar/vector/tensor messages."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import AtomBitConfig
from .tensor_ops import DEFAULT_FLOAT_DTYPE


class PhysicsGating(nn.Module):
    """Channel gates from scalar chemistry and vector projections on each edge."""

    def __init__(self, config: AtomBitConfig) -> None:
        super().__init__()
        self.cfg = config
        self.F = config.hidden_dim
        self.W_query = nn.Linear(self.F, self.F, bias=False)
        self.W_key = nn.Linear(self.F, self.F, bias=False)
        self.phys_bias_mlp = nn.Sequential(
            nn.Linear(3 * self.F, self.F, bias=False),
            nn.SiLU(),
            nn.Linear(self.F, 3 * self.F, bias=False),
        )
        self.channel_mixer = nn.Linear(self.F, 3 * self.F, bias=True)
        self.register_buffer('gate_scale', torch.tensor(2.0, dtype=DEFAULT_FLOAT_DTYPE))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.channel_mixer.weight)
        if self.channel_mixer.bias is not None:
            nn.init.zeros_(self.channel_mixer.bias)
        nn.init.zeros_(self.phys_bias_mlp[-1].weight)

    def forward(
        self,
        msgs: Dict[int, Optional[torch.Tensor]],
        h_node0: torch.Tensor,
        scalar_basis: torch.Tensor,
        r_hat: torch.Tensor,
        h_node1: Optional[torch.Tensor],
        edge_index: torch.Tensor,
        capture_weights: bool = False,
    ) -> Dict[int, torch.Tensor]:
        if not self.cfg.use_gating:
            return {key: value for key, value in msgs.items() if value is not None}
        center, nbr = edge_index
        p_ij: Optional[torch.Tensor] = None
        if h_node1 is not None:
            h_center = h_node1[center]
            h_nbr = h_node1[nbr]
            p_center = torch.einsum('ed,edf->ef', r_hat, h_center)
            p_nbr = torch.einsum('ed,edf->ef', r_hat, h_nbr)
            phys_input = torch.cat([scalar_basis, p_center, p_nbr], dim=-1)
        else:
            p_ij = torch.zeros((scalar_basis.shape[0], 2 * self.F), device=scalar_basis.device, dtype=scalar_basis.dtype)
            phys_input = torch.cat([scalar_basis, p_ij], dim=-1)
        chem_logits = self.channel_mixer(self.W_query(h_node0)[center] * self.W_key(h_node0)[nbr])
        phys_logits = self.phys_bias_mlp(phys_input)
        gates = torch.sigmoid(chem_logits + phys_logits) * self.gate_scale.to(h_node0.dtype)
        if capture_weights:
            self.scalar_basis_captured = scalar_basis.detach()
            self.p_ij_captured = None if p_ij is None else p_ij.detach()
            self.chem_logits_captured = chem_logits.detach()
            self.phys_logits_captured = phys_logits.detach()
        g0, g1, g2 = torch.split(gates, self.F, dim=-1)
        if capture_weights:
            self.g0_captured = g0.detach()
            self.g1_captured = g1.detach()
            self.g2_captured = g2.detach()
        out_msgs: Dict[int, torch.Tensor] = {}
        if msgs.get(0) is not None:
            out_msgs[0] = msgs[0] * g0
        if msgs.get(1) is not None:
            out_msgs[1] = msgs[1] * g1.unsqueeze(1)
        if msgs.get(2) is not None:
            out_msgs[2] = msgs[2] * g2.unsqueeze(1).unsqueeze(1)
        return out_msgs


class PassthroughGating(nn.Module):
    def forward(
        self,
        msgs,
        h_node0: torch.Tensor,
        scalar_basis: torch.Tensor,
        r_hat: torch.Tensor,
        h_node1: Optional[torch.Tensor],
        edge_index: torch.Tensor,
        capture_weights: bool = False,
    ):
        return {key: value for key, value in msgs.items() if value is not None}
