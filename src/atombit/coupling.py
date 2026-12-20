"""Learned, ordered Cartesian coupling paths from neighbors to edge messages."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import AtomBitConfig
from .tensor_ops import tensor_product


class LeibnizCoupling(nn.Module):
    def __init__(self, config: AtomBitConfig) -> None:
        super().__init__()
        self.cfg = config
        self.F = config.hidden_dim
        self.path_weights = nn.ModuleDict()

        for path_key, active in config.active_paths.items():
            if not active:
                continue

            l_in, l_edge, l_out, op_name = path_key
            if (l_in == 2 or l_edge == 2 or l_out == 2) and not config.use_L2:
                continue
            if (l_in == 1 or l_edge == 1 or l_out == 1) and not config.use_L1:
                continue

            name = f"{l_in}_{l_edge}_{l_out}_{op_name}"
            self.path_weights[name] = nn.Linear(self.F, self.F, bias=False)

        self.inv_sqrt_f = self.F ** -0.5

    def forward(
        self,
        h_nodes: Dict[int, Optional[torch.Tensor]],
        basis_edges: Dict[int, torch.Tensor],
        edge_index: torch.Tensor,
    ) -> Dict[int, Optional[torch.Tensor]]:
        _, nbr = edge_index
        messages: Dict[int, Optional[torch.Tensor]] = {0: None, 1: None, 2: None}

        for path_key, active in self.cfg.active_paths.items():
            if not active:
                continue

            l_in, l_edge, l_out, op_type = path_key
            if basis_edges.get(l_edge) is None:
                continue

            layer_name = f"{l_in}_{l_edge}_{l_out}_{op_type}"
            if layer_name not in self.path_weights:
                continue

            inp = h_nodes.get(l_in)
            if inp is None:
                continue

            h_trans = self.path_weights[layer_name](inp)[nbr]
            geom = basis_edges[l_edge]
            res = tensor_product(h_trans, geom, l_in, l_edge, op_type)

            if res is not None:
                scaled = res * self.inv_sqrt_f
                messages[l_out] = scaled if messages[l_out] is None else messages[l_out] + scaled

        return messages
