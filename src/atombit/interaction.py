"""One residual interaction layer composed from validated model components."""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from .config import AtomBitConfig
from .coupling import LeibnizCoupling
from .density import CartesianDensityBlock
from .gating import PassthroughGating, PhysicsGating
from .normalization import IdentityNorm, OptionalEquivariantNorm
from .readout import build_mlp_readout


COMPONENT_FACTORIES: Dict[str, Callable[..., nn.Module]] = {
    "equivariant_norm": lambda config, *, enabled=True: OptionalEquivariantNorm(config.hidden_dim, enabled=enabled),
    "identity_norm": lambda config, **kwargs: IdentityNorm(),
    "leibniz": lambda config, **kwargs: LeibnizCoupling(config),
    "physics_gating": lambda config, **kwargs: PhysicsGating(config),
    "identity_gating": lambda config, **kwargs: PassthroughGating(),
    "cartesian_density": lambda config, **kwargs: CartesianDensityBlock(config),
    "mlp_readout": lambda config, **kwargs: build_mlp_readout(config.hidden_dim),
}


def build_registered_component(name: str, config: AtomBitConfig, **kwargs) -> nn.Module:
    try:
        factory = COMPONENT_FACTORIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown AtomBit block component '{name}'.") from exc
    return factory(config, **kwargs)


class InteractionBlock(nn.Module):
    def __init__(self, config: AtomBitConfig) -> None:
        super().__init__()
        self.use_L1 = config.use_L1
        self.use_L2 = config.use_L2
        impls = dict(config.block_impls)
        self.norm = nn.LayerNorm(config.hidden_dim)
        norm_l1_name = impls.get("norm_l1", "equivariant_norm") if config.use_L1 else "identity_norm"
        norm_l2_name = impls.get("norm_l2", "equivariant_norm") if config.use_L2 else "identity_norm"
        gating_name = impls.get("gating", "physics_gating") if config.use_gating else "identity_gating"
        self.norm_L1 = build_registered_component(norm_l1_name, config, enabled=config.use_L1)
        self.norm_L2 = build_registered_component(norm_l2_name, config, enabled=config.use_L2)
        self.coupling = build_registered_component(impls.get("coupling", "leibniz"), config)
        self.gating = build_registered_component(gating_name, config)
        self.density = build_registered_component(impls.get("density", "cartesian_density"), config)
        self.readout = build_registered_component(impls.get("readout", "mlp_readout"), config)
        self.density_product = None
        self.angular_branch = None
        self.l3_backbone = None

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(
        self,
        h0: torch.Tensor,
        h1: Optional[torch.Tensor],
        h2: Optional[torch.Tensor],
        basis_edges,
        r_hat: torch.Tensor,
        data,
        inv_sqrt_deg: torch.Tensor,
        capture_weights: bool = False,
        h3: Optional[torch.Tensor] = None,
    ) -> (tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
          | tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]):
        h0_norm = self.norm(h0)
        h1_in = self.norm_L1(h1)
        h2_in = self.norm_L2(h2)

        node_feats = {0: h0_norm, 1: h1_in, 2: h2_in}
        raw_msgs = self.coupling(node_feats, basis_edges, data.edge_index)
        gated_msgs = self.gating(
            raw_msgs,
            h0_norm,
            basis_edges[0],
            r_hat,
            h1_in,
            data.edge_index,
            capture_weights=capture_weights,
        )
        scalar_addition = None
        next_h3 = None
        if self.l3_backbone is not None:
            next_h3, scalar_addition = self.l3_backbone(
                h0_norm, h3, basis_edges[0], r_hat, data.edge_index, inv_sqrt_deg,
            )
        if self.angular_branch is not None:
            scalar_addition = self.angular_branch(
                h0_norm, basis_edges[0], r_hat, data.edge_index, inv_sqrt_deg,
            )
        density_kwargs = {"return_rho1": True} if self.density_product is not None else {}
        density_result = self.density(
            gated_msgs,
            data.edge_index[0],
            data.z.size(0),
            inv_sqrt_deg=inv_sqrt_deg,
            scalar_addition=scalar_addition,
            **density_kwargs,
        )
        delta_h0, delta_h1, delta_h2 = density_result[:3]

        next_h0 = h0 + delta_h0
        next_h1 = h1
        next_h2 = h2

        if self.use_L1:
            next_h1 = delta_h1 if h1 is None else (h1 + delta_h1 if delta_h1 is not None else h1)
        if self.use_L2:
            next_h2 = delta_h2 if h2 is None else (h2 + delta_h2 if delta_h2 is not None else h2)

        if self.density_product is not None:
            next_h2 = next_h2 + self.density_product(density_result[3])

        atomic_energy = self.readout(next_h0)
        if self.l3_backbone is not None:
            return next_h0, next_h1, next_h2, atomic_energy, next_h3
        return next_h0, next_h1, next_h2, atomic_energy
