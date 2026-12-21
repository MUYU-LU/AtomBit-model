"""The AtomBit residual-energy model.

Input is a validated graph-like object with z[N], pos[N,3], edge_index[2,E],
batch[N], num_graphs, and optional cell[B,3,3]/shifts_int[E,3]. Edges follow
(center, neighbor). The default output is residual energy [B,1] in eV after
scale_shift. Direct-force mode returns {energy, force} and is distinct from
conservative coordinate derivatives. atomic_ref is retained only for strict
legacy state loading and never adds E0.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .config import AtomBitConfig
from .angular import AngularMomentBranch
from .correlation import DensityCorrelation
from .geometry import GeometricBasis
from .interaction import InteractionBlock
from .readout import ScaleShift
from .tensor_ops import scatter_add


def grouped_edge_vectors(data, center, nbr, cell):
    """Use one differentiable product per contiguous cell in a validated batch."""
    delta = data.pos[center] - data.pos[nbr]
    counts = data.cell_edge_counts
    if counts == ():
        return delta
    shifts = data.shifts_int.to(data.pos.dtype)
    if len(counts) == 1:
        return delta - shifts @ cell[0]
    # GraphBatch.validate verified the contiguous edge segments. Only the
    # segment sizes are reused; cell may include differentiable strain.
    return delta - torch.cat([x @ h for x, h in zip(shifts.split(counts), cell.unbind())])


class AtomBit(nn.Module):
    """Legacy Cartesian or statically planned O(3) message passing."""

    def __init__(self, config: AtomBitConfig) -> None:
        super().__init__()
        if not isinstance(config, AtomBitConfig):
            raise TypeError("AtomBit requires an AtomBitConfig")
        config.validate()
        self.cfg = config

        configured_map = list(getattr(config, "atom_types_map", []) or [])
        if configured_map:
            self.used_atomic_numbers: List[int] = sorted({int(z) for z in configured_map})
        else:
            self.used_atomic_numbers = list(range(1, int(config.num_atom_types) + 1))

        num_actual_types = len(self.used_atomic_numbers)
        max_z = max(self.used_atomic_numbers)
        self.register_buffer("z_mapper", torch.full((max_z + 1,), -1, dtype=torch.long))
        for idx, atomic_number in enumerate(self.used_atomic_numbers):
            self.z_mapper[atomic_number] = idx

        self.embedding = nn.Embedding(num_actual_types, config.hidden_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.embedding_norm = nn.LayerNorm(config.hidden_dim)
        self.geom_basis = GeometricBasis(config)
        if config.layers is not None:
            from .planned_block import install
            install(self, config)
        elif config.use_parity:
            from .parity import ParityInteraction
            self.blocks = nn.ModuleList([ParityInteraction(config) for _ in range(config.num_layers)])
        else:
            self.blocks = nn.ModuleList([InteractionBlock(config) for _ in range(config.num_layers)])

        self.readout_force = None
        if config.layers is None and config.use_direct_force and config.use_L1:
            self.readout_force = nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim, bias=False),
                nn.Linear(config.hidden_dim, config.hidden_dim, bias=False),
                nn.Linear(config.hidden_dim, 1, bias=False),
            )

        # Serialized legacy state only. E0 is applied explicitly by prediction,
        # never inside this residual-energy core.
        self.atomic_ref = nn.Embedding(num_actual_types, 1)
        nn.init.zeros_(self.atomic_ref.weight)
        self.scale_shift = ScaleShift(mean=0.0, std=1.0)
        self.reset_parameters()
        if config.layers is not None:
            return
        if config.angular_branch_order:
            # Create the optional branch only after all original modules, so
            # shared parameter initialization and the caller's RNG stay intact.
            # The research runner sets a separate, recorded branch seed.
            with torch.random.fork_rng(devices=[]):
                self.blocks[0].angular_branch = AngularMomentBranch(
                    config.hidden_dim, config.angular_branch_channels,
                    config.angular_branch_order,
                )
        if config.correlation_order:
            # All original modules and zero readouts have already been created.
            # The branch uses its own CPU generator and never advances global RNG.
            self.blocks[0].density.correlation_branch = DensityCorrelation(
                config.hidden_dim, config.correlation_order, config.correlation_seed,
            )
        if config.use_les:
            from .les import ScalarChargeHead
            self.les_head = ScalarChargeHead(config.hidden_dim, config.les_head_seed)
        if config.use_l3:
            from .l3 import L3BackboneLayer
            # All shared construction/reset is complete. Seed only the CPU
            # generator inside its fork; neither caller CPU nor CUDA RNG moves.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.l3_seed)
                for index, block in enumerate(self.blocks):
                    block.l3_backbone = L3BackboneLayer(
                        config.hidden_dim, config.l3_channels, first=index == 0,
                    )

        if config.use_density_product:
            from .density_product import DensityProduct
            # Construct only after every original parameter; preserve caller RNG.
            branch = DensityProduct(config.hidden_dim, config.density_product_seed)
            self.blocks[0].density_product = branch

        if config.parity_extension not in {'off', 'factorial', 'complete-factorial', 'path-specific-basis', 'route-gate-keep', 'route-gate-split', 'route-gate-remove'}:
            from .parity_extensions import CenterDensityCross, PathRadial, SeparatedPathChannel, PathGroupReadout, NeighborMomentReadout, EdgeTensorCross
            from .parity import ROUTES
            # Seed only the forked CPU generator after every original reset.
            # Variant and parity mode are deliberately absent from this seed.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.parity_extension_seed)
                if config.parity_extension == 'edge-tensor-cross':
                    self.blocks[1].edge_tensor_cross = EdgeTensorCross(config.hidden_dim)
                elif config.parity_extension == 'path-group-readout':
                    self.blocks[1].path_group_readout = PathGroupReadout(config.hidden_dim)
                elif config.parity_extension == 'neighbor-moment-readout':
                    self.blocks[1].neighbor_moment_readout = NeighborMomentReadout(config.hidden_dim)
                elif config.parity_extension == 'separated-path-channel':
                    for block in self.blocks:
                        block.path_radial = SeparatedPathChannel(config.num_rbf, config.hidden_dim, len(ROUTES), config.parity_extension_rank)
                        block.separated_environment_gate = True
                        block.phys_bias_mlp = nn.Sequential(nn.Linear(2*config.hidden_dim, config.hidden_dim, bias=False), nn.SiLU(), nn.Linear(config.hidden_dim, 6*config.hidden_dim, bias=False))
                        nn.init.zeros_(block.phys_bias_mlp[-1].weight)
                elif config.parity_extension == 'path-radial':
                    for block in self.blocks:
                        block.path_radial = PathRadial(config.num_rbf, config.hidden_dim, len(ROUTES))
                else:
                    self.blocks[1].center_density_cross = CenterDensityCross(config.hidden_dim, config.parity_extension)

        if config.parity_extension == 'path-specific-basis':
            from copy import deepcopy
            from .parity import ROUTES, route_name
            for block in self.blocks:
                block.path_specific_basis = nn.ModuleDict({route_name(route): deepcopy(self.geom_basis.rbf_mlp) for route in ROUTES})

        if config.parity_extension in {'factorial', 'complete-factorial'}:
            from .parity_extensions import install_factorial
            install_factorial(self.blocks, config)
            if config.parity_factorial_route_gate:
                from .route_gates import expand_head
                with torch.random.fork_rng(devices=[]):
                    for block in self.blocks:
                        block.channel_mixer = expand_head(block.channel_mixer, config.hidden_dim)
                        block.phys_bias_mlp[-1] = expand_head(block.phys_bias_mlp[-1], config.hidden_dim)
                        block.route_gating = True

        if config.parity_extension in {'route-gate-keep','route-gate-split','route-gate-remove'}:
            from .route_gates import install_route_gates
            install_route_gates(self.blocks, config)

        if config.density_update_order:
            from .density_powers import DensityPowers
            for index, block in enumerate(self.blocks):
                base_order = 2 if config.internal_lmax3 or config.path_fusion != 'off' else config.density_update_order
                block.density_update = DensityPowers(config.hidden_dim, config.parity_mode, base_order, index == len(self.blocks)-1, config.density_update_seed+10*index, config.density_coeff_sha256)
                del block.scalar_update_mlp, block.scale_mlp, block.mix

        if config.independent_density != 'off':
            from .independent_density import IndependentDensity
            self.blocks[0].independent_density = IndependentDensity(config.hidden_dim, config.parity_mode, config.independent_density, config.independent_density_seed, config.independent_density_coeff_sha256)

        if config.geometric_preembedding:
            from .preembedding import GeometricPreembedding
            self.preembedding = GeometricPreembedding(config.hidden_dim, config.num_rbf, config.geometric_preembedding_seed, high_only=config.geometric_preembedding_high_only)

        if config.node_initialization_impl == 'esen':
            from .esen_initialization import ESENNodeInitialization
            self.esen_initialization = ESENNodeInitialization(config)

        if config.selective_112 or config.selective_222 or config.coupling_gate != 'off' or config.edge_mask != 'off' or config.aa_mask != 'off':
            from .selective_coupling import install
            install(self, config)

        if config.full_lmax3:
            from .full_lmax3 import install
            install(self, config)

        if config.internal_lmax3:
            from .internal_lmax3 import install
            install(self, config)

        if config.aa_gate != 'off':
            from .aa_gate import install
            install(self, config)

        if config.gate_joint or config.scalar_bias:
            from .gate_joint import install
            install(self, config)

        if config.radial_product_gate:
            from .radial_product_gate import install
            install(self, config)
        if config.internal_lmax4:
            from .internal_lmax4 import install
            install(self, config)
        if config.path_fusion != 'off':
            from .path_fusion import install
            install(self.blocks[1], config.path_fusion)
            if config.first_path_fusion:
                install(self.blocks[0], config.path_fusion)
        if (config.internal_lmax3 or config.path_fusion != 'off') and config.density_update_order > 2:
            from .symmetric_density import HigherDensity
            for index, block in enumerate(self.blocks):
                density = block.density_update
                density.higher = HigherDensity(density, config.density_update_order, first=index==0)
                density.order = config.density_update_order

        if config.initialization_joint_norm != 'off':
            from .joint_norm import InitialJointNorm
            self.initial_joint_norm = InitialJointNorm(config.hidden_dim, config.parity_mode, config.initialization_joint_norm)

        if any([config.block_joint_norm,config.norm_unified_eps,config.norm_fp64]):
            from .numerical_install import install
            install(self,config)

    def get_coupling_summary(self, num_nodes=1, num_edges=1, dtype_bytes=None):
        from .architecture import summary
        return summary(self, num_nodes, num_edges, dtype_bytes)

    def print_architecture(self, **sizes):
        import json
        print(json.dumps(self.get_coupling_summary(**sizes), indent=2))

    def print_coupling_paths(self):
        import json
        for i, layer in enumerate(self.get_coupling_summary()["layers"]):
            print(f"Layer {i}: " + json.dumps(layer["paths"]))

    @property
    def layers(self):
        return self.blocks

    def reset_parameters(self) -> None:
        for block in self.blocks:
            block.reset_parameters()
        if self.readout_force is not None:
            nn.init.zeros_(self.readout_force[-1].weight)

    def _as_batched_cell(self, cell: torch.Tensor | None, num_graphs: int) -> torch.Tensor | None:
        if cell is None:
            return None
        if cell.dim() == 3 and tuple(cell.shape) == (num_graphs, 3, 3):
            return cell
        if cell.dim() == 2:
            if tuple(cell.shape) == (3, 3) and num_graphs == 1:
                return cell.unsqueeze(0)
            if cell.shape[1] == 3 and cell.shape[0] == num_graphs * 3:
                return cell.view(num_graphs, 3, 3)
        raise ValueError(f"Unsupported cell shape {tuple(cell.shape)} for num_graphs={num_graphs}")

    def _map_atomic_numbers(self, z_raw: torch.Tensor) -> torch.Tensor:
        if not isinstance(z_raw, torch.Tensor) or z_raw.ndim != 1:
            raise ValueError("atomic numbers must be a one-dimensional tensor")
        if z_raw.dtype not in (torch.int32, torch.int64):
            raise TypeError("atomic numbers must use integer tensor dtype")
        invalid = (z_raw < 1) | (z_raw >= self.z_mapper.shape[0])
        if self.cfg.layers is not None and (torch.compiler.is_compiling() or
                (z_raw.is_cuda and torch.cuda.is_current_stream_capturing())):
            torch._assert_async(~invalid.any(), "atomic number out of range")
            mapped = self.z_mapper[z_raw]
            torch._assert_async((mapped >= 0).all(), "unmapped atomic number")
            return mapped
        if invalid.any():
            missing = torch.unique(z_raw[invalid]).detach().cpu().tolist()
            raise ValueError(
                "Input batch contains atomic numbers outside the model map: "
                f"{missing}. Config atom_types_map={self.used_atomic_numbers}"
            )
        z_idx = self.z_mapper[z_raw]
        if (z_idx < 0).any():
            missing = torch.unique(z_raw[z_idx < 0]).detach().cpu().tolist()
            raise ValueError(
                "Input batch contains atomic numbers not covered by the model map: "
                f"{missing}. Config atom_types_map={self.used_atomic_numbers[:20]}"
                + ("..." if len(self.used_atomic_numbers) > 20 else "")
            )
        return z_idx

    def _compute_inv_sqrt_degree(
        self,
        center: torch.Tensor,
        cutoff_weight: torch.Tensor,
        num_nodes: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        # A training-derived constant scales every node/type identically and
        # carries no position/cell derivative. None preserves historical math.
        fixed_scale = self.cfg.fixed_degree_scale
        if fixed_scale is not None:
            return torch.full((num_nodes,), fixed_scale, dtype=dtype, device=device)
        degree_norm = getattr(self.cfg, "degree_norm", "hard")
        if degree_norm == "hard":
            ones = torch.ones(center.shape, dtype=dtype, device=device)
            degree = scatter_add(ones, center, dim_size=num_nodes)
            return torch.rsqrt(degree.clamp_min(1.0))
        if degree_norm == "smooth_rms":
            effective_degree = scatter_add(
                cutoff_weight.square(),
                center,
                dim_size=num_nodes,
            )
            return torch.rsqrt(1.0 + effective_degree)
        raise ValueError("degree_norm must be either 'hard' or 'smooth_rms'")

    def forward(self, data, capture_weights: bool = False, capture_descriptors: bool = False,
                capture_les: bool = False, *, readout_overrides=None, scale_shift_override=None):
        # Explicit call-local readouts let independent energy heads share the
        # same message computation. The default call and state keys stay intact.
        if readout_overrides is not None:
            if not self.cfg.use_parity or len(readout_overrides) != len(self.blocks):
                raise ValueError("readout_overrides requires one readout per parity block")
        if capture_les and not self.cfg.use_les:
            raise ValueError("capture_les requires use_les=True")
        if capture_descriptors:
            self.all_layer_descriptors = []
            self.edge_info = {}

        z_raw = data.z
        z_idx = self._map_atomic_numbers(z_raw)

        center, nbr = data.edge_index
        cell = self._as_batched_cell(getattr(data, "cell", None), data.num_graphs)
        if self.cfg.use_les and self.cfg.les_boundary == "periodic_3d":
            # Enabling les_boundary=periodic_3d is the caller's explicit PBC
            # declaration. It is insufficient on its own: each graph must also
            # carry loader-verified PBC provenance. Historical prepared files
            # are immutable; the future runner must verify their source chain
            # before attaching this metadata to an in-memory batch.
            has_cell = getattr(data, "has_cell", None)
            if cell is None or has_cell is None or not bool(has_cell.all()):
                raise ValueError("LES requires an explicitly periodic GraphBatch with cells for every graph")
            provenance = getattr(data, "provenance", None)
            if not isinstance(provenance, list) or len(provenance) != data.num_graphs:
                raise ValueError("LES requires per-graph PBC provenance")
            for record in provenance:
                flags = record.get("pbc")
                source = record.get("pbc_source")
                if (not isinstance(flags, list) or len(flags) != 3
                        or any(type(flag) is not bool or not flag for flag in flags)
                        or not isinstance(source, str) or not source):
                    raise ValueError("LES requires verified pbc=[True,True,True] and pbc_source for every graph")
            pbc = getattr(data, "pbc", None)
            if pbc is not None and not bool(torch.as_tensor(pbc).all()):
                raise ValueError("LES supports full 3D periodicity only")
        if self.cfg.use_les and self.cfg.les_boundary == "nonperiodic":
            provenance = getattr(data, "provenance", None)
            if not isinstance(provenance, list) or len(provenance) != data.num_graphs:
                raise ValueError("nonperiodic LES requires verified provenance")
            for record in provenance:
                if record.get("pbc") != [False, False, False] or not record.get("pbc_source"):
                    raise ValueError("nonperiodic LES requires pbc=False source proof")
            if bool(data.has_cell.any()) or bool(data.shifts_int.any()):
                raise ValueError("nonperiodic LES accepts no cells or periodic shifts")
        runtime_device = data.pos.device
        runtime_dtype = data.pos.dtype

        if (getattr(data, "cell_edge_counts", None) is not None and cell is not None
                and getattr(data, "shifts_int", None) is not None
                and not torch.is_autocast_enabled(runtime_device.type)):
            vec_ji = grouped_edge_vectors(data, center, nbr, cell)
        else:
            if hasattr(data, "shifts_int") and data.shifts_int is not None and cell is not None:
                current_shifts = torch.matmul(data.shifts_int.unsqueeze(1).to(dtype=runtime_dtype), cell[data.batch[center]]).squeeze(1)
            else:
                current_shifts = torch.zeros((center.size(0), 3), device=runtime_device, dtype=runtime_dtype)

            vec_ji = data.pos[center] - data.pos[nbr] - current_shifts
        q_ji = (vec_ji * vec_ji).sum(dim=-1)
        selected_q = q_ji if self.cfg.true_radial_distance else q_ji + 1e-12
        d_ji = torch.sqrt(selected_q)

        if capture_descriptors:
            self.edge_info = {
                "d_ji": d_ji.detach().cpu(),
                "center_z": z_raw[center].detach().cpu(),
                "nbr_z": z_raw[nbr].detach().cpu(),
                "center_idx": center.detach().cpu(),
                "nbr_idx": nbr.detach().cpu(),
                "node_pos": data.pos.detach().cpu(),
                "node_z": z_raw.detach().cpu(),
            }

        if self.cfg.layers is not None:
            radial = None
            if self.cfg.use_zbl and self.cfg.zbl_mode == "radial":
                from .short_range import radial_transform
                radial = radial_transform(d_ji, z_raw[center], z_raw[nbr])
            features, r_hat, cutoff_weight, raw = self.geom_basis.radial_features(
                vec_ji, d_ji, radial, selected_q if radial is None else radial.square())
            angles = self.angles(r_hat)
        elif self.cfg.use_zbl and self.cfg.zbl_mode == "radial":
            from .short_range import radial_transform
            radial = radial_transform(d_ji, z_raw[center], z_raw[nbr])
            basis_edges, r_hat, cutoff_weight = self.geom_basis(vec_ji, d_ji, radial)
        else:
            basis_edges, r_hat, cutoff_weight = self.geom_basis(vec_ji, d_ji, squared_distance=selected_q)
        h0 = self.embedding_norm(self.embedding(z_idx))
        h1 = None
        h2 = None
        h3 = None

        total_energy = torch.zeros((data.num_graphs, 1), dtype=runtime_dtype, device=runtime_device)
        total_force = torch.zeros((data.z.shape[0], 3), dtype=runtime_dtype, device=runtime_device) if self.cfg.use_direct_force else None

        inv_sqrt_deg = self._compute_inv_sqrt_degree(
            center,
            cutoff_weight,
            data.z.size(0),
            dtype=runtime_dtype,
            device=runtime_device,
        )

        atomic_sum = torch.zeros((data.z.shape[0], 1), dtype=runtime_dtype, device=runtime_device) if self.cfg.use_zbl and self.cfg.zbl_mode == "mixed" else None
        path_raw_bessel = self.geom_basis.rbf(d_ji.unsqueeze(-1), selected_q.unsqueeze(-1)) if (self.cfg.parity_extension in {'path-radial', 'separated-path-channel', 'path-specific-basis', 'route-gate-split'} or (self.cfg.parity_extension in {'factorial', 'complete-factorial'} and self.cfg.parity_factorial_radial != 'off')) else None
        if self.cfg.layers is not None:
            from .parity import state_name
            states = self.geometry_init(h0, center, nbr, raw, cutoff_weight, angles, inv_sqrt_deg)
            if capture_descriptors:
                self.initial_descriptors = {state_name(k):v.detach().cpu() for k,v in states.items()}
        elif self.cfg.use_parity:
            from .parity import STATES, stf, state_name
            basis_edges = dict(basis_edges)
            basis_edges[2] = stf(basis_edges[2])
            state_order = getattr(self.blocks[0], "state_order", STATES)
            if self.cfg.full_lmax3 or self.cfg.internal_lmax3:
                basis_edges[3] = self.blocks[0].l3_product.geometry(r_hat, basis_edges[0])
                if self.cfg.internal_lmax4:
                    from .internal_lmax4 import geometry
                    basis_edges[4] = geometry(self.blocks[0].l3_product, r_hat, basis_edges[3])
            states = {key:h0.new_zeros((len(h0),*([3]*key[0]),h0.shape[-1])) for key in state_order}
            states[0,1] = h0
            if self.cfg.geometric_preembedding:
                raw = path_raw_bessel if path_raw_bessel is not None else self.geom_basis.rbf(d_ji.unsqueeze(-1), selected_q.unsqueeze(-1))
                states[0,1], states[1,-1], states[2,1] = self.preembedding(h0, raw, r_hat, cutoff_weight, center, nbr, inv_sqrt_deg if self.cfg.preembedding_degree else torch.ones_like(inv_sqrt_deg))
            if self.cfg.node_initialization_impl == 'esen':
                states[0,1], states[1,-1], states[2,1] = self.esen_initialization(z_raw, center, nbr, vec_ji,
                    host_raw_bessel=(path_raw_bessel if path_raw_bessel is not None else self.geom_basis.rbf(d_ji.unsqueeze(-1), selected_q.unsqueeze(-1))) if self.cfg.esen_distance_function=='host_bessel' else None,
                    host_envelope=cutoff_weight if self.cfg.esen_distance_function=='host_bessel' else None)
            pre_norm_states = states
            if hasattr(self, 'initial_joint_norm'):
                states = self.initial_joint_norm(states)
            observer = getattr(self, 'initial_state_observer', None)
            if observer is not None:
                observer(pre_norm_states, states, data)
            if capture_descriptors:
                self.initial_descriptors = {state_name(k):v.detach().cpu() for k,v in states.items()}
        for block_index, block in enumerate(self.blocks):
            if self.cfg.layers is not None:
                states, atomic_energy = block(
                    states, center, nbr, angles, features, raw, inv_sqrt_deg, capture_weights,
                    readout_overrides[block_index] if readout_overrides is not None else None)
                h0 = states[0,1][:,0]
                h1, h2 = states.get((1,-1)), states.get((2,1))
                if block.force is not None:
                    total_force = total_force + block.force(h1).squeeze(-1)
            elif self.cfg.use_parity:
                states, atomic_energy = block(states,basis_edges,r_hat,data,inv_sqrt_deg,capture_weights=capture_weights,
                    **({'raw_bessel':path_raw_bessel} if path_raw_bessel is not None else {}),
                    **({'readout_override':readout_overrides[block_index]} if readout_overrides is not None else {}),
                    **({'path_envelope':cutoff_weight} if self.cfg.parity_extension == 'path-specific-basis' else {}))
                h0, h1, h2 = states[0,1], states[1,-1], states[2,1]
            else:
                output = block(
                    h0,
                    h1,
                    h2,
                    basis_edges,
                    r_hat,
                    data,
                    inv_sqrt_deg,
                    capture_weights=capture_weights,
                    **({"h3": h3} if self.cfg.use_l3 else {}),
                )
            if self.cfg.use_parity:
                pass
            elif self.cfg.use_l3:
                h0, h1, h2, atomic_energy, h3 = output
            else:
                h0, h1, h2, atomic_energy = output

            if capture_descriptors:
                current_layer_feats = {"h0": h0.detach().cpu()}
                if self.cfg.use_parity:
                    current_layer_feats.update({state_name(k):v.detach().cpu() for k,v in states.items()})
                if h3 is not None:
                    current_layer_feats["h3"] = h3.detach().cpu()
                if self.cfg.use_L1 and h1 is not None:
                    current_layer_feats["h1"] = h1.detach().cpu()
                if self.cfg.use_L2 and h2 is not None:
                    current_layer_feats["h2"] = h2.detach().cpu()
                self.all_layer_descriptors.append(current_layer_feats)

            if atomic_sum is not None:
                atomic_sum = atomic_sum + atomic_energy
            total_energy = total_energy + scatter_add(atomic_energy, data.batch, dim_size=data.num_graphs)
            if self.cfg.use_direct_force and self.readout_force is not None and h1 is not None:
                total_force = total_force + self.readout_force(h1).squeeze(-1)

        energy_transform = self.scale_shift if scale_shift_override is None else scale_shift_override
        total_energy = energy_transform(total_energy)
        if self.cfg.use_zbl and self.cfg.zbl_mode == "mixed":
            from .short_range import mixed_correction
            correction = mixed_correction(vec_ji, z_raw, data.edge_index, atomic_sum,
                                          self.scale_shift.std, self.cfg.cutoff)
            total_energy = total_energy + scatter_add(correction, data.batch, dim_size=data.num_graphs)
        elif self.cfg.use_zbl:
            from .zbl import graph_energy
            total_energy = total_energy + graph_energy(
                vec_ji, z_raw, data.edge_index, data.batch, data.num_graphs,
                cutoff=self.cfg.cutoff if self.cfg.zbl_cutoff_mode == "global" else None,
                partition=(self.cfg.zbl_partition_alpha, self.cfg.zbl_partition_beta)
                if self.cfg.zbl_cutoff_mode == "partition" else None)

        if self.cfg.use_les:
            from .les import scalar_periodic_energy, scalar_nonperiodic_energy
            energy_function = scalar_periodic_energy if self.cfg.les_boundary == "periodic_3d" else scalar_nonperiodic_energy
            charges = self.les_head(h0)
            les_result = energy_function(
                charges, data.pos, cell, data.batch, data.num_graphs,
                sigma=self.cfg.les_sigma, dl=self.cfg.les_dl,
                remove_self_interaction=self.cfg.les_remove_self_interaction,
                max_grid_points=self.cfg.les_max_grid_points,
                max_phase_elements=self.cfg.les_max_phase_elements,
                return_components=capture_les,
            )
            les_energy, components = les_result if capture_les else (les_result, None)
            short_range_energy = total_energy
            total_energy = total_energy + les_energy
            if capture_les:
                # Attached tensors for explicit future derivative diagnostics;
                # not cached on the model, detached, or used as an extra loss.
                return {"energy": total_energy, "short_range_energy": short_range_energy,
                        "les_energy": les_energy, "les_charges": charges,
                        "les_k_counts": components["k_counts"],
                        "les_reciprocal_energy": components["reciprocal_energy"],
                        "les_self_energy": components["self_energy"]}
        if self.cfg.use_direct_force:
            return {"energy": total_energy, "force": total_force}
        return total_energy
