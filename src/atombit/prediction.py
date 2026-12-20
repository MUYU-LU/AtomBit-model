"""Scientific energy, gradient force and strain-derivative stress interface.

Cells store lattice vectors as rows. Positive stress is +dE/d(symmetric strain)
divided by the original cell volume, in eV/angstrom^3. Full 3x3 tensors are used.
"""

from dataclasses import replace
import math

import torch

from .model import AtomBit


def _known_geometry_independent(model, batch):
    """Recognize AtomBit's structural constant-energy cases, without sampling."""
    if not isinstance(model, AtomBit):
        return False
    if model.cfg.use_les:
        # Long-range geometry dependence exists even with an empty local graph.
        return False
    if batch.edge_index.shape[1] == 0:
        return True
    if model.cfg.use_zbl:
        return False
    if model.cfg.use_parity:
        # The validated parity architecture always has active scalar-to-geometry
        # paths; its blocks intentionally do not expose legacy coupling modules.
        return False
    if any(getattr(block, "angular_branch", None) is not None for block in model.blocks):
        return False
    # Initial features have only degree zero. Without a usable path from that
    # channel, every layer receives no messages; L1/L2 cannot bootstrap later.
    # Gating and degree normalization then never enter the scalar readout.
    config = model.cfg
    for (l_in, l_edge, l_out, operation), active in config.active_paths.items():
        if not active or l_in != 0:
            continue
        if (l_in == 1 or l_out == 1) and not config.use_L1:
            continue
        if (l_in == 2 or l_out == 2) and not config.use_L2:
            continue
        if l_edge == 1 and not (config.use_L1 or config.use_L2):
            continue
        if l_edge == 2 and not config.use_L2:
            continue
        path_name = f"{l_in}_{l_edge}_{l_out}_{operation}"
        if any(path_name in block.coupling.path_weights for block in model.blocks):
            return False
    return True


def _e0_totals(batch, e0):
    if e0 is None:
        raise ValueError("total energy requires an explicit E0 mapping")
    numbers = batch.z.detach().cpu().tolist()
    missing = sorted(set(numbers) - set(e0))
    if missing:
        raise ValueError(f"E0 missing atomic numbers: {missing}")
    values = [float(e0[z]) for z in numbers]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("E0 values must be finite")
    atom_e0 = batch.pos.new_tensor(values)
    return batch.pos.new_zeros(batch.num_graphs).index_add(0, batch.batch, atom_e0)


def _zero_derivative(variable, energy, create_graph):
    """Represent a known zero derivative, retaining zero higher derivatives."""
    if not create_graph:
        return torch.zeros_like(variable)
    zero = variable * 0.0
    # A trainable geometry-independent energy still has zero parameter
    # derivatives of its forces/stress. Keep those zeros available to backward.
    if energy.requires_grad:
        zero = zero + energy.sum() * 0.0
    return zero


@torch.enable_grad()
def predict(model, batch, *, energy_mode="residual", e0=None, forces=True,
            stress=False, create_graph=False, force_mode="gradient", stress_structures=None):
    """Predict without modifying input geometry; raw/residual are the same core energy.

    E0 is added once only when energy_mode='total'. Direct forces are explicitly
    nonconservative; force_mode='gradient' always differentiates the energy.
    stress_structures optionally selects structures with observed stress labels.
    Unrequested stresses are NaN and identified by stress_available; default
    stress=True requests every structure and requires a cell for each of them.
    Derivative requests reject torch.inference_mode(); torch.no_grad() is
    supported because this function explicitly enables the required autograd.
    """
    if energy_mode not in {"raw", "residual", "total"}:
        raise ValueError("energy_mode must be raw, residual or total")
    if force_mode not in {"gradient", "direct"}:
        raise ValueError("force_mode must be gradient or direct")
    if torch.is_inference_mode_enabled() and ((forces and force_mode == "gradient") or stress):
        raise RuntimeError("gradient forces/stress do not support torch.inference_mode(); use torch.no_grad() instead")
    batch.validate()
    parameter = next(model.parameters())
    if batch.pos.dtype != parameter.dtype or batch.pos.device != parameter.device:
        raise ValueError("geometry dtype/device must match the model")
    if force_mode == "direct" and not model.cfg.use_direct_force:
        raise ValueError("direct forces require a model configured for direct force output")
    if stress_structures is not None and not stress:
        raise ValueError("stress_structures requires stress=True")
    selected = None
    if stress:
        selected = torch.ones(batch.num_graphs, dtype=torch.bool, device=batch.pos.device) if stress_structures is None else stress_structures
        if not torch.is_tensor(selected) or selected.dtype != torch.bool or selected.shape != (batch.num_graphs,) or selected.device != batch.pos.device:
            raise ValueError("stress_structures must be a bool [B] tensor on the geometry device")
        if batch.cell is None or bool((selected & ~batch.has_cell).any()):
            raise ValueError("stress requires a valid cell for every requested structure")
        volumes = torch.linalg.det(batch.cell).abs()
        if not torch.isfinite(volumes[selected]).all() or (volumes[selected] <= 1e-12).any():
            raise ValueError("stress requires finite nondegenerate cells")
        volumes = torch.where(selected, volumes, torch.ones_like(volumes))
    need_position_grad = forces and force_mode == "gradient"
    positions = batch.pos.detach().clone().requires_grad_(need_position_grad)
    deformation = None
    geometry = replace(batch, pos=positions)
    if stress:
        deformation = positions.new_zeros((batch.num_graphs, 3, 3), requires_grad=True)
        strain = 0.5 * (deformation + deformation.transpose(-1, -2)) * selected[:, None, None]
        deformed_pos = positions + torch.bmm(positions[:, None, :], strain[batch.batch]).squeeze(1)
        geometry = replace(geometry, pos=deformed_pos, cell=batch.cell + torch.bmm(batch.cell, strain))
    output = model(geometry)
    energy = (output["energy"] if isinstance(output, dict) else output).reshape(batch.num_graphs)
    if energy_mode == "total":
        energy = energy + _e0_totals(batch, e0)
    if not torch.isfinite(energy).all():
        raise FloatingPointError("non-finite predicted energy")
    inputs = []
    if need_position_grad:
        inputs.append(positions)
    if stress:
        inputs.append(deformation)
    gradients = ()
    if inputs:
        if energy.requires_grad:
            # Do not catch autograd errors: broken custom backward graphs and
            # disconnected implementations must remain visible.
            gradients = torch.autograd.grad(energy.sum(), inputs, create_graph=create_graph,
                                           retain_graph=create_graph, allow_unused=True)
            if any(gradient is None for gradient in gradients) and not _known_geometry_independent(model, batch):
                raise RuntimeError("energy has disconnected geometry gradients despite an active geometry path")
        elif _known_geometry_independent(model, batch):
            # A structurally element-only energy with frozen parameters
            # legitimately has no grad_fn for either geometry.
            gradients = (None,) * len(inputs)
        else:
            raise RuntimeError("energy has no gradient graph despite an active geometry path; check for detached energy or disabled autograd")
    index, predicted_forces, predicted_stress = 0, None, None
    if need_position_grad:
        gradient = gradients[index]
        predicted_forces = -gradient if gradient is not None else _zero_derivative(positions, energy, create_graph)
        index += 1
    elif forces:
        predicted_forces = output["force"]
    if stress:
        gradient = gradients[index]
        predicted_stress = (gradient if gradient is not None else _zero_derivative(deformation, energy, create_graph)) / volumes[:, None, None]
        predicted_stress = predicted_stress.masked_fill(~selected[:, None, None], float("nan"))
    for label, value in [("forces", predicted_forces), ("stress", predicted_stress)]:
        if label == "stress" and value is not None:
            value = value[selected]
        if value is not None and not torch.isfinite(value).all():
            raise FloatingPointError(f"non-finite predicted {label}")
    return {"energy": energy, "forces": predicted_forces, "stress": predicted_stress,
            "energy_mode": energy_mode, "force_mode": force_mode,
            "stress_available": selected,
            "conservative_forces": force_mode == "gradient"}
