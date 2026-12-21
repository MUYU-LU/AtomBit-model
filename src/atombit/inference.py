"""Checkpoint-driven potential and ASE calculator, independent of a training cache."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from . import AtomBit, AtomBitConfig
from .checkpoint import load_checkpoint
from .data import collate_graphs
from .datasets.graph import build
from .model_ops.fusion import configure
from .multihead import MultiHeadAtomBit
from .prediction import predict


def _restore(path, head, energy_mode):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "contract" not in data:
        if "format_version" not in data:
            raise ValueError("Supply a training checkpoint with architecture metadata, not bare weights")
        if head not in (None, "single"):
            raise ValueError("Native single-head checkpoints use head='single'")
        owner, info = load_checkpoint(path)
        meta = info["metadata"]
        if energy_mode == "total" and info.get("training_config", {}).get("energy_weight") == 0:
            raise ValueError("No energy supervision. Request energy_mode='core'")
        mode = meta.get("energy_mode", "residual")
        ref = meta.get("e0_values") or {}
        if mode == "raw":
            ref = {str(z): 0. for z in owner.used_atomic_numbers}
        return owner, "single", ref, 0., "matscipy", not ref
    contract = data["contract"]
    if contract.get("version") != 1:
        raise ValueError("Unsupported training contract version")
    domains = contract["domains"]
    names = [d["head"] for d in domains]
    if len(names) == 1 and head is None:
        head = names[0]
    if head not in names or len(names) not in (1,2) or (len(names)==2 and set(names)!={"spice","omc"}):
        raise ValueError(f"Select a checkpoint head explicitly from {names}")
    d = domains[names.index(head)]
    cfg = AtomBitConfig.from_dict(contract["model"], from_checkpoint=True)
    owner = (MultiHeadAtomBit(cfg) if len(names)==2 else AtomBit(cfg)).float()
    owner.load_state_dict(data["model"], strict=True)
    stats = data["stats"][d["name"]]
    if energy_mode == "total" and (not stats.get("counts", [1])[0] or
            not data.get("energy_supervised", {}).get(d["name"], True)):
        raise ValueError("No energy supervision. Request energy_mode='core'")
    source = data.get("source_formats", {}).get(d["name"])
    graph = data.get("graph", {})
    if graph.get("cutoff", cfg.cutoff) != cfg.cutoff:
        raise ValueError("Checkpoint graph and model cutoffs disagree")
    offset = float(stats["energy_per_atom_mean"]) if d.get("center_energy", False) else 0.
    if not math.isfinite(offset):
        raise ValueError("Nonfinite energy shift")
    ref = stats["e0"]
    # Older workflows omitted the source format. Zero stored offsets alone
    # cannot distinguish raw targets from externally shifted labels.
    custom = d.get("energy_key", "dft_total_energy") != "dft_total_energy"
    residual = source == "spice_sqlite" or (custom and not any(ref.values())) or (
        source is None and not any(ref.values()))
    if "source_e0" in d:
        if any(ref.values()):
            raise ValueError("Ambiguous source and fitted offsets")
        ref, residual = d["source_e0"], False
    return owner, head, ref, offset, graph.get("backend", "matscipy"), residual


class Predictor:
    """One fixed head, returning energies in eV and derivatives in Å units.

    energy_mode='core' omits all elemental and mean offsets. When a residual
    source lacks references, supply source_e0 or explicitly request core.
    """
    def __init__(self, checkpoint, head=None, *, device="cpu", backend="auto",
                 neighbors=None, source_e0=None, energy_mode="total"):
        if backend not in ("auto", "native") or energy_mode not in ("total", "core"):
            raise ValueError("Choose backend auto/native and energy_mode total/core")
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            owner, self.head, ref, shift, default, missing = _restore(checkpoint, head, energy_mode)
        if owner.cfg.use_direct_force or owner.cfg.use_les or owner.cfg.use_zbl:
            raise ValueError("Expected a conservative local checkpoint without LES, ZBL or direct forces")
        if source_e0 is not None:
            if not missing or energy_mode != "total":
                raise ValueError("External E0 is only for missing total-energy references")
            ref, missing = source_e0, False
        if missing and energy_mode == "total":
            raise ValueError("Missing source E0: supply source_e0 or request energy_mode='core'")
        self.energy_mode = energy_mode
        self.shift = shift if energy_mode == "total" else 0.
        self.e0 = {int(k): float(v) for k,v in ref.items()} if energy_mode == "total" else {}
        if not all(map(math.isfinite, self.e0.values())) or (energy_mode == "total" and len(ref)!=len(self.e0)):
            raise ValueError("Invalid elemental reference")
        self.neighbors = default if neighbors is None else neighbors
        self.owner = owner.to(self.device).eval().requires_grad_(False)
        self.model = owner.for_head(self.head) if isinstance(owner, MultiHeadAtomBit) else owner
        self.dtype = next(owner.parameters()).dtype
        if owner.cfg.layers is not None:
            configure(owner, "auto" if backend == "auto" else "off", inference=True)

    def __call__(self, atoms):
        if not len(atoms) or (atoms.pbc.any() and not atoms.pbc.all()):
            raise ValueError("Provide a nonempty molecule or a fully periodic cell")
        elements = set(atoms.numbers.tolist())
        unknown = elements.difference(self.owner.used_atomic_numbers)
        if unknown:
            raise ValueError(f"Unsupported elements: {sorted(unknown)}")
        if self.energy_mode == "total" and not elements.issubset(self.e0):
            raise ValueError(f"Missing E0 for atomic numbers {sorted(elements.difference(self.e0))}")
        periodic = bool(atoms.pbc.all())
        row = dict(id="inference", z=atoms.numbers, pos=atoms.positions,
                   cell=atoms.cell.array if periodic else None)
        graph = build(row, dict(periodic=periodic, targets=[]),
                      dict(cutoff=self.owner.cfg.cutoff, backend=self.neighbors))
        i, j = graph.edge_index
        delta = graph.pos[j] - graph.pos[i]
        if periodic:
            delta += graph.shifts_int.double() @ graph.cell
        if (delta.norm(dim=-1) < 1e-7).any():
            raise ValueError("Overlapping atoms or periodic images")
        batch = collate_graphs([graph.to(dtype=self.dtype)]).to(self.device)
        with torch.enable_grad():
            out = predict(self.model, batch, forces=True, stress=periodic)
        core = out["energy"].detach().item()
        shift = len(atoms)*self.shift
        offset = math.fsum(self.e0[int(z)] for z in atoms.numbers) if self.e0 else 0.
        result = dict(head=self.head, atoms=len(atoms), energy_mode=self.energy_mode,
                      energy_eV=math.fsum((core, shift, offset)), model_energy_eV=core,
                      mean_shift_eV=shift, e0_energy_eV=offset,
                      forces_eV_per_angstrom=out["forces"].detach().cpu().tolist())
        if periodic:
            result["stress_eV_per_angstrom3"] = out["stress"][0].detach().cpu().tolist()
        return result


class AtomBitCalculator(Calculator):
    """ASE adapter for checkpoint-driven inference."""
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, checkpoint, head=None, *, device="cpu", backend="auto",
                 neighbors=None, source_e0=None, energy_mode="total", **kwargs):
        super().__init__(**kwargs)
        self.predictor = Predictor(checkpoint, head, device=device, backend=backend,
                                   neighbors=neighbors, source_e0=source_e0, energy_mode=energy_mode)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if "stress" in properties and not self.atoms.pbc.all():
            raise PropertyNotImplementedError("Stress requires full periodicity")
        row = self.predictor(self.atoms)
        self.results = dict(energy=row["energy_eV"], free_energy=row["energy_eV"],
                            forces=np.asarray(row["forces_eV_per_angstrom"]))
        if "stress_eV_per_angstrom3" in row:
            self.results["stress"] = full_3x3_to_voigt_6_stress(np.asarray(row["stress_eV_per_angstrom3"]))


def main():
    from ase.io import iread
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--head")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=["auto","native"], default="auto")
    parser.add_argument("--neighbors", choices=["matscipy","ase","dense","legacy"])
    parser.add_argument("--source-e0", type=Path, help="JSON map of atomic number to eV")
    parser.add_argument("--energy-mode", choices=["total","core"], default="total")
    args = vars(parser.parse_args())
    path = args.pop("input")
    if args["source_e0"]:
        args["source_e0"] = json.loads(args["source_e0"].read_text(encoding="utf8"))
    predictor = Predictor(**args)
    for frame in iread(path, index=":"):
        print(json.dumps(predictor(frame), allow_nan=False))


if __name__ == "__main__":
    main()
