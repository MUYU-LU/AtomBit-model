"""AtomBit epoch 60 multihead prediction and ASE calculator."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.io import iread
from ase.neighborlist import neighbor_list
from ase.stress import full_3x3_to_voigt_6_stress

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "src"))
import atombit
if Path(atombit.__file__).resolve().parent != ROOT.parents[1] / "src" / "atombit":
    raise ImportError("Another atombit module is loaded. Start a fresh Python process.")
from atombit import AtomBitConfig
from atombit.data import AtomicGraph, collate_graphs
from atombit.multihead import MultiHeadAtomBit
from atombit.prediction import predict


WEIGHTS = ROOT / "AtomBit-OFF-OMC-60M.pt"
WEIGHTS_SHA256 = "42dd32d469055d653aa826f778ef1df9f3b80e81b7337e367bb5566f68425fb3"
CONFIG_SHA256 = "e23bb9c8a6c3352fbbce62515bdc94127e0ae973f6dc0f2f2efb4f108042d2ac"


def verify_files():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Download {WEIGHTS.name} from the GitHub release into {ROOT}.")
    for path, expected in ((WEIGHTS, WEIGHTS_SHA256), (ROOT / "model.json", CONFIG_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Epoch 60 checksum mismatch for {path.name}")


def graph_for(atoms, cutoff, elements):
    if not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError("Provide a nonempty structure with finite positions in angstrom.")
    unknown = set(atoms.numbers.tolist()) - set(elements)
    if unknown:
        raise ValueError(f"Unsupported atomic numbers: {sorted(unknown)}")
    periodic = bool(atoms.pbc.all())
    if atoms.pbc.any() and not periodic:
        raise ValueError("Use either three periodic axes or a nonperiodic molecule.")
    if periodic and (not np.isfinite(atoms.cell.array).all() or np.linalg.det(atoms.cell.array) <= 1e-12):
        raise ValueError("Use a finite right-handed periodic cell with positive volume.")
    structure = atoms.copy()
    if not periodic:
        structure.set_cell(np.zeros((3, 3)))
    i, j, shifts, dist = neighbor_list("ijSd", structure, cutoff, self_interaction=False)
    if np.any(dist < 1e-7):
        raise ValueError("Overlapping atoms or periodic images.")
    order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], j, i))
    return AtomicGraph(
        z=torch.tensor(atoms.numbers, dtype=torch.long),
        pos=torch.tensor(atoms.positions, dtype=torch.float32),
        edge_index=torch.tensor(np.stack([i[order], j[order]]), dtype=torch.long),
        shifts_int=torch.tensor(shifts[order], dtype=torch.long),
        cell=torch.tensor(atoms.cell.array, dtype=torch.float32) if periodic else None,
        provenance=dict(pbc=atoms.pbc.tolist(), pbc_source="ASE input"),
    )


class Predictor:
    """FP32 predictor for one explicit fixed head. Inputs are ase.Atoms."""

    def __init__(self, head, device="cpu"):
        if head not in ("spice", "omc"):
            raise ValueError("Choose head='spice' or head='omc'.")
        verify_files()
        self.meta = json.loads((ROOT / "model.json").read_bytes())
        self.device = torch.device(device)
        self.reference = self.meta["heads"][head]
        with torch.random.fork_rng(devices=[]):
            self.owner = MultiHeadAtomBit(AtomBitConfig.from_dict(self.meta["model_config"])).float()
        weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        self.owner.load_state_dict(weights, strict=True)
        self.owner.to(self.device).eval().requires_grad_(False)
        self.model = self.owner.for_head(head).eval()

    def __call__(self, atoms):
        graph = graph_for(atoms, self.model.cfg.cutoff, self.meta["elements"])
        batch = collate_graphs([graph]).to(self.device)
        with torch.enable_grad():
            out = predict(self.model, batch, forces=True, stress=graph.cell is not None,
                          create_graph=False, energy_mode="residual", force_mode="gradient")
        e0 = math.fsum(self.reference["e0_eV"][str(z)] for z in atoms.numbers)
        core = out["energy"].detach().item()
        shift = len(atoms) * self.reference["mean_per_atom_eV"]
        result = dict(head=self.model.head, atoms=len(atoms), energy_eV=math.fsum([core, shift, e0]),
                      model_energy_eV=core, mean_shift_eV=shift, e0_energy_eV=e0,
                      forces_eV_per_angstrom=out["forces"].detach().cpu().tolist())
        if not math.isfinite(result["energy_eV"]):
            raise FloatingPointError("Nonfinite energy.")
        if graph.cell is not None:
            result["stress_eV_per_angstrom3"] = out["stress"][0].detach().cpu().tolist()
        return result


class AtomBitCalculator(Calculator):
    """ASE interface. The head is fixed when the calculator is created."""
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, head, device="cpu", **kwargs):
        super().__init__(**kwargs)
        self.predictor = Predictor(head, device)

    def check_state(self, atoms, tol=0.0):
        return super().check_state(atoms, tol=0.0)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if "stress" in properties and not self.atoms.pbc.all():
            raise PropertyNotImplementedError("Stress requires a 3D periodic cell.")
        row = self.predictor(self.atoms)
        self.results = dict(energy=row["energy_eV"], free_energy=row["energy_eV"],
                            forces=np.asarray(row["forces_eV_per_angstrom"]))
        if "stress_eV_per_angstrom3" in row:
            self.results["stress"] = full_3x3_to_voigt_6_stress(np.asarray(row["stress_eV_per_angstrom3"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--head", choices=("spice", "omc"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.output and args.output.resolve() == args.input.resolve():
        parser.error("Choose an output file distinct from the input.")
    torch.set_num_threads(args.threads)
    predictor = Predictor(args.head, args.device)
    rows = [predictor(a) for a in iread(args.input, index=":")]
    if not rows:
        parser.error("No structures found.")
    result = json.dumps(dict(head=args.head, step=predictor.meta["step"], predictions=rows),
                        indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
