"""Optional OMC graph acceleration for the m143 epoch-60 standalone package."""
import math
import numpy as np
import torch

import infer

try:
    from matscipy.neighbours import neighbour_list
except (ImportError, OSError):
    neighbour_list = None


class FastPredictor:
    """Wrap an infer.Predictor. Use one wrapper per sequential stream of frames.

    skin=0 rebuilds every frame. With skin=0.5, reuse only the sorted candidate
    list. All physical edges and all E/F/S results are recomputed on every call.
    """

    def __init__(self, predictor, *, skin=0.0):
        self.predictor = predictor
        if skin not in (0.0, 0.5):
            raise ValueError("Use skin=0 or 0.5 angstrom.")
        self._skin = float(skin)
        self.builds = self.hits = self.fallbacks = 0
        self.reset()

    def reset(self):
        """Drop the candidate list. Cumulative counters are retained."""
        self._entry = None

    def _fallback(self, atoms, cutoff, elements):
        self.reset()
        self.fallbacks += 1
        return infer.graph_for(atoms, cutoff, elements)

    def graph(self, atoms):
        api = self.predictor
        cutoff = float(api.model.cfg.cutoff)
        elements = api.meta["elements"]
        pos, cell, z = atoms.positions, atoms.cell.array, atoms.numbers
        if (neighbour_list is None or api.model.head != "omc" or cutoff != 6.0
                or not atoms.pbc.all() or not len(z) or pos.dtype != np.float64
                or cell.dtype != np.float64 or not np.isfinite(pos).all()
                or not np.isfinite(cell).all() or np.linalg.det(cell) <= 1e-12
                or set(z.tolist()).difference(elements)):
            return self._fallback(atoms, cutoff, elements)

        # Bound the native neighbour search to ordinary, well-scaled cells.
        # Very small heights, extreme images or sparse boxes stay on ASE.
        if np.max(np.abs(cell)) > 500 or np.max(np.abs(pos)) > 1e4:
            return self._fallback(atoms, cutoff, elements)
        heights = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
        if np.min(heights) < 2.0 or np.linalg.cond(cell) > 100:
            return self._fallback(atoms, cutoff, elements)

        entry = self._entry
        # With a fixed cell any pair can move by at most twice the largest
        # displacement from the build frame. Raw displacements include wraps.
        if (entry is not None and np.array_equal(z, entry[0])
                and np.array_equal(cell, entry[1])
                and np.max(np.linalg.norm(pos - entry[2], axis=1)) < self._skin / 2):
            i, j, shifts = entry[3:]
            self.hits += 1
        else:
            self.reset()
            try:
                # Only pad the search. The physical test below is strictly < R.
                i, j, shifts = neighbour_list("ijS", atoms, cutoff + self._skin + 1e-8)
            except (RuntimeError, ValueError, OverflowError):
                return self._fallback(atoms, cutoff, elements)
            order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], j, i))
            i, j, shifts = (v[order].astype(np.int64, copy=False) for v in (i, j, shifts))
            self.builds += 1
            if self._skin:
                self._entry = (z.copy(), cell.copy(), pos.copy(), i, j, shifts)

        # Match ASE's float64 expression and operation order at the cutoff.
        vec = pos[j] - pos[i] + shifts.dot(cell)
        dist = np.sqrt(np.sum(vec * vec, axis=1))
        if np.any(dist < 1e-7):
            self.reset()
            raise ValueError("Overlapping atoms or periodic images.")
        keep = dist < cutoff
        return infer.AtomicGraph(
            z=torch.tensor(z, dtype=torch.long),
            pos=torch.tensor(pos, dtype=torch.float32),
            edge_index=torch.from_numpy(np.stack([i[keep], j[keep]])),
            shifts_int=torch.from_numpy(shifts[keep]),
            cell=torch.tensor(cell, dtype=torch.float32),
            provenance=dict(pbc=atoms.pbc.tolist(), pbc_source="ASE input"),
        )

    def __call__(self, atoms):
        api = self.predictor
        graph = self.graph(atoms)
        # Same prediction, reference energy and CPU return as infer.Predictor.
        batch = infer.collate_graphs([graph]).to(api.device)
        with torch.enable_grad():
            out = infer.predict(api.model, batch, forces=True, stress=graph.cell is not None,
                                create_graph=False, energy_mode="residual", force_mode="gradient")
        e0 = math.fsum(api.reference["e0_eV"][str(z)] for z in atoms.numbers)
        core = out["energy"].detach().item()
        shift = len(atoms) * api.reference["mean_per_atom_eV"]
        result = dict(head=api.model.head, atoms=len(atoms), energy_eV=math.fsum([core, shift, e0]),
                      model_energy_eV=core, mean_shift_eV=shift, e0_energy_eV=e0,
                      forces_eV_per_angstrom=out["forces"].detach().cpu().tolist())
        if not math.isfinite(result["energy_eV"]):
            raise FloatingPointError("Nonfinite energy.")
        if graph.cell is not None:
            result["stress_eV_per_angstrom3"] = out["stress"][0].detach().cpu().tolist()
        return result
