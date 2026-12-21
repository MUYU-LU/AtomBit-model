"""Train-only reference fitting and component statistics."""
import numpy as np


class Statistics:
    def __init__(self, elements):
        self.elements = tuple(elements)
        self.seen = set()
        self.buffer = []
        self.r = np.zeros((0, len(elements)+1))
        self.sums = np.zeros(len(elements)+1)
        self.count = 0
        self.squares = np.zeros(2)
        self.components = np.zeros(2, dtype=np.int64)

    def add(self, g):
        z = g.z.numpy()
        self.seen.update(z.tolist())
        if g.energy_mask:
            counts = np.bincount(z, minlength=119)[list(self.elements)]
            row = np.append(counts, g.energy.item())
            self.sums += row / len(z)
            self.count += 1
            self.buffer.append(row)
            if len(self.buffer) >= 2048:
                self.flush()
        for i, (v, m) in enumerate(((g.forces, g.forces_mask), (g.stress, g.stress_mask))):
            observed = v.numpy()[m.numpy()]
            self.squares[i] += observed.ravel() @ observed.ravel()
            self.components[i] += observed.size

    def flush(self):
        if self.buffer:
            self.r = np.linalg.qr(np.vstack([self.r, *self.buffer]), mode="r")
            self.buffer.clear()

    def finish(self, reference):
        self.flush()
        if reference == "fit":
            if not self.count:
                raise ValueError("fitting E0 requires labeled training energies")
            a, b = self.r[:, :-1], self.r[:, -1]
            if np.any((a == 0).all(0) & np.isin(self.elements, list(self.seen))):
                raise ValueError("missing energy observations for an element")
            coeff, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        else:
            rank = None
            if reference == "zero":
                reference = {z: 0. for z in self.seen}
            reference = {int(k): float(v) for k, v in reference.items()}
            if not self.seen.issubset(reference) or not all(np.isfinite(list(reference.values()))):
                raise ValueError("incomplete or nonfinite elemental reference")
            coeff = np.array([reference.get(z, 0.) for z in self.elements])
        mean = (self.sums[-1] - self.sums[:-1] @ coeff) / max(self.count, 1)
        rms = np.sqrt(self.squares / np.maximum(self.components, 1))
        return dict(e0={str(z): float(v) for z, v in zip(self.elements, coeff) if z in self.seen},
                    fit_rank=None if rank is None else int(rank), energy_per_atom_mean=float(mean),
                    force_rms=float(rms[0]), stress_rms=float(rms[1]),
                    counts=[self.count, *self.components.tolist()])
