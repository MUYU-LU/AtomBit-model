"""Generate a small, synthetic harmonic pair for the CLI walkthrough."""
from pathlib import Path

import torch

from atombit.data import AtomicGraph, write_dataset


def pair(distance: float, *, periodic: bool = False) -> AtomicGraph:
    # E = k (r - r0)^2 / 2, with k = 1 eV/Å² and r0 = 1 Å.
    # A 16 Å cell keeps every periodic image outside the example's 6 Å cutoff.
    dr = distance - 1.0
    stress = torch.zeros(3, 3)
    stress[0, 0] = distance * dr / 16**3
    return AtomicGraph(
        z=torch.tensor([1, 1]),
        pos=torch.tensor([[0., 0., 0.], [distance, 0., 0.]]),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        shifts_int=torch.zeros(2, 3, dtype=torch.long),
        cell=16 * torch.eye(3) if periodic else None,
        energy=0.5 * dr**2,
        forces=torch.tensor([[dr, 0., 0.], [-dr, 0., 0.]]),
        stress=stress if periodic else None,
        stress_mask=True if periodic else None,
        sample_id=f"pair-{distance}-{periodic}",
        energy_mode="residual",
        e0_identity="synthetic-zero",
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "outputs" / "example"
    out.mkdir(parents=True, exist_ok=True)
    write_dataset(out / "train.json", [pair(0.85), pair(1.2)])
    write_dataset(out / "held-out.json", [pair(1.1)])
    print(f"Wrote synthetic manifests in {out}")
