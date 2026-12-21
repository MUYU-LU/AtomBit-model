"""Write small, disjoint, labeled molecular and periodic extxyz splits."""
from pathlib import Path

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from make_example import pair


def frame(distance, periodic):
    g = pair(distance, periodic=periodic)
    atoms = Atoms(numbers=g.z.numpy(), positions=g.pos.numpy(), pbc=periodic,
                  cell=g.cell.numpy() if periodic else None)
    atoms.info["sample_id"] = g.sample_id
    atoms.calc = SinglePointCalculator(atoms, energy=g.energy.item(), forces=g.forces.numpy(),
                                       stress=g.stress.numpy() if periodic else None)
    return atoms


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]/"outputs"/"pipeline"/"raw"
    root.mkdir(parents=True, exist_ok=False)
    for domain in ("spice", "omc"):
        (root/domain).mkdir()
        periodic = domain == "omc"
        train = [.83, .96, 1.21] + ([1.09, 1.15] if periodic else [])
        for split, values in dict(train=train, validation=[1.05], test=[1.18]).items():
            write(root/domain/(split+".extxyz"), [frame(v, periodic) for v in values])
