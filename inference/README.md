# Inference

For the published **AtomBit-OFF-OMC-60M** model use [epoch060](epoch060/README.md). It fixes the architecture, weights, per-head references and cutoff together. Use the [standalone ZIP](https://github.com/MUYU-LU/AtomBit-model/releases/tag/AtomBit-OFF-OMC-60M) if you prefer a self-contained download.

## First prediction on CPU

From the repository root, in a Python 3.11 environment, run the following commands. The download uses GitHub CLI. You can also [download the weights](https://github.com/MUYU-LU/AtomBit-model/releases/download/AtomBit-OFF-OMC-60M/AtomBit-OFF-OMC-60M.pt) manually into `inference/epoch060/`.

```sh
cd inference/epoch060
python -m pip install -r requirements.txt
gh release download AtomBit-OFF-OMC-60M -R MUYU-LU/AtomBit-model -p AtomBit-OFF-OMC-60M.pt
python -c "from ase.build import molecule; from infer import Predictor; print(Predictor('spice')(molecule('H2O')))"
```

For your own inputs, run these commands from the same directory.

```sh
python infer.py molecule.xyz --head spice --output molecule.json
python infer.py crystal.extxyz --head omc --output crystal.json
```

| Input | Suggested head | Output |
| --- | --- | --- |
| Isolated molecular structures | `spice` | Energy in eV and forces in eV/Å |
| Fully periodic organic crystals | `omc` | Energy, forces and tensile-positive stress in eV/Å³ |

Select the head by reference domain. The structure's periodicity controls stress evaluation. Keep the same head for energy differences. Check [supported elements, boundary conditions and GPU requirements](epoch060/README.md) before using new systems. The native ASE calculator supports CPU and CUDA. The optional Direct and Legacy kernels target periodic OMC inference on supported GPUs.

## Your own checkpoint

From the repository root install `python -m pip install -e ".[training]"`. The [checkpoint loader](../src/atombit/inference.py) reconstructs the complete architecture, loads parameters strictly, selects a head and restores its energy offsets. It needs no YAML or graph cache. Use a conservative local model with gradient forces. Direct-force, LES and ZBL variants are excluded. Bare state dictionaries such as the fixed 60-epoch release use their own adapter above.

After the [CPU training example](../training/pipeline.md#try-both-heads-on-cpu), run

```sh
python -m atombit.inference outputs/pipeline/dual/last.pt outputs/pipeline/raw/omc/test.extxyz --head omc
```

The command writes one JSON record per frame. The Python API accepts `ase.Atoms`.

```python
from ase.io import read
from atombit.inference import AtomBitCalculator, Predictor

path = "outputs/pipeline/dual/last.pt"
atoms = read("outputs/pipeline/raw/omc/test.extxyz")
atoms.calc = AtomBitCalculator(checkpoint=path, head="omc", device="cpu", backend="auto")
print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
print(Predictor(path, head="omc")(atoms))
```

- Omit the head for a single-head checkpoint. For dual heads choose `spice` or `omc` explicitly. Stress requires full 3D periodicity. Energy, forces and stress use eV, eV/Å and eV/Å³.
- New workflow checkpoints retain the graph backend (default matscipy). Use `--neighbors ase` to override. Recheck edge sets near the cutoff if switching backends.
- For GPU inference set `device="cuda"` or `--device cuda`. `auto` shares the [training kernels](../docs/training-acceleration.md) where eligible. `native` forces PyTorch. Native single-head checkpoints from the original CLI are also accepted.
- Total energy includes the appropriate mean shift and elemental offsets. For older snapshots with ambiguous zero references or pre-subtracted labels, supply `source_e0={1: ..., 6: ...}` in eV or `--source-e0 refs.json` with the original mapping. For force-only models with no fitted energy zero use `energy_mode="core"` or `--energy-mode core`. Core energy omits both offsets. Forces and stress are unchanged. Verify the training label convention before comparing absolute energies.
