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

For a new single-head training checkpoint use [the evaluation CLI](../training/README.md#single-head-cli). For a custom dual-head model reconstruct the owner, load the full state dict and select `model.for_head("spice")` or `model.for_head("omc")`. Apply your own reference energies and normalization metadata. The epoch 60 adapter verifies the published weight and configuration hashes.
