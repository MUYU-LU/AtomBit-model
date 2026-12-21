# AtomBit-OFF-OMC-60M inference

Use the [epoch 60 release](https://github.com/MUYU-LU/AtomBit-model/releases/tag/AtomBit-OFF-OMC-60M) with this directory. The model has 609,788 parameters, a 6 Å cutoff and two readouts. Both extra EqFFN branches are off. The code loads the two heads strictly and verifies the weights and reference configuration before prediction.

## Native SPICE and OMC

From this directory, download the weights with an authenticated GitHub CLI or place the release's `AtomBit-OFF-OMC-60M.pt` here manually. The matching `model.json` is already included. Use a Python 3.11 environment with the correct PyTorch build for your device.

```sh
gh release download AtomBit-OFF-OMC-60M -R MUYU-LU/AtomBit-model -p AtomBit-OFF-OMC-60M.pt
python -m pip install -r requirements.txt
python infer.py molecule.xyz --head spice --output molecule.json
python infer.py periodic.extxyz --head omc --device cuda:0 --output crystal.json
```

Supply your own structures or use the two examples from the standalone release ZIP. The ZIP also works independently of this checkout and uses its bundled `weights.pt`. It includes a self-test, `python check.py`.

Inputs may be isolated molecules or fully periodic right-handed cells with positions in Å. Supported elements are H, C, N, O, F, P, S, Cl, Br and I. Total energies include each head's element references and mean shift. Use one head consistently for energy differences. Forces are negative energy gradients. Periodic stress is tensile-positive in eV/Å³.

## Fused Gain for periodic OMC

The [Direct standalone ZIP](https://github.com/MUYU-LU/AtomBit-model/releases/download/AtomBit-OFF-OMC-60M/AtomBit-OFF-OMC-60M-direct.zip) and this checkout use `GainPredictor` for single-cell multiplication. On eligible calls it multiplies all image offsets by the current strained cell. The adapter checks the bundled model source at import. Use a separate instance for each concurrent trajectory.

For the original indexed-cell calculation, import `LegacyGainPredictor` from `gain_message` and use it in place of `GainPredictor`. The original release ZIP retains that calculation under its original name. In the earlier 26-case comparison, all 450 paired energy and force checks passed. Nine stress comparisons in five cases exceeded the agreement tolerance of 2e-7 eV/Å³. Use Legacy for reproducing the original benchmark. The comparison does not establish absolute stress accuracy.

Use Linux or WSL with CUDA, Triton, matscipy and a GPU with compute capability 12.0 (e.g. RTX 5090). The target environment uses PyTorch 2.9.1+cu128 and Triton 3.5.1. Keep FP32 with TF32 and autocast disabled. The fused operations support first derivatives for inference only. Use the native model for training, other devices and SPICE.

```sh
python -m pip install -r requirements-fast.txt
python check_gain.py periodic.extxyz
```

The check compares both predictors with native CUDA inference and checks the direct call and fused operations. The tolerance is intended for the small example. Absolute differences in total energy can scale with system size.

```python
import torch
from ase.io import iread
from gain_message import GainPredictor

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
predict = GainPredictor(device="cuda:0", skin=0.5, enabled=True)
for atoms in iread("periodic.extxyz", index=":"):
    result = predict(atoms)
    print(result["energy_eV"], predict.counts, predict.fallbacks)
```

Reuse one predictor per sequential trajectory. Small moves at fixed cell can reuse a candidate neighbor list. The physical cutoff is applied every frame. Check counters for native calls and fallbacks. Unsupported kernel layouts can raise an error. The native ASE calculator is available as `infer.AtomBitCalculator`.
