"""Check one periodic OMC frame on the supported CUDA device."""
import argparse
import json
import numpy as np
import torch
from ase.io import read

from unittest.mock import patch
from gain_message import GainPredictor, LegacyGainPredictor
import gain_direct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    atoms = read(args.structure, index=0)
    if not atoms.pbc.all():
        parser.error("Expected a three-dimensional periodic structure.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for predictor, expected in ((GainPredictor, 1), (LegacyGainPredictor, 0)):
        check(predictor, expected, args.device, atoms)


def check(predictor, expected, device, atoms):
    gain = predictor(device=device, skin=0.5, enabled=True)
    native = gain.predictor(atoms)
    with patch.object(gain_direct, "direct_b1", wraps=gain_direct.direct_b1) as direct:
        fused = gain(atoms)
        if direct.call_count != expected:
            raise RuntimeError(f"Expected {expected} direct calls, got {direct.call_count}")
    keys = [f"{i}.{op}.{direction}" for i in range(2)
            for op in ("gate", "L0", "L1", "L2", "L3", "L4")
            for direction in ("fwd", "bwd")]
    if gain.fallbacks or gain.counts["fused_calls"] != 1 or any(gain.counts[k] != 1 for k in keys):
        raise RuntimeError(f"Expected all fused kernels, got {gain.counts}, fallbacks={gain.fallbacks}")
    errors = {}
    for name in ("energy_eV", "forces_eV_per_angstrom", "stress_eV_per_angstrom3"):
        a, b = np.asarray(native[name]), np.asarray(fused[name])
        errors[name] = float(np.max(np.abs(a - b)))
        np.testing.assert_allclose(b, a, atol=2e-5, rtol=1e-5, equal_nan=False)
    print(json.dumps(dict(device=torch.cuda.get_device_name(device), torch=torch.__version__,
                          direct_calls=direct.call_count,
                          max_abs=errors, calls=gain.counts, fallbacks=gain.fallbacks), allow_nan=False))


if __name__ == "__main__":
    main()
