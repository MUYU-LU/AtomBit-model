# Maintaining AtomBit

Keep changes on a topic branch and review the diff against `main` in a pull request. Record which tests ran, the hardware used for acceleration checks and any unavailable dependencies.

- Put reusable tensor operations in `src/atombit/model_ops/` and batch scheduling or graph replay in `src/atombit/runtime/`. Keep training-only execution state out of serialized model parameters.
- Keep [training examples](training/README.md) separate from [versioned inference adapters](inference/README.md). Store weights in GitHub Releases. Exclude local data, credentials, experiment logs and machine-specific launch scripts.
- Test an installed checkout with `python -m unittest discover -s tests -v`. For training changes, run both examples in a clean checkout. Verify energies, forces, stress and parameter gradients when changing a derivative path.
- The Direct inference adapter pins the exact bytes of `src/atombit/model.py`. If this file changes, review its displacement calculation and validate both Direct and Legacy with the original weights before accepting a new digest. Preserve the Git line-ending rule. Use [the GPU check](inference/epoch060/README.md#fused-gain-for-periodic-omc) on supported hardware.
- Keep existing release tags and artifacts stable. For incompatible architectures, publish a new version with the matching model config, elemental references, supported elements, units and checksums.
