# AtomBit

Equivariant interatomic potential with configurable angular couplings, density products, node updates and energy readouts. Forces and stress are computed from energy derivatives.

## Pretrained inference

[AtomBit-OFF-OMC-60M](https://github.com/MUYU-LU/AtomBit-model/releases/tag/AtomBit-OFF-OMC-60M) provides the epoch 60 weights and a standalone ZIP. See the [inference guide](inference/epoch060/README.md) for native SPICE and OMC prediction, the ASE calculator and optional fused Gain inference for periodic OMC on CUDA compute capability 12.0.

## Quick start

Use Python 3.10 or newer. From the repository root run

```sh
python -m pip install -e .
python -m atombit architecture configs/spice-omc/default.yaml
python -m unittest discover -s tests -v
```

The architecture command inspects a single backbone and its primary readout. To construct both energy heads use

```python
from atombit import AtomBitConfig
from atombit.multihead import MultiHeadAtomBit

cfg = AtomBitConfig.from_yaml("configs/spice-omc/default.yaml")
model = MultiHeadAtomBit(cfg).float()
print(sum(p.numel() for p in model.parameters()))
spice = model.for_head("spice")
omc = model.for_head("omc")
```

## Training acceleration

The [training guide](docs/training-acceleration.md) covers two independent options.

| Component | Responsibility | Entry point |
| --- | --- | --- |
| [Model operators](src/atombit/model_ops) | Gate projection, edge contractions and derivatives | `configure(model, "BF")` |
| [Training runtime](src/atombit/runtime) | Batch shape planning, masked loss, CUDA Graph replay and eager fallback | `BucketTrainer` |

Both options are opt-in. The model YAML, checkpoint keys, training CLI defaults and inference interface stay unchanged.

## Configurations

| File | Purpose |
| --- | --- |
| [default.yaml](configs/spice-omc/default.yaml) | Current two-head architecture, 692,476 parameters. The first node FFN uses scalar SiLU and gates the other types. The last FFN updates only the even scalar. |
| [no-ffn.yaml](configs/spice-omc/no-ffn.yaml) | Earlier two-head architecture used at epoch 60, 609,788 parameters. Both extra FFNs are disabled. |
| [training-reference.yaml](configs/spice-omc/training-reference.yaml) | Historical two-head optimizer, loss weights and schedule for reference. The training CLI accepts single-head training configurations. |
| [Coupling examples](configs/coupling) | Natural and full parity, different layer widths, higher angular orders, manual path selection and product trees. |

Both two-head configurations use a 6 Å cutoff. For new layer-based models, omitted `eqffn` selects `gated` in hidden blocks and `scalar` in the final block. Use `eqffn: "off"` to disable an individual branch.

The examples construct untrained models. Training requires your own graph data, element references and normalization statistics. The repository includes fixed tensor contraction coefficients used by model code. It contains no pretrained parameters or datasets.

The bundled radial basis implementation retains its [upstream MIT license](src/atombit/vendor/esen/LICENSE.md).
