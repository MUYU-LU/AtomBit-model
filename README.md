# AtomBit

Equivariant interatomic potential with configurable angular couplings, density products, node updates and energy readouts. Forces and stress are computed from energy derivatives.

| Goal | Start here |
| --- | --- |
| Predict with pretrained weights | [Inference](inference/README.md) · [Epoch 60 weights and standalone packages](https://github.com/MUYU-LU/AtomBit-model/releases/tag/AtomBit-OFF-OMC-60M) |
| Change channels, angular ranks or depth | [Flexible architecture](configs/training/scalable-model.yaml) · [Training settings](training/pipeline.md#changing-the-architecture) |
| Predict from a new training checkpoint | [Checkpoint predictor and ASE calculator](inference/README.md#your-own-checkpoint) |
| Prepare raw structures, train and evaluate | [Cached single-head and SPICE + OMC pipelines](training/pipeline.md) |
| Compare accuracy and training cost | [Default two-stage recipe](configs/training/default.yaml) · [Schedule and timing](training/pipeline.md#two-stage-training) |
| Use prebuilt native manifests | [Single-head CLI](training/README.md#single-head-cli) |
| Speed up training | [Model fusion and CUDA Graph replay](docs/training-acceleration.md) |
| Configure angular paths and node updates | [Architecture examples](configs/coupling) |

## Inference

The [inference walkthrough](inference/README.md) includes a CPU water example. The released model uses 609,788 parameters with EqFFN disabled. Choose the SPICE or OMC head explicitly. The release adapter restores that head's energy references. Weights live in GitHub Releases.

## Training

Start in the repository root with Python 3.11. This CPU example generates molecular and periodic structures, builds neighbors once with **matscipy**, trains both heads and evaluates the held-out split.

```sh
python -m pip install -e ".[training]"
python training/make_pipeline_example.py
python training/prepare.py --config configs/training/example.yaml
python training/train.py --config configs/training/example.yaml
python training/evaluate.py --config configs/training/example.yaml --checkpoint outputs/pipeline/dual/last.pt --split test
```

See the [data and training guide](training/pipeline.md) for supported formats, units, train-only statistics, multi-GPU launch and resume. The [native CLI and Python examples](training/README.md) are also available.

Run `python -m atombit architecture configs/spice-omc/default.yaml` to inspect the backbone and its primary readout. To construct both energy heads use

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
| [spice-omc.yaml](configs/training/spice-omc.yaml) | Two-head training recipe for user-provided SPICE and OMC SQLite files. |
| [training-reference.yaml](configs/spice-omc/training-reference.yaml) | Historical two-head optimizer, loss weights and schedule for reference. |
| [Coupling examples](configs/coupling) | Natural and full parity, different layer widths, higher angular orders, manual path selection and product trees. |

Both two-head configurations use a 6 Å cutoff. For new layer-based models, omitted `eqffn` selects `gated` in hidden blocks and `scalar` in the final block. Use `eqffn: "off"` to disable an individual branch.

## Development

The shared [model package](src/atombit) contains the [single-head trainer](src/atombit/training.py), [multihead model](src/atombit/multihead.py) and [prediction API](src/atombit/prediction.py). The training and inference directories provide separate entry points. Published weights, datasets and run outputs stay outside Git.

Run `python -m unittest discover -s tests -v` after installing the package. See the [maintenance checklist](CONTRIBUTING.md) for changes affecting shared code or released inference.

The bundled radial basis implementation retains its [upstream MIT license](src/atombit/vendor/esen/LICENSE.md).
