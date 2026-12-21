# Training

Run the commands from the repository root with Python 3.11. Install the package once with `python -m pip install -e .`. The examples generate harmonic pair labels locally. They exercise the interfaces without downloading a dataset or any pretrained parameters.

## Single-head CLI

```sh
python training/make_example.py
python -m atombit train training/train.yaml
python -m atombit evaluate training/evaluate.yaml
```

[train.yaml](train.yaml) builds a small 8-channel model and performs two CPU updates using energies and gradient forces. [evaluate.yaml](evaluate.yaml) loads the resulting checkpoint and checks a third distance. The example verifies plumbing only. It cannot measure generalization to real molecules.

| Generated path under `outputs/example/` | Contents |
| --- | --- |
| `train.json`, `held-out.json` | Native manifests with directed edges and synthetic labels |
| `fit/checkpoint.pt` | Model and training state for the single-head CLI |
| `fit/result.json`, `fit/training-log.json` | Run summary and training metrics |
| `evaluation/evaluation.json`, `evaluation/predictions.jsonl` | Evaluation metrics and per-structure predictions |

The writer and trainer reject existing outputs. To repeat the demo, use a fresh checkout or move your own previous example directory first.

### Use your data

1. Build [AtomicGraph](../src/atombit/data.py) records using atomic numbers, positions in Å, directed edges and integer image shifts. The example generator hard-codes only the two edges of a pair. For actual data construct neighbors with the model cutoff, including periodic images. Supply the cell for periodic structures.
2. Write separate manifests with `write_dataset`. Use eV for energy, eV/Å for forces, and eV/Å³ for stress. Declare the stress mask explicitly. Keep the energy mode and elemental reference consistent across splits. Total-energy targets require matching E0 values. Keep related configurations together when splitting.
3. Copy the training YAML, point `dataset_manifest` at the training manifest and choose a fresh `output_dir`. Relative paths resolve against the YAML directory. Set `model` to an inline mapping or the path to an [architecture YAML](../configs/coupling). Match the element map, cutoff and dtype to the data. Enable stress supervision only for appropriate periodic data.
4. Choose exactly one of `model` (new initialization), `checkpoint` (start from saved model parameters), or `resume_checkpoint` (resume training state). For a resume, `training.steps` is the target total step count. See [TrainingConfig](../src/atombit/training.py) for accepted loss and optimizer options.

## Dual-head Python API

```sh
python training/dual_head_step.py
```

[dual_head_step.py](dual_head_step.py) constructs [the default architecture](../configs/spice-omc/default.yaml). The SPICE head receives energy and force labels. The OMC head also receives stress labels. The heads have separate readouts and scale/shift modules. Their gradients accumulate on one backbone before one optimizer update. This CPU example uses synthetic data, unit energy and force weights, and no checkpoint writes.

For a real run, prepare each domain's energy references and scales, sampling schedule, validation split and loss weights. Build one runner per head. Save the configuration, domain references, full owner state dict and optimizer state together. Restore the same `MultiHeadAtomBit` architecture before loading the owner state dict. The CLI checkpoint loader handles single-head checkpoints.

[training-reference.yaml](../configs/spice-omc/training-reference.yaml) records the original 60-epoch schedule. It is a reference for a custom two-head loop. Passing an architecture to the single-head CLI creates one readout, even if that architecture also supports two heads.

## Performance

[Training acceleration](../docs/training-acceleration.md) explains fused model derivatives and optional CUDA Graph replay. Both can be selected separately. The runner uses masked MSE losses. Review those weights and reductions before switching from the CLI's Huber defaults.
