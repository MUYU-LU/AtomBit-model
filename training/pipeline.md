# From structures to a trained potential

Run these commands from the repository root. Paths inside a recipe resolve relative to its YAML file. Command-line paths resolve from the working directory. Use a fresh cache for each input contract and a fresh output directory for each new run.

## Try both heads on CPU

```sh
python -m pip install -e ".[training]"
python training/make_pipeline_example.py
python training/prepare.py --config configs/training/example.yaml
python training/train.py --config configs/training/example.yaml
python training/evaluate.py --config configs/training/example.yaml --checkpoint outputs/pipeline/dual/last.pt --split test
```

The [example](../configs/training/example.yaml) uses synthetic harmonic pairs with disjoint distances. The SPICE head sees energies and forces. The periodic OMC head also sees stress. Two epochs give four optimizer updates, including padded final batches. The input generator refuses to overwrite existing structures.

For [one head](../configs/training/single.yaml), reuse the same generated molecular files.

```sh
python training/prepare.py --config configs/training/single.yaml
python training/train.py --config configs/training/single.yaml
python training/evaluate.py --config configs/training/single.yaml --checkpoint outputs/pipeline/single/last.pt
```

A single dataset builds an AtomBit model. Two datasets require one `spice` and one `omc` head. They share the backbone and use separate readouts and output scales. The model file must declare `layers` and an explicit `atom_types_map` covering the input elements. The workflow supports conservative planned models without LES, direct forces or ZBL.

## Bring your own data

Use one file per split. Prepare train, validation and test sets before running the workflow. Assign related configurations to the same split. The loader checks exact ordered geometries at cached precision within each domain and rejects duplicate sample IDs. Set `check_groups: true` to require group IDs and reject overlapping groups. Reordering atoms or applying a symmetry can evade an exact-geometry check.

```yaml
datasets:
  molecules:
    format: extxyz
    splits:
      train: ../../data/train.extxyz
      validation: ../../data/validation.extxyz
      test: ../../data/test.extxyz
    periodic: false
    targets: [energy, forces]
    e0: fit
    center_energy: true
    force_scale: rms
    global_batch_size: 32
    seed: 123
    loss: {energy: 40, forces: 1000}
sampling: {epoch_reference: molecules}
```

Replace the dataset and sampling sections of a single-head recipe and update its model, cache and output paths. A directory in `path` can replace `splits` when files use the names `train`, `validation` and `test` with the extensions below. Only train is mandatory. Evaluation reports the domains that contain the requested split.

| Format | Source contract |
| --- | --- |
| `extxyz` | ASE-readable `.extxyz` with standard energy, forces and optional stress. |
| `ase_db` | ASE `.db` rows, including calculator results, row data and key-value pairs. |
| `hdf5` | One group per structure in `.h5` with `z`, `pos`, optional `cell`, labels and boolean masks. Optional attributes are `sample_id`, `group_id`. |
| `spice_hdf5` | Split-specific `.h5` files with one group per molecule, `atomic_numbers`, `conformations` in Bohr, `dft_total_energy` in Hartree and `dft_total_gradient` in Hartree/Bohr. The reader converts units and negates gradients. Select another Hartree energy field with `energy_key`. |
| `spice_sqlite` | Table `frames(id, split, payload)`. JSON payload fields are `z, positions, energy_residual, forces, molecule`. Supply `e0: zero` because the elemental reference is already removed. |
| `omc_sqlite` | Table `samples(id, split, atoms_json, energy_mask, forces_mask, stress_mask)`. JSON fields are `sid, molecule, z, pos, cell, pbc, raw_energy_eV, forces, stress`. Each mask column is a validity flag. |
| `cache` | Offline use of a verified cache. Remove source `path` or `splits`, retain graph and label settings, and point `cache.directory` at the prepared directory. |

For the two SQLite formats, `path` selects train and validation rows from one closed, checkpointed database. Use explicit `splits` to select different files or include test. The reader filters on the corresponding split name. See the [source adapters](../src/atombit/datasets/readers.py).

Unless specified otherwise, use atomic numbers, positions and cell rows in Å, structure energies in eV, forces in eV/Å and tensile stress in eV/Å³, defined as the symmetric strain derivative of energy divided by volume. Provide full 3×3 stress tensors. ASE six-component stress is expanded to a symmetric matrix. All nine components count. Supply either full 3D periodicity with a right-handed cell or no PBC. Stress requires periodic data.

Missing labels are masked. Supplied labels default to valid, including zero-valued stress. To mark unavailable components, use boolean `energy_mask`, `forces_mask` and `stress_mask` with scalar, N×3 and 3×3 shapes respectively, or one boolean per field. Keep placeholders finite. Every supervised term needs observations in training. Each global batch per domain needs at least one observed component with positive loss weight.

## Graphs, statistics and reuse

The default backend is **matscipy** for molecules and periodic cells. It requires the training extra. There is no implicit fallback. The graph uses the model cutoff, directed edges sorted by center, neighbor and integer cell shift, and retains periodic self-images. Zero-shift self edges are excluded. Only neighbor topology is precomputed. The model recomputes displacements and their derivatives for forces and stress. Choose `graph.backend: ase` explicitly for ASE, `dense` for molecular all-pairs FP32, or `legacy` for dense molecules and ASE crystals. Check structures near the cutoff when comparing backends.

Preparation streams records to binary shards with NumPy indexes. Each worker maps shards on demand. The manifest records source and split hashes, graph settings, units, elements, label policy, statistics and shard checksums. Repeating preparation verifies existing files. Changes to inputs, reference policy, backend, cutoff or elements require a fresh cache directory. Keep the cache immutable and shared across ranks. Rank zero verifies file checksums and available sources at startup. Offline mode checks cached files without reading raw inputs.

Only train contributes to statistics. `e0` accepts `zero`, a mapping from atomic numbers to eV, or `fit` for a least-squares fit of structure energies to elemental counts. Inspect `fit_rank` in `statistics.json` before interpreting fitted offsets. `center_energy: true` restores the training mean residual per atom at loss and evaluation time. `force_scale` sets the head output multiplier. `stress_scale` divides the stress error in the loss. Both accept a positive number or `rms` for the observed component RMS and default to 1. Predictions in original energy units require adding the per-atom offset times atom count and the sum of E0 terms to the model output. For pre-subtracted SPICE SQLite data, retain the external elemental references to reconstruct absolute totals.

## Two-stage training

Use [default.yaml](../configs/training/default.yaml) for new SPICE + OMC experiments. Check input paths and the atomic references below before preparing the data. The recipe uses the scalable architecture, the D feed-forward blocks, FP32, automatic model fusion and CUDA Graph replay with two buckets. Use the same acceleration settings for cost comparisons.

```sh
python training/prepare.py --config configs/training/default.yaml
torchrun --standalone --nproc-per-node=4 training/train.py --config configs/training/default.yaml
```

The schedule also works with a single dataset. Define the initial weights in each dataset's `loss` mapping and set these training options.

```yaml
training:
  epochs: 60
  lr: 0.001
  two_stage: {}  # defaults to force_fraction = 2/3 and energy_multiplier = 5
```

For a halfway switch use `two_stage: {force_fraction: 0.5, energy_multiplier: 5}`. The fraction controls the number of optimizer updates, independent of accumulation and worker count. The switch rounds to the nearest step (ties up), keeping at least one step on each side. Each head needs positive energy and force weights. Stress and force weights stay fixed. Set the multiplier to 1 for a constant-weight control with the same learning rate.

| Stage | SPICE energy / force | OMC energy / force / stress |
| --- | --- | --- |
| First 2/3 | 40 / 1000 | 5 / 125 / 1 |
| Last 1/3 | 200 / 1000 | 25 / 125 / 1 |

After `k` completed updates the rate for the next update is `lr * (1 + cos(pi * k / T)) / 2`, with `T` equal to all planned updates. The first update uses the initial rate. The rate reaches zero after the last update. Switching weights keeps Adam state and the same global clock. For a 60-epoch run paused at epoch 10, set `epochs: 60` from the start and stop at the absolute update using `--max-steps`. Setting `epochs: 10` would finish a different cosine curve. Resume requires the same schedule. Existing short recipes without `two_stage` retain constant rates. Explicit `phases` retain their per-phase schedules and cannot be combined with `two_stage`.

Each metrics record includes parameter count, loss weights and the rate used for that update. Two-stage runs add `stage` and `next_lr`, with a checkpoint at the switch. Each `training_cost` window reports the slowest rank's seconds, update count and mean milliseconds per update. On CUDA it also reports the largest single-rank peak allocated bytes and estimated training GPU-hours. Windows include batch loading during updates, kernel compilation and graph capture. They exclude initial cache setup, validation and checkpoint writes. Sum seconds and divide by total steps for a weighted average. Compare equal hardware, batch sizes and data order. Compare validation errors at equal GPU-hours as well as equal steps.

## Changing the architecture

For a new run, copy the [default recipe](../configs/training/default.yaml) in its original directory. Give the run its own `output_dir` and copy the [flexible model](../configs/training/scalable-model.yaml) to the filename you select in `model`. It starts with the same paths and state layout as the current FFN model. The epoch 60 recipe still selects its original explicit no-FFN architecture.

| Setting in the flexible model | What follows automatically |
| --- | --- |
| `hidden_dim: 128` | All unspecified initialization, node and density widths. Explicit channel lists take priority. |
| `edge_lmax: 5` | Edge directions, message rank, density rank and unspecified product caps. Node states stay at their specified ranks. Above four, install the package dependencies including e3nn. |
| `correlation: 4` | Products through order four with the default left-associated tree. For a balanced fourth product use `product_tree: {4: [2, 2]}`. |
| `layers` | Insert another hidden row before the scalar output. Input ranks follow the previous output unless specified. Initial geometry follows the first input rank. Gate projections follow each block's available inputs. |

To test unequal widths, set `model: mixed-width.yaml` in a copy of the default recipe. [This example](../configs/training/mixed-width.yaml) uses 128, 96 and 64 channels for initial and hidden nodes and 128, 96, 64, 48 and 32 for densities. Compare with uniform widths 64, 96 and 128 at the same cutoff, parity, paths, schedule and batch sizes. Keep a distinct output directory for each run. Channel projections, path intermediates and backpropagation also consume memory, so use measured peak allocation and step time to compare cost.

Explicit `density_channels` and `node_channels` lists need one entry per rank from zero through the corresponding cap. Explicit `product_lmax` lists need one entry per product order. Run `python -m atombit architecture configs/training/scalable-model.yaml` to inspect a plan. Keep the model filename and options used for each run. Channel, depth and angular changes alone can reuse an existing graph cache. A changed cutoff or element map requires a new cache. Resume requires the original architecture and schedule.

Set `acceleration.model_fusion: auto` to request [shape-aware kernels](../docs/training-acceleration.md). The recipe defaults to `off`. Use the [checkpoint predictor](../inference/README.md#your-own-checkpoint) directly on the resulting `last.pt`.

## Multi-GPU SPICE + OMC

The [60-epoch recipe](../configs/training/spice-omc.yaml) expects user-provided SQLite files. It uses the [released architecture](../configs/spice-omc/no-ffn.yaml), fixed OMC elemental references and scales, train-derived SPICE statistics and the [historical schedule](../configs/spice-omc/training-reference.yaml). It initializes new parameters. Original input splits and numerical conditions affect reproducibility.

**Check the reference before using a new file.** For pre-subtracted labels use `e0: zero` and set `source_e0` to the exact atomic-number-to-eV map removed upstream. The example map is specific to the released SPICE setup. This map travels with the checkpoint for inference only. For raw total energies remove `source_e0` and select `e0: fit`, `zero` or your own subtraction map. The model output scale is already stored in the weights. Never add the same reference twice.

```sh
python training/prepare.py --config configs/training/spice-omc.yaml
torchrun --standalone --nproc-per-node=4 training/train.py --config configs/training/spice-omc.yaml --max-steps 100
torchrun --standalone --nproc-per-node=4 training/train.py --config configs/training/spice-omc.yaml --resume outputs/spice-omc/fit/last.pt
torchrun --standalone --nproc-per-node=4 training/evaluate.py --config configs/training/spice-omc.yaml --checkpoint outputs/spice-omc/fit/last.pt --split validation
```

Prepare once before launching workers. Use ordinary Python for one process. CUDA uses NCCL and CPU uses Gloo. The trainer uses FP32 Adam, gradient clipping and a single update after both heads. Set `training.grad_accum` to split a global update into smaller microbatches. Each global batch size must be divisible by world size times accumulation. The four-rank example processes 32 SPICE and four OMC structures per rank per update. The reference domain sets the epoch length. Each domain shuffles using its seed plus its own epoch index. Secondary streams cycle continuously. Final padding has zero weight.

Energy MSE uses per-atom residuals averaged over valid structures. Force and scaled stress MSE use valid components. Each term uses the global count across ranks and microbatches. Gradients are summed before clipping. The cosine phase uses the number of completed updates within the phase, divided by the planned phase length. The optional absolute `--max-steps` stop leaves the schedule unchanged. See [training acceleration](../docs/training-acceleration.md) for opt-in `acceleration.model_fusion` and `acceleration.cuda_graph`.

Each epoch, optional `training.save_every_steps` interval and requested stop update `last.pt` atomically and append to `metrics.jsonl`. The log records the last global batch loss and end-of-epoch validation. Evaluation reports counts, MAE and RMSE in eV/atom, eV/Å and eV/Å³. Test data is used only on request. Resume with the same model, input contract, sampling and schedule. A different compatible world size or accumulation is allowed. Checkpoints store the model, Adam state, step, training statistics and run contract. They belong to this workflow. Published inference packages have their own [loading instructions](../inference/README.md).

## CPU integration checks

After running the dual-head example, use a fresh second output directory for the two-process comparison.

```sh
torchrun --standalone --nproc-per-node=2 training/train.py --config configs/training/example.yaml --output-dir outputs/pipeline/gloo
ATOMBIT_SYNTHETIC_TEST=1 python -m unittest -v tests.test_training_workflow
```

These tests compare resumed parameters and Adam state, check two-rank evaluation metrics and exercise offline worker loading with gradient accumulation. They test the pipeline on small fixtures. They do not measure real-data accuracy or accelerator throughput.
