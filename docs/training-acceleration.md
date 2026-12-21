# Training acceleration

The model operators and the training runtime can be enabled independently. The examples below use the Python API. Begin with a planned model in training mode on its final device. The default training CLI does not create graph runners.

## Model operators

```python
import torch
from atombit import AtomBitConfig
from atombit.multihead import MultiHeadAtomBit
from atombit.model_ops.fusion import configure

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = AtomBitConfig.from_yaml("configs/spice-omc/no-ffn.yaml")
model = MultiHeadAtomBit(cfg).float().to(device).train()
configure(model, "BF")
```

This constructs a fresh model. Load an existing state dict strictly on the owner if resuming. Alternatively set `ATOMBIT_TRAIN_FUSION=BF` before construction. Use `off` for the reference implementation. Configure before capture and rebuild the runners after changing modes.

| Mode | Computation |
| --- | --- |
| auto | Gate projection, fused aggregation and derivatives where eligible, packed edge products for other compatible paths |
| B | Fused edge projection for the Gate input |
| F | Fused gated edge aggregation with first and mixed second derivatives for force and stress training |
| BF | B and F together |
| C, BC | Forward aggregation with PyTorch derivatives, optionally with B |
| T, BT | Experimental packed edge multiplication, optionally with B |

The cached training recipe accepts `acceleration.model_fusion: auto`. The [checkpoint predictor](../inference/README.md#your-own-checkpoint) opts into the same kernels during evaluation. Both use native PyTorch for unsupported groups. The fixed epoch 60 inference adapter remains separate.

The Triton fast path targets CUDA FP32, compute capability 9.0 or 12.0 and TF32 disabled. It accepts 1–256 channels per eligible group and 1–17 input/output angular components. These are dispatch limits. Wider and higher-order layouts remain available through PyTorch. The original 64-channel, five-input-component gain kernel is retained for small outputs. Other packed layouts use masked channel tiles with the actual width for normalization. Gate projections preserve endpoint order and square pseudo projections. Different layouts may incur fresh compilation. Check speed on your target workload.

Autocast, strict deterministic algorithms and compiled model paths bypass these kernels. A missing Triton installation causes native dispatch. Recognized compilation and resource-limit errors warn and fall back. Execution errors and CUDA memory exhaustion propagate. The CPU path requires no Triton installation. To compare small GPU derivatives with the native path run `ATOMBIT_TEST_CUDA=1 python -m unittest -v tests.test_generic_cuda` on a supported Linux CUDA installation.

## Shape planning

Count atoms and directed edges including periodic images for every graph. Create a CSV with columns `atoms,edges` or an integer N×2 NumPy file. Plan each head separately using its local batch size and sampler order.

```sh
python -m atombit.runtime.buckets counts.csv --local-batch 16 --world 4 --buckets 1 2 --coverage 0.99
```

This simulates padding and coverage without reading coordinates. Use `--balance` only if your sampler applies the same sharding. For a custom sampler fit the actual per-batch counts. Each pair supplied to `BucketPlan` specifies the maximum number of atoms and edges in a whole local batch. Choose a graph budget for the available memory.

## One training step

```python
from atombit.runtime.buckets import BucketPlan
from atombit.runtime.bucket_training import BucketTrainer, LossSpec

# Illustrative single-GPU capacities and weights. Fit these to your data.
plan = BucketPlan(slots=16, capacities=[(546, 11560), (653, 15804)])
loss = LossSpec(energy=1.0, force=1.0)
spice = BucketTrainer(model.for_head("spice"), loss, plan, compact=False)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

def train_step(cpu_batch):
    optimizer.zero_grad(set_to_none=True)
    predictions, value = spice.backward(cpu_batch)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return value.detach(), spice.stats.copy()
```

Pass a labeled CPU `GraphBatch` from `collate_graphs`. The runner already computes gradients. The loss uses per-atom energy MSE and component-wise force MSE. Set `energy_shift` in eV/atom to restore any reference offset before subtraction. For stress supervision set a positive stress weight and the appropriate `stress_scale` on periodic batches.

- For a single-head model pass the model itself. For two heads, create another runner for `model.for_head("omc")` with its own plan and loss. Call both backward methods before clipping and stepping the shared optimizer.
- For multiple ranks pass `totals=(energy_count, force_component_count, stress_component_count)` summed across ranks for each head after masking. Sum parameter gradients across ranks before clipping. The runner handles neither communication nor optimizer updates. Pass a boolean `valid` vector for repeated sampler slots.
- The runner supports conservative planned models without direct force, LES or ZBL. Keep the stream, model storage, loss, mode and plan fixed. Use `plan=None` for eager execution. CPU, oversized and unmatched batches fall back to eager processing. The counters in `runner.stats` report captures, hits and fallbacks.
- Standard mode captures up to two shapes per head by default. `compact=True` shares one maximum capacity per head. It saves graph pool memory at the cost of extra padding. The reference runs used `PYTORCH_ALLOC_CONF=expandable_segments:True` before process startup.

## Scope of the measurements

In a 64-step FP32 benchmark on H100 80 GB, each rank processed 16 SPICE and 2 OMC structures per step. Standard BF replay averaged 114.9 ms on one GPU and 119.9 ms on four GPUs after capture. B eager averaged 251.6 and 252.6 ms respectively. Each step restored the same epoch-60 weights and optimizer state. The timing includes collation, transfer, derivatives, gradient synchronization, clipping and Adam. It excludes dataset loading, state restoration and initial compilation. These measurements cover training steps only. Refit the buckets and measure again for a different workload.
