"""One FP32 update on two synthetic batches, using the current two-head model."""
from pathlib import Path

import torch

from atombit import AtomBitConfig
from atombit.data import collate_graphs
from atombit.multihead import MultiHeadAtomBit
from atombit.runtime.bucket_training import BucketTrainer, LossSpec
from make_example import pair


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    cfg = AtomBitConfig.from_yaml(root / "configs/spice-omc/default.yaml")
    model = MultiHeadAtomBit(cfg).float().train()
    # Synthetic labels have zero elemental and per-atom offsets.
    batches = {
        "spice": collate_graphs([pair(0.85)]),
        "omc": collate_graphs([pair(1.2, periodic=True)]),
    }
    losses = {
        "spice": LossSpec(energy=1., force=1.),
        "omc": LossSpec(energy=1., force=1., stress=1., stress_scale=0.001),
    }
    # plan=None uses eager execution. Each backward adds to the shared gradients.
    runners = {
        head: BucketTrainer(model.for_head(head), losses[head], plan=None)
        for head in model.HEADS
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    for head, runner in runners.items():
        _, loss = runner.backward(batches[head])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite {head} loss")
        print(f"{head} loss: {loss.item():.6g}")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    print("Completed one shared optimizer update.")


if __name__ == "__main__":
    main()
