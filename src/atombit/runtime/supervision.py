"""Per-domain energy conventions, global SUM gradients and masked reporting."""
import math

import torch
import torch.distributed as dist

from ..data import collate_graphs
from ..prediction import predict
from .bucket_training import LossSpec


def loss_spec(d, stats, weights=None):
    values = dict(d.get("loss", {}))
    for key in d["targets"]:
        values.setdefault(key, 1.)
    if weights:
        for key, short in (("energy","energy"), ("forces","force"), ("stress","stress")):
            override = d["head"] + "_" + short
            if override in weights:
                if key not in d["targets"]:
                    raise ValueError(f"disabled target for {override}")
                values[key] = weights[override]
    if not any(values.values()):
        raise ValueError("at least one nonzero loss weight required per head")
    scale = d.get("stress_scale", 1.)
    if scale == "rms":
        scale = stats["stress_rms"]
    return LossSpec(values.get("energy", 0.), values.get("forces", 0.), values.get("stress", 0.),
                    stats["energy_per_atom_mean"] if d.get("center_energy", False) else 0., scale)


def reduce_gradients(model):
    """Labels already have global denominators. Preserve None for unused parameters."""
    if not dist.is_initialized():
        return
    params = [p for p in model.parameters() if p.requires_grad]
    used = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    active = [p for p, flag in zip(params, used.tolist()) if flag]
    if not active:
        return
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                      for p in active])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for p, g in zip(active, flat.split([p.numel() for p in active])):
        p.grad = g.view_as(p)


def metrics(view, dataset, spec, device, batch_size, rank, world):
    # Partition without padding. Ranks with no samples still join the final SUM.
    totals = torch.zeros(3, 3, dtype=torch.float64, device=device)
    for start in range(rank*batch_size, len(dataset), world*batch_size):
        rows = [dataset[i] for i in range(start, min(start+batch_size, len(dataset)))]
        b = collate_graphs(rows).to(device)
        out = predict(view, b, forces=True, stress=dataset.periodic and bool(b.stress_mask.any()))
        out["energy"] = out["energy"].detach()/b.natoms + spec.energy_shift
        for j, key in enumerate(("energy", "forces", "stress")):
            if out[key] is None:
                continue
            target = b.energy/b.natoms if j == 0 else getattr(b, key)
            err = (out[key].detach()-target)[getattr(b, key+"_mask")].double()
            totals[j, 0] += err.numel()
            totals[j, 1] += err.abs().sum()
            totals[j, 2] += err.square().sum()
    if dist.is_initialized():
        dist.all_reduce(totals)
    result = {}
    for key, (count, absolute, square) in zip(("energy_per_atom","forces","stress"), totals.tolist()):
        if count:
            result[key] = dict(count=int(count), mae=absolute/count, rmse=math.sqrt(square/count))
    return result
