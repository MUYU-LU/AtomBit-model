"""FP32 single-head and shared-backbone training on prepared graphs."""
import json
import math
import os
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from .. import AtomBit
from ..datasets.cache import CachedGraphs, open_cache, encode, digest
from ..datasets.config import only, positive, recipe
from ..datasets.loader import make_loader, plan_for
from ..datasets.sampler import GlobalBatches
from ..model_ops.fusion import configure
from ..multihead import MultiHeadAtomBit
from .bucket_training import BucketTrainer
from .supervision import loss_spec, metrics, reduce_gradients


def phases(cfg, stats, epoch_steps):
    t = cfg["training"]
    if "two_stage" in t:
        opts = t["two_stage"]
        total = t["epochs"] * epoch_steps
        if total < 2:
            raise ValueError("two_stage needs at least two optimizer updates")
        split = min(total - 1, max(1, math.floor(total * opts["force_fraction"] + 0.5)))
        initial = {n: loss_spec(d, stats[n]) for n, d in cfg["datasets"].items()}
        late = {n: replace(s, energy=s.energy * opts["energy_multiplier"])
                for n, s in initial.items()}
        # Only the loss changes here. Both intervals share the global LR clock.
        return [(0, split, t["lr"], 0., initial), (split, total, t["lr"], 0., late)]
    if "phases" in t:
        if "lr" in t or "epochs" in t:
            raise ValueError("choose phases or epochs/lr")
        plan = t["phases"]
    else:
        plan = [dict(epochs=[1, t["epochs"]], lr=t["lr"])]
    if not plan:
        raise ValueError("empty training schedule")
    result = []
    previous = 0
    keys = {d["head"]+"_"+key for d in cfg["datasets"].values()
            for key in ("energy","force","stress")}
    for p in plan:
        only(p, "epochs lr final_lr schedule weights")
        first, last = map(positive, p["epochs"])
        if first != previous+1 or last < first:
            raise ValueError("phase epochs must be contiguous, beginning at 1")
        schedule = p.get("schedule", "constant")
        if schedule not in ("constant","cosine_per_step") or (
                schedule == "constant" and "final_lr" in p):
            raise ValueError("use constant or cosine_per_step with optional final_lr")
        lr = float(p["lr"])
        end = float(p.get("final_lr", 0.)) if schedule == "cosine_per_step" else lr
        if not (0 < lr < math.inf and 0 <= end < math.inf):
            raise ValueError("invalid learning rate")
        if set(p.get("weights", {})) - keys:
            raise ValueError("unknown phase loss weight")
        specs = {n: loss_spec(d, stats[n], p.get("weights")) for n, d in cfg["datasets"].items()}
        result.append((previous*epoch_steps, last*epoch_steps, lr, end, specs))
        previous = last
    return result


def cosine_lr(initial, final, completed, length):
    """Rate after 'completed' updates. The first update uses the initial rate."""
    return final + (initial - final) * 0.5 * (1 + math.cos(math.pi * completed / length))


def _start_window(device):
    # Other ranks must not time rank zero's checkpoint writes.
    if dist.is_initialized():
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def _training_cost(device, world, started, steps):
    # Synchronize only at reporting boundaries. Validation and checkpoint I/O
    # are outside the measurement. Account for the slowest and largest rank.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    if world > 1:
        values = torch.tensor([elapsed, peak], device=device, dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        elapsed, peak = values.tolist()
    return dict(steps=steps, world_size=world, seconds=elapsed, ms_per_step=1000 * elapsed / steps,
                gpu_hours=world * elapsed / 3600 if device.type == "cuda" else None,
                peak_allocated_bytes=int(peak) if device.type == "cuda" else None)


def _contract(cfg, model, manifest):
    domains = [{k: v for k, v in d.items() if k not in ("format","splits","e0")} | {"name": n}
               for n, d in cfg["datasets"].items()]
    schedule = {k: v for k, v in cfg["training"].items()
                if k not in ("device", "grad_accum", "save_every_steps")}
    return json.loads(encode(dict(version=1, manifest=manifest["identity"], model=model.to_dict(),
                                  domains=domains, sampling=cfg["sampling"], training=schedule)))


def _setup(cfg, model, manifest, device, checkpoint):
    torch.manual_seed(cfg["training"].get("seed", 123))
    dual = len(cfg["datasets"]) == 2
    net = (MultiHeadAtomBit(model) if dual else AtomBit(model)).float()
    for name, d in cfg["datasets"].items():
        scale = d.get("force_scale", 1.)
        scale = manifest["stats"][name]["force_rms"] if scale == "rms" else float(scale)
        if not 0 < scale < math.inf:
            raise ValueError(f"{name}: invalid force scale")
        transform = net.omc_scale_shift if dual and d["head"] == "omc" else net.scale_shift
        transform.std.fill_(scale)
    contract = _contract(cfg, model, manifest)
    state = {}
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        saved = state.get("contract")
        if saved and "source_formats" not in state:
            # v1 snapshots predate inference-only external references. No
            # training value changes when a missing reference is supplied.
            updated = {d["name"]: d for d in contract["domains"]}
            saved = {**saved, "domains": [
                {**d, "source_e0": updated[d["name"]]["source_e0"]}
                if "source_e0" not in d and "source_e0" in updated.get(d["name"], {}) else d
                for d in saved["domains"]]}
        if saved != contract:
            raise ValueError("checkpoint mismatch: check cache, architecture, sampling and loss schedule")
        net.load_state_dict(state["model"], strict=True)
    configure(net, cfg["acceleration"].get("model_fusion", "off"))
    return net.to(device), contract, state


def _view(net, d):
    return net.for_head(d["head"]) if isinstance(net, MultiHeadAtomBit) else net


def _report(net, cfg, manifest, specs, split, device, rank, world):
    net.eval()
    report = {}
    for name, d in cfg["datasets"].items():
        if split in manifest["files"][name]:
            data = CachedGraphs(cfg["cache"]["directory"], manifest, name, split)
            size = max(1, d["global_batch_size"]//(world*cfg["training"].get("grad_accum", 1)))
            report[name] = metrics(_view(net, d), data, specs[name], device, size, rank, world)
    net.train()
    return report


def _save(folder, net, optimizer, contract, manifest, record, supervised):
    tmp = folder / "last.pt.tmp"
    torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                    contract=contract, stats=manifest["stats"], step=record["step"],
                    source_formats={n: s["format"] for n,s in manifest["sources"].items()},
                    energy_supervised=supervised,
                    graph=manifest["contract"]["graph"]), tmp)
    tmp.replace(folder / "last.pt")
    with (folder/"metrics.jsonl").open("a", encoding="utf8") as log:
        print(json.dumps(record, allow_nan=False), file=log)
    print(json.dumps(record), flush=True)


def _train(cfg, manifest, net, contract, state, device, rank, world, folder, limit):
    t, acc = cfg["training"], cfg["acceleration"]
    start = state.get("step", 0)
    accumulation = positive(t.get("grad_accum", 1))
    clip = float(t.get("clip_grad_norm", 1.))
    if not 0 < clip < math.inf:
        raise ValueError("invalid clip_grad_norm")
    sets = {n: CachedGraphs(cfg["cache"]["directory"], manifest, n, "train") for n in cfg["datasets"]}
    ref = cfg["sampling"]["epoch_reference"]
    epoch_steps = math.ceil(len(sets[ref])/cfg["datasets"][ref]["global_batch_size"])
    plan = phases(cfg, manifest["stats"], epoch_steps)
    supervised = {n: any(begin < start and specs[n].energy > 0
                         for begin, _, _, _, specs in plan) for n in sets}
    supervised.update(state.get("energy_supervised", {}))
    stop = plan[-1][1] if limit is None else min(positive(limit), plan[-1][1])
    if start >= stop:
        raise ValueError("no updates left at requested stop")
    interval = positive(t.get("save_every_steps", epoch_steps))
    optimizer = torch.optim.Adam(net.parameters(), lr=plan[0][2], weight_decay=float(t.get("weight_decay", 0.)))
    if state:
        optimizer.load_state_dict(state["optimizer"])
    shapes, streams = {}, {}
    for name, d in cfg["datasets"].items():
        sampler = GlobalBatches(sets[name].index, d["global_batch_size"], d["seed"],
                                rank=rank, world=world, accumulation=accumulation,
                                shuffle=cfg["sampling"]["shuffle"], start=start, stop=stop)
        shapes[name] = plan_for(sets[name], sampler, acc)
        streams[name] = iter(make_loader(sets[name], sampler, cfg["loader"]))
    net.train()
    two_stage = "two_stage" in t
    total = plan[-1][1]
    parameters = sum(p.numel() for p in net.parameters())
    for begin, end, lr, final, specs in plan:
        if start >= end or begin >= stop:
            continue
        window_begin = max(start, begin)
        started = _start_window(device)
        runners = {n: BucketTrainer(_view(net, d), specs[n], shapes[n],
                                    max_graphs=acc.get("buckets", 2), compact=acc.get("compact", False))
                   for n, d in cfg["datasets"].items()}
        for i in range(max(start, begin), min(stop, end)):
            rate = (cosine_lr(lr, 0., i, total) if two_stage
                    else cosine_lr(lr, final, i - begin, end - begin))
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            for name, runner in runners.items():
                for _ in range(accumulation):
                    entry = next(streams[name])
                    if not any(w and n for w, n in zip(
                            (runner.loss.energy, runner.loss.force, runner.loss.stress), entry.totals)):
                        raise ValueError(f"{name}: no supervised labels in global batch {i}")
                    _, local = runner.backward(entry.batch, totals=entry.totals)
                    if runner.loss.energy and entry.totals[0]:
                        supervised[name] = True
                    loss += local
            reduce_gradients(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
            optimizer.step()
            step = i+1
            if step % epoch_steps == 0 or step % interval == 0 or step == stop or (two_stage and step == end):
                cost = _training_cost(device, world, started, step - window_begin)
                if two_stage:
                    optimizer.param_groups[0]["lr"] = cosine_lr(lr, 0., step, total)
                if world > 1:
                    dist.all_reduce(loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite training loss")
                val = (_report(net, cfg, manifest, specs, "validation", device, rank, world)
                       if step % epoch_steps == 0 else None)
                if rank == 0:
                    record = dict(step=step, epoch=step/epoch_steps, lr=rate, last_batch_loss=loss.item(),
                                  training_cost=cost, parameters=parameters,
                                  loss_weights={n: dict(energy=s.energy, forces=s.force, stress=s.stress)
                                                for n, s in specs.items()},
                                  validation=val, rank0_phase_runtime={n: r.stats for n,r in runners.items()})
                    if two_stage:
                        record.update(stage="force" if begin == 0 else "energy",
                                      next_lr=optimizer.param_groups[0]["lr"])
                    _save(folder, net, optimizer, contract, manifest, record, supervised)
                if step < min(stop, end):
                    window_begin, started = step, _start_window(device)
        for runner in runners.values():
            runner.clear()


def run(config, *, checkpoint=None, split=None, output_dir=None, max_steps=None):
    cfg, model = recipe(config)
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    kind = cfg["training"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if kind not in ("cpu", "cuda"):
        raise ValueError("set device to cpu or cuda, use LOCAL_RANK to select GPU")
    device = torch.device(kind)
    if kind == "cuda":
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0)))
        torch.backends.cuda.matmul.allow_tf32 = False
    if world > 1:
        dist.init_process_group("nccl" if kind == "cuda" else "gloo", timeout=timedelta(hours=2))
    try:
        manifest = open_cache(cfg, model, verify=rank==0, check_sources=rank==0)
        net, contract, state = _setup(cfg, model, manifest, device, checkpoint)
        if world > 1:
            inputs = [None]*world
            execution = (cfg["training"], cfg["acceleration"], split, max_steps,
                         digest(Path(checkpoint)) if checkpoint else None)
            dist.all_gather_object(inputs, (contract, execution))
            if any(x != inputs[0] for x in inputs):
                raise ValueError("inconsistent configuration or checkpoint across ranks")
            for tensor in net.state_dict().values():
                dist.broadcast(tensor, src=0)
        if split:
            if not checkpoint:
                raise ValueError("evaluation requires a checkpoint")
            # Evaluation uses shifts and scales only. Do not infer the number
            # of training updates from a dummy one-step epoch.
            if "two_stage" in cfg["training"]:
                specs = {n: loss_spec(d, manifest["stats"][n]) for n, d in cfg["datasets"].items()}
            else:
                specs = phases(cfg, manifest["stats"], 1)[0][4]
            report = _report(net, cfg, manifest, specs, split, device, rank, world)
            if not report:
                raise ValueError(f"no {split} data")
            if rank == 0:
                print(json.dumps(dict(step=state["step"], split=split, metrics=report), allow_nan=False))
            return report
        folder = Path(output_dir or cfg["output_dir"]).resolve()
        if rank == 0:
            resume_here = checkpoint and Path(checkpoint).resolve() == folder/"last.pt"
            folder.mkdir(parents=True, exist_ok=bool(resume_here))
        _train(cfg, manifest, net, contract, state, device, rank, world, folder, max_steps)
    finally:
        if world > 1:
            dist.destroy_process_group()
