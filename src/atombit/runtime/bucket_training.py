"""Opt-in, per-head, fixed-capacity CUDA graphs for conservative planned models.

Pass CPU GraphBatch objects. Call backward once per head, then synchronize, clip
and step the owning model as usual. Keep the model, device and execution options
fixed for the lifetime of a runner. No data-specific references or I/O here.
"""
from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass, replace

import torch
from torch.nn.functional import pad

from .buckets import BucketPlan
from ..data import GraphBatch
from ..prediction import predict


@dataclass(frozen=True)
class LossSpec:
    energy: float
    force: float
    stress: float = 0.
    energy_shift: float = 0.
    stress_scale: float = 1.

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in vars(self).values()) or self.stress_scale <= 0
                or min(self.energy,self.force,self.stress) < 0):
            raise ValueError("finite nonnegative weights and positive stress_scale required")


def masked_batch(batch: GraphBatch, valid=None):
    """Combine sampler validity with existing component masks before any padding."""
    if batch.pos.device.type != "cpu":
        raise ValueError("pass a CPU GraphBatch")
    if valid is None:
        batch.validate()
        return batch
    keep = torch.as_tensor(valid, device="cpu")
    if keep.dtype != torch.bool or keep.shape != (batch.num_graphs,):
        raise ValueError("valid must contain one boolean per structure")
    return replace(batch, energy_mask=batch.energy_mask & keep,
                   forces_mask=batch.forces_mask & keep[batch.batch,None],
                   stress_mask=batch.stress_mask & keep[:,None,None])


def padded_batch(b: GraphBatch, capacity, cutoff):
    """Reserve two extra isolated nodes even at exact capacity.

    All surplus edges go between those nodes at a finite distance beyond
    cutoff. No sentinel touches a real endpoint or contributes to any loss.
    """
    n,e = capacity
    count = n+2-len(b.z)
    extra = e-b.edge_index.shape[1]
    if count < 2 or extra < 0 or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("invalid capacity or cutoff")
    pos = pad(b.pos,(0,0,0,count))
    pos[-1,0] = cutoff+1.
    pairs = b.edge_index.new_empty((2,extra))
    pairs[0].fill_(n)
    pairs[1].fill_(n+1)
    return replace(b, num_graphs=b.num_graphs+1, cell_edge_counts=None,
                   z=pad(b.z,(0,count),value=int(b.z[0])), pos=pos,
                   edge_index=torch.cat((b.edge_index,pairs),dim=1),
                   shifts_int=pad(b.shifts_int,(0,0,0,extra)),
                   cell=torch.cat((b.cell,torch.eye(3,dtype=b.cell.dtype)[None])),
                   has_cell=pad(b.has_cell,(0,1),value=True),
                   batch=pad(b.batch,(0,count),value=b.num_graphs),
                   natoms=pad(b.natoms,(0,1),value=count),
                   energy=pad(b.energy,(0,1)), forces=pad(b.forces,(0,0,0,count)),
                   stress=pad(b.stress,(0,0,0,0,0,1)),
                   energy_mask=pad(b.energy_mask,(0,1)),
                   forces_mask=pad(b.forces_mask,(0,0,0,count)),
                   stress_mask=pad(b.stress_mask,(0,0,0,0,0,1)),
                   sample_ids=b.sample_ids+[None], group_ids=b.group_ids+[None],
                   comparison_group_ids=b.comparison_group_ids+[None],
                   identities=b.identities+[{}], provenance=b.provenance+[{}])


def denominators(b):
    return tuple(int(m.sum()) for m in (b.energy_mask,b.forces_mask,b.stress_mask))


def weighted_loss(p, b, spec, totals):
    def mse(error, mask, k):
        return error.masked_fill(~mask,0).square().sum()/totals[k].clamp_min(1)
    e = (p["energy"]+spec.energy_shift*b.natoms-b.energy)/b.natoms
    loss = spec.energy*mse(e,b.energy_mask,0)
    loss = loss + spec.force*mse(p["forces"]-b.forces,b.forces_mask,1)
    if spec.stress:
        loss = loss + spec.stress*mse((p["stress"]-b.stress)/spec.stress_scale,b.stress_mask,2)
    return loss


def _prediction(model, b, volume):
    # Host validation, fixed layout and nondegenerate volume are checked before capture.
    geo = copy.copy(b)
    pos = b.pos.detach().clone().requires_grad_()
    geo.pos = pos
    inputs = [pos]
    if volume is not None:
        deformation = pos.new_zeros((b.num_graphs,3,3),requires_grad=True)
        strain = 0.5*(deformation+deformation.transpose(-1,-2))
        geo.pos = pos + torch.bmm(pos[:,None,:],strain[b.batch]).squeeze(1)
        geo.cell = b.cell + torch.bmm(b.cell,strain)
        inputs.append(deformation)
    energy = model(geo).reshape(b.num_graphs)
    deriv = torch.autograd.grad(energy.sum(),inputs,create_graph=True)
    result = {"energy":energy,"forces":-deriv[0]}
    if volume is not None:
        result["stress"] = deriv[1]/volume[:,None,None]
    for value in result.values():
        torch._assert_async(torch.isfinite(value).all(),"nonfinite prediction")
    return result


class _Replay:
    """One private graph pool. Copies outputs and gradients before any later replay."""
    def __init__(self, model, params, spec, cpu, totals, device):
        self.batch = cpu.to(device)
        self.totals = totals.to(device)
        self.vol = torch.linalg.det(self.batch.cell).abs() if spec.stress else None
        def body():
            pred = _prediction(model,self.batch,self.vol)
            loss = weighted_loss(pred,self.batch,spec,self.totals)
            grads = torch.autograd.grad(loss,params,allow_unused=True)
            return {k:v.detach() for k,v in pred.items()}, loss.detach(), grads
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                body()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.pred,self.loss,self.grads = body()

    def run(self, cpu, totals, params, n):
        for key,value in vars(cpu).items():
            if torch.is_tensor(value):
                getattr(self.batch,key).copy_(value,non_blocking=True)
        self.totals.copy_(totals,non_blocking=True)
        if self.vol is not None:
            self.vol.copy_(torch.linalg.det(self.batch.cell).abs())
            torch._assert_async((self.vol>1e-12).all() & torch.isfinite(self.vol).all(),"bad cell")
        self.graph.replay()
        # Do not bind p.grad to a private pool. Another head may have accumulated already.
        dest,src,accum,updates = [],[],[],[]
        for p,g in zip(params,self.grads):
            if g is None:
                continue
            if p.grad is None:
                p.grad = torch.empty_like(g)
                dest.append(p.grad)
                src.append(g)
            else:
                accum.append(p.grad)
                updates.append(g)
        if dest:
            torch._foreach_copy_(dest,src)
        if accum:
            torch._foreach_add_(accum,updates)
        values = {k:(v[:n] if k=="forces" else v[:-1]).clone() for k,v in self.pred.items()}
        return values,self.loss.clone()


class BucketTrainer:
    """One immutable model/head/loss signature. Cache local to this process.

    Passing plan=None selects the ordinary path. No optimizer or communication
    is captured. All local calls must use the same stream and model storage.
    compact=True pads all eligible batches to one common shape per head,
    trading extra computation for fewer persistent graph pools. The original
    plan still controls eligibility, including for non-nested rectangles.
    """
    def __init__(self, model, loss: LossSpec, plan: BucketPlan | None = None, *, max_graphs=2,
                 compact: bool = False):
        cfg = model.cfg
        if cfg.layers is None or cfg.use_direct_force or cfg.use_les or cfg.use_zbl:
            raise ValueError("requires a conservative planned model without LES/ZBL")
        if type(max_graphs) is not int or max_graphs < 0:
            raise ValueError("max_graphs must be nonnegative")
        if type(compact) is not bool:
            raise ValueError("compact must be a boolean")
        self.common_capacity = (tuple(map(max, zip(*plan.capacities)))
                                if compact and plan is not None else None)
        self.model,self.loss,self.plan = model,loss,plan
        self.device = next(model.parameters()).device
        self.params = tuple(p for p in model.parameters() if p.requires_grad)
        self.max_graphs = max_graphs
        self.cache = {}
        self.stats = Counter()
        self.signature = None

    def clear(self):
        self.cache.clear()
        self.signature = None

    def capacity(self, slots, atoms, edges):
        if self.plan is None or self.max_graphs == 0:
            return None
        cap = self.plan.select(slots, atoms, edges)
        if cap is None:
            return None
        cap = self.common_capacity or cap
        if cap not in self.cache and len(self.cache) >= self.max_graphs:
            return None
        return cap

    def backward(self, batch, *, valid=None, totals=None):
        """Accumulate masked gradients and return unpadded predictions and loss.

        totals is (valid energies, force components, stress components). Use the
        same global totals on every rank when summing gradients across ranks.
        """
        if not self.model.training or not torch.is_grad_enabled():
            raise ValueError("requires training mode and enabled gradients")
        cpu = masked_batch(batch,valid)
        if self.loss.stress and (not bool(cpu.has_cell.all()) or
                                 bool((torch.linalg.det(cpu.cell).abs()<=1e-12).any())):
            raise ValueError("stress requires valid periodic cells")
        den = torch.as_tensor(denominators(cpu) if totals is None else totals,device="cpu")
        if den.shape!=(3,) or den.dtype not in (torch.int32,torch.int64) or bool((den<0).any()):
            raise ValueError("totals must contain three nonnegative integer counts")
        n = len(cpu.z)
        cap = self.capacity(cpu.num_graphs,n,cpu.edge_index.shape[1])
        if (cap is None or self.device.type!="cuda" or cpu.pos.dtype!=torch.float32
                or torch.is_autocast_enabled("cuda") or torch.are_deterministic_algorithms_enabled()):
            self.stats["fallback"] += 1
            b = cpu.to(self.device)
            pred = predict(self.model,b,forces=True,stress=bool(self.loss.stress),create_graph=True)
            loss = weighted_loss(pred,b,self.loss,den.to(self.device))
            loss.backward()
            return {k:v.detach() for k,v in pred.items() if k in ("energy","forces","stress")
                    and v is not None},loss.detach()

        with torch.cuda.device(self.device):
            sig = (torch.cuda.current_stream().cuda_stream,
                   tuple((p.data_ptr(),p.requires_grad) for p in self.model.parameters()),
                   tuple(b.data_ptr() for b in self.model.buffers()))
            if self.signature is not None and self.signature!=sig:
                raise RuntimeError("model storage or stream changed, rebuild BucketTrainer")
            self.signature = sig
            padded = padded_batch(cpu,cap,self.model.cfg.cutoff)
            if cap not in self.cache:
                self.cache[cap] = _Replay(self.model,self.params,self.loss,padded,den,self.device)
                self.stats["capture"] += 1
            else:
                self.stats["hit"] += 1
            return self.cache[cap].run(padded,den,self.params,n)
