"""Executable static plans in the orthonormal 2l+1 component STF basis."""
import math
import os
from collections import Counter
from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F

from .coupling_plan import SCALAR, VECTOR, natural
from .internal_lmax4 import cg as checked_cg
from .parity import state_name as name
from .parity_extensions import PathRadial
from .readout import build_mlp_readout
from .tensor_ops import scatter_add


def cg(a, b, c):
    if max(a,b,c) <= 4:
        return checked_cg(a,b,c)
    # Same convention as tools/m109_generate.py. Load only at construction.
    try:
        from e3nn.o3 import wigner_3j
    except ImportError as exc:
        raise ValueError("l > 4 requires e3nn. Install this package with its dependencies.") from exc
    matrix = wigner_3j(a,b,c,dtype=torch.float64,device="cpu")
    return matrix.permute(2,0,1).contiguous()*math.sqrt(2*c+1)


def project(a, b):
    return nn.Identity() if a == b else nn.Linear(a, b, bias=False)


def dims(route):
    return tuple(t[0] for t in route)


class AngularBasis(nn.Module):
    """One shared STF recursion per graph, independent of radial channels."""
    def __init__(self, orders):
        super().__init__()
        self.orders = tuple(sorted(orders))
        self.maximum = max(orders, default=0)
        for l in range(2, self.maximum+1):
            self.register_buffer(f"raise_{l}", cg(l-1, 1, l), persistent=False)

    def forward(self, direction):
        basis = {}
        if 0 in self.orders:
            basis[0] = direction.new_ones((direction.shape[0], 1))
        current = direction
        for l in range(1, self.maximum+1):
            if l > 1:
                current = torch.einsum("oij,ei,ej->eo", getattr(self, f"raise_{l}").to(direction),
                                       current, direction)
            if l in self.orders:
                basis[l] = current
        return basis


class GeometryInit(nn.Module):
    """Channel-specific invariant amplitudes times natural-parity STF features."""
    def __init__(self, cfg, types, update):
        super().__init__()
        self.keys = tuple(t for t in types if t != SCALAR or update)
        self.widths = tuple(types[t] for t in self.keys)
        self.degree = cfg.preembedding_degree
        if self.keys:
            h = cfg.hidden_dim
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg.geometric_preembedding_seed)
                self.amplitudes = nn.Sequential(nn.Linear(cfg.num_rbf+2*h, h), nn.SiLU(),
                                                nn.Linear(h, sum(self.widths)))
                self.mix = nn.ModuleList(nn.Linear(w, w, bias=False) for w in self.widths)

    def forward(self, h, center, nbr, raw, env, angles, scale):
        states = {SCALAR: h[:, None, :]}
        if self.keys:
            amp = self.amplitudes(torch.cat((raw, h[center], h[nbr]), -1)) * env[:, None]
            parts = amp.split(self.widths, dim=-1)
            for i, mix in enumerate(self.mix):
                t = self.keys[i]
                msg = angles[t[0]][:, :, None] * parts[i][:, None, :]
                value = scatter_add(msg, center, dim_size=h.shape[0])
                if self.degree:
                    value = value * scale[:, None, None]
                delta = mix(value)
                states[t] = states[t] + delta if t == SCALAR else delta
        return states


class PackedNorm(nn.Module):
    def __init__(self, plan, cfg):
        super().__init__()
        self.joint = plan.joint
        self.used = plan.normalized
        self.stats = tuple(plan.inputs) if self.joint and self.used else self.used
        self.gamma = nn.ParameterDict({name(t): nn.Parameter(torch.ones(plan.inputs[t]))
                                       for t in self.used})
        if SCALAR in self.used:
            self.beta = nn.Parameter(torch.zeros(plan.inputs[SCALAR]))
        self.fp64 = cfg.norm_fp64
        self.eps = plan.joint_eps if plan.joint else (1e-5 if cfg.norm_unified_eps else 1e-6)

    def forward(self, h):
        centered, powers = {}, {}
        for t in self.stats:
            x = h[t].double() if self.fp64 else h[t]
            if t == SCALAR:
                x = x - x.mean(-1, keepdim=True)
            centered[t] = x
            powers[t] = x.square().mean((1, 2), keepdim=True)
        if self.joint and self.used:
            shared = torch.rsqrt(sum(powers.values()) / len(self.stats) + self.eps)
        out = {}
        for t in self.used:
            if self.joint:
                scale = shared
            else:
                scale = torch.rsqrt(powers[t]*(2*t[0]+1) + (1e-5 if t == SCALAR else self.eps))
            y = centered[t] * scale * self.gamma[name(t)]
            out[t] = (y+self.beta if t == SCALAR else y).to(h[t].dtype)
        return out


class Gate(nn.Module):
    fuse_in_eval = False
    fuse_projection = False

    def __init__(self, plan, cfg, sizes):
        super().__init__()
        self.types = plan.gates
        self.sizes = sizes
        width = cfg.hidden_dim
        self.features = 2*sum(plan.inputs[t] for t in self.types)
        self.radial = nn.Sequential(nn.Linear(cfg.num_rbf, width), nn.SiLU(),
                                    nn.Linear(width, self.features))
        self.head = nn.Sequential(nn.Linear(self.features, width, bias=False), nn.SiLU(),
                                  nn.Linear(width, sum(sizes), bias=False))
        nn.init.zeros_(self.head[-1].weight)

    def forward(self, h, angles, center, nbr, raw):
        if (self.fuse_projection and (self.training or self.fuse_in_eval) and not torch.compiler.is_compiling()
                and self.types):
            from .model_ops.fusion import project_gate
            z = project_gate(tuple(h[t] for t in self.types),
                             tuple(angles[t[0]] for t in self.types), center, nbr,
                             tuple(natural(t[0]) != t for t in self.types))
            if z is not None:
                return torch.sigmoid(self.head(z*self.radial(raw))).split(self.sizes, -1)
        parts = []
        for idx in (center, nbr):
            for t in self.types:
                x = torch.einsum("em,emc->ec", angles[t[0]], h[t][idx])
                parts.append(x if natural(t[0]) == t else x.square())
        z = torch.cat(parts, dim=-1)
        return torch.sigmoid(self.head(z*self.radial(raw))).split(self.sizes, -1)


class BinaryProducts(nn.Module):
    """Shared CG maps, no learned mixing of magnetic components."""
    def __init__(self, routes):
        super().__init__()
        for key in dict.fromkeys(dims(r) for r in routes):
            self.register_buffer("cg_%d_%d_%d" % key, cg(*key), persistent=False)

    def matrix(self, key):
        return getattr(self, "cg_%d_%d_%d" % key)

    def forward(self, key, x, y):
        # Both inputs have already been explicitly adapted to the output width.
        if x.shape[-1] != y.shape[-1]:
            raise ValueError("channel mismatch at tensor product")
        if key[0] == 0 or key[1] == 0:
            return x*y  # only the single spatial scalar component expands
        mat = self.matrix(key).to(x)
        return torch.einsum("oij,nic,njc->noc", mat, x, y)


class EdgeGroup(nn.Module):
    """Contract a whole output type without expanding Y_l over feature channels."""
    fuse_in_eval = False
    fast_product = False
    def __init__(self, indices, keys, kernel):
        super().__init__()
        self.indices = indices
        self.keys = tuple(keys[i] for i in indices)
        self.orders = tuple(dict.fromkeys(b for _, b, _ in self.keys))
        self.dout = 2*self.keys[0][2]+1
        self.din = max(2*a+1 for a,_,_ in self.keys)
        self.pad = tuple(self.din-(2*a+1) for a,_,_ in self.keys)
        self.register_buffer("ids", torch.tensor(indices, dtype=torch.long), persistent=False)
        # Bound the dense angular map for very high ranks or sparse manual plans.
        cols = sum(2*b+1 for b in self.orders)
        self.packed = len(indices)>1 and len(indices)*self.dout*self.din*cols <= 524288
        if not self.packed:
            return
        offsets = {}
        start = 0
        for b in self.orders:
            offsets[b] = start
            start += 2*b+1
        mat = torch.zeros(len(indices), self.dout, self.din, cols, dtype=torch.float64)
        for p,(a,b,c) in enumerate(self.keys):
            # Scalar routes in BinaryProducts use an unscaled identity.
            if not a or not b:
                block = torch.eye(self.dout, dtype=mat.dtype).view(self.dout,2*a+1,2*b+1)
            else:
                block = kernel.matrix((a,b,c))
            mat[p,:,:2*a+1,offsets[b]:offsets[b]+2*b+1] = block
        self.register_buffer("angular", mat.flatten(0,2), persistent=False)

    def forward(self, projected, angles, nbr, kernel):
        if not self.packed:
            rows = [kernel(key, projected[i][nbr],
                           angles[key[1]][:,:,None].expand(-1,-1,projected[i].shape[-1]))
                    for i,key in zip(self.indices,self.keys)]
            return torch.stack(rows,1)
        x, maps = self.packed_inputs(projected, angles)
        gathered = x.index_select(0,nbr)
        if self.fast_product and (self.training or self.fuse_in_eval) and not torch.compiler.is_compiling():
            from .model_ops.edge_product import contract
            return contract(maps, gathered)
        return maps @ gathered

    def packed_inputs(self, projected, angles):
        # Pad on nodes, before gathering neighbours. The path axis stays distinct.
        x = torch.stack([F.pad(projected[i], (0,0,0,p)) if p else projected[i]
                         for i,p in zip(self.indices,self.pad)], 1)
        y = torch.cat([angles[b] for b in self.orders], -1)
        maps = F.linear(y, self.angular.to(y)).view(y.shape[0],len(self.indices),self.dout,self.din)
        return x, maps


class Message(nn.Module):
    fuse_in_eval = False
    fuse_gain = False
    fuse_derivatives = False

    def __init__(self, plan, cfg, kernel):
        super().__init__()
        self.routes = plan.routes[1]
        self.types = plan.available[1]
        self.widths = tuple(plan.widths[z[0]] for _,_,z in self.routes)
        self.keep = plan.fusion != "off"
        self.independent = plan.fusion == "route_gate"
        self.slots = tuple(self.types.index(z) for _,_,z in self.routes)
        self.groups = tuple(tuple(i for i,slot in enumerate(self.slots) if slot == k)
                            for k in range(len(self.types)))
        self.keys = tuple(dims(route) for route in self.routes)
        # Logical angular/radial bases used by architecture inspection.
        self.bases = tuple(dict.fromkeys((y[0],w) for (_,y,_),w in zip(self.routes,self.widths)))
        self.batches = nn.ModuleList(EdgeGroup(g,self.keys,kernel) for g in self.groups)
        by_input = {}
        for i,(x,_,_) in enumerate(self.routes):
            by_input.setdefault(x,[]).append(i)
        self.projections = tuple((x,tuple(ids),tuple(self.widths[i] for i in ids))
                                 for x,ids in by_input.items())
        self.weights = nn.ModuleList(nn.Linear(plan.inputs[x], w, bias=False)
                                     for (x,_,_),w in zip(self.routes,self.widths))
        self.radials = nn.ModuleDict({str(w): project(cfg.hidden_dim,w)
                                      for w in dict.fromkeys(self.widths)})
        self.path = PathRadial(cfg.num_rbf,cfg.hidden_dim,len(self.routes)) if (
            self.routes and plan.radial) else None
        sizes = self.widths if self.independent else tuple(plan.widths[t[0]] for t in self.types)
        self.gate = Gate(plan, cfg, sizes) if plan.gates else None
        self.pre = nn.ModuleList(nn.Linear(plan.widths[t[0]]*(len(group) if self.keep else 1),
                                           plan.widths[t[0]],bias=False)
                                 for t,group in zip(self.types,self.groups))

    def forward(self, h, center, nbr, angles, radial, raw, scale, kernel, capture):
        gates = self.gate(h, angles, center, nbr, raw) if self.gate is not None else ()
        coeff = self.path(raw) if self.path is not None else None
        radial_by_width = {key: op(radial) for key,op in self.radials.items()}
        projected = {}
        for x,ids,widths in self.projections:
            weight = torch.cat([self.weights[i].weight for i in ids],0)
            projected.update(zip(ids,F.linear(h[x],weight).split(widths,-1)))
        a, captured = {}, {}
        fuse = (self.fuse_gain and (self.training or self.fuse_in_eval) and not torch.compiler.is_compiling()
                and not capture and self.keep and not self.independent and bool(gates)
                and coeff is not None and radial.is_cuda)
        for slot,(group,op) in enumerate(zip(self.batches,self.pre)):
            ids = group.indices
            w = self.widths[ids[0]]
            if (fuse and group.packed
                    and not group._forward_hooks and not group._forward_pre_hooks
                    and not group._backward_hooks and not group._backward_pre_hooks):
                from .model_ops.fusion import aggregate
                x, maps = group.packed_inputs(projected, angles)
                path_coeff = coeff.index_select(1, group.ids)
                result = aggregate(x, maps, radial_by_width[str(w)], path_coeff,
                                   gates[slot], center, nbr, derivatives=self.fuse_derivatives)
                if result is not None:
                    density = result.transpose(1, 2).flatten(2)
                    a[self.types[slot]] = op(density * scale[:,None,None])
                    continue
                value = maps @ x.index_select(0, nbr)
            else:
                value = group(projected,angles,nbr,kernel)
            # All these scalars are shared over the spatial components. Combine
            # them before touching the much larger [edges, paths, 2L+1, width].
            gain = radial_by_width[str(w)][:,None,:] / math.sqrt(w)
            if coeff is not None:
                gain = gain * coeff.index_select(1,group.ids)[:,:,None]
            if capture:
                raw_paths = value.detach() * gain.detach()[:,:,None,:]
                captured.update(zip(ids,raw_paths.cpu().unbind(1)))
            if self.keep:
                if gates:
                    gate = torch.stack([gates[i] for i in ids],1) if self.independent else gates[slot][:,None,:]
                    gain = gain * gate
                routed = value * gain[:,:,None,:]
                density = scatter_add(routed,center,dim_size=scale.shape[0]).transpose(1,2).flatten(2)
            else:
                v = (value * gain[:,:,None,:]).sum(1)
                if gates:
                    v = v * gates[slot][:,None,:]
                density = scatter_add(v, center, dim_size=scale.shape[0])
            a[self.types[slot]] = op(density * scale[:,None,None])
        if capture:
            self.path_messages_captured = {i:captured[i] for i in range(len(self.routes))}
        return a


class ProductStage(nn.Module):
    """One binary tree node. Reuse each input projection for a given target width."""
    def __init__(self, plan, k, kernel):
        super().__init__()
        self.operands = plan.tree[k]
        self.routes = plan.routes[k]
        self.keys = tuple(dims(route) for route in self.routes)
        counts = Counter(z for _,_,z in self.routes)
        self.factors = tuple(1/math.sqrt(counts[z]) for _,_,z in self.routes)
        self.adapters = nn.ModuleList()
        self.sources, self.pairs = [], []
        self.weights = nn.ParameterList()
        for x,y,z in self.routes:
            width = product_width(plan,z)
            indices = []
            for order,t in zip(self.operands,(x,y)):
                key = (order,t,width)
                if key not in self.sources:
                    self.sources.append(key)
                    self.adapters.append(project(product_width(plan,t),width))
                indices.append(self.sources.index(key))
            self.pairs.append(tuple(indices))
            self.weights.append(nn.Parameter(torch.randn(width)*0.01))
        # Adapter indices encode the operand order, parity, rank and target width.
        groups = {}
        for i,pair in enumerate(self.pairs):
            groups.setdefault(pair,[]).append(i)
        self.groups = tuple(tuple(ids) for ids in groups.values())
        self.splits = tuple(tuple(2*self.keys[i][2]+1 for i in ids) for ids in self.groups)
        for j,ids in enumerate(self.groups):
            if len(ids)>1:
                mat = torch.cat([kernel.matrix(self.keys[i]) for i in ids],0)
                self.register_buffer(f"packed_{j}", mat.flatten(1), persistent=False)

    def forward(self, cache, kernel):
        values = [op(cache[k][t]) for (k,t,_),op in zip(self.sources,self.adapters)]
        parts = {}
        for j,ids in enumerate(self.groups):
            i = ids[0]
            a,b = self.pairs[i]
            x,y = values[a],values[b]
            if len(ids)==1:
                parts[i] = kernel(self.keys[i],x,y)
            else:
                # Form the channel-wise outer product once for all retained L.
                outer = (x[:,:,None,:]*y[:,None,:,:]).flatten(1,2)
                mat = getattr(self,f"packed_{j}").to(outer)
                joined = F.linear(outer.transpose(1,2),mat).transpose(1,2)
                parts.update(zip(ids,joined.split(self.splits[j],1)))
        out = {}
        for i, weight in enumerate(self.weights):
            route = self.routes[i]
            z = route[2]
            delta = parts[i]*weight*self.factors[i]
            out[z] = out[z]+delta if z in out else delta
        return out


def product_width(plan, t):
    # A product can reach a higher rank than any one density.
    return plan.widths[min(t[0], plan.density)]


class NodeFFN(nn.Module):
    """Second node residual. Every spatial component shares channel weights."""
    def __init__(self, plan, cfg):
        super().__init__()
        widths = plan.outputs
        self.types = (SCALAR,) if plan.eqffn == "scalar" else tuple(widths)
        self.norm = PackedNorm(replace(plan, inputs=widths, joint=True, normalized=self.types), cfg)
        self.up, self.down, self.gates = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        for t in self.types:
            key, w = name(t), widths[t]
            scalar = t == SCALAR
            # Match the extra gate matrix by widening the linear control:
            # 2*w*hidden = (2*w + scalar_width)*(2*w).
            hidden = 2*w + (widths[SCALAR] if not scalar and plan.eqffn == "linear" else 0)
            self.up[key] = nn.Linear(w, hidden, bias=scalar)
            self.down[key] = nn.Linear(hidden, w, bias=scalar)
            nn.init.zeros_(self.down[key].weight)
            if scalar:
                nn.init.zeros_(self.down[key].bias)
        self.nonlinear = plan.eqffn != "linear"
        for t in self.types:
            if t != SCALAR and self.nonlinear:
                self.gates[name(t)] = nn.Linear(widths[SCALAR], 2*widths[t], bias=False)

    def forward(self, states):
        x = self.norm(states)
        out = dict(states)
        for t in self.types:
            key = name(t)
            z = self.up[key](x[t])
            if self.nonlinear:
                if t == SCALAR:
                    z = F.silu(z)
                else:
                    z = z * torch.sigmoid(self.gates[key](x[SCALAR]))
            out[t] = states[t] + self.down[key](z)
        return out


class PlannedBlock(nn.Module):
    def __init__(self, plan, cfg):
        super().__init__()
        self.plan = plan
        self.norm = PackedNorm(plan,cfg)
        self.kernel = BinaryProducts(r for rows in plan.routes.values() for r in rows)
        self.message = Message(plan,cfg,self.kernel)
        self.orders = tuple(k for k in plan.tree if plan.routes[k])
        self.products = nn.ModuleList(ProductStage(plan,k,self.kernel) for k in self.orders)
        self.skip = nn.ModuleDict({name(t): project(plan.inputs[t],w)
                                   for t,w in plan.outputs.items() if t in plan.inputs})
        self.contributions = {t: tuple(k for k,types in plan.available.items() if t in types)
                              for t in plan.outputs}
        self.linear = nn.ParameterDict({name(t): nn.Parameter(torch.ones(product_width(plan,t)))
                                        for t,ks in self.contributions.items() if 1 in ks})
        self.post = nn.ModuleDict({name(t): nn.Linear(product_width(plan,t),plan.outputs[t],bias=False)
                                   for t,ks in self.contributions.items() if ks})
        self.readout = build_mlp_readout(plan.outputs[SCALAR])
        self.force = nn.Linear(plan.outputs[VECTOR],1,bias=False) if plan.force else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        if self.force is not None:
            nn.init.zeros_(self.force.weight)

    def forward(self, states, center, nbr, angles, radial, raw, scale, capture=False, override=None):
        cache = {1: self.message(self.norm(states), center, nbr, angles, radial, raw,
                                 scale, self.kernel, capture)}
        for k, stage in zip(self.orders,self.products):
            cache[k] = stage(cache,self.kernel)
        outputs = {}
        for t, orders in self.contributions.items():
            key = name(t)
            if orders:
                combined = sum(cache[k][t]*self.linear[key] if k == 1 else cache[k][t]
                               for k in orders)
                outputs[t] = self.post[key](combined)
            if key in self.skip:
                skip = self.skip[key](states[t])
                outputs[t] = skip+outputs[t] if orders else skip
        if self.plan.eqffn != "off":
            outputs = self.eqffn(outputs)
        readout = self.readout if override is None else override
        return outputs, readout(outputs[SCALAR][:,0])


def install(model, cfg):
    plans, update = cfg._execution_plan
    model.geometry_init = GeometryInit(cfg, plans[0].inputs, update)
    orders = {t[0] for t in model.geometry_init.keys}
    for p in plans:
        orders.update(y[0] for _,y,_ in p.routes[1])
        orders.update(t[0] for t in p.gates)
    model.angles = AngularBasis(orders)
    model.blocks = nn.ModuleList(PlannedBlock(p,cfg) for p in plans)
    fusion = os.environ.get("ATOMBIT_TRAIN_FUSION", "off")
    if fusion != "off":
        from .model_ops.fusion import configure
        configure(model, fusion)
    for index, block in enumerate(model.blocks):
        if block.plan.eqffn != "off":
            # Keep both backbone and sampler RNG identical across paired arms.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((torch.initial_seed()+13200+1000*index) % 2**64)
                block.eqffn = NodeFFN(block.plan, cfg)
    if cfg.use_les:
        from .les import ScalarChargeHead
        model.les_head = ScalarChargeHead(plans[-1].outputs[SCALAR],cfg.les_head_seed)
