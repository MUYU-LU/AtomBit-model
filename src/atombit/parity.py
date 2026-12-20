"""Explicit O(3) irreps through l=2; channel-last Cartesian convention.

For Q in O(3), a type (l,p) transforms as det(Q)^a Q^tensor(l),
where (-1)^a=p*(-1)^l. See exports/m052-parity-design.md.
This module is only instantiated by use_parity=True.
"""
from __future__ import annotations

import torch
from torch import nn
from .config import default_active_paths
from .readout import build_mlp_readout
from .normalization import EquivariantLayerNorm
from .tensor_ops import scatter_add, spatial_cross

STATES = ((0, 1), (0, -1), (1, -1), (1, 1), (2, 1), (2, -1))
NATURAL = ((0, 1), (1, -1), (2, 1))
ROUTES = tuple((li, p, le, lo, p*(-1)**le, op)
               for li, le, lo, op in default_active_paths() for p in (1, -1))


def state_name(key):
    l, p = key
    return f"l{l}_{'even' if p == 1 else 'odd'}"


def route_name(route):
    li, p, le, lo, po, op = route
    return f"{state_name((li,p))}_edge{le}_{state_name((lo,po))}_{op}"


def stf(x):
    """Orthogonal symmetric trace-free projection, no in-place writes."""
    sym = (x+x.transpose(1, 2))*0.5
    trace = sym.diagonal(dim1=1, dim2=2).sum(-1)
    eye = torch.eye(3, device=x.device, dtype=x.dtype)[None, :, :, None]
    return sym-eye*trace[:, None, None, :]/3


def product(a, b, li, le, lo):
    """Unnormalized real Cartesian CG maps, fixed signs and scales."""
    if li == 0:
        return a.reshape(a.shape[0], *([1]*le), a.shape[-1])*b
    if le == 0:
        return a*b.reshape(b.shape[0], *([1]*li), b.shape[-1])
    if (li, le) == (1, 1):
        if lo == 0: return (a*b).sum(1)
        if lo == 1: return spatial_cross(a, b, dim=1)
        if lo == 2: return stf(a.unsqueeze(2)*b.unsqueeze(1))
    if (li, le) == (1, 2):
        if lo == 1: return torch.einsum('eif,eijf->ejf', a, b)
        if lo == 2: return stf(spatial_cross(a.unsqueeze(2).expand_as(b), b, dim=1))
    if (li, le) == (2, 1):
        if lo == 1: return torch.einsum('eijf,ejf->eif', a, b)
        # Fixed exchanged-input convention: same map as (1,2) with inputs swapped.
        if lo == 2: return stf(spatial_cross(b.unsqueeze(2).expand_as(a), a, dim=1))
    if (li, le) == (2, 2):
        if lo == 0: return (a*b).sum((1, 2))
        ab = torch.einsum('eikf,ekjf->eijf', a, b)
        if lo == 2: return stf(ab)
        if lo == 1:
            # axial(AB-BA), components (C21,C02,C10).
            c = ab-ab.transpose(1, 2)
            return torch.stack((c[:,2,1], c[:,0,2], c[:,1,0]), dim=1)
    raise ValueError(f"unsupported parity product {(li,le,lo)}")


def invariants(x, l):
    return x.square() if l == 0 else x.square().sum(tuple(range(1, l+1)))


class ParityInteraction(nn.Module):
    """Thirty typed paths; even gates and scalar invariant feedback."""
    def __init__(self, config):
        super().__init__()
        self.density_product = None
        self.density_update = None
        self.center_density_cross = None
        self.path_radial = None
        self.path_specific_basis = None
        self.edge_tensor_cross = None
        self.path_group_readout = None
        self.neighbor_moment_readout = None
        self.separated_environment_gate = False
        self.route_gating = False
        self.typed_edge_mask = frozenset(config.typed_edge_mask)
        self.width = config.hidden_dim
        self.mode = config.parity_mode
        self.use_gating = config.use_gating
        self.norm = nn.LayerNorm(self.width)
        self.sector_norms = nn.ModuleDict({state_name(k):EquivariantLayerNorm(self.width) for k in STATES if k[0]>0})
        self.odd_scalar_norm_weight = nn.Parameter(torch.ones(self.width))
        self.path_weights = nn.ModuleDict({route_name(r):nn.Linear(self.width,self.width,bias=False) for r in ROUTES})
        self.mix = nn.ModuleDict({state_name(k):nn.Linear(self.width,self.width,bias=False) for k in STATES if k!=(0,1)})
        self.scalar_update_mlp = nn.Sequential(nn.Linear(6*self.width,3*self.width),nn.LayerNorm(3*self.width),nn.SiLU(),nn.Linear(3*self.width,self.width))
        self.scale_mlp = nn.Sequential(nn.Linear(self.width,self.width),nn.SiLU(),nn.Linear(self.width,5*self.width))
        if self.use_gating:
            self.W_query = nn.Linear(self.width,self.width,bias=False)
            self.W_key = nn.Linear(self.width,self.width,bias=False)
            self.phys_bias_mlp = nn.Sequential(nn.Linear(3*self.width,self.width,bias=False),nn.SiLU(),nn.Linear(self.width,6*self.width,bias=False))
            self.channel_mixer = nn.Linear(self.width,6*self.width,bias=True)
            self.register_buffer('gate_scale',torch.tensor(2.0))
            nn.init.zeros_(self.channel_mixer.weight)
            nn.init.zeros_(self.channel_mixer.bias)
            nn.init.zeros_(self.phys_bias_mlp[-1].weight)
        self.readout = build_mlp_readout(self.width)

    def reset_parameters(self):
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, states, basis, r_hat, data, inv_sqrt_deg, capture_weights=False, raw_bessel=None, path_envelope=None, readout_override=None):
        readout = self.readout if readout_override is None else readout_override
        state_order = getattr(self, "state_order", STATES)
        message_order = getattr(self, "message_order", state_order)
        natural_states = getattr(self, "natural_states", NATURAL)
        routes = getattr(self, "routes", ROUTES)
        center, nbr = data.edge_index
        if self.mode == 'natural':
            # Keep identical modules/RNG/allocated shapes while forbidding all
            # unnatural input, generation and residual feedback, even if injected.
            states = {k:v if k in natural_states else torch.zeros_like(v) for k,v in states.items()}
        if getattr(self,'joint_input',False):
            from .numerical_policy import joint_norm
            types=NATURAL if self.mode=='natural' else STATES
            gamma={t:self.norm.weight if t==(0,1) else self.odd_scalar_norm_weight if t==(0,-1) else self.sector_norms[state_name(t)].weight for t in types}
            normalized=joint_norm(states,types,gamma,self.norm.bias,self.feature_eps,self.norm_fp64)
        else:
            normalized = {}
            for (l,p), x in states.items():
                if (l,p)==(0,1):normalized[l,p]=self.norm(x)
                elif l==0:
                    normalized[l,p]=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*self.odd_scalar_norm_weight
                    if getattr(self,'norm_fp64',False) or getattr(self,'feature_eps',1e-6)!=1e-6:
                        from .numerical_policy import odd_scalar_norm
                        normalized[l,p]=odd_scalar_norm(x,self.odd_scalar_norm_weight,self.feature_eps,self.norm_fp64)
                else:normalized[l,p]=self.sector_norms[state_name((l,p))](x)
        messages = {k:v.new_zeros((len(center),*v.shape[1:])) for k,v in states.items()}
        # High angular messages can live only inside this block. They have no
        # incoming node state, normalization, residual, or inter-block storage.
        for key in message_order:
            if key not in messages:
                # l=4 is already in the orthonormal nine-component basis.
                shape = (9,) if key[0]==4 else (3,)*key[0]
                messages[key] = basis[0].new_zeros((len(center), *shape, self.width))
        captured = {}
        fusion = getattr(self, 'path_fusion', None)
        separated = {} if fusion is not None else None
        observe = getattr(self, 'observe_path', None)
        edge_paths = {} if self.edge_tensor_cross is not None else None
        grouped = {(l,a):torch.zeros_like(messages[l,(-1)**l]) for l in [1,2] for a in range(3)} if self.path_group_readout is not None else None
        if self.path_radial is not None and raw_bessel is None:
            raise ValueError('path-radial requires actual raw Bessel geometry')
        path_coefficients = self.path_radial(raw_bessel) if self.path_radial is not None else None
        route_gates = None
        if self.route_gating:
            h0=normalized[0,1];h1=normalized[1,-1]
            pc=torch.einsum('ed,edf->ef',r_hat,h1[center])
            pn=torch.einsum('ed,edf->ef',r_hat,h1[nbr])
            physical=torch.cat([pc,pn] if self.separated_environment_gate else [basis[0],pc,pn],dim=-1)
            chemistry=self.channel_mixer(self.W_query(h0)[center]*self.W_key(h0)[nbr])
            route_gates=(torch.sigmoid(chemistry+self.phys_bias_mlp(physical))*self.gate_scale.to(h0.dtype)).reshape(len(center),len(routes),self.width)
        for route_index, route in enumerate(routes):
            li,p,le,lo,po,_ = route
            if route in getattr(self,"masked_routes",()) or (self.typed_edge_mask and route_name(route) in self.typed_edge_mask):
                if capture_weights:captured[route_name(route)]=torch.zeros_like(messages[lo,po]).detach().cpu()
                continue
            if self.mode == 'natural' and ((li,p) not in natural_states or (lo,po) not in natural_states):
                if capture_weights:captured[route_name(route)] = torch.zeros_like(messages[lo,po]).detach().cpu()
                continue
            a = self.path_weights[route_name(route)](normalized[li,p])[nbr]
            route_basis = basis[le]
            if self.path_specific_basis is not None:
                radial = self.path_specific_basis[route_name(route)](raw_bessel) * path_envelope.unsqueeze(-1)
                if le == 0:
                    route_basis = radial
                elif le == 1:
                    route_basis = r_hat.unsqueeze(-1) * radial.unsqueeze(1)
                else:
                    angular = stf((r_hat.unsqueeze(2) * r_hat.unsqueeze(1)).unsqueeze(-1))
                    route_basis = angular * radial[:, None, None, :]
            value = (self.l3_product(a,route_basis,li,le,lo) if hasattr(self,"l3_product") else product(a,route_basis,li,le,lo))/self.width**0.5
            if path_coefficients is not None:
                value = value*path_coefficients[:,route_index].reshape(len(center),*([1]*(value.ndim-2)), self.width if path_coefficients.ndim == 3 else 1)
            if route_gates is not None:
                value=value*route_gates[:,route_index].reshape(len(center),*([1]*lo),self.width)
            if observe is not None:
                observe(route, value)
            if fusion is None:
                messages[lo,po] = messages[lo,po]+value
            else:
                slot = fusion.slot[route]
                separated[slot] = separated[slot] + value if slot in separated else value
            if edge_paths is not None:
                from .parity_extensions import EDGE_TENSOR_ROUTES
                if route in EDGE_TENSOR_ROUTES:edge_paths[route]=value
            if grouped is not None and (lo,po) in [(1,-1),(2,1)]:
                grouped[lo,li] = grouped[lo,li]+value
            if capture_weights: captured[route_name(route)] = value.detach().cpu()
        if edge_paths is not None:
            from .parity_extensions import EDGE_TENSOR_ROUTES
            messages[0,1] = messages[0,1] + self.edge_tensor_cross([edge_paths[r] for r in EDGE_TENSOR_ROUTES])
        if hasattr(self, 'radial_product_gate'):
            gates=self.radial_product_gate(normalized, r_hat, center, nbr, raw_bessel)
            if capture_weights:self.output_gates_captured=gates.detach().cpu()
        elif self.use_gating and not self.route_gating:
            h0=normalized[0,1];h1=normalized[1,-1]
            pc=torch.einsum('ed,edf->ef',r_hat,h1[center])
            pn=torch.einsum('ed,edf->ef',r_hat,h1[nbr])
            physical=torch.cat([pc,pn] if self.separated_environment_gate else [basis[0],pc,pn],dim=-1)
            u=self.W_query(h0)[center]*self.W_key(h0)[nbr]
            if hasattr(self, 'joint_mlp'):
                logits=self.joint_mlp(torch.cat([u,physical],dim=-1))
            else:
                logits=self.channel_mixer(u)+self.phys_bias_mlp(physical)
            gates=torch.sigmoid(logits)*self.gate_scale.to(h0.dtype)
            if capture_weights:self.output_gates_captured=gates.detach().cpu()
        else:gates=basis[0].new_ones((len(center),len(message_order)*self.width))
        if capture_weights:
            self.path_message_capture_stage = "after_route_gate" if self.route_gating else "before_output_gate"
            if route_gates is not None:self.route_gates_captured=route_gates.detach().cpu()
        if fusion is not None:
            densities = fusion.aggregate(separated, gates, center, inv_sqrt_deg, len(data.z))
        else:
            densities={}
            for i,(l,p) in enumerate(message_order):
                dims=(1,)*(messages[l,p].ndim-2)
                value=messages[l,p]*gates[:,i*self.width:(i+1)*self.width].reshape(len(center),*dims,self.width)
                x=scatter_add(value,center,dim_size=len(data.z))*inv_sqrt_deg.reshape(len(data.z),*dims,1)
                densities[l,p]=stf(x) if l==2 else x
        if self.density_update is not None:
            updates = self.density_update(densities, normalized) if hasattr(self.density_update, 'selective_enabled') else self.density_update(densities, normalized[0,1]) if hasattr(self.density_update, 'aa_gate') else self.density_update(densities)
            if hasattr(self, 'independent_density'):
                extra = self.independent_density(densities)
                updates = {k: value + extra[k] if k in extra else value for k,value in updates.items()}
            next_states = {k: states[k]+updates[k] if k in updates else states[k] for k in state_order}
            if self.mode == 'natural':
                next_states = {k:v if k in natural_states else torch.zeros_like(v) for k,v in next_states.items()}
            if capture_weights:self.path_messages_captured = captured
            atomic_energy = readout(next_states[0,1])
            if self.center_density_cross is not None:
                # C sees the normalized incoming node and raw pre-D density.
                cross_input = densities if fusion is None else fusion.terminal_densities(densities)
                atomic_energy = atomic_energy + self.center_density_cross(normalized, cross_input)
            return next_states, atomic_energy
        extra_energy = None
        if grouped is not None:
            for (l,a),value in grouped.items():
                i=state_order.index((l,(-1)**l))
                value=value*gates[:,i*self.width:(i+1)*self.width].reshape(len(center),*([1]*l),self.width)
                x=scatter_add(value,center,dim_size=len(data.z))*inv_sqrt_deg.reshape(len(data.z),*([1]*l),1)
                grouped[l,a]=stf(x) if l==2 else x
            extra_energy=self.path_group_readout(grouped)
        if self.neighbor_moment_readout is not None:
            i=state_order.index((1,-1))
            u=messages[1,-1]*gates[:,i*self.width:(i+1)*self.width].unsqueeze(1)
            extra_energy=self.neighbor_moment_readout(u,center,inv_sqrt_deg,densities[2,1])
        # Preserve the density mechanism: raw 0+ and five even smooth norms.
        inv=torch.cat([densities[0,1]]+[torch.sqrt(invariants(densities[k],k[0])+1e-8) for k in state_order if k!=(0,1)],dim=-1)
        cross = self.center_density_cross(normalized,densities) if self.center_density_cross is not None else None
        if cross is not None and self.center_density_cross.mode == 'density-joint':
            pre = self.scalar_update_mlp[0](inv) + cross
            delta_h0 = self.scalar_update_mlp[3](self.scalar_update_mlp[2](self.scalar_update_mlp[1](pre)))
        else:
            delta_h0=self.scalar_update_mlp(inv)
        scales=self.scale_mlp(delta_h0)
        next_states={(0,1):states[0,1]+delta_h0}
        for i,(l,p) in enumerate(k for k in state_order if k!=(0,1)):
            if self.mode == 'natural' and (l,p) not in natural_states:
                next_states[l,p] = torch.zeros_like(states[l,p])
                continue
            delta=self.mix[state_name((l,p))](densities[l,p])*scales[:,i*self.width:(i+1)*self.width].reshape(len(data.z),*([1]*l),self.width)
            x = states[l,p]+delta
            next_states[l,p] = stf(x) if l == 2 else x
        if self.density_product is not None:
            next_states[2,1] = next_states[2,1] + self.density_product(densities[1,-1])
        if capture_weights: self.path_messages_captured = captured
        atomic_energy = readout(next_states[0,1])
        if cross is not None and self.center_density_cross.mode == 'terminal-cross':
            atomic_energy = atomic_energy + cross
        if extra_energy is not None:
            atomic_energy = atomic_energy + extra_energy
        return next_states, atomic_energy
