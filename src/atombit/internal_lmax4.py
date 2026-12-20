"""Internal rank four in packed real components. Inter-block states stay l<=2."""
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from itertools import combinations_with_replacement
import hashlib
import json
import torch
from torch import nn
from .full_lmax3 import expand_linear
from .parity import state_name, route_name


@lru_cache(None)
def coefficients():
    raw = files('atombit').joinpath('assets/internal4.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'b3e7c5e4c04f7e23f5185258219baa318ae4787d51211b5f2144a3025333cd11':
        raise ValueError('rank-four CG asset changed')
    return json.loads(raw)


def cg(a, b, c):
    return torch.tensor(coefficients()['maps'][f'{a}_{b}_{c}'], dtype=torch.float64)


def geometry(product, direction, basis3):
    # STF(n^3) already carries one radial factor. The fourth input is just n.
    return torch.einsum('oij,eih,ej->eoh', product.raise4.to(direction),
                        product.pack(basis3, 3), direction)


def extend_aa(density, new_types):
    density.inputs += new_types
    for t in new_types:
        density.pre[state_name(t)] = nn.Linear(density.width, density.width, bias=False)
    paths = []
    for a,b in combinations_with_replacement(density.inputs, 2):
        if max(a[0],b[0]) != 4:
            continue
        for t in density.outputs:
            L,p = t
            if p != a[1]*b[1] or not abs(a[0]-b[0]) <= L <= a[0]+b[0]:
                continue
            if a==b and L%2:
                continue
            paths.append((a,b,t))
    counts = Counter(t for a,b,t in paths)
    for a,b,t in paths:
        i = len(density.paths)
        density.register_buffer(f'coefficient_{i}', cg(a[0],b[0],t[0]).unsqueeze(0))
        density.paths.append(dict(degree=2,inputs=[a,b],output=t,multiplicity=1,
                                  normalization_group='new_l4',normalization_count=counts[t]))
        density.weights[str(i)] = nn.Parameter(torch.randn(1,density.width)*.01)


def install(model, cfg):
    routes = tuple((a,p,b,L,p*(-1)**b,'cg4') for a in range(3) for b in range(5)
                   for L in range(abs(a-b),min(4,a+b)+1) if max(b,L)==4 for p in (1,-1))
    for i,block in enumerate(model.blocks):
        block.routes += routes
        block.message_order += ((4,1),(4,-1))
        block.natural_states += ((4,1),)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.internal_lmax3_seed+500+i)
            block.l3_product.register_buffer('raise4',cg(3,1,4))
            for route in routes:
                a,_,b,L,_,_ = route
                key = f'cg_{a}_{b}_{L}'
                if not hasattr(block.l3_product,key):
                    block.l3_product.register_buffer(key,cg(a,b,L).permute(1,2,0).contiguous())
                block.path_weights[route_name(route)] = nn.Linear(block.width,block.width,bias=False)
            radial = block.path_radial.network
            radial[-1] = expand_linear(radial[-1],len(block.routes))
            head = block.radial_product_gate.head
            head[-1] = expand_linear(head[-1],len(block.message_order)*block.width)
            extend_aa(block.density_update, ((4,1),) if block.mode=='natural' else ((4,1),(4,-1)))
