"""Factorized same-channel symmetric density products for the internal-l3 model."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from importlib.resources import files
import json
import math
import torch
from torch import nn

DIGEST = '34743784fae141865a9f54db3b5cb591c075a76d0aa9453c0604ea225643542c'


@lru_cache(None)
def asset():
    raw = files('atombit').joinpath('assets/symmetric-order34.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('symmetric tensor coefficients changed')
    return json.loads(raw)


def couple(left, right, cg):
    # [nodes, paths, components, channels], same channel on both sides.
    if cg.shape[0] == 1:
        # The real scalar CG map is the normalized Euclidean inner product.
        return (left * right).sum(2, keepdim=True) * cg[0,0,0]
    return torch.einsum('oij,npih,npjh->npoh', cg, left, right)


class HigherDensity(nn.Module):
    def __init__(self, density, order, first):
        super().__init__()
        rows = []
        if any(l==4 for l,p in density.inputs):
            from .internal_lmax4 import coefficients
            data = coefficients()
        else:
            data = asset()
        for item in data['rows']:
            t = tuple(item['output'])
            types = tuple(map(tuple,item['inputs']))
            if len(types)>order or t not in density.outputs or not set(types)<=set(density.inputs):
                continue
            # Keep the first-block basis fixed across the m121/m122 comparison.
            # Only the scalar-only initial state makes the omitted inputs
            # identically zero. Geometry can activate them in the A/AA branches.
            if first and any(p!=(-1)**l for l,p in types):
                continue
            rows.append((types,t,item))
        counts = Counter()
        for types,t,item in rows:
            counts[len(types),t] += item['rank']
        self.counts = dict(counts)
        self.weights = nn.ParameterDict()
        self.pairs = defaultdict(list)
        self.outputs = defaultdict(list)
        pairs = set()

        def register(left, right, L):
            key = f'{left}_{right}_{L}'
            if not hasattr(self, 'cg_'+key):
                co = torch.tensor(data['maps'][key], dtype=torch.float64)
                if L==0:
                    torch.testing.assert_close(co[0], torch.eye(co.size(1),dtype=co.dtype)*co[0,0,0])
                self.register_buffer('cg_'+key,co,persistent=False)
            return key

        for d in range(3,order+1):
            matrices = []
            offset = 0
            for types,t,item in rows:
                if len(types)!=d:
                    continue
                transform = torch.tensor(item['change'],dtype=torch.float64)
                keep = torch.where(transform.abs().sum(0)>0)[0].tolist()
                matrices.append(transform[:,keep].T / math.sqrt(counts[d,t]))
                for idx in keep:
                    j,k = item['pairs'][idx]
                    left = (types[0],types[1],j)
                    right = (types[2],types[3],k) if d==4 else types[2]
                    for pair in (left,right):
                        if len(pair)==3 and pair not in pairs:
                            a,b,J=pair
                            self.pairs[register(a[0],b[0],J)].append(pair)
                            pairs.add(pair)
                    self.outputs[t,register(j,k,t[0]),d].append((left,right,offset))
                    offset += 1
            change = torch.block_diag(*matrices)
            assert change.shape[0]==offset
            self.register_buffer(f'change_{d}',change,persistent=False)
            self.weights[str(d)] = nn.Parameter(torch.zeros(change.shape[1],density.width))
        for i,(key,entries) in enumerate(self.outputs.items()):
            self.register_buffer(f'indices_{i}',torch.tensor([r[2] for r in entries]),persistent=False)

    def forward(self, a):
        cache = dict(a)
        def evaluate(key,entries):
            left = torch.stack([cache[x[0]] for x in entries],dim=1)
            right = torch.stack([cache[x[1]] for x in entries],dim=1)
            return couple(left,right,getattr(self,'cg_'+key).to(left))
        for key,entries in self.pairs.items():
            cache.update(zip(entries,evaluate(key,entries).unbind(1)))
        weights = {int(d):getattr(self,'change_'+d).to(w) @ w for d,w in self.weights.items()}
        updates = {}
        for i,((t,key,d),entries) in enumerate(self.outputs.items()):
            w = weights[d].index_select(0,getattr(self,f'indices_{i}'))
            term = (evaluate(key,entries)*w[None,:,None,:]).sum(1)
            updates[t] = updates[t]+term if t in updates else term
        return updates
