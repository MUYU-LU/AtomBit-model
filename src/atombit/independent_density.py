"""First-layer ordered independent density TP or parameter-matched scalar control."""
import hashlib,json,math
from importlib.resources import files
import torch
from torch import nn
from .parity import NATURAL,state_name

def ordered_paths(mode):
 outputs=set(NATURAL) if mode=='natural' else {(0,1),(1,-1),(1,1),(2,1),(2,-1)}
 return [(a,b,(l,a[1]*b[1])) for a in NATURAL for b in NATURAL for l in range(abs(a[0]-b[0]),min(2,a[0]+b[0])+1) if (l,a[1]*b[1]) in outputs]

class IndependentDensity(nn.Module):
 def __init__(self,width,mode,variant,seed,coefficient_sha256):
  super().__init__()
  if width!=64 or mode not in {'natural','full'} or variant not in {'tp','scalar'}:raise ValueError('unsupported independent density setup')
  self.variant=variant;self.paths=ordered_paths(mode);self.outputs=tuple(sorted({p[2] for p in self.paths}));self.counts={t:sum(p[2]==t for p in self.paths) for t in self.outputs}
  if variant=='tp':
   raw=files('atombit').joinpath('assets/independent-density-v1.json').read_bytes();side=files('atombit').joinpath('assets/independent-density-v1.sha256').read_text().strip()
   if hashlib.sha256(raw).hexdigest()!=coefficient_sha256 or side!=coefficient_sha256:raise ValueError('independent CG identity mismatch')
   asset=json.loads(raw)
   if asset['schema']!=1 or asset['normalization']!='unit-output-row':raise ValueError('unsupported independent CG asset')
   self.register_buffer('bridge_l2',torch.tensor(asset['bridge_l2'],dtype=torch.float64))
   records={(tuple(x['left']),tuple(x['right']),tuple(x['output'])):x for x in asset['records']}
   if set(records)!=set(ordered_paths('full')):raise ValueError('incomplete ordered CG asset')
   for i,(a,b,t) in enumerate(self.paths):
    co=torch.tensor(records[a,b,t]['coefficients'],dtype=torch.float64)
    if co.shape!=(2*t[0]+1,2*a[0]+1,2*b[0]+1) or not torch.isfinite(co).all():raise ValueError('invalid independent CG block')
    self.register_buffer('coefficient_'+str(i),co)
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(seed)
   if variant=='scalar':
    hidden=293 if mode=='natural' else 359
    self.mlp=nn.Sequential(nn.Linear(width,hidden,bias=False),nn.SiLU(),nn.Linear(hidden,width,bias=True))
    nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
   else:
    self.left=nn.ModuleDict({state_name(t):nn.Linear(width,width,bias=False) for t in NATURAL})
    self.right=nn.ModuleDict({state_name(t):nn.Linear(width,width,bias=False) for t in NATURAL})
    self.path_weights=nn.Parameter(torch.ones(len(self.paths),width))
    self.post=nn.ModuleDict({state_name(t):nn.Linear(width,width,bias=False) for t in self.outputs})
    for layer in self.post.values():nn.init.zeros_(layer.weight)
  expected=37568 if mode=='natural' else 46016
  if sum(x.numel() for x in self.parameters())!=expected:raise ValueError('capacity mismatch')
 def pack(self,x,l):
  if l==0:return x.unsqueeze(1)
  if l==1:return x
  return torch.einsum('ijm,nijh->nmh',self.bridge_l2.to(x),x)
 def unpack(self,x,l):
  if l==0:return x[:,0]
  if l==1:return x
  return torch.einsum('ijm,nmh->nijh',self.bridge_l2.to(x),x)
 def forward(self,densities):
  if self.variant=='scalar':return {(0,1):self.mlp(densities[0,1])}
  u={t:self.pack(self.left[state_name(t)](densities[t]),t[0]) for t in NATURAL}
  v={t:self.pack(self.right[state_name(t)](densities[t]),t[0]) for t in NATURAL};out={}
  for i,(a,b,t) in enumerate(self.paths):
   term=torch.einsum('oij,nih,njh->noh',getattr(self,'coefficient_'+str(i)).to(u[a]),u[a],v[b])*self.path_weights[i]/math.sqrt(self.counts[t])
   out[t]=out[t]+term if t in out else term
  return {t:self.post[state_name(t)](self.unpack(x,t[0])) for t,x in out.items()}
