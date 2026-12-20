"""Same-channel symmetric density powers; runtime requires torch only."""
import hashlib,json,math
from importlib.resources import files
import torch
from torch import nn
from .parity import STATES,NATURAL,state_name

class DensityPowers(nn.Module):
 def __init__(self,width,mode,order,last,seed,coefficient_sha256):
  super().__init__();self.width=width;self.order=order;self.inputs=tuple(NATURAL if mode=='natural' else STATES);self.outputs=((0,1),) if last else self.inputs
  asset=files('atombit').joinpath('assets/density-powers-v1.json')
  if not asset.is_file():raise RuntimeError('Density coefficients not built: run fixed m067 offline generator first')
  raw=asset.read_bytes()
  sidecar=files('atombit').joinpath('assets/density-powers-v1.sha256').read_text().strip()
  if hashlib.sha256(raw).hexdigest()!=sidecar:raise ValueError('density coefficient sidecar mismatch')
  if len(coefficient_sha256)!=64 or hashlib.sha256(raw).hexdigest()!=coefficient_sha256:raise ValueError('density coefficient SHA256 differs from fixed model config')
  data=json.loads(raw)
  if data.get('schema')!=1 or data.get('e3nn_version')!='0.5.8':raise ValueError('unsupported density coefficient schema/version')
  if torch.tensor(data['bridge_l2']).shape!=(3,3,5):raise ValueError('invalid Cartesian bridge shape')
  self.register_buffer('bridge_l2',torch.tensor(data['bridge_l2'],dtype=torch.float64));self.paths=[]
  for row in data['records']:
   if row['degree']>order or tuple(row['output']) not in self.outputs or any(tuple(t) not in self.inputs for t in row['inputs']):continue
   shape=(row['multiplicity'],2*row['output'][0]+1,*[2*t[0]+1 for t in row['inputs']])
   if row['degree']!=len(row['inputs']) or row['degree'] not in [2,3] or row['multiplicity']<1 or torch.tensor(row['coefficients']).shape!=shape:raise ValueError('invalid density coefficient shape')
   i=len(self.paths);self.register_buffer('coefficient_'+str(i),torch.tensor(row['coefficients'],dtype=torch.float64));self.paths.append(dict(degree=row['degree'],inputs=[tuple(t) for t in row['inputs']],output=tuple(row['output']),multiplicity=row['multiplicity']))
  self.weights=nn.ParameterDict()
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(seed)
   self.pre=nn.ModuleDict({state_name(t):nn.Linear(width,width,bias=False) for t in self.inputs});self.post=nn.ModuleDict({state_name(t):nn.Linear(width,width,bias=False) for t in self.outputs})
   self.linear_weights=nn.ParameterDict({state_name(t):nn.Parameter(torch.ones(width)) for t in self.outputs})
   for i,path in enumerate(self.paths):
    if path['degree']==2:self.weights[str(i)]=nn.Parameter(torch.randn(path['multiplicity'],width)*.01)
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(seed+1)
   for i,path in enumerate(self.paths):
    if path['degree']==3:self.weights[str(i)]=nn.Parameter(torch.randn(path['multiplicity'],width)*.01)
  self.counts={(t,d):sum(p['multiplicity'] for p in self.paths if p['output']==t and p['degree']==d) for t in self.outputs for d in [2,3]}
 def pack(self,x,l):
  if l==4:return x
  if l==0:return x.unsqueeze(1)
  if l==1:return x
  if l==3:return torch.einsum('ijkm,nijkh->nmh',self.bridge_l3.to(x),x)
  return torch.einsum('ijm,nijh->nmh',self.bridge_l2.to(x),x)
 def unpack(self,x,l):
  if l==0:return x[:,0]
  if l==1:return x
  if l==3:return torch.einsum('ijkm,nmh->nijkh',self.bridge_l3.to(x),x)
  return torch.einsum('ijm,nmh->nijh',self.bridge_l2.to(x),x)
 def forward(self,densities,h0=None):
  if hasattr(self,"selective_enabled"):
   from .selective_coupling import forward
   return forward(self,densities,h0)
  a={t:self.pack(self.pre[state_name(t)](densities[t]),t[0]) for t in self.inputs};out={t:a[t]*self.linear_weights[state_name(t)] for t in self.outputs}
  if hasattr(self,'aa_gate'):
   linear=out;out={t:torch.zeros_like(x) for t,x in linear.items()};cached=[]
  for i,p in enumerate(self.paths):
   args=[a[t] for t in p['inputs']];co=getattr(self,'coefficient_'+str(i)).to(args[0]);equation='poij,nih,njh->npoh' if p['degree']==2 else 'poijk,nih,njh,nkh->npoh';terms=torch.einsum(equation,co,*args);term=torch.einsum('npoh,ph->noh',terms,self.weights[str(i)])/math.sqrt(max(1,p.get('normalization_count',self.counts.get((p['output'],p['degree']),1))));out[p['output']]=out[p['output']]+term
   if hasattr(self,'aa_gate'):cached.append((p['output'],term))
  if hasattr(self,'aa_gate'):
   if h0 is None:raise ValueError('AA gate requires normalized input h0')
   A0=a[0,1][:,0];B0=out[0,1][:,0]
   zeros=torch.zeros_like(h0)
   source=torch.cat([h0,A0,B0] if self.aa_gate_mode=='density' else [h0,zeros,zeros],dim=-1)
   gates=2*torch.sigmoid(self.aa_gate(source)).reshape(len(h0),len(self.outputs),self.width)
   out=linear
   for t,term in cached:out[t]=out[t]+term*gates[:,self.outputs.index(t),None,:]
  if hasattr(self,'higher'):
   for t,delta in self.higher(a).items():out[t]=out[t]+delta
  return {t:self.post[state_name(t)](self.unpack(x,t[0])) for t,x in out.items()}
