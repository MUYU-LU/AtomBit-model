"""Complete l<=3 extension; immutable low-order maps and separate new AA counts."""
import hashlib,json,math
from importlib.resources import files
import torch
from torch import nn
from .parity import STATES,NATURAL,ROUTES,state_name,route_name,product

STATES3=STATES+((3,-1),(3,1))
NATURAL3=NATURAL+((3,-1),)

class RankThreeNorm(nn.Module):
 def __init__(self,width):
  super().__init__();self.weight=nn.Parameter(torch.ones(width))
 def forward(self,x):
  scale=torch.rsqrt(x.square().sum((1,2,3)).mean(-1,keepdim=True)+1e-6)
  return x*scale[:,None,None,None,:]*self.weight

class Products(nn.Module):
 def __init__(self,asset):
  super().__init__()
  self.register_buffer('bridge_l2',torch.tensor(asset['bridge_l2'],dtype=torch.float64))
  self.register_buffer('bridge_l3',torch.tensor(asset['bridge_l3'],dtype=torch.float64))
  for row in asset['cg']:
   key=f"cg_{row['input_l']}_{row['edge_l']}_{row['output_l']}"
   self.register_buffer(key,torch.tensor(row['coefficients'],dtype=torch.float64))
 def pack(self,x,l):
  if l==4:return x
  if l==0:return x[:,None,:]
  if l==1:return x
  if l==2:return torch.einsum('ijm,nijh->nmh',self.bridge_l2.to(x),x)
  return torch.einsum('ijkm,nijkh->nmh',self.bridge_l3.to(x),x)
 def unpack(self,x,l):
  if l==4:return x
  if l==0:return x[:,0,:]
  if l==1:return x
  if l==2:return torch.einsum('ijm,nmh->nijh',self.bridge_l2.to(x),x)
  return torch.einsum('ijkm,nmh->nijkh',self.bridge_l3.to(x),x)
 def geometry(self,direction,radial):
  # Projection of n^3 gives Cartesian STF, without normalization singularities.
  angular=torch.einsum('ijkm,ni,nj,nk->nm',self.bridge_l3.to(direction),direction,direction,direction)
  return self.unpack(angular[:,:,None]*radial[:,None,:],3)
 def forward(self,a,b,li,le,lo):
  if max(li,le,lo)<3:return product(a,b,li,le,lo)
  co=getattr(self,f'cg_{li}_{le}_{lo}').to(a)
  result=torch.einsum('ijo,nih,njh->noh',co,self.pack(a,li),self.pack(b,le))
  return self.unpack(result,lo)

def expand_linear(layer,output):
 new=nn.Linear(layer.in_features,output,bias=layer.bias is not None).to(layer.weight)
 with torch.no_grad():
  new.weight.zero_();new.weight[:layer.out_features].copy_(layer.weight)
  if layer.bias is not None:new.bias.zero_();new.bias[:layer.out_features].copy_(layer.bias)
 return new

def extend_density(module,asset,seed,*,output_lmax=None):
 old_inputs=module.inputs;old_outputs=module.outputs
 module.inputs=old_inputs+tuple(t for t in (NATURAL3 if len(old_inputs)==3 else STATES3) if t not in old_inputs)
 if len(old_outputs)>1:module.outputs=tuple(t for t in module.inputs if output_lmax is None or t[0]<=output_lmax)
 module.register_buffer('bridge_l3',torch.tensor(asset['bridge_l3'],dtype=torch.float64))
 rows=[r for r in asset['new_aa_records'] if tuple(r['output']) in module.outputs and all(tuple(t) in module.inputs for t in r['inputs'])]
 counts={t:sum(r['multiplicity'] for r in rows if tuple(r['output'])==t) for t in module.outputs}
 with torch.random.fork_rng(devices=[]):
  torch.random.default_generator.manual_seed(seed)
  for t in module.inputs:
   if t not in old_inputs:module.pre[state_name(t)]=nn.Linear(module.width,module.width,bias=False)
  for t in module.outputs:
   if t not in old_outputs:
    module.post[state_name(t)]=nn.Linear(module.width,module.width,bias=False)
    module.linear_weights[state_name(t)]=nn.Parameter(torch.ones(module.width))
  for row in rows:
   i=len(module.paths);t=tuple(row['output'])
   module.register_buffer('coefficient_'+str(i),torch.tensor(row['coefficients'],dtype=torch.float64))
   module.paths.append(dict(degree=2,inputs=[tuple(x) for x in row['inputs']],output=t,multiplicity=row['multiplicity'],normalization_count=counts[t],normalization_group='new_l3'))
   module.weights[str(i)]=nn.Parameter(torch.randn(row['multiplicity'],module.width)*.01)
 module.new_l3_counts={state_name(t):n for t,n in counts.items()}

def install(model,config):
 if not config.use_parity or config.density_update_order!=2 or config.aa_gate!='off' or config.gate_joint or config.scalar_bias or config.use_l3 or config.geometric_preembedding or config.node_initialization_impl!='legacy':
  raise ValueError('full_lmax3 requires independent parity/order2 legacy-initialized model')
 if config.parity_extension!='complete-factorial' or config.parity_factorial_radial!='path' or config.parity_factorial_route_gate:
  raise ValueError('full_lmax3 currently requires complete-factorial/path radial/output gate')
 assetfile=files('atombit').joinpath('assets/lmax3-order2-v1.json');raw=assetfile.read_bytes()
 digest=hashlib.sha256(raw).hexdigest()
 if digest!=config.full_lmax3_asset_sha256 or digest!=files('atombit').joinpath('assets/lmax3-order2-v1.sha256').read_text().strip():raise ValueError('full lmax3 asset identity mismatch')
 asset=json.loads(raw)
 if asset['schema']!=1 or asset['lmax']!=3 or asset['order']!=2:raise ValueError('full lmax3 asset schema')
 from .training import state_sha256
 model.pre_l3_raw_state_sha256=state_sha256(model.state_dict())
 model.pre_l3_fp32_state_sha256=state_sha256({k:v.float() if v.is_floating_point() else v for k,v in model.state_dict().items()})
 model.pre_l3_rng_sha256=state_sha256(torch.get_rng_state())
 newroutes=tuple((r['input'][0],r['input'][1],r['edge'][0],r['output'][0],r['output'][1],'cg3') for r in asset['routes'] if r['new_l3'])
 routes=ROUTES+newroutes
 assert len(routes)==68 and sum((r[0],r[1]) in NATURAL3 and (r[3],r[4]) in NATURAL3 for r in routes)==23
 for index,block in enumerate(model.blocks):
  block.state_order=STATES3;block.natural_states=NATURAL3;block.routes=routes
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(config.full_lmax3_seed+100*index)
   block.l3_product=Products(asset)
   for t in STATES3[len(STATES):]:block.sector_norms[state_name(t)]=RankThreeNorm(config.hidden_dim)
   for route in newroutes:block.path_weights[route_name(route)]=nn.Linear(config.hidden_dim,config.hidden_dim,bias=False)
   block.path_radial.network[-1]=expand_linear(block.path_radial.network[-1],len(routes))
   if block.use_gating:
    block.channel_mixer=expand_linear(block.channel_mixer,len(STATES3)*config.hidden_dim)
    block.phys_bias_mlp[-1]=expand_linear(block.phys_bias_mlp[-1],len(STATES3)*config.hidden_dim)
  extend_density(block.density_update,asset,config.full_lmax3_seed+100*index+1)
