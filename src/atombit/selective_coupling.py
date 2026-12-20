"""Selective scalar cubic terms, invariant gates and contribution-only masks."""
import math
import torch
from torch import nn
from .parity import ROUTES,state_name
from .density_powers import DensityPowers

def install(model,cfg):
 if cfg.coupling_gate not in ['off','U','h','H','H0'] or cfg.edge_mask not in ['off','11','12','22','odd'] or cfg.aa_mask not in ['off','11','12','22','odd_first']:raise ValueError('invalid selective coupling mode')
 if cfg.density_update_order!=2 or not cfg.use_parity or cfg.aa_gate!='off' or cfg.full_lmax3 or cfg.gate_joint or cfg.scalar_bias or cfg.geometric_preembedding or cfg.node_initialization_impl!='legacy':raise ValueError('selective coupling requires independent parity D2 baseline')
 from .training import state_sha256
 state=model.state_dict();model.pre_coupling_raw_state_sha256=state_sha256(state);model.pre_coupling_fp32_state_sha256=state_sha256({k:v.float() if v.is_floating_point() else v for k,v in state.items()});model.pre_coupling_rng_sha256=state_sha256(torch.get_rng_state())
 for layer,block in enumerate(model.blocks):
  block.masked_routes=tuple(r for r in ROUTES if (cfg.edge_mask in ['11','12','22'] and ''.join(map(str,sorted([r[0],r[2]])))==cfg.edge_mask) or (cfg.edge_mask=='odd' and (r[0],r[2],r[3]) in [(1,1,1),(1,2,2),(2,1,2),(2,2,1)]))
  d=block.density_update;d.selective_enabled=True;d.coupling_gate_mode=cfg.coupling_gate;d.capture_coupling=False
  d.masked_paths=tuple(i for i,p in enumerate(d.paths) if (cfg.aa_mask in ['11','12','22'] and ''.join(map(str,sorted(t[0] for t in p['inputs'])))==cfg.aa_mask) or (cfg.aa_mask=='odd_first' and layer==0 and p['inputs']==[(1,-1),(2,1)] and p['output']==(2,-1)))
  d.cubic_paths=[];d.cubic_weights=nn.ParameterDict()
  if cfg.selective_112 or cfg.selective_222:
   # Exact old order3 construction consumes the complete independent stream.
   old=DensityPowers(cfg.hidden_dim,cfg.parity_mode,3,layer==len(model.blocks)-1,cfg.density_update_seed+10*layer,cfg.density_coeff_sha256)
   d.cubic_denominator=old.counts[(0,1),3]
   for i,p in enumerate(old.paths):
    angular=tuple(sorted(t[0] for t in p['inputs']))
    if p['degree']==3 and p['output']==(0,1) and ((cfg.selective_112 and angular==(1,1,2)) or (cfg.selective_222 and angular==(2,2,2))):
     j=len(d.cubic_paths);d.cubic_paths.append(dict(p,old_copy_index=i));d.register_buffer('cubic_coefficient_'+str(j),getattr(old,'coefficient_'+str(i)).clone());d.cubic_weights[str(j)]=nn.Parameter(old.weights[str(i)].detach().clone())
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(cfg.coupling_gate_seed+layer)
   if cfg.coupling_gate in ['U','h']:
    d.coupling_gate=nn.Sequential(nn.Linear(3*d.width,d.width),nn.SiLU(),nn.Linear(d.width,len(d.outputs)*d.width));nn.init.zeros_(d.coupling_gate[-1].weight);nn.init.zeros_(d.coupling_gate[-1].bias)
   if cfg.coupling_gate in ['H','H0']:
    d.input_gates=nn.ModuleDict()
    for t in d.inputs:
     if t[0]==0:continue
     gate=nn.Sequential(nn.Linear(2*d.width,d.width),nn.SiLU(),nn.Linear(d.width,d.width));nn.init.zeros_(gate[-1].weight);nn.init.zeros_(gate[-1].bias);d.input_gates[state_name(t)]=gate

def forward(d,densities,h):
 a={t:d.pack(d.pre[state_name(t)](densities[t]),t[0]) for t in d.inputs};linear={t:a[t]*d.linear_weights[state_name(t)] for t in d.outputs};b2={t:torch.zeros_like(v) for t,v in linear.items()};gates={};aa=a
 if d.coupling_gate_mode in ['H','H0']:
  aa=dict(a)
  for t in d.inputs:
   if t[0]==0:continue
   inv=d.pack(h[t],t[0]).square().sum(1) if d.coupling_gate_mode=='H' else torch.zeros_like(h[0,1]);gates[t]=2*torch.sigmoid(d.input_gates[state_name(t)](torch.cat([h[0,1],inv],-1)));aa[t]=a[t]*gates[t][:,None,:]
 terms=[]
 for i,p in enumerate(d.paths):
  if i in d.masked_paths:continue
  args=[aa[t] for t in p['inputs']];co=getattr(d,'coefficient_'+str(i)).to(args[0]);raw=torch.einsum('poij,nih,njh->npoh',co,*args);term=torch.einsum('npoh,ph->noh',raw,d.weights[str(i)])/math.sqrt(max(1,d.counts[p['output'],2]));terms.append((p['output'],term));b2[p['output']]=b2[p['output']]+term
 u={t:linear[t]+b2[t] for t in d.outputs}
 if d.coupling_gate_mode=='h':
  z=torch.zeros_like(h[0,1]);allg=2*torch.sigmoid(d.coupling_gate(torch.cat([h[0,1],z,z],-1))).reshape(len(z),len(d.outputs),d.width);gates={t:allg[:,i] for i,t in enumerate(d.outputs)}
 elif d.coupling_gate_mode=='U':
  z=torch.zeros_like(h[0,1])
  for i,t in enumerate(d.outputs):
   inv=z if t==(0,1) else u[t].square().sum(1);allg=2*torch.sigmoid(d.coupling_gate(torch.cat([h[0,1],inv,z],-1))).reshape(len(z),len(d.outputs),d.width);gates[t]=allg[:,i]
 out=dict(linear)
 for t,term in terms:out[t]=out[t]+(term*gates[t][:,None,:] if d.coupling_gate_mode in ['U','h'] else term)
 cubic=[]
 for i,p in enumerate(d.cubic_paths):
  args=[a[t] for t in p['inputs']];co=getattr(d,'cubic_coefficient_'+str(i)).to(args[0]);raw=torch.einsum('poijk,nih,njh,nkh->npoh',co,*args);term=torch.einsum('npoh,ph->noh',raw,d.cubic_weights[str(i)])/math.sqrt(max(1,d.cubic_denominator));out[0,1]=out[0,1]+term;cubic.append(term)
 if d.capture_coupling:d.last_a=a;d.last_aa_args=aa;d.last_b2=b2;d.last_u=u;d.last_gates=gates;d.last_terms=terms;d.last_cubic=cubic
 return {t:d.post[state_name(t)](d.unpack(x,t[0])) for t,x in out.items()}
