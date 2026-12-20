"""Node invariant gates on only the quadratic AA update."""
import torch
from torch import nn

def install(model,cfg):
 if cfg.aa_gate not in ['h','density'] or cfg.density_update_order!=2 or cfg.gate_joint or cfg.scalar_bias or cfg.node_initialization_impl!='legacy' or cfg.geometric_preembedding:
  raise ValueError('AA gate requires independent legacy D2 baseline')
 from .training import state_sha256
 state=model.state_dict()
 model.pre_aa_raw_state_sha256=state_sha256(state)
 model.pre_aa_fp32_state_sha256=state_sha256({k:v.float() if v.is_floating_point() else v for k,v in state.items()})
 model.pre_aa_rng_sha256=state_sha256(torch.get_rng_state())
 for i,block in enumerate(model.blocks):
  density=block.density_update;density.aa_gate_mode=cfg.aa_gate
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(cfg.aa_gate_seed+i)
   density.aa_gate=nn.Sequential(nn.Linear(3*cfg.hidden_dim,cfg.hidden_dim),nn.SiLU(),nn.Linear(cfg.hidden_dim,len(density.outputs)*cfg.hidden_dim))
  nn.init.zeros_(density.aa_gate[-1].weight);nn.init.zeros_(density.aa_gate[-1].bias)
