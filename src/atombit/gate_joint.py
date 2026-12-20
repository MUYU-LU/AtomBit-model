"""Post-reset optional joint logits and typed even-scalar zero biases."""
import torch
from torch import nn
from .parity import ROUTES,NATURAL,route_name,state_name

def install(model,cfg):
    if not cfg.use_parity or not cfg.use_gating or cfg.node_initialization_impl!='legacy' or cfg.geometric_preembedding:
        raise ValueError('joint/bias study requires legacy parity gates')
    from .training import state_sha256
    model.pre_gate_initial_state_sha256=state_sha256(model.state_dict())
    model.pre_gate_fp32_initial_state_sha256=state_sha256({k:v.float() if v.is_floating_point() else v for k,v in model.state_dict().items()})
    model.pre_gate_cpu_rng_sha256=state_sha256(torch.get_rng_state())
    added=[]
    def bias(layer,name):
        if layer.bias is None:
            layer.bias=nn.Parameter(layer.weight.new_zeros(layer.out_features));added.append(name)
    for i,block in enumerate(model.blocks):
        if block.route_gating:raise ValueError('joint/bias study uses output-sector gates')
        prefix=f'blocks.{i}.'
        if cfg.gate_joint:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg.gate_joint_seed+i)
                block.joint_mlp=nn.Sequential(nn.Linear(block.width+block.phys_bias_mlp[0].in_features,3*block.width,bias=cfg.scalar_bias),nn.SiLU(),nn.Linear(3*block.width,6*block.width,bias=True))
            nn.init.zeros_(block.joint_mlp[-1].weight);nn.init.zeros_(block.joint_mlp[-1].bias)
            if cfg.scalar_bias:nn.init.zeros_(block.joint_mlp[0].bias);added.append(prefix+'joint_mlp.0')
            del block.channel_mixer,block.phys_bias_mlp
        if cfg.scalar_bias:
            bias(block.W_query,prefix+'W_query');bias(block.W_key,prefix+'W_key')
            if not cfg.gate_joint:
                for j in [0,2]:bias(block.phys_bias_mlp[j],prefix+f'phys_bias_mlp.{j}')
            for route in ROUTES:
                li,p,le,lo,po,_=route
                if (li,p)!=(0,1):continue
                if block.mode=='natural' and (lo,po) not in NATURAL:continue
                name=route_name(route);bias(block.path_weights[name],prefix+'path_weights.'+name)
            if block.density_update is not None:
                for name in ['pre','post']:
                    layer=getattr(block.density_update,name)[state_name((0,1))]
                    bias(layer,prefix+'density_update.'+name+'.'+state_name((0,1)))
            if block.center_density_cross is not None:
                for name,layer in block.center_density_cross.output.named_modules():
                    if isinstance(layer,nn.Linear):bias(layer,prefix+'center_density_cross.output'+('.'+name if name else ''))
    model.scalar_bias_added=added
