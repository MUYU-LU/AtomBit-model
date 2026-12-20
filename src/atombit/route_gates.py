"""Route-specific gate heads, initialized from their original output LP heads."""
import torch
from torch import nn
from .parity import ROUTES,STATES
from .parity_extensions import SeparatedPathChannel

def expand_head(head,width):
    indices=torch.tensor([STATES.index((r[3],r[4]))*width+c for r in ROUTES for c in range(width)])
    result=nn.Linear(head.in_features,len(ROUTES)*width,bias=head.bias is not None)
    with torch.no_grad():
        result.weight.copy_(head.weight[indices])
        if head.bias is not None:result.bias.copy_(head.bias[indices])
    return result

def install_route_gates(blocks,config):
    width=config.hidden_dim
    if config.parity_extension in {'route-gate-split','route-gate-remove'}:
        # Match install_factorial's interleaved radial/replacement-geometry stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.parity_extension_seed)
            for block in blocks:
                radial=SeparatedPathChannel(config.num_rbf,width,len(ROUTES),4)
                if config.parity_extension=='route-gate-split':block.path_radial=radial
                else:del radial
                block.phys_bias_mlp=nn.Sequential(nn.Linear(2*width,width,bias=False),nn.SiLU(),nn.Linear(width,6*width,bias=False))
                nn.init.zeros_(block.phys_bias_mlp[-1].weight)
                block.separated_environment_gate=True
    with torch.random.fork_rng(devices=[]):
        for block in blocks:
            block.channel_mixer=expand_head(block.channel_mixer,width)
            block.phys_bias_mlp[-1]=expand_head(block.phys_bias_mlp[-1],width)
            block.route_gating=True
