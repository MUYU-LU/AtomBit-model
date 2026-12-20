"""Even node projections times raw-Bessel radial features, then sigmoid.

Nodes supply l<=2 projections (6F inputs). Internal-l3 blocks additionally
need gates for their l=3 messages, without introducing an h3 node state.
"""
import torch
from torch import nn

class RadialProductGate(nn.Module):
    def __init__(self, width, output_types=6):
        super().__init__()
        if output_types not in (6, 8):
            raise ValueError('radial product gate supports six or eight message types')
        self.radial = nn.Sequential(nn.Linear(10,width),nn.SiLU(),nn.Linear(width,6*width))
        self.head = nn.Sequential(nn.Linear(6*width,width,bias=False),nn.SiLU(),nn.Linear(width,output_types*width,bias=False))
        nn.init.zeros_(self.head[-1].weight)
        self.capture = False

    def extend_parity(self):
        # Share the Bessel trunk. The added projection starts as an exact no-op.
        width = self.head[0].out_features
        self.parity_radial = nn.Linear(width, 6*width)
        self.parity_mix = nn.Linear(6*width, width, bias=False)
        nn.init.zeros_(self.parity_mix.weight)

    @staticmethod
    def parity_features(h, r, center, neighbor):
        # Every projection here is a pseudoscalar. Square before channel mixing.
        parts = []
        for idx in (center, neighbor):
            parts.extend((h[0,-1][idx],
                          torch.einsum('ei,eih->eh', r, h[1,1][idx]),
                          torch.einsum('ei,eijh,ej->eh', r, h[2,-1][idx], r)))
        return torch.cat(parts, dim=-1).square()

    def forward(self, h, r, center, neighbor, b):
        if b is None or b.shape[-1] != 10:
            raise ValueError('radial product gate requires raw Bessel10')
        parts=[]
        for index in (center,neighbor):
            parts.extend((h[0,1][index],torch.einsum('ei,eih->eh',r,h[1,-1][index]),torch.einsum('ei,eijh,ej->eh',r,h[2,1][index],r)))
        z=torch.cat(parts,dim=-1)
        if hasattr(self, 'parity_mix'):
            trunk = self.radial[1](self.radial[0](b))
            f = self.radial[2](trunk)
            u = z*f
            extra = self.parity_features(h, r, center, neighbor)
            hidden = self.head[0](u) + self.parity_mix(extra*self.parity_radial(trunk))
            g = torch.sigmoid(self.head[2](self.head[1](hidden)))
        else:
            f=self.radial(b)
            u=z*f
            g=torch.sigmoid(self.head(u))
        if self.capture:
            self.last=dict(z=z,f=f,u=u,g=g)
        return g

def install(model,cfg):
    if (not cfg.use_parity or not cfg.use_gating or (cfg.density_update_order!=2 and not cfg.internal_lmax3) or cfg.parity_extension!='complete-factorial' or cfg.parity_factorial_radial!='path' or cfg.parity_factorial_route_gate or cfg.num_rbf!=10 or cfg.node_initialization_impl!='legacy' or cfg.use_l3 or cfg.full_lmax3 or cfg.aa_gate!='off' or cfg.gate_joint or cfg.scalar_bias or (cfg.geometric_preembedding and not cfg.c2_geometric_input()) or cfg.selective_112 or cfg.selective_222 or cfg.coupling_gate!='off' or cfg.edge_mask!='off' or cfg.aa_mask!='off'):
        raise ValueError('radial product gate requires the isolated parity density/path/post-gate baseline')
    from .training import state_sha256
    state=model.state_dict()
    model.pre_radial_gate_raw_state_sha256=state_sha256(state)
    model.pre_radial_gate_fp32_state_sha256=state_sha256({k:v.float() if v.is_floating_point() else v for k,v in state.items()})
    model.pre_radial_gate_rng_sha256=state_sha256(torch.get_rng_state())
    model.radial_gate_replaced_keys=[]
    for i,block in enumerate(model.blocks):
        for name in ('W_query','W_key','phys_bias_mlp','channel_mixer','gate_scale'):
            model.radial_gate_replaced_keys.extend(k for k in state if k.startswith(f'blocks.{i}.{name}.') or k==f'blocks.{i}.{name}')
            delattr(block,name)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.radial_product_gate_seed+i)
            from .parity import STATES
            output_types = len(getattr(block, 'message_order', STATES))
            block.radial_product_gate=RadialProductGate(cfg.hidden_dim, output_types)
            if cfg.parity_gate_inputs and i == 1:
                block.radial_product_gate.extend_parity()
    model.radial_gate_common_keys=sorted(set(state)-set(model.radial_gate_replaced_keys))
