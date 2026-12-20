"""Block-local path separation until the linear projection before A+AA."""
import torch
from torch import nn
from .parity import NATURAL, ROUTES, STATES, state_name, stf
from .tensor_ops import scatter_add


class PathFusion:
    """Slot indices are local to this block and always preserve output parity."""
    def __init__(self, block, mode):
        self.width = block.width
        self.slot = {}
        self.groups = {}
        self.gate_rows = []
        for t in block.density_update.inputs:
            slots = {}
            for r in getattr(block, 'routes', ROUTES):
                if r[3:5] != t or (block.mode == 'natural' and r[:2] not in getattr(block, 'natural_states', NATURAL)):
                    continue
                key = r if mode.startswith('route') else r[0]
                if key not in slots:
                    slots[key] = len(self.gate_rows)
                    self.gate_rows.append(getattr(block, 'message_order', STATES).index(t))
                self.slot[r] = slots[key]
            if not slots:
                raise ValueError(f'no incoming routes for {t}')
            self.groups[t] = tuple(slots.values())
        self.independent = mode.endswith('_gate')

    def terminal_densities(self, densities):
        # Rank 01 reads the summed gated density, before the learned pre-projection.
        return {t: densities[t].unflatten(-1, (len(self.groups[t]), self.width)).sum(-2)
                for t in ((1, -1), (2, 1))}

    def aggregate(self, values, gates, center, scale, n):
        out = {}
        for t, slots in self.groups.items():
            l = t[0]
            pieces = []
            for slot in slots:
                row = slot if self.independent else self.gate_rows[slot]
                g = gates[:, row*self.width:(row+1)*self.width]
                dims = (1,)*(values[slot].ndim-2)
                gated = values[slot] * g.reshape(len(center), *dims, self.width)
                pieces.append(scatter_add(gated, center, dim_size=n))
            rho = torch.cat(pieces, -1) * scale.reshape(n, *dims, 1)
            out[t] = stf(rho) if l == 2 else rho
        return out


@torch.no_grad()
def install(block, mode):
    fusion = PathFusion(block, mode)
    block.path_fusion = fusion
    # Each column block starts as the original projection, then trains freely.
    # Copying Gate rows also preserves the function with nonzero Gate logits.
    with torch.random.fork_rng(devices=[]):
        pre = block.density_update.pre
        for t, slots in fusion.groups.items():
            name = state_name(t)
            original = pre[name].weight
            wider = nn.Linear(original.size(1)*len(slots), original.size(0),
                              bias=False, dtype=original.dtype, device=original.device)
            wider.weight.copy_(original.repeat(1, len(slots)))
            pre[name] = wider
        if fusion.independent:
            def expand(layer):
                w = layer.weight
                indices = torch.tensor(fusion.gate_rows, device=w.device)
                new = nn.Linear(layer.in_features, len(indices)*block.width,
                                bias=layer.bias is not None, dtype=w.dtype, device=w.device)
                new.weight.copy_(w.view(-1, block.width, layer.in_features)[indices].flatten(0, 1))
                if layer.bias is not None:
                    new.bias.copy_(layer.bias.view(-1, block.width)[indices].flatten())
                return new

            if hasattr(block, 'radial_product_gate'):
                head = block.radial_product_gate.head
                head[-1] = expand(head[-1])
            else:
                # Both logits enter the same 2*sigmoid. Preserve the chemistry bias.
                block.channel_mixer = expand(block.channel_mixer)
                block.phys_bias_mlp[-1] = expand(block.phys_bias_mlp[-1])
