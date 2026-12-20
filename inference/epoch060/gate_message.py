"""Optional first-order Gate input fusion for the frozen t106 OMC predictor."""
from collections import Counter
from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable

import fused_message as base
from fast_infer import FastPredictor
from atombit.planned_block import Gate

try:
    from gate_kernels import gate_forward, gate_backward
except (ImportError, OSError):
    gate_forward = gate_backward = None

_TYPES = ((0, 1), (1, -1), (2, 1))


def _supported(xs, angles, i, j):
    x = xs[0]
    if gate_forward is None or not x.is_cuda or x.ndim != 3 or i.ndim != 1:
        return False
    n, e = x.shape[0], i.shape[0]
    return (0 < e <= (2**31 - 1) // 384 and n > 0 and j.shape == i.shape
            and i.dtype == j.dtype == torch.long
            and all(h.shape == (n, d, 64) and a.shape == (e, d)
                    for h, a, d in zip(xs, angles, (1, 3, 5)))
            and all(t.dtype == torch.float32 for t in xs + angles)
            and all(t.device == x.device and t.is_contiguous() and not t.is_neg()
                    for t in xs + angles + (i, j))
            and not torch.is_autocast_enabled('cuda') and not torch.are_deterministic_algorithms_enabled()
            and torch.cuda.get_device_capability(x.device) == (12, 0)
            and not torch.backends.cuda.matmul.allow_tf32
            and torch.get_float32_matmul_precision() == 'highest')


class _Project(torch.autograd.Function):
    """Internal only. Indices come from the validated GraphBatch."""
    @staticmethod
    def forward(ctx, x0, x1, x2, a0, a1, a2, i, j, counts, key):
        z = x0.new_empty((i.numel(), 384))
        with torch.cuda.device(x0.device):
            gate_forward[(i.numel(),)](x0, x1, x2, a0, a1, a2, i, j, z, num_warps=1)
        ctx.save_for_backward(x0, x1, x2, a0, a1, a2, i, j)
        ctx.counts, ctx.key = counts, key
        counts[key + '.fwd'] += 1
        return z

    @staticmethod
    @once_differentiable
    def backward(ctx, dz):
        x0, x1, x2, a0, a1, a2, i, j = ctx.saved_tensors
        dx = tuple(torch.zeros_like(t) for t in (x0, x1, x2))
        da0 = torch.empty_like(a0) if ctx.needs_input_grad[3] else None
        da1, da2 = torch.empty_like(a1), torch.empty_like(a2)
        with torch.cuda.device(x0.device):
            gate_backward[(i.numel(),)](x0, x1, x2, a0, a1, a2, i, j, dz.contiguous(),
                                        *dx, da0, da1, da2, da0 is not None, num_warps=1)
        ctx.counts[ctx.key + '.bwd'] += 1
        return (*dx, da0, da1, da2, None, None, None, None)


class _BoundGate(torch.nn.Module):
    def __init__(self, native, layer, counts):
        super().__init__()
        self.native = native
        self.key = f'{layer}.gate'
        self.counts = counts

    def forward(self, h, angles, center, nbr, raw):
        g = self.native
        if (type(g) is Gate and not g.training and 'forward' not in vars(g)
                and tuple(g.types) == _TYPES and g.features == 384 and tuple(g.sizes) == (64,)*5
                and not g._forward_hooks and not g._forward_pre_hooks
                and not g._backward_hooks and not g._backward_pre_hooks):
            xs = tuple(h[t] for t in _TYPES)
            basis = (angles[0], angles[1], angles[2])
            if _supported(xs, basis, center, nbr):
                z = _Project.apply(*xs, *basis, center, nbr, self.counts, self.key)
                return torch.sigmoid(g.head(z * g.radial(raw))).split(g.sizes, -1)
        self.counts[self.key + '.native'] += 1
        return g(h, angles, center, nbr, raw)


class GatePredictor(base.FusedPredictor):
    """Use a private sequential predictor. The optional baseline is for paired tests."""
    def __init__(self, device='cuda:0', *, skin=0.5, enabled=True, baseline=None):
        if baseline is None:
            super().__init__(device, skin=skin, enabled=enabled)
        else:
            FastPredictor.__init__(self, baseline.predictor, skin=skin)
            self.enabled, self.counts, self._active = enabled, Counter(), False

    @contextmanager
    def _scope(self, periodic):
        with super()._scope(periodic):
            replaced = []
            try:
                for layer, block in enumerate(self.predictor.owner.blocks):
                    if isinstance(block.message, base._BoundMessage):
                        msg = block.message.native
                        replaced.append((msg, msg.gate))
                        msg.gate = _BoundGate(msg.gate, layer, self.counts)
                yield
            finally:
                for msg, original in replaced:
                    msg.gate = original
