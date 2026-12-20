"""Optional m143 epoch-60 OMC E/F/S evaluator. No changes to package classes."""
from collections import Counter
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

import infer
from fast_infer import FastPredictor
from atombit.planned_block import Message, EdgeGroup

try:
    from message_kernels import forward_kernel, backward_kernel
except (ImportError, OSError):
    forward_kernel = backward_kernel = None


_GROUPS = ((3, 1), (5, 3), (6, 5), (5, 7), (4, 9))


def _supported(x, maps, gain, center, nbr):
    if forward_kernel is None or not x.is_cuda or x.ndim != 4 or maps.ndim != 4:
        return False
    n, p, d, w = x.shape
    e, q, o, k = maps.shape
    return (n > 0 and 0 < e <= 2**30 // 384 and (p, o) in _GROUPS
            and (q, d, k, w) == (p, 5, 5, 64) and gain.shape == (e, p, 64)
            and center.shape == nbr.shape == (e,)
            and all(v.device == x.device and v.is_contiguous() for v in (x, maps, gain, center, nbr))
            and all(v.dtype == torch.float32 for v in (x, maps, gain))
            and center.dtype == nbr.dtype == torch.long
            and not torch.is_autocast_enabled('cuda') and not torch.are_deterministic_algorithms_enabled()
            and not torch.backends.cuda.matmul.allow_tf32
            and torch.get_float32_matmul_precision() == 'highest'
            and torch.cuda.get_device_capability(x.device) == (12, 0))


class _Contract(torch.autograd.Function):
    """Private op. Indices belong to the original predict() validated GraphBatch."""

    @staticmethod
    def forward(ctx, x, maps, gain, center, nbr, counts, key):
        if not _supported(x, maps, gain, center, nbr):
            raise ValueError("Unsupported packed message tensors")
        e, p, o, _ = maps.shape
        out = x.new_zeros((x.shape[0], p, o, 64))
        with torch.cuda.device(x.device):
            forward_kernel[(e*p,)](x, maps, gain, center, nbr, out, p, o, num_warps=1)
        ctx.save_for_backward(x, maps, gain, center, nbr)
        ctx.counts, ctx.key = counts, key
        counts[key + '.fwd'] += 1
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, maps, gain, center, nbr = ctx.saved_tensors
        e, p, o, _ = maps.shape
        dx = torch.zeros_like(x)
        dm, dg = torch.empty_like(maps), torch.empty_like(gain)
        with torch.cuda.device(x.device):
            backward_kernel[(e*p,)](x, maps, gain, center, nbr, grad.contiguous(),
                                     dx, dm, dg, p, o, num_warps=1)
        ctx.counts[ctx.key + '.bwd'] += 1
        return dx, dm, dg, None, None, None, None


def _standard(msg):
    return (type(msg) is Message and not msg.training and msg.keep and not msg.independent
            and msg.path is not None and msg.gate is not None and len(msg.batches) == 5
            and all(w == 64 for w in msg.widths)
            and all(type(g) is EdgeGroup and g.packed and g.din == 5
                    and (len(g.indices), g.dout) == pair and not g._forward_hooks
                    and not g._forward_pre_hooks and not g._backward_hooks
                    and not g._backward_pre_hooks and 'forward' not in vars(g)
                    for g, pair in zip(msg.batches, _GROUPS)))


def _message(msg, layer, counts, h, center, nbr, angles, radial, raw, scale, kernel, capture):
    if capture or not _standard(msg) or not nbr.numel():
        counts['native_message'] += 1
        return msg(h, center, nbr, angles, radial, raw, scale, kernel, capture)
    gates = msg.gate(h, angles, center, nbr, raw)
    coeff = msg.path(raw)
    radial_by_width = {key: op(radial) for key, op in msg.radials.items()}
    projected = {}
    for x, ids, widths in msg.projections:
        weight = torch.cat([msg.weights[i].weight for i in ids], 0)
        projected.update(zip(ids, F.linear(h[x], weight).split(widths, -1)))
    result = {}
    for slot, (group, op) in enumerate(zip(msg.batches, msg.pre)):
        ids = group.indices
        w = msg.widths[ids[0]]
        nodes = torch.stack([F.pad(projected[i], (0, 0, 0, pad)) if pad else projected[i]
                             for i, pad in zip(ids, group.pad)], 1)
        y = torch.cat([angles[b] for b in group.orders], -1)
        maps = F.linear(y, group.angular.to(y)).view(nbr.shape[0], len(ids), group.dout, group.din)
        gain = radial_by_width[str(w)][:, None, :] / math.sqrt(w)
        gain = gain * coeff.index_select(1, group.ids)[:, :, None]
        gain = gain * gates[slot][:, None, :]
        key = f'{layer}.L{slot}'
        if _supported(nodes, maps, gain, center, nbr):
            z = _Contract.apply(nodes, maps, gain, center, nbr, counts, key)
        else:
            counts['native_group'] += 1
            routed = (maps @ nodes.index_select(0, nbr)) * gain[:, :, None, :]
            z = routed.new_zeros((scale.shape[0], *routed.shape[1:])).index_add_(0, center, routed)
        density = z.transpose(1, 2).flatten(2)
        result[msg.types[slot]] = op(density * scale[:, None, None])
    return result


class _BoundMessage(torch.nn.Module):
    def __init__(self, native, layer, counts):
        super().__init__()
        self.native = native
        self.layer = layer
        self.counts = counts

    def forward(self, *args):
        return _message(self.native, self.layer, self.counts, *args)


class FusedPredictor(FastPredictor):
    """A private model per sequential caller. Public calls return ordinary CPU results."""

    def __init__(self, device='cuda:0', *, skin=0.5, enabled=True):
        super().__init__(infer.Predictor('omc', device), skin=skin)
        self.enabled = enabled
        self.counts = Counter()
        self._active = False

    def _eligible(self):
        api = self.predictor
        if (not self.enabled or forward_kernel is None or api.device.type != 'cuda'
                or api.model.head != 'omc' or api.owner.training or api.model.training
                or api.meta.get('step') != 425580 or api.meta.get("epoch") != 60
                or any(b.plan.eqffn != "off" for b in api.owner.blocks) or len(api.owner.blocks) != 2
                or torch.is_autocast_enabled('cuda') or torch.are_deterministic_algorithms_enabled()
                or torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != 'highest'
                or torch.cuda.get_device_capability(api.device) != (12, 0)):
            return False
        return (all(not p.requires_grad and p.is_cuda and p.dtype == torch.float32 for p in api.owner.parameters())
                and all(_standard(b.message) for b in api.owner.blocks)
                and all(not m.training and not m._forward_hooks and not m._forward_pre_hooks
                        and not m._backward_hooks and not m._backward_pre_hooks
                        for m in api.owner.modules()))

    @contextmanager
    def _scope(self, periodic):
        if self._active:
            raise RuntimeError("Use a separate predictor per concurrent stream")
        self._active = True
        replaced = []
        try:
            if periodic and self._eligible():
                for layer, block in enumerate(self.predictor.owner.blocks):
                    original = block.message
                    replaced.append((block, original))
                    block.message = _BoundMessage(original, layer, self.counts)
                self.counts['fused_calls'] += 1
            else:
                self.counts['native_calls'] += 1
            yield
        finally:
            for block, original in replaced:
                block.message = original
            self._active = False

    def __call__(self, atoms):
        with self._scope(bool(atoms.pbc.all())):
            return super().__call__(atoms)

    def predict_batch(self, batch):
        """Single prebuilt periodic GraphBatch, GPU residual E/F/S as in infer.predict."""
        with self._scope(batch.num_graphs == 1 and batch.cell is not None):
            return infer.predict(self.predictor.model, batch, forces=True, stress=True,
                                 create_graph=False, energy_mode='residual', force_mode='gradient')
