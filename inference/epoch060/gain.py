"""One first-order Gain fusion for the frozen epoch060 OMC GatePredictor."""
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl
import gate_message as gm
import fused_message as fm


@triton.jit
def gain_kernel(X, M, R, C, G, Center, Nbr, Y, DX, DM, DR, DC, DG,
                P: tl.constexpr, O: tl.constexpr, RS: tl.constexpr,
                CS: tl.constexpr, GS: tl.constexpr, BWD: tl.constexpr):
    # Preserve the Best mapping (one warp per edge and path).
    ep = tl.program_id(0)
    edge = ep // P
    path = ep % P
    row = tl.load(Center + edge) * P + path
    src = tl.load(Nbr + edge) * P + path
    ch = tl.arange(0, 64)
    base = X + src * 320 + ch
    x0 = tl.load(base)
    x1 = tl.load(base + 64)
    x2 = tl.load(base + 128)
    x3 = tl.load(base + 192)
    x4 = tl.load(base + 256)
    r = tl.load(R + edge * RS + ch) * 0.125
    c = tl.load(C + edge * CS + path)
    gate = tl.load(G + edge * GS + ch)
    g = (r * c) * gate
    if BWD:
        dg = tl.full((64,), 0., tl.float32)
        dx0 = tl.full((64,), 0., tl.float32)
        dx1 = tl.full((64,), 0., tl.float32)
        dx2 = tl.full((64,), 0., tl.float32)
        dx3 = tl.full((64,), 0., tl.float32)
        dx4 = tl.full((64,), 0., tl.float32)
        for o in tl.static_range(O):
            dy = tl.load(Y + (row * O + o) * 64 + ch)
            dv = dy * g
            off = (ep * O + o) * 5
            m0 = tl.load(M + off)
            m1 = tl.load(M + off + 1)
            m2 = tl.load(M + off + 2)
            m3 = tl.load(M + off + 3)
            m4 = tl.load(M + off + 4)
            dx0 += m0 * dv
            dx1 += m1 * dv
            dx2 += m2 * dv
            dx3 += m3 * dv
            dx4 += m4 * dv
            tl.store(DM + off, tl.sum(dv * x0, 0))
            tl.store(DM + off + 1, tl.sum(dv * x1, 0))
            tl.store(DM + off + 2, tl.sum(dv * x2, 0))
            tl.store(DM + off + 3, tl.sum(dv * x3, 0))
            tl.store(DM + off + 4, tl.sum(dv * x4, 0))
            # Recompute the ungated contraction for the gain derivative.
            v = m0 * x0 + m1 * x1 + m2 * x2 + m3 * x3 + m4 * x4
            dg += dy * v
        # Sum channel contributions once per coefficient. The shared
        # radial and Gate inputs each receive a contribution from every path.
        dt = dg * gate
        tl.store(DC + ep, tl.sum(dt * r, 0))
        tl.atomic_add(DR + edge * 64 + ch, (dt * c) * 0.125, sem="relaxed")
        tl.atomic_add(DG + edge * 64 + ch, dg * (r * c), sem="relaxed")
        dst = DX + src * 320 + ch
        tl.atomic_add(dst, dx0, sem="relaxed")
        tl.atomic_add(dst + 64, dx1, sem="relaxed")
        tl.atomic_add(dst + 128, dx2, sem="relaxed")
        tl.atomic_add(dst + 192, dx3, sem="relaxed")
        tl.atomic_add(dst + 256, dx4, sem="relaxed")
    else:
        for o in tl.static_range(O):
            m = M + (ep * O + o) * 5
            v = tl.load(m) * x0
            v += tl.load(m + 1) * x1
            v += tl.load(m + 2) * x2
            v += tl.load(m + 3) * x3
            v += tl.load(m + 4) * x4
            tl.atomic_add(Y + (row * O + o) * 64 + ch, v * g, sem="relaxed")


def _check(x, maps, r, c, gate, center, nbr):
    n, p, d, w = x.shape
    e, q, o, k = maps.shape
    if not (x.is_cuda and n > 0 and 0 < e <= 2**30 // 384 and (p, o) in fm._GROUPS
            and (q, d, k, w) == (p, 5, 5, 64)
            and center.shape == nbr.shape == (e,) and center.dtype == nbr.dtype == torch.long
            and r.shape == gate.shape == (e, 64) and c.shape == (e, p)
            and all(t.device == x.device and not t.is_neg() for t in (x, maps, r, c, gate, center, nbr))
            and all(t.is_contiguous() for t in (x, maps, center, nbr))
            and all(t.dtype == torch.float32 for t in (x, maps, r, c, gate))
            and all(t.stride(1) == 1 and t.shape[1] <= t.stride(0) <= 384 for t in (r, c, gate))
            and not torch.is_autocast_enabled('cuda') and not torch.are_deterministic_algorithms_enabled()
            and not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == 'highest'
            and torch.cuda.get_device_capability(x.device) == (12, 0)):
        raise ValueError('Unsupported Gain layout or precision')


class _Gain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, maps, r, c, gate, center, nbr, counts, key):
        _check(x, maps, r, c, gate, center, nbr)
        e, p, o, _ = maps.shape
        out = x.new_zeros((x.shape[0], p, o, 64))
        with torch.cuda.device(x.device):
            gain_kernel[(e*p,)](x, maps, r, c, gate, center, nbr, out, None, None, None, None, None,
                                 p, o, r.stride(0), c.stride(0), gate.stride(0), False, num_warps=1)
        ctx.save_for_backward(x, maps, r, c, gate, center, nbr)
        ctx.counts, ctx.key = counts, key
        counts[key + '.fwd'] += 1
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, maps, r, c, gate, center, nbr = ctx.saved_tensors
        e, p, o, _ = maps.shape
        dx, dm = torch.zeros_like(x), torch.empty_like(maps)
        # Gradients are dense irrespective of the forward view offsets/strides.
        dr, dc, dg = r.new_zeros(r.shape), c.new_empty(c.shape), gate.new_zeros(gate.shape)
        with torch.cuda.device(x.device):
            gain_kernel[(e*p,)](x, maps, r, c, gate, center, nbr, grad.contiguous(), dx, dm, dr, dc, dg,
                                 p, o, r.stride(0), c.stride(0), gate.stride(0), True, num_warps=1)
        ctx.counts[ctx.key + '.bwd'] += 1
        return dx, dm, dr, dc, dg, None, None, None, None


def _message(msg, layer, counts, h, center, nbr, angles, radial, raw, scale, kernel, capture):
    if capture or not fm._standard(msg) or not nbr.numel():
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
        c = coeff.index_select(1, group.ids)
        z = _Gain.apply(nodes, maps, radial_by_width[str(w)], c, gates[slot],
                        center, nbr, counts, f'{layer}.L{slot}')
        density = z.transpose(1, 2).flatten(2)
        result[msg.types[slot]] = op(density * scale[:, None, None])
    return result


class _BoundGain(fm._BoundMessage):
    def forward(self, *args):
        return _message(self.native, self.layer, self.counts, *args)


class Candidate(gm.GatePredictor):
    @contextmanager
    def _scope(self, periodic):
        with super()._scope(periodic):
            replaced = []
            try:
                for block in self.predictor.owner.blocks:
                    original = block.message
                    if isinstance(original, fm._BoundMessage):
                        replaced.append((block, original))
                        block.message = _BoundGain(original.native, original.layer, original.counts)
                yield
            finally:
                for block, original in replaced:
                    block.message = original
