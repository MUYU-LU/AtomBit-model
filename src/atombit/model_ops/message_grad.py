"""Fused derivatives of the packed, gated edge sum. No training-loop state."""
import torch

from .fusion import _Gain, _kernels, gain_vjp, packed_args, compile_errors, fallback


class FusedMessage(_Gain):
    """Same forward and saved inputs as C, with a differentiable fused VJP."""

    @staticmethod
    def backward(ctx, grad):
        return (*_MessageVJP.apply(*ctx.saved_tensors, grad), None, None)


def _launch(x, m, r, c, g, i, j, dy, directions=None):
    # Only node quantities and the compact angular maps/gains are materialized.
    # Neighbor and center indices may repeat, as can the path-shared r and g.
    e, p, o, _ = m.shape
    dx = torch.zeros_like(x)
    dm = torch.empty_like(m)
    dr = r.new_zeros(r.shape)
    dc = c.new_empty(c.shape)
    dg = g.new_zeros(g.shape)
    second = directions is not None
    ddy = dy.new_zeros(dy.shape) if second else None
    vectors = (tuple(t.resolve_neg().contiguous() for t in directions)
               if second else (None,) * 5)
    with torch.cuda.device(x.device):
        fixed = x.shape[-2:] == (5, 64) and o <= 9
        op = _kernels().message_vjp if fixed else _kernels().packed_vjp
        args = (p, o) if fixed else packed_args(x, m)
        op[(e*p,)](
            x, m, r, c, g, i, j, dy.resolve_neg().contiguous(), *vectors,
            dx, dm, dr, dc, dg, ddy,
            *args, r.stride(0), c.stride(0), g.stride(0), second, num_warps=1 if fixed else 4)
    return dx, dm, dr, dc, dg, ddy


class _MessageVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, r, c, g, i, j, dy):
        ctx.save_for_backward(x, m, r, c, g, i, j, dy)
        if not x.is_cuda:
            return gain_vjp(x, m, r, c, g, i, j, dy)
        try:
            return _launch(x, m, r, c, g, i, j, dy)[:5]
        except compile_errors() as exc:
            fallback(exc)
            return gain_vjp(x, m, r, c, g, i, j, dy)

    @staticmethod
    def backward(ctx, *directions):
        x, m, r, c, g, i, j, dy = ctx.saved_tensors
        values = None
        if not torch.is_grad_enabled() and x.is_cuda:
            try:
                values = _launch(x, m, r, c, g, i, j, dy, directions)
            except compile_errors() as exc:
                fallback(exc)
        if values is None:
            # Preserve a graph when a caller requests derivatives beyond order two.
            def native(a, b, d, e, f, seed):
                return gain_vjp(a, b, d, e, f, i, j, seed)
            _, pullback = torch.func.vjp(native, x, m, r, c, g, dy)
            values = pullback(directions)
        return *values[:5], None, None, values[5]
