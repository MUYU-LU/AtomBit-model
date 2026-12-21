"""Optional Triton training forwards. VJPs retain the force/stress loss graph."""
from functools import lru_cache

import torch


def configure(model, mode):
    """B = gate, C = gain forward, T = edge tile, F = gain through double backward."""
    mode = mode.strip().upper().replace("B+C", "BC").replace("B+T", "BT").replace("B+F", "BF")
    if mode not in ("OFF", "B", "C", "BC", "T", "BT", "F", "BF"):
        raise ValueError("ATOMBIT_TRAIN_FUSION must be off, B, C, BC, T, BT, F or BF")
    for block in model.blocks:
        message = block.message
        message.fuse_derivatives = mode in ("F", "BF")
        message.fuse_gain = "C" in mode or message.fuse_derivatives
        for group in message.batches:
            group.fast_product = "T" in mode
        if message.gate is not None:
            message.gate.fuse_projection = "B" in mode


@lru_cache(None)
def _kernels():
    try:
        from . import _triton
    except (ImportError, OSError):
        return None
    return _triton


def _eligible(x, center, nbr):
    return (x.is_cuda and x.dtype == torch.float32 and torch.version.cuda is not None
            and 0 < center.numel() <= 2**30 // 384 and x.shape[0] > 0
            and center.ndim == 1 and center.shape == nbr.shape
            and center.dtype == nbr.dtype == torch.long
            and all(t.device == x.device and t.is_contiguous() and not t.is_neg()
                    for t in (x, center, nbr))
            and not torch.is_autocast_enabled("cuda")
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.backends.cuda.matmul.allow_tf32
            and torch.get_float32_matmul_precision() == "highest"
            and torch.cuda.get_device_capability(x.device) in ((9, 0), (12, 0))
            and _kernels() is not None)


def project_gate(xs, angles, center, nbr):
    n, e = xs[0].shape[0], center.numel()
    if (_eligible(xs[0], center, nbr)
            and all(h.shape == (n, d, 64) and a.shape == (e, d)
                    for h, a, d in zip(xs, angles, (1, 3, 5)))
            and all(t.device == xs[0].device and t.dtype == torch.float32
                    and t.is_contiguous() and not t.is_neg() for t in xs + angles)):
        return _GateProjection.apply(*xs, *angles, center, nbr)
    return None


def aggregate(x, maps, radial, coeff, gate, center, nbr, *, derivatives=False):
    e, p, o, k = maps.shape
    if (_eligible(x, center, nbr) and k == 5 and x.shape[1:] == (p, 5, 64)
            and (p, o) in ((3, 1), (5, 3), (6, 5), (5, 7), (4, 9))
            and e == center.numel() and maps.is_contiguous()
            and radial.shape == gate.shape == (e, 64) and coeff.shape == (e, p)
            and all(t.device == x.device and t.dtype == torch.float32 and not t.is_neg()
                    for t in (maps, radial, coeff, gate))
            and all(t.stride(1) == 1 and t.shape[1] <= t.stride(0) <= 384
                    for t in (radial, coeff, gate))):
        if derivatives:
            if max(x.numel(), maps.numel(), x.shape[0]*p*o*64) >= 2**31:
                return None
            from .message_grad import FusedMessage
            return FusedMessage.apply(x, maps, radial, coeff, gate, center, nbr)
        return _Gain.apply(x, maps, radial, coeff, gate, center, nbr)
    return None


class _GateProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, x1, x2, a0, a1, a2, i, j):
        ctx.save_for_backward(x0, x1, x2, a0, a1, a2, i, j)
        z = x0.new_empty((i.numel(), 384))
        with torch.cuda.device(x0.device):
            _kernels().gate_forward[(i.numel(),)](x0, x1, x2, a0, a1, a2, i, j, z, num_warps=1)
        return z

    @staticmethod
    def backward(ctx, dz):
        *inputs, i, j = ctx.saved_tensors
        parts = dz.split(64, dim=-1)
        dx, da = [], []
        for k, (x, a) in enumerate(zip(inputs[:3], inputs[3:])):
            left, right = parts[k], parts[k + 3]
            w = a.unsqueeze(-1)
            dh = torch.zeros_like(x).index_add(0, i, w * left[:, None])
            dx.append(dh.index_add(0, j, w * right[:, None]))
            da.append(((x.index_select(0, i) * left[:, None]).sum(-1)
                       + (x.index_select(0, j) * right[:, None]).sum(-1))
                      if ctx.needs_input_grad[k + 3] else None)
        return *dx, *da, None, None


class _Gain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, maps, radial, coeff, gate, center, nbr):
        ctx.save_for_backward(x, maps, radial, coeff, gate, center, nbr)
        e, p, o, _ = maps.shape
        y = x.new_zeros((x.shape[0], p, o, 64))
        with torch.cuda.device(x.device):
            _kernels().gain_kernel[(e*p,)](x, maps, radial, coeff, gate, center, nbr, y,
                                           p, o, radial.stride(0), coeff.stride(0),
                                           gate.stride(0), num_warps=1)
        return y

    @staticmethod
    def backward(ctx, grad):
        return (*gain_vjp(*ctx.saved_tensors, grad), None, None)


def gain_vjp(x, maps, radial, coeff, gate, center, nbr, grad):
    """Differentiable reference for the five continuous inputs of the edge sum."""
    xx = x.index_select(0, nbr)
    dy = grad.index_select(0, center)
    r, c, g = radial[:, None, :] * 0.125, coeff[:, :, None], gate[:, None, :]
    rc = r * c
    dv = dy * (rc * g).unsqueeze(2)
    dx = torch.zeros_like(x).index_add(0, nbr, maps.transpose(-1, -2) @ dv)
    dm = dv @ xx.transpose(-1, -2)
    dgain = (dy * (maps @ xx)).sum(2)
    dt = dgain * g
    return dx, dm, (dt * c).sum(1) * 0.125, (dt * r).sum(-1), (dgain * rc).sum(1)
