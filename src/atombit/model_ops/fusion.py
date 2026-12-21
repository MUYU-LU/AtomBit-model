"""Optional Triton training forwards. VJPs retain the force/stress loss graph."""
import math
import warnings
from functools import lru_cache

import torch


def configure(model, mode, *, inference=False):
    """B = gate, C = gain forward, T = edge tile, F = gain through double backward."""
    mode = mode.strip().upper().replace("B+C", "BC").replace("B+T", "BT").replace("B+F", "BF")
    auto = mode == "AUTO"
    if auto:
        mode = "BF"
    if mode not in ("OFF", "B", "C", "BC", "T", "BT", "F", "BF"):
        raise ValueError("ATOMBIT_TRAIN_FUSION must be auto, off, B, C, BC, T, BT, F or BF")
    for block in model.blocks:
        message = block.message
        message.fuse_in_eval = inference
        message.fuse_derivatives = mode in ("F", "BF")
        message.fuse_gain = "C" in mode or message.fuse_derivatives
        for group in message.batches:
            group.fast_product = auto or "T" in mode
            group.fuse_in_eval = inference
        if message.gate is not None:
            message.gate.fuse_in_eval = inference
            message.gate.fuse_projection = "B" in mode


@lru_cache(None)
def _kernels():
    try:
        from . import _triton
    except (ImportError, OSError):
        return None
    return _triton


@lru_cache(None)
def compile_errors():
    # Only failures before a kernel launches can safely use a native retry.
    try:
        from triton.compiler.errors import CompilationError
        from triton.runtime.errors import OutOfResources, PTXASError
    except (ImportError, OSError):
        return ()
    return (CompilationError, OutOfResources, PTXASError)


def fallback(exc):
    warnings.warn(f"Triton {type(exc).__name__}: using native PyTorch", RuntimeWarning, stacklevel=2)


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


def tile(width):
    return max(16, 1 << (width - 1).bit_length())


def packed_args(x, maps):
    k, w = x.shape[-2:]
    return (maps.shape[1], maps.shape[2], k, w, 1 << (k-1).bit_length(),
            tile(w), 1 / math.sqrt(w))


class _TypeProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, i, j):
        ctx.save_for_backward(x, a, i, j)
        d, w = x.shape[1:]
        y = x.new_empty((i.numel(), 2*w))
        with torch.cuda.device(x.device):
            _kernels().project_type[(i.numel(),)](x, a, i, j, y, d, w, tile(w), num_warps=2)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, a, i, j = ctx.saved_tensors
        left, right = dy.chunk(2, -1)
        dx = torch.zeros_like(x).index_add(0, i, a[..., None] * left[:, None])
        dx = dx.index_add(0, j, a[..., None] * right[:, None])
        da = ((x[i] * left[:, None] + x[j] * right[:, None]).sum(-1)
              if ctx.needs_input_grad[1] else None)
        return dx, da, None, None


def project_gate(xs, angles, center, nbr, pseudo=None):
    try:
        return _project_gate(xs, angles, center, nbr, pseudo)
    except compile_errors() as exc:
        fallback(exc)
        return None


def _project_gate(xs, angles, center, nbr, pseudo):
    """Preserve endpoint-major order and square pseudoscalar projections."""
    if not xs or not _eligible(xs[0], center, nbr):
        return None
    if pseudo is None:
        pseudo = (False,)*len(xs)
    if len(xs) != len(angles) or len(xs) != len(pseudo):
        raise ValueError("inconsistent gate types")
    n, e = xs[0].shape[0], center.numel()
    if any(h.ndim != 3 or h.shape[0] != n or a.shape != (e, h.shape[1])
           or not 1 <= h.shape[1] <= 17 or not 1 <= h.shape[2] <= 256
           or max(h.numel(), a.numel(), e*2*h.shape[2]) >= 2**30
           for h, a in zip(xs, angles)):
        return None
    if not all(t.device == xs[0].device and t.dtype == torch.float32
               and t.is_contiguous() and not t.is_neg() for t in xs + angles):
        return None
    if (len(xs) == 3 and not any(pseudo)
            and all(h.shape == (n, d, 64) and a.shape == (e, d)
                    for h, a, d in zip(xs, angles, (1, 3, 5)))):
        return _GateProjection.apply(*xs, *angles, center, nbr)
    parts = []
    for x, a, square in zip(xs, angles, pseudo):
        z = _TypeProjection.apply(x, a, center, nbr)
        parts.append((z.square() if square else z).chunk(2, -1))
    return torch.cat([x for endpoint in zip(*parts) for x in endpoint], -1)


def aggregate(x, maps, radial, coeff, gate, center, nbr, *, derivatives=False):
    e, p, o, k = maps.shape
    w = x.shape[-1]
    if (_eligible(x, center, nbr) and x.shape[1:] == (p, k, w)
            and 1 <= k <= 17 and 1 <= o <= 17 and 1 <= w <= 256 and p > 0
            and e == center.numel() and maps.is_contiguous()
            and radial.shape == gate.shape == (e, w) and coeff.shape == (e, p)
            and all(t.device == x.device and t.dtype == torch.float32 and not t.is_neg()
                    for t in (maps, radial, coeff, gate))
            and all(t.stride(1) == 1 and t.shape[1] <= t.stride(0) and e*t.stride(0) < 2**30
                    for t in (radial, coeff, gate))
            and max(x.numel(), maps.numel(), x.shape[0]*p*o*w) < 2**30):
        from .message_grad import FusedMessage
        try:
            op = FusedMessage if derivatives else _Gain
            return op.apply(x, maps, radial, coeff, gate, center, nbr)
        except compile_errors() as exc:
            fallback(exc)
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
        e, p, o, k = maps.shape
        w = x.shape[-1]
        y = x.new_zeros((x.shape[0], p, o, w))
        fixed = k == 5 and w == 64 and o <= 9
        with torch.cuda.device(x.device):
            op = _kernels().gain_kernel if fixed else _kernels().packed_gain
            args = (p, o) if fixed else packed_args(x, maps)
            op[(e*p,)](x, maps, radial, coeff, gate, center, nbr, y, *args,
                       radial.stride(0), coeff.stride(0), gate.stride(0),
                       num_warps=1 if fixed else 4)
        return y

    @staticmethod
    def backward(ctx, grad):
        return (*gain_vjp(*ctx.saved_tensors, grad), None, None)


def gain_vjp(x, maps, radial, coeff, gate, center, nbr, grad):
    """Differentiable reference for the five continuous inputs of the edge sum."""
    scale = 1 / math.sqrt(x.shape[-1])
    xx = x.index_select(0, nbr)
    dy = grad.index_select(0, center)
    r, c, g = radial[:, None, :] * scale, coeff[:, :, None], gate[:, None, :]
    rc = r * c
    dv = dy * (rc * g).unsqueeze(2)
    dx = torch.zeros_like(x).index_add(0, nbr, maps.transpose(-1, -2) @ dv)
    dm = dv @ xx.transpose(-1, -2)
    dgain = (dy * (maps @ xx)).sum(2)
    dt = dgain * g
    return dx, dm, (dt * c).sum(1) * scale, (dt * r).sum(-1), (dgain * rc).sum(1)
