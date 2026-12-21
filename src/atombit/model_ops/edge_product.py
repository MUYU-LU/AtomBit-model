"""Packed STF maps times node channels. Derivatives stay bilinear at every order."""
import torch

from .fusion import _kernels, tile, compile_errors, fallback


def contract(maps, values):
    # The general model accepts arbitrary angular orders, widths and backends.
    if (maps.is_cuda and torch.version.cuda is not None and maps.ndim == values.ndim == 4
            and maps.dtype == values.dtype == torch.float32 and values.device == maps.device
            and maps.shape[:2] == values.shape[:2] and maps.shape[-1] == values.shape[-2]
            and 1 <= values.shape[-1] <= 256 and all(1 <= n <= 17 for n in maps.shape[-2:])
            and 0 < max(maps.numel(), values.numel(), maps.shape[0]*maps.shape[1]*
                        maps.shape[-2]*values.shape[-1]) < 2**30
            and _dense(maps) and _dense(values)
            and not torch.is_autocast_enabled("cuda")
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.backends.cuda.matmul.allow_tf32
            and torch.get_float32_matmul_precision() == "highest"
            and torch.cuda.get_device_capability(maps.device) in ((9,0),(12,0))
            and _kernels() is not None):
        return _Mix.apply(maps, values)
    return maps @ values


def _dense(x):
    return x.is_contiguous() and not x.is_neg()


class _Mix(torch.autograd.Function):
    """Y = M X. Its two VJPs are row dot products and another mixing."""
    @staticmethod
    def forward(ctx, m, x):
        ctx.save_for_backward(m, x)
        transposed = not m.is_contiguous()
        if not (m.is_cuda and _dense(x) and _dense(m.mT if transposed else m)):
            return m @ x
        o, k = m.shape[-2:]
        out = x.new_empty((*m.shape[:2], o, x.shape[-1]))
        try:
            with torch.cuda.device(m.device):
                _kernels().edge_mix[(m.shape[0]*m.shape[1],)](
                    m, x, out, o, k, transposed, x.shape[-1], tile(x.shape[-1]), num_warps=1)
        except compile_errors() as exc:
            fallback(exc)
            return m @ x
        return out

    @staticmethod
    def backward(ctx, dy):
        m, x = ctx.saved_tensors
        return (_Rows.apply(dy, x) if ctx.needs_input_grad[0] else None,
                _Mix.apply(m.mT, dy) if ctx.needs_input_grad[1] else None)


class _Rows(torch.autograd.Function):
    """D = A B^T. Express its VJPs with the same differentiable operation."""
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        if not (a.is_cuda and _dense(a) and _dense(b)):
            return a @ b.mT
        o, k = a.shape[-2], b.shape[-2]
        out = a.new_empty((*a.shape[:2], o, k))
        try:
            with torch.cuda.device(a.device):
                _kernels().edge_rows[(a.shape[0]*a.shape[1],)](
                    a, b, out, o, k, a.shape[-1], tile(a.shape[-1]), num_warps=1)
        except compile_errors() as exc:
            fallback(exc)
            return a @ b.mT
        return out

    @staticmethod
    def backward(ctx, dd):
        a, b = ctx.saved_tensors
        return (_Mix.apply(dd, b) if ctx.needs_input_grad[0] else None,
                _Mix.apply(dd.mT, a) if ctx.needs_input_grad[1] else None)
