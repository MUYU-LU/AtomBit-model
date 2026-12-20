"""One warp per edge. Endpoints share the angular basis, not the node indices."""
import triton
import triton.language as tl


@triton.jit
def _project(H, A, Z, edge, i, j, ch, D: tl.constexpr, OFF: tl.constexpr):
    left = tl.full((64,), 0., tl.float32)
    right = tl.full((64,), 0., tl.float32)
    for m in tl.static_range(D):
        w = tl.load(A + edge * D + m)
        left += w * tl.load(H + (i * D + m) * 64 + ch)
        right += w * tl.load(H + (j * D + m) * 64 + ch)
    tl.store(Z + edge * 384 + OFF + ch, left)
    tl.store(Z + edge * 384 + 192 + OFF + ch, right)


@triton.jit
def gate_forward(H0, H1, H2, A0, A1, A2, I, J, Z):
    edge = tl.program_id(0)
    i = tl.load(I + edge)
    j = tl.load(J + edge)
    ch = tl.arange(0, 64)
    _project(H0, A0, Z, edge, i, j, ch, 1, 0)
    _project(H1, A1, Z, edge, i, j, ch, 3, 64)
    _project(H2, A2, Z, edge, i, j, ch, 5, 128)


@triton.jit
def _vjp(H, A, DZ, DH, DA, edge, i, j, ch, D: tl.constexpr, OFF: tl.constexpr,
         ANGLE: tl.constexpr):
    di = tl.load(DZ + edge * 384 + OFF + ch)
    dj = tl.load(DZ + edge * 384 + 192 + OFF + ch)
    for m in tl.static_range(D):
        ix = (i * D + m) * 64 + ch
        jx = (j * D + m) * 64 + ch
        w = tl.load(A + edge * D + m)
        tl.atomic_add(DH + ix, di * w, sem="relaxed")
        tl.atomic_add(DH + jx, dj * w, sem="relaxed")
        if ANGLE:
            left = tl.sum(di * tl.load(H + ix), 0)
            right = tl.sum(dj * tl.load(H + jx), 0)
            tl.store(DA + edge * D + m, left + right)


@triton.jit
def gate_backward(H0, H1, H2, A0, A1, A2, I, J, DZ, DH0, DH1, DH2, DA0, DA1, DA2,
                  SCALAR_GRAD: tl.constexpr):
    edge = tl.program_id(0)
    i = tl.load(I + edge)
    j = tl.load(J + edge)
    ch = tl.arange(0, 64)
    _vjp(H0, A0, DZ, DH0, DA0, edge, i, j, ch, 1, 0, SCALAR_GRAD)
    _vjp(H1, A1, DZ, DH1, DA1, edge, i, j, ch, 3, 64, True)
    _vjp(H2, A2, DZ, DH2, DA2, edge, i, j, ch, 5, 128, True)
