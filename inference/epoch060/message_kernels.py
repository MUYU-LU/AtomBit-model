"""Private Triton kernels for fused_message.py. All arithmetic is FP32."""
import triton
import triton.language as tl


@triton.jit
def forward_kernel(X, M, G, Center, Nbr, Y, P: tl.constexpr, O: tl.constexpr):
    # One warp handles one edge/path and all 64 channels.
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
    g = tl.load(G + ep * 64 + ch)
    for o in tl.static_range(O):
        m = M + (ep * O + o) * 5
        v = tl.load(m) * x0
        v += tl.load(m + 1) * x1
        v += tl.load(m + 2) * x2
        v += tl.load(m + 3) * x3
        v += tl.load(m + 4) * x4
        tl.atomic_add(Y + (row * O + o) * 64 + ch, v * g, sem="relaxed")


@triton.jit
def backward_kernel(X, M, G, Center, Nbr, DY, DX, DM, DG, P: tl.constexpr, O: tl.constexpr):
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
    g = tl.load(G + ep * 64 + ch)
    dg = tl.full((64,), 0., tl.float32)
    dx0 = tl.full((64,), 0., tl.float32)
    dx1 = tl.full((64,), 0., tl.float32)
    dx2 = tl.full((64,), 0., tl.float32)
    dx3 = tl.full((64,), 0., tl.float32)
    dx4 = tl.full((64,), 0., tl.float32)
    for o in tl.static_range(O):
        dy = tl.load(DY + (row * O + o) * 64 + ch)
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
    tl.store(DG + ep * 64 + ch, dg)
    dst = DX + src * 320 + ch
    tl.atomic_add(dst, dx0, sem="relaxed")
    tl.atomic_add(dst + 64, dx1, sem="relaxed")
    tl.atomic_add(dst + 128, dx2, sem="relaxed")
    tl.atomic_add(dst + 192, dx3, sem="relaxed")
    tl.atomic_add(dst + 256, dx4, sem="relaxed")
