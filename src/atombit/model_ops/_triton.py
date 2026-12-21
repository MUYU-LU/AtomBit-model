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
def gain_kernel(X, M, R, C, G, Center, Nbr, Y,
                P: tl.constexpr, O: tl.constexpr, RS: tl.constexpr,
                CS: tl.constexpr, GS: tl.constexpr):
    # One warp per edge and path.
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
    for o in tl.static_range(O):
        m = M + (ep * O + o) * 5
        v = tl.load(m) * x0
        v += tl.load(m + 1) * x1
        v += tl.load(m + 2) * x2
        v += tl.load(m + 3) * x3
        v += tl.load(m + 4) * x4
        tl.atomic_add(Y + (row * O + o) * 64 + ch, v * g, sem="relaxed")


@triton.jit
def edge_mix(M, X, Y, O: tl.constexpr, K: tl.constexpr, TRANSPOSE: tl.constexpr,
             W: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0)
    ch = tl.arange(0, B)
    for i in range(O):
        v = tl.full((B,), 0., tl.float32)
        for j in tl.static_range(K):
            if TRANSPOSE:
                w = tl.load(M + p * O * K + j * O + i)
            else:
                w = tl.load(M + p * O * K + i * K + j)
            v += w * tl.load(X + (p * K + j) * W + ch, ch < W, 0.)
        tl.store(Y + (p * O + i) * W + ch, v, ch < W)


@triton.jit
def edge_rows(A, B, D, O: tl.constexpr, K: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    ch = tl.arange(0, BLOCK)
    for i in range(O):
        a = tl.load(A + (p * O + i) * W + ch, ch < W, 0.)
        for j in tl.static_range(K):
            b = tl.load(B + (p * K + j) * W + ch, ch < W, 0.)
            tl.store(D + (p * O + i) * K + j, tl.sum(a * b, 0))


@triton.jit
def message_vjp(X, M, R, C, G, Center, Nbr, DY,
                UX, UM, UR, UC, UG, DX, DM, DR, DC, DG, DDY,
                P: tl.constexpr, O: tl.constexpr, RS: tl.constexpr,
                CS: tl.constexpr, GS: tl.constexpr, SECOND: tl.constexpr):
    # Differentiate <dy, scatter(q * M x)>; SECOND differentiates its
    # directional derivative along (ux, um, ur, uc, ug), including w.r.t. dy.
    ep = tl.program_id(0)
    edge = ep // P
    path = ep % P
    row = tl.load(Center + edge) * P + path
    src = tl.load(Nbr + edge) * P + path
    ch = tl.arange(0, 64)
    base = src * 320 + ch
    r = tl.load(R + edge * RS + ch) * 0.125
    c = tl.load(C + edge * CS + path)
    g = tl.load(G + edge * GS + ch)
    q = (r * c) * g
    x0 = tl.load(X + base + 0)
    x1 = tl.load(X + base + 64)
    x2 = tl.load(X + base + 128)
    x3 = tl.load(X + base + 192)
    x4 = tl.load(X + base + 256)
    dx0 = tl.full((64,), 0., tl.float32)
    dx1 = tl.full((64,), 0., tl.float32)
    dx2 = tl.full((64,), 0., tl.float32)
    dx3 = tl.full((64,), 0., tl.float32)
    dx4 = tl.full((64,), 0., tl.float32)
    dq = tl.full((64,), 0., tl.float32)
    if SECOND:
        ur = tl.load(UR + edge * 64 + ch) * 0.125
        uc = tl.load(UC + ep)
        ug = tl.load(UG + edge * 64 + ch)
        uq = (ur * c + r * uc) * g + (r * c) * ug
        udq = tl.full((64,), 0., tl.float32)
        u0 = tl.load(UX + base + 0)
        u1 = tl.load(UX + base + 64)
        u2 = tl.load(UX + base + 128)
        u3 = tl.load(UX + base + 192)
        u4 = tl.load(UX + base + 256)
    for o in range(O):
        off = (ep * O + o) * 5
        dst = (row * O + o) * 64 + ch
        dy = tl.load(DY + dst)
        m0 = tl.load(M + off + 0)
        m1 = tl.load(M + off + 1)
        m2 = tl.load(M + off + 2)
        m3 = tl.load(M + off + 3)
        m4 = tl.load(M + off + 4)
        v = m0 * x0 + m1 * x1 + m2 * x2 + m3 * x3 + m4 * x4
        dq += dy * v
        dv = dy * q
        if SECOND:
            a0 = tl.load(UM + off + 0)
            a1 = tl.load(UM + off + 1)
            a2 = tl.load(UM + off + 2)
            a3 = tl.load(UM + off + 3)
            a4 = tl.load(UM + off + 4)
            uv = (a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3 + a4 * x4)
            uv += (m0 * u0 + m1 * u1 + m2 * u2 + m3 * u3 + m4 * u4)
            udq += dy * uv
            tl.atomic_add(DDY + dst, uv * q + v * uq, sem="relaxed")
            udv = dy * uq
            dx0 += a0 * dv + m0 * udv
            dx1 += a1 * dv + m1 * udv
            dx2 += a2 * dv + m2 * udv
            dx3 += a3 * dv + m3 * udv
            dx4 += a4 * dv + m4 * udv
            tl.store(DM + off + 0, tl.sum(udv * x0 + dv * u0, 0))
            tl.store(DM + off + 1, tl.sum(udv * x1 + dv * u1, 0))
            tl.store(DM + off + 2, tl.sum(udv * x2 + dv * u2, 0))
            tl.store(DM + off + 3, tl.sum(udv * x3 + dv * u3, 0))
            tl.store(DM + off + 4, tl.sum(udv * x4 + dv * u4, 0))
        else:
            dx0 += m0 * dv
            dx1 += m1 * dv
            dx2 += m2 * dv
            dx3 += m3 * dv
            dx4 += m4 * dv
            tl.store(DM + off + 0, tl.sum(dv * x0, 0))
            tl.store(DM + off + 1, tl.sum(dv * x1, 0))
            tl.store(DM + off + 2, tl.sum(dv * x2, 0))
            tl.store(DM + off + 3, tl.sum(dv * x3, 0))
            tl.store(DM + off + 4, tl.sum(dv * x4, 0))
    tl.atomic_add(DX + base + 0, dx0, sem="relaxed")
    tl.atomic_add(DX + base + 64, dx1, sem="relaxed")
    tl.atomic_add(DX + base + 128, dx2, sem="relaxed")
    tl.atomic_add(DX + base + 192, dx3, sem="relaxed")
    tl.atomic_add(DX + base + 256, dx4, sem="relaxed")
    if SECOND:
        dt = udq * g + dq * ug
        dr = (dt * c + dq * g * uc) * 0.125
        dc = dt * r + dq * g * ur
        dg = udq * (r * c) + dq * (ur * c + r * uc)
    else:
        dr = (dq * g * c) * 0.125
        dc = dq * g * r
        dg = dq * (r * c)
    tl.atomic_add(DR + edge * 64 + ch, dr, sem="relaxed")
    tl.store(DC + ep, tl.sum(dc, 0))
    tl.atomic_add(DG + edge * 64 + ch, dg, sem="relaxed")


@triton.jit
def project_type(X, A, I, J, Y, D: tl.constexpr, W: tl.constexpr, B: tl.constexpr):
    edge = tl.program_id(0)
    ch = tl.arange(0, B)
    i = tl.load(I + edge)
    j = tl.load(J + edge)
    left = tl.full((B,), 0., tl.float32)
    right = tl.full((B,), 0., tl.float32)
    for m in tl.static_range(D):
        a = tl.load(A + edge * D + m)
        left += a * tl.load(X + (i * D + m) * W + ch, ch < W, 0.)
        right += a * tl.load(X + (j * D + m) * W + ch, ch < W, 0.)
    tl.store(Y + edge * (2 * W) + ch, left, ch < W)
    tl.store(Y + edge * (2 * W) + W + ch, right, ch < W)


@triton.jit
def packed_gain(X, M, R, C, G, Center, Nbr, Y, P: tl.constexpr, O: tl.constexpr,
                K: tl.constexpr, W: tl.constexpr, KD: tl.constexpr, B: tl.constexpr,
                SCALE: tl.constexpr, RS: tl.constexpr, CS: tl.constexpr, GS: tl.constexpr):
    ep = tl.program_id(0)
    edge = ep // P
    row = tl.load(Center + edge) * P + ep % P
    src = tl.load(Nbr + edge) * P + ep % P
    ch = tl.arange(0, B)
    k = tl.arange(0, KD)
    live = (k[:, None] < K) & (ch[None, :] < W)
    x = tl.load(X + (src*K + k[:, None])*W + ch[None, :], live, 0.)
    gain = (tl.load(R + edge*RS + ch, ch < W, 0.) * SCALE
            * tl.load(C + edge*CS + ep % P) * tl.load(G + edge*GS + ch, ch < W, 0.))
    for o in range(O):
        m = tl.load(M + (ep*O + o)*K + k, k < K, 0.)
        val = tl.sum(x * m[:, None], 0)
        tl.atomic_add(Y + (row*O + o)*W + ch, val * gain, mask=ch < W, sem="relaxed")


@triton.jit
def packed_vjp(X, M, R, C, G, Center, Nbr, DY, UX, UM, UR, UC, UG, DX, DM, DR, DC, DG, DDY,
               P: tl.constexpr, O: tl.constexpr, K: tl.constexpr, W: tl.constexpr,
               KD: tl.constexpr, B: tl.constexpr, SCALE: tl.constexpr,
               RS: tl.constexpr, CS: tl.constexpr, GS: tl.constexpr, SECOND: tl.constexpr):
    # One path and edge per program. SECOND computes the directional derivative
    # of the first VJP, together with the derivative w.r.t. its incoming cotangent.
    ep = tl.program_id(0)
    edge = ep // P
    row = tl.load(Center + edge) * P + ep % P
    src = tl.load(Nbr + edge) * P + ep % P
    ch = tl.arange(0, B)
    k = tl.arange(0, KD)
    live = (k[:, None] < K) & (ch[None, :] < W)
    src_idx = (src*K + k[:, None])*W + ch[None, :]
    x = tl.load(X + src_idx, live, 0.)
    dx = tl.full((KD, B), 0., tl.float32)
    r = tl.load(R + edge*RS + ch, ch < W, 0.) * SCALE
    c = tl.load(C + edge*CS + ep % P)
    g = tl.load(G + edge*GS + ch, ch < W, 0.)
    q = r * c * g
    dq = tl.full((B,), 0., tl.float32)
    if SECOND:
        ux = tl.load(UX + src_idx, live, 0.)
        ur = tl.load(UR + edge*W + ch, ch < W, 0.) * SCALE
        uc = tl.load(UC + ep)
        ug = tl.load(UG + edge*W + ch, ch < W, 0.)
        uq = (ur*c + r*uc)*g + r*c*ug
        udq = tl.full((B,), 0., tl.float32)
    for o in range(O):
        off = (ep*O + o)*K + k
        dst = (row*O + o)*W + ch
        m = tl.load(M + off, k < K, 0.)
        dy = tl.load(DY + dst, ch < W, 0.)
        v = tl.sum(x * m[:, None], 0)
        dq += dy * v
        dv = dy * q
        if SECOND:
            um = tl.load(UM + off, k < K, 0.)
            uv = tl.sum(x * um[:, None] + ux * m[:, None], 0)
            udq += dy * uv
            tl.atomic_add(DDY + dst, uv*q + v*uq, mask=ch < W, sem="relaxed")
            udv = dy * uq
            dx += um[:, None]*dv[None, :] + m[:, None]*udv[None, :]
            dm = tl.sum(x*udv[None, :] + ux*dv[None, :], 1)
        else:
            dx += m[:, None] * dv[None, :]
            dm = tl.sum(x*dv[None, :], 1)
        tl.store(DM + off, dm, k < K)
    tl.atomic_add(DX + src_idx, dx, mask=live, sem="relaxed")
    if SECOND:
        dt = udq*g + dq*ug
        dr = (dt*c + dq*g*uc) * SCALE
        dc = dt*r + dq*g*ur
        dg = udq*r*c + dq*(ur*c + r*uc)
    else:
        dr = dq*g*c * SCALE
        dc = dq*g*r
        dg = dq*r*c
    tl.atomic_add(DR + edge*W + ch, dr, mask=ch < W, sem="relaxed")
    tl.store(DC + ep, tl.sum(dc, 0))
    tl.atomic_add(DG + edge*W + ch, dg, mask=ch < W, sem="relaxed")
