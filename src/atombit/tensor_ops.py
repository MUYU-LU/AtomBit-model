"""Cartesian tensor products and index-add reduction.

Features always occupy the final axis. Spatial axes have length three; input
and output ranks are selected by validated (l_in, l_edge, l_out, operation) paths.
"""

from __future__ import annotations

from typing import Optional

import torch

DEFAULT_FLOAT_DTYPE = torch.float32


def scatter_add(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    """Small ``torch_scatter.scatter_add``-compatible implementation."""

    if index.dtype != torch.long:
        index = index.long()
    if dim < 0:
        dim += src.ndim
    if not 0 <= dim < src.ndim:
        raise ValueError(f"invalid dim={dim} for source with ndim={src.ndim}")

    if dim != 0:
        src = src.movedim(dim, 0)
    if index.ndim != 1 or index.shape[0] != src.shape[0]:
        raise ValueError("index must be one-dimensional and match src along scatter dim")

    if dim_size is None:
        dim_size = 0 if index.numel() == 0 else int(index.max().item()) + 1
    out = torch.zeros(
        (int(dim_size),) + tuple(src.shape[1:]),
        dtype=src.dtype,
        device=src.device,
    )
    if src.numel() > 0:
        out.index_add_(0, index, src)
    if dim != 0:
        out = out.movedim(0, dim)
    return out


def spatial_cross(a: torch.Tensor, b: torch.Tensor, dim: int) -> torch.Tensor:
    """AMP may project a node in BF16 while the spatial basis stays FP32."""
    if a.dtype != b.dtype:
        common = torch.promote_types(a.dtype, b.dtype)
        a, b = a.to(common), b.to(common)
    return torch.linalg.cross(a, b, dim=dim)


def tensor_product(
    h_trans: torch.Tensor,
    geom: torch.Tensor,
    l_in: int,
    l_edge: int,
    op_type: str,
) -> torch.Tensor:
    """Apply one reference Cartesian product after channel transformation."""
    res = None
    if op_type == 'prod':
        if l_in == 0 and l_edge == 0:
            res = h_trans * geom
        elif l_in == 0 and l_edge == 1:
            res = h_trans.unsqueeze(1) * geom
        elif l_in == 0 and l_edge == 2:
            res = h_trans.unsqueeze(1).unsqueeze(1) * geom
        elif l_in == 1 and l_edge == 0:
            res = h_trans * geom.unsqueeze(1)
        elif l_in == 2 and l_edge == 0:
            res = h_trans * geom.unsqueeze(1).unsqueeze(1)
    elif op_type == 'dot':
        res = torch.sum(h_trans * geom, dim=1)
    elif op_type == 'cross':
        g = geom.unsqueeze(-1) if geom.dim() == 2 else geom
        res = spatial_cross(h_trans, g, dim=1)
    elif op_type == 'outer':
        outer = h_trans.unsqueeze(2) * geom.unsqueeze(1)
        sym = 0.5 * (outer + outer.transpose(1, 2))
        trace = (h_trans * geom).sum(dim=1) / 3.0
        res = sym
        res[:, 0, 0, :] -= trace
        res[:, 1, 1, :] -= trace
        res[:, 2, 2, :] -= trace
    elif op_type == 'mat_vec':
        res = (h_trans * geom.unsqueeze(1)).sum(dim=2)
    elif op_type == 'vec_mat':
        res = (h_trans.unsqueeze(2) * geom).sum(dim=1)
    elif op_type == 'double_dot':
        res = torch.sum(h_trans * geom, dim=(1, 2))
    elif op_type == 'mat_mul_sym':
        e_dim, i_dim, k_dim, f_dim = h_trans.shape
        j_dim = geom.shape[2]
        raw = torch.zeros((e_dim, i_dim, j_dim, f_dim), dtype=h_trans.dtype, device=h_trans.device)
        for k_idx in range(k_dim):
            raw.add_(h_trans[:, :, k_idx, :].unsqueeze(2) * geom[:, k_idx, :, :].unsqueeze(1))
        sym = 0.5 * (raw + raw.transpose(1, 2))
        trace = (sym[:, 0, 0, :] + sym[:, 1, 1, :] + sym[:, 2, 2, :]) / 3.0
        res = sym
        res[:, 0, 0, :] -= trace
        res[:, 1, 1, :] -= trace
        res[:, 2, 2, :] -= trace
    elif op_type == 'vec_cross_tensor':
        v_broad = h_trans.unsqueeze(2)
        res_raw = spatial_cross(v_broad, geom, dim=1)
        res_sym = 0.5 * (res_raw + res_raw.transpose(1, 2))
        trace = (res_sym[:, 0, 0, :] + res_sym[:, 1, 1, :] + res_sym[:, 2, 2, :]) / 3.0
        res = res_sym
        res[:, 0, 0, :] -= trace
        res[:, 1, 1, :] -= trace
        res[:, 2, 2, :] -= trace
    elif op_type == 'tensor_cross_vector':
        v_broad = geom.unsqueeze(2)
        term1 = spatial_cross(v_broad, h_trans, dim=1)
        term2 = spatial_cross(v_broad, h_trans.transpose(1, 2), dim=1).transpose(1, 2)
        res_raw = term1 + term2
        res_sym = 0.5 * (res_raw + res_raw.transpose(1, 2))
        trace = (res_sym[:, 0, 0, :] + res_sym[:, 1, 1, :] + res_sym[:, 2, 2, :]) / 3.0
        res = res_sym
        res[:, 0, 0, :] -= trace
        res[:, 1, 1, :] -= trace
        res[:, 2, 2, :] -= trace
    elif op_type == 'tensor_commutator':
        a00, a01, a02 = (h_trans[:, 0, 0, :], h_trans[:, 0, 1, :], h_trans[:, 0, 2, :])
        a10, a11, a12 = (h_trans[:, 1, 0, :], h_trans[:, 1, 1, :], h_trans[:, 1, 2, :])
        a20, a21, a22 = (h_trans[:, 2, 0, :], h_trans[:, 2, 1, :], h_trans[:, 2, 2, :])
        b00, b01, b02 = (geom[:, 0, 0, :], geom[:, 0, 1, :], geom[:, 0, 2, :])
        b10, b11, b12 = (geom[:, 1, 0, :], geom[:, 1, 1, :], geom[:, 1, 2, :])
        b20, b21, b22 = (geom[:, 2, 0, :], geom[:, 2, 1, :], geom[:, 2, 2, :])
        res = torch.empty((h_trans.shape[0], 3, h_trans.shape[-1]), dtype=h_trans.dtype, device=h_trans.device)
        res[:, 0, :] = a20 * b01 + a21 * b11 + a22 * b21 - (b20 * a01 + b21 * a11 + b22 * a21)
        res[:, 1, :] = a00 * b02 + a01 * b12 + a02 * b22 - (b00 * a02 + b01 * a12 + b02 * a22)
        res[:, 2, :] = a10 * b00 + a11 * b10 + a12 * b20 - (b10 * a00 + b11 * a10 + b12 * a20)
    if res is None:
        raise ValueError(f"unsupported tensor product {(l_in, l_edge, op_type)!r}")
    return res
