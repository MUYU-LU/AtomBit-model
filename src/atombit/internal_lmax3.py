"""l<=3 edge messages/densities, l<=2 inter-block node states.

The existing Cartesian low-order products and their AA normalization counts
are retained. New CG maps use the already fixed m084 coefficient asset. There
is no h3 state: each block contracts its own rho3 into low-order AA updates.
"""
from __future__ import annotations

import hashlib
import json
from importlib.resources import files

import torch
from torch import nn

from .full_lmax3 import NATURAL3, STATES3, Products, expand_linear, extend_density
from .parity import ROUTES, route_name


def install(model, config):
    """Append high-order routes after construction without moving caller RNG."""
    asset_file = files('atombit').joinpath('assets/lmax3-order2-v1.json')
    raw = asset_file.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    sidecar = files('atombit').joinpath('assets/lmax3-order2-v1.sha256').read_text().strip()
    if digest != config.internal_lmax3_asset_sha256 or digest != sidecar:
        raise ValueError('internal lmax3 coefficient identity mismatch')
    asset = json.loads(raw)
    if (asset['schema'], asset['lmax'], asset['order']) != (1, 3, 2):
        raise ValueError('internal lmax3 coefficient schema mismatch')

    # Input nodes remain l<=2; both edge and output message orders may be 3.
    # Keep old route IDs/row order first, preserving learned/initial low rows.
    new_routes = tuple(
        (row['input'][0], row['input'][1], row['edge'][0],
         row['output'][0], row['output'][1], 'cg3')
        for row in asset['routes'] if row['new_l3'] and row['input'][0] <= 2
    )
    routes = ROUTES + new_routes
    if len(routes) != 48:
        raise ValueError('unexpected internal lmax3 route inventory')

    for index, block in enumerate(model.blocks):
        block.message_order = STATES3
        block.natural_states = NATURAL3
        block.routes = routes
        # state_order deliberately remains the original six low-order types.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.internal_lmax3_seed + 100*index)
            block.l3_product = Products(asset)
            for route in new_routes:
                block.path_weights[route_name(route)] = nn.Linear(
                    config.hidden_dim, config.hidden_dim, bias=False)
            if block.path_radial is not None:
                block.path_radial.network[-1] = expand_linear(
                    block.path_radial.network[-1], len(routes))
            if block.use_gating:
                block.channel_mixer = expand_linear(
                    block.channel_mixer, len(STATES3)*config.hidden_dim)
                block.phys_bias_mlp[-1] = expand_linear(
                    block.phys_bias_mlp[-1], len(STATES3)*config.hidden_dim)
        # Add rho3 inputs, but no h3 outputs or h3 trainable post projections.
        # Last block retains its existing scalar-only output contract.
        extend_density(block.density_update, asset,
                       config.internal_lmax3_seed + 100*index + 1, output_lmax=2)
