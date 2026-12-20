"""Explicit compatibility boundary for trusted historical AtomBit weights.

Production state attribute names are deliberately retained in the rewrite.
The migration table is therefore identity after one optional ``module.`` prefix.
Unknown, colliding, non-tensor and incompatible keys fail before loading.
"""

import io
import pickle
from collections.abc import Mapping

import torch


class LegacyConfig:
    """Inert holder for an old pickled configuration's attribute dictionary."""


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "AtomBitConfig" and module in {
            "src.utils.Utils", "src.utils", "src.Utils", "atombit_model.utils"
        }:
            return LegacyConfig
        return super().find_class(module, name)


def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()


def loads(data, **kwargs):
    return load(io.BytesIO(data), **kwargs)


def migrate_state_dict(raw_state, expected=None, *, strict=True):
    if not isinstance(raw_state, Mapping):
        raise TypeError("model_state_dict must be a mapping")
    state, mapping = {}, {}
    for old_key, value in raw_state.items():
        if not isinstance(old_key, str) or not torch.is_tensor(value):
            raise TypeError("state keys must be strings and values must be tensors")
        key = old_key[7:] if old_key.startswith("module.") else old_key
        if key.startswith("module."):
            raise ValueError(f"only one module. prefix is supported: {old_key!r}")
        if key in state:
            raise ValueError(f"state migration key collision: {old_key!r} -> {key!r}")
        state[key], mapping[old_key] = value, key
    floating = {v.dtype for v in state.values() if v.is_floating_point()}
    if len(floating) != 1:
        raise ValueError("checkpoint state must contain exactly one floating dtype")
    dtype = next(iter(floating))
    if dtype not in {torch.float32, torch.float64}:
        raise ValueError("supported checkpoint floating dtypes are float32 and float64")
    for key, tensor in state.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"non-finite checkpoint state: {key}")
    if expected is not None:
        unknown, missing = set(state) - set(expected), set(expected) - set(state)
        if unknown:
            raise ValueError(f"unknown state keys: {sorted(unknown)}")
        if strict and missing:
            raise ValueError(f"missing state keys: {sorted(missing)}")
        for key, tensor in state.items():
            if tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype:
                raise ValueError(f"state shape/dtype mismatch for {key}: {tuple(tensor.shape)}, {tensor.dtype}")
            if key == "z_mapper" and not torch.equal(tensor.cpu(), expected[key].cpu()):
                raise ValueError("state z_mapper conflicts with configured element mapping")
    return state, dtype, mapping
