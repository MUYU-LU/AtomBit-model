"""Versioned, CPU-readable model and training checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Integral
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import compatibility
from .config import AtomBitConfig
from .model import AtomBit

FORMAT_VERSION = 1
MODEL_NAME = "AtomBit"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_data(value, name):
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite JSON data") from exc


def capture_rng_state(cuda_device=None):
    """Capture CPU RNGs and, when explicitly selected, one CUDA generator.

    CPU checkpointing does not initialize CUDA or inspect other GPU devices.
    The stored CUDA byte tensor remains CPU-readable with the native format.
    """
    np_state = np.random.get_state()
    result = {"python": random.getstate(), "torch": torch.random.get_rng_state(),
              "numpy": [np_state[0], np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])]}
    if cuda_device is not None:
        device = torch.device(cuda_device)
        if device.type == "cuda":
            index = torch.cuda.current_device() if device.index is None else device.index
            result["cuda"] = {"device_index": index, "state": torch.cuda.get_rng_state(index).cpu()}
    return result


def restore_rng_state(state, *, device=None):
    """Restore CPU RNGs and the selected destination CUDA device, if supplied.

    A CPU destination ignores saved CUDA state. Moving between CUDA indices
    restores the recorded generator onto the selected destination; this does
    not assert identical numerics across GPU models or software environments.
    """
    if state is None:
        return {"cpu": "unavailable", "cuda": "unavailable"}
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch"].cpu())
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    status = {"cpu": "restored", "cuda": "not_requested"}
    if device is not None and torch.device(device).type == "cuda":
        target = torch.device(device)
        saved_cuda = state.get("cuda")
        if saved_cuda is None:
            status["cuda"] = "unavailable"
        else:
            index = torch.cuda.current_device() if target.index is None else target.index
            torch.cuda.set_rng_state(saved_cuda["state"].cpu(), device=index)
            status["cuda"] = "restored"
    return status


def save_checkpoint(path, model, *, optimizer=None, step=0, training_config=None, metadata=None):
    """Save a new file; refuses overwrites, including the published source assets."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"checkpoint output already exists: {path}")
    if not isinstance(model, AtomBit):
        raise TypeError("expected an AtomBit model")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    config = _json_data(model.cfg.to_dict(), "model config")
    payload = {"format_version": FORMAT_VERSION, "model_name": MODEL_NAME,
               "model_config": config, "model_state_dict": model.state_dict(),
               "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
               "step": step, "training_config": _json_data(training_config or {}, "training config"),
               "metadata": _json_data(metadata or {}, "metadata"),
               "rng_state": capture_rng_state(next(model.parameters()).device)}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents an original asset being overwritten in a race.
    with path.open("xb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def _read(path, *, trusted_legacy=False):
    if trusted_legacy:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False, pickle_module=compatibility)
    else:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint payload must be a mapping")
    if "format_version" in payload:
        if payload["format_version"] != FORMAT_VERSION or payload.get("model_name") != MODEL_NAME:
            raise ValueError("unsupported checkpoint format_version or model_name")
        raw = payload["model_config"]
        if isinstance(raw, Mapping) and raw.get("layers") is not None and "joint_norm_eps" not in raw:
            # Pre-m128 plans always used 1e-5 for joint statistics. Native
            # checkpoints include resolved switches, even when YAML omitted them.
            raw = {"degree_norm": "hard", "block_joint_norm": False, **raw, "joint_norm_eps": 1e-5}
        config = AtomBitConfig.from_dict(raw, from_checkpoint=True)
        legacy = False
    else:
        if not trusted_legacy:
            raise ValueError("historical checkpoint requires trusted_legacy=True")
        raw = payload.get("model_config")
        if isinstance(raw, compatibility.LegacyConfig):
            raw = vars(raw)
        if not isinstance(raw, Mapping):
            raise TypeError("legacy model_config must be a mapping or recognized configuration")
        config = AtomBitConfig.from_legacy(raw)
        legacy = True
    state, dtype, mapping = compatibility.migrate_state_dict(payload.get("model_state_dict"))
    metadata = {"format_version": payload.get("format_version"), "legacy": legacy,
                "source_sha256": file_sha256(path), "state_dtype": str(dtype),
                "state_tensor_count": len(state), "state_key_mapping": mapping,
                "step": payload.get("step", 0), "epoch": payload.get("epoch"),
                "label_mode": payload.get("label_mode", payload.get("metadata", {}).get("label_mode")),
                "training_config": payload.get("training_config", {}), "metadata": payload.get("metadata", {}),
                "optimizer_state_dict": payload.get("optimizer_state_dict"), "rng_state": payload.get("rng_state")}
    return config, state, dtype, metadata


def load_checkpoint(path, *, trusted_legacy=False, strict=True):
    """Load native weights safely by default; legacy pickle requires explicit trust."""
    config, state, dtype, metadata = _read(path, trusted_legacy=trusted_legacy)
    model = AtomBit(config).to(dtype=dtype)
    compatibility.migrate_state_dict(state, model.state_dict(), strict=strict)
    model.load_state_dict(state, strict=strict)
    return model, metadata


def _restore_optimizer_devices(optimizer):
    """Match parameter state to each parameter, preserving ordinary Adam's CPU step."""
    def move(value, device):
        if torch.is_tensor(value):
            return value.to(device=device)
        if isinstance(value, dict):
            return {key: move(item, device) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item, device) for item in value]
        if isinstance(value, tuple):
            return tuple(move(item, device) for item in value)
        return value
    for group in optimizer.param_groups:
        cpu_step = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)) and not (group.get("capturable") or group.get("fused"))
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            for key, value in tuple(state.items()):
                state[key] = move(value, "cpu" if key == "step" and cpu_step else parameter.device)


def restore_checkpoint(path, model, optimizer=None):
    """Restore a native training checkpoint, including RNG for the next step."""
    config, state, dtype, metadata = _read(path)
    if config.to_dict() != model.cfg.to_dict():
        raise ValueError("restore model configuration differs from checkpoint")
    compatibility.migrate_state_dict(state, model.state_dict(), strict=True)
    model.load_state_dict(state, strict=True)
    if optimizer is not None:
        if metadata["optimizer_state_dict"] is None:
            raise ValueError("checkpoint has no optimizer state")
        optimizer.load_state_dict(metadata["optimizer_state_dict"])
        _restore_optimizer_devices(optimizer)
    metadata["rng_restore"] = restore_rng_state(metadata["rng_state"], device=next(model.parameters()).device)
    return metadata


def load_e0(source, *, trusted_legacy=False):
    """Read explicit atomic-number offsets; trusted_legacy enables old .pt files."""
    if isinstance(source, Mapping):
        payload = source
    elif source is None:
        return {}
    elif Path(source).suffix.lower() == ".json":
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        if not trusted_legacy:
            raise ValueError("legacy E0 pickle requires trusted_legacy=True")
        payload = torch.load(Path(source), map_location="cpu", weights_only=False)
    if isinstance(payload, Mapping) and "e0_dict" in payload:
        payload = payload["e0_dict"]
    if not isinstance(payload, Mapping):
        raise TypeError("E0 must contain an atomic-number mapping")
    result = {}
    for key, value in payload.items():
        if isinstance(key, bool) or not isinstance(key, (str, Integral)):
            raise ValueError("E0 atomic numbers must be integer keys or integer strings")
        z, offset = int(key), float(value)
        if not 1 <= z <= 118 or not math.isfinite(offset) or z in result:
            raise ValueError("invalid or duplicate E0 atomic number/offset")
        result[z] = offset
    return result
