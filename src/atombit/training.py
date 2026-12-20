"""Single-device research training with explicit labels and resumable sampling.

The original Huber formula is 0.5*error**2 below delta, and
delta*(abs(error)-0.5*delta) otherwise. Conditional Huber scales force delta by
1, .7, .4, or .1 for target-vector norms <100, [100,200), [200,300), or >=300.
It requires complete observed force vectors; use Huber for component masks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch

from .checkpoint import capture_rng_state, file_sha256, restore_checkpoint, restore_rng_state, save_checkpoint
from .data import collate_graphs
from .evaluation import MetricAccumulator, check_energy_reference, check_split_overlap, evaluate, validate_dataset_contract
from .prediction import predict


@dataclass(frozen=True)
class TrainingConfig:
    """``steps`` is the target total optimizer step, including resumed steps."""

    steps: int = 4
    batch_size: int = 1
    lr: float = 1e-3
    seed: int = 0
    dtype: str = "float32"
    energy_mode: str = "residual"
    force_mode: str = "gradient"
    energy_weight: float = 10.0
    force_weight: float = 10.0
    stress_weight: float = 10.0
    energy_loss: str = "huber"
    force_loss: str = "conditional_huber"
    stress_loss: str = "huber"
    huber_delta: float = 0.01
    device: str = "cpu"
    shuffle: bool = False
    validation_interval: int = 0
    checkpoint_interval: int = 0
    max_wall_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in ("steps", "batch_size", "seed"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < (1 if name != "seed" else 0):
                raise ValueError(f"{name} must be an integer >= {1 if name != 'seed' else 0}")
        for name in ("lr", "huber_delta", "energy_weight", "force_weight", "stress_weight"):
            value = getattr(self, name)
            if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value) or value < 0 or (name in {"lr", "huber_delta"} and value == 0):
                raise ValueError(f"{name} must be finite and {'positive' if name in {'lr', 'huber_delta'} else 'nonnegative'}")
        if not any((self.energy_weight, self.force_weight, self.stress_weight)):
            raise ValueError("at least one loss weight must be positive")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")
        if self.energy_mode not in {"raw", "residual", "total"}:
            raise ValueError("energy_mode must be raw, residual, or total")
        if self.force_mode not in {"gradient", "direct"}:
            raise ValueError("force_mode must be gradient or direct")
        if self.energy_loss != "huber" or self.stress_loss != "huber" or self.force_loss not in {"huber", "conditional_huber", "mse"}:
            raise ValueError("energy/stress loss must be huber; force loss must be huber, conditional_huber, or mse")
        if not isinstance(self.device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be cpu, cuda, or cuda:<nonnegative index>")
        if type(self.shuffle) is not bool:
            raise ValueError("shuffle must be a boolean")
        for name in ("validation_interval", "checkpoint_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer (0 disables periodic work)")
        if self.max_wall_seconds is not None and (isinstance(self.max_wall_seconds, bool) or not isinstance(self.max_wall_seconds, (int, float)) or not math.isfinite(self.max_wall_seconds) or self.max_wall_seconds <= 0):
            raise ValueError("max_wall_seconds must be a finite positive number or null")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingConfig":
        if not isinstance(data, Mapping):
            raise ValueError("training configuration must be an object")
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown training options: {sorted(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LearningRateFork:
    """An explicit new run from a fixed training snapshot, changing only LR.

    The output directory is supplied to ``train`` and bound in its fork record.
    The unchanged-LR control arm uses this same entry point and budget clock.
    """

    parent_checkpoint: str | Path
    parent_sha256: str
    task: str
    old_lr: float
    new_lr: float

    def __post_init__(self) -> None:
        if not isinstance(self.parent_checkpoint, (str, Path)) or not str(self.parent_checkpoint):
            raise ValueError("fork parent_checkpoint must be a nonempty path")
        if not isinstance(self.parent_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.parent_sha256):
            raise ValueError("fork parent_sha256 must be a lowercase SHA256")
        if not isinstance(self.task, str) or not self.task.strip():
            raise ValueError("fork task must be a nonempty string")
        for name in ("old_lr", "new_lr"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"fork {name} must be finite and positive")


def state_sha256(value: Any) -> str:
    """Canonical identity of nested state; tensor device and list/tuple are ignored.

    Tensor dtype, shape and exact bytes are included. This permits independent
    comparison of CPU-loaded checkpoints and restored device state, including
    JSON-roundtripped sampler state. It does not perform a model calculation.
    """
    digest = hashlib.sha256()

    def token(data: bytes) -> None:
        digest.update(str(len(data)).encode() + b":" + data)

    def visit(item: Any) -> None:
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            token(b"tensor")
            token(str(tensor.dtype).encode())
            visit(list(tensor.shape))
            token(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, Mapping):
            token(b"mapping")
            token(str(len(item)).encode())
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            token(b"sequence")
            token(str(len(item)).encode())
            for member in item:
                visit(member)
        elif item is None or type(item) in (str, int, float, bool):
            token(type(item).__name__.encode())
            token(json.dumps(item, allow_nan=False, separators=(",", ":")).encode())
        else:
            raise TypeError(f"unsupported state identity value: {type(item).__name__}")

    visit(value)
    return digest.hexdigest()


def _optimizer_without_lr(state: Mapping[str, Any]) -> dict[str, Any]:
    return {**state, "param_groups": [{key: value for key, value in group.items() if key != "lr"}
                                      for group in state["param_groups"]]}


def _fork_state_identity(model, optimizer, sampler, device) -> dict[str, str]:
    state = optimizer.state_dict()
    return {"model_sha256": state_sha256(model.state_dict()),
            "optimizer_sha256": state_sha256(state),
            "optimizer_without_lr_sha256": state_sha256(_optimizer_without_lr(state)),
            "rng_sha256": state_sha256(capture_rng_state(device)),
            "sampler_sha256": state_sha256(sampler.state_dict())}


def seed_everything(seed: int) -> None:
    """Seed before model construction for reproducible fresh runs."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def huber_values(error: torch.Tensor, delta: float | torch.Tensor) -> torch.Tensor:
    absolute = error.abs()
    return torch.where(absolute < delta, 0.5 * error.square(), delta * (absolute - 0.5 * delta))


def masked_huber(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, *, delta: float = 0.01, conditional: bool = False) -> tuple[torch.Tensor | None, int]:
    """Return valid-component mean and count; no labels yields (None, 0)."""
    if prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("prediction, target, and bool mask must have identical shapes")
    count = int(mask.sum().item())
    if not count:
        return None, 0
    selected_pred, selected_target = prediction[mask], target[mask]
    if not torch.isfinite(selected_pred).all() or not torch.isfinite(selected_target).all():
        raise ValueError("non-finite prediction or valid training label")
    actual_delta: float | torch.Tensor = delta
    if conditional:
        if target.ndim != 2 or target.shape[1] != 3:
            raise ValueError("conditional_huber requires force vectors with shape [N,3]")
        if (mask.any(dim=1) != mask.all(dim=1)).any():
            raise ValueError("conditional_huber requires complete force-vector labels; use huber for partial component masks")
        safe_target = torch.where(mask, target, torch.zeros_like(target))
        norms = torch.linalg.vector_norm(safe_target, dim=1, keepdim=True)
        scale = torch.ones_like(norms)
        scale = torch.where(norms >= 100, 0.7, scale)
        scale = torch.where(norms >= 200, 0.4, scale)
        scale = torch.where(norms >= 300, 0.1, scale)
        actual_delta = (delta * scale).expand_as(target)[mask]
    loss = huber_values(selected_pred - selected_target, actual_delta).sum() / count
    if not torch.isfinite(loss):
        raise ValueError("non-finite training loss")
    return loss, count


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor | None, int]:
    """Mean squared error over valid components; missing labels contribute nothing."""
    if prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("prediction, target, and bool mask must have identical shapes")
    count = int(mask.sum().item())
    if not count:
        return None, 0
    selected_pred, selected_target = prediction[mask], target[mask]
    if not torch.isfinite(selected_pred).all() or not torch.isfinite(selected_target).all():
        raise ValueError("non-finite prediction or valid training label")
    loss = (selected_pred - selected_target).square().sum() / count
    if not torch.isfinite(loss):
        raise ValueError("non-finite training loss")
    return loss, count


def compute_losses(batch: Any, outputs: Mapping[str, Any], config: TrainingConfig) -> tuple[torch.Tensor, dict[str, Any]]:
    """Energy mean is per structure after dividing each by its atom count."""
    natoms = batch.natoms.to(device=batch.energy.device, dtype=batch.energy.dtype)
    entries = (
        ("energy", config.energy_weight, None if outputs.get("energy") is None else outputs["energy"].reshape(-1) / natoms, batch.energy / natoms, batch.energy_mask, False),
        ("forces", config.force_weight, outputs.get("forces"), batch.forces, batch.forces_mask, config.force_loss == "conditional_huber"),
        ("stress", config.stress_weight, outputs.get("stress"), batch.stress, batch.stress_mask, False),
    )
    total: torch.Tensor | None = None
    report: dict[str, Any] = {}
    for name, weight, prediction, target, mask, conditional in entries:
        if weight == 0:
            report[name] = {"status": "disabled", "count": 0, "loss": None, "weight": weight}
            continue
        if prediction is None:
            if mask.any():
                raise ValueError(f"{name} supervision requested but prediction is unavailable")
            loss, count = None, 0
        elif name == "forces" and config.force_loss == "mse":
            loss, count = masked_mse(prediction, target, mask)
        else:
            loss, count = masked_huber(prediction, target, mask, delta=config.huber_delta, conditional=conditional)
        report[name] = {"status": "ok" if count else "no_data", "count": count, "loss": float(loss.detach()) if loss is not None else None, "weight": weight}
        if loss is not None:
            weighted = weight * loss
            total = weighted if total is None else total + weighted
    if total is None:
        raise ValueError("batch has no valid labels with a positive loss weight")
    return total, report


def dataset_fingerprint(graphs: Iterable[Any]) -> str:
    """Hash training inputs, labels, masks, order, and declared identities."""
    digest = hashlib.sha256()
    for graph in graphs:
        batch = collate_graphs([graph]).to(device="cpu")
        identity = {"sample_ids": batch.sample_ids, "group_ids": batch.group_ids, "energy_mode": batch.energy_mode, "e0_identity": batch.e0_identity, "units": batch.units}
        research = {name: getattr(graph, name, None) for name in ("comparison_group_id", "identities", "provenance")}
        if any(research.values()):
            identity["research_metadata"] = research
        digest.update(json.dumps(identity, sort_keys=True, allow_nan=False).encode())
        for field in ("z", "pos", "edge_index", "shifts_int", "cell", "has_cell", "energy", "forces", "stress", "energy_mask", "forces_mask", "stress_mask"):
            tensor = getattr(batch, field).detach().cpu().contiguous()
            digest.update(f"{field}:{tensor.dtype}:{list(tensor.shape)}:".encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def prepare_output_directory(output_dir: str | Path, filenames: Iterable[str]) -> Path:
    """Create output only after verifying planned files do not already exist."""
    path = Path(output_dir).expanduser().resolve()
    if any(part.lower() == "assets" for part in path.parts):
        raise ValueError("training/evaluation outputs cannot be written under an assets directory")
    for name in filenames:
        if (path / name).exists():
            raise FileExistsError(f"output already exists: {path / name}; use a fresh output directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, value: Any) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


class ResumableBatchSampler:
    """Explicit epoch permutation and next-unseen cursor, using a private RNG."""

    def __init__(self, size: int, batch_size: int, *, shuffle: bool, seed: int):
        if type(size) is not int or size < 1 or type(batch_size) is not int or batch_size < 1:
            raise ValueError("sampler size and batch_size must be positive integers")
        self.size, self.batch_size, self.shuffle, self.seed = size, batch_size, shuffle, seed
        self.rng = random.Random(seed)
        self.epoch, self.cursor = 0, 0
        self.order = list(range(size))
        if shuffle:
            self.rng.shuffle(self.order)

    def next_indices(self) -> list[int]:
        if self.cursor == self.size:
            self.epoch += 1
            self.cursor = 0
            self.order = list(range(self.size))
            if self.shuffle:
                self.rng.shuffle(self.order)
        indices = self.order[self.cursor:self.cursor + self.batch_size]
        self.cursor += len(indices)
        return indices

    @property
    def samples_seen(self) -> int:
        return self.epoch * self.size + self.cursor

    def state_dict(self) -> dict[str, Any]:
        return {"format_version": 1, "size": self.size, "batch_size": self.batch_size, "shuffle": self.shuffle,
                "seed": self.seed, "epoch": self.epoch, "cursor": self.cursor,
                "order": list(self.order), "rng_state": self.rng.getstate()}

    def restore(self, state: Mapping[str, Any] | None, *, step: int) -> None:
        batches_per_epoch = math.ceil(self.size / self.batch_size)
        if state is None:
            if self.shuffle:
                raise ValueError("shuffled resume requires a recorded sampler state")
            # Old sequential checkpoints encode the next batch in global step.
            complete_epochs, remaining_batches = divmod(step, batches_per_epoch)
            self.epoch = complete_epochs - int(step > 0 and remaining_batches == 0)
            self.cursor = self.size if step > 0 and remaining_batches == 0 else remaining_batches * self.batch_size
            return
        required = {"format_version": 1, "size": self.size, "batch_size": self.batch_size, "shuffle": self.shuffle, "seed": self.seed}
        if any(state.get(key) != value for key, value in required.items()):
            raise ValueError("resume sampler configuration differs")
        order, epoch, cursor = state.get("order"), state.get("epoch"), state.get("cursor")
        if not isinstance(order, list) or any(type(index) is not int for index in order) or sorted(order) != list(range(self.size)):
            raise ValueError("resume sampler order must be a permutation of dataset indices")
        if not self.shuffle and order != list(range(self.size)):
            raise ValueError("sequential resume sampler order must follow dataset indices")
        if type(epoch) is not int or epoch < 0 or type(cursor) is not int or not 0 <= cursor <= self.size:
            raise ValueError("invalid resume sampler epoch or cursor")
        if cursor != self.size and cursor % self.batch_size != 0:
            raise ValueError("resume sampler cursor is not at a batch boundary")
        if epoch * batches_per_epoch + math.ceil(cursor / self.batch_size) != step:
            raise ValueError("resume sampler state does not match the optimizer step")
        def tuples(value):
            return tuple(tuples(item) for item in value) if isinstance(value, (list, tuple)) else value
        self.rng.setstate(tuples(state["rng_state"]))
        self.epoch, self.cursor, self.order = epoch, cursor, list(order)


def _resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA training requested but CUDA is unavailable")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is unavailable")
        device = torch.device("cuda", index)
    return device


def _recipe(config: TrainingConfig) -> dict[str, Any]:
    values = config.to_dict()
    for name in ("steps", "device", "validation_interval", "checkpoint_interval", "max_wall_seconds"):
        values.pop(name)
    return values


def train(model: torch.nn.Module, dataset: Iterable[Any], config: TrainingConfig, *, output_dir: str | Path, e0: Mapping[int, float] | None = None, resume_checkpoint: str | Path | None = None, learning_rate_fork: LearningRateFork | None = None, metadata: Mapping[str, Any] | None = None, validation_dataset: Iterable[Any] | None = None, clear_wall_time_limit: bool = False, require_complete_rng_restore: bool = False, stop_requested: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Train on one device with durable events and independent checkpoints.

    ``steps`` is the total optimizer-step ceiling. Sampling is sequential by
    default, or one saved permutation per epoch with ``shuffle=True``. Resume
    keeps data, loss, precision, seed and sampler settings fixed; the step cap,
    device, validation/save intervals and wall cap may be explicitly changed.

    The wall cap covers active time in the saved budget window plus this
    invocation (including preparation and validation). Old checkpoints without
    a separate budget clock use cumulative elapsed time. A null resume cap
    inherits a recorded cap. Checks occur between steps/validation batches;
    an in-flight operation and final checkpoint may finish after the deadline.
    A separate run ledger/watchdog must account for hard limits, checkpoint
    finalization, failed invocations, and work abandoned after an older snapshot.

    An explicit ``learning_rate_fork`` restores the same state, permits only its
    declared LR change, and starts a new wall-cap window. Ordinary resume of
    that child continues its window; another explicit fork starts a new one.
    Cumulative elapsed time always includes the parent snapshot's history.
    """
    started = time.monotonic()
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be TrainingConfig")
    fork = learning_rate_fork
    if fork is not None:
        if not isinstance(fork, LearningRateFork):
            raise TypeError("learning_rate_fork must be LearningRateFork")
        if resume_checkpoint is not None:
            raise ValueError("learning-rate fork and ordinary resume are mutually exclusive")
        if config.lr != fork.new_lr:
            raise ValueError("fork new_lr must equal the requested training lr")
        parent_path = Path(fork.parent_checkpoint).expanduser().resolve()
        output_path = Path(output_dir).expanduser().resolve()
        if parent_path == output_path or output_path in parent_path.parents:
            raise ValueError("fork output directory must not contain the parent checkpoint")
        if output_path.exists() and any(output_path.iterdir()):
            raise FileExistsError(f"fork output already exists: {output_path}; use a fresh output directory")
        if file_sha256(parent_path) != fork.parent_sha256:
            raise ValueError("fork parent checkpoint SHA256 does not match")
    if type(clear_wall_time_limit) is not bool or type(require_complete_rng_restore) is not bool:
        raise ValueError("execution flags must be boolean")
    if clear_wall_time_limit and config.max_wall_seconds is not None:
        raise ValueError("clear_wall_time_limit requires max_wall_seconds=None")
    restore_path = fork.parent_checkpoint if fork is not None else resume_checkpoint
    graphs = list(dataset)
    if not graphs:
        raise ValueError("training dataset is empty")
    validate_dataset_contract(graphs, energy_mode=config.energy_mode)
    validation = None if validation_dataset is None else list(validation_dataset)
    if config.validation_interval and validation is None:
        raise ValueError("validation_interval requires validation_dataset")
    identity = check_split_overlap(graphs, validation or ())
    if validation is not None:
        validate_dataset_contract(validation, energy_mode=config.energy_mode)
        check_energy_reference(validation, energy_mode=config.energy_mode, e0=e0,
                               checkpoint_metadata={"metadata": {"e0_identity": graphs[0].e0_identity, "e0_values": e0 or {}, "energy_mode": config.energy_mode}})
    device = _resolve_device(config.device)
    fingerprint = dataset_fingerprint(graphs)
    validation_fingerprint = None if validation is None else dataset_fingerprint(validation)
    model.to(device=device, dtype=getattr(torch, config.dtype))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    sampler = ResumableBatchSampler(len(graphs), config.batch_size, shuffle=config.shuffle, seed=config.seed)
    seed_everything(config.seed)
    step, previous_elapsed = 0, 0.0
    previous_budget_elapsed = 0.0
    budget_scope = "fork_window" if fork is not None else "cumulative_snapshot_time"
    wall_limit = config.max_wall_seconds
    e0_values = {str(key): float(value) for key, value in sorted((e0 or {}).items())}
    run_metadata = dict(metadata or {})
    run_metadata.update({"dataset_sha256": fingerprint, "dataset_size": len(graphs), "energy_mode": config.energy_mode,
                         "e0_identity": graphs[0].e0_identity, "e0_values": e0_values, "validation_dataset_sha256": validation_fingerprint,
                         "batch_order": "shuffled-epochs" if config.shuffle else "sequential-cycle", "device": str(device),
                         "training_config_sha256": hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()})
    run_metadata["clear_wall_time_limit"] = clear_wall_time_limit
    run_metadata["require_complete_rng_restore"] = require_complete_rng_restore
    fork_record = None
    if restore_path is not None:
        restored = restore_checkpoint(restore_path, model, optimizer=optimizer)
        if require_complete_rng_restore:
            rng_status = restored.get("rng_restore", {})
            if rng_status.get("cpu") != "restored" or (device.type == "cuda" and rng_status.get("cuda") != "restored"):
                raise ValueError("resume requires complete CPU and selected-device RNG restoration")
        previous_config = TrainingConfig.from_dict(restored.get("training_config") or {})
        old_recipe, new_recipe = _recipe(previous_config), _recipe(config)
        if fork is not None:
            if restored["source_sha256"] != fork.parent_sha256:
                raise ValueError("fork parent checkpoint SHA256 changed during restoration")
            if previous_config.lr != fork.old_lr:
                raise ValueError("fork old_lr does not match the parent training lr")
            old_recipe.pop("lr")
            new_recipe.pop("lr")
        if old_recipe != new_recipe:
            raise ValueError("resume training configuration differs (only execution limits, device, and recording intervals may change)")
        previous_metadata = restored.get("metadata", restored)
        if previous_metadata.get("dataset_sha256") != fingerprint or previous_metadata.get("e0_values") != e0_values:
            raise ValueError("resume dataset or E0 differs from the saved training inputs")
        if previous_metadata.get("validation_dataset_sha256") is not None and previous_metadata["validation_dataset_sha256"] != validation_fingerprint:
            raise ValueError("resume validation dataset differs from the saved inputs")
        step = int(restored["step"])
        sampler.restore(previous_metadata.get("sampler_state"), step=step)
        if previous_metadata.get("samples_seen", sampler.samples_seen) != sampler.samples_seen:
            raise ValueError("resume samples_seen does not match sampler state")
        previous_elapsed = float(previous_metadata.get("elapsed_seconds", 0.0))
        if not math.isfinite(previous_elapsed) or previous_elapsed < 0:
            raise ValueError("resume elapsed_seconds must be finite and nonnegative")
        if wall_limit is None and fork is None and not clear_wall_time_limit:
            wall_limit = previous_metadata.get("wall_time_limit_seconds", previous_config.max_wall_seconds)
        run_metadata["rng_restore"] = restored.get("rng_restore")
        run_metadata["previous_device"] = previous_metadata.get("device", previous_config.device)
        if fork is None:
            run_metadata["resume_checkpoint_sha256"] = restored["source_sha256"]
            previous_budget_elapsed = previous_metadata.get("wall_time_budget_elapsed_seconds", previous_elapsed)
            if isinstance(previous_budget_elapsed, bool) or not isinstance(previous_budget_elapsed, (int, float)) or not math.isfinite(previous_budget_elapsed) or not 0 <= previous_budget_elapsed <= previous_elapsed:
                raise ValueError("resume wall_time_budget_elapsed_seconds must be finite, nonnegative, and no greater than elapsed_seconds")
            budget_scope = previous_metadata.get("wall_time_budget_scope", "cumulative_snapshot_time")
        else:
            if restored.get("rng_state") is None or previous_metadata.get("sampler_state") is None:
                raise ValueError("learning-rate fork requires saved RNG and sampler state")
            if restored["rng_restore"].get("cpu") != "restored" or (device.type == "cuda" and restored["rng_restore"].get("cuda") != "restored"):
                raise ValueError("learning-rate fork requires all selected-device RNG states restored")
            actual_old_lr = [group["lr"] for group in optimizer.param_groups]
            if not actual_old_lr or any(value != fork.old_lr for value in actual_old_lr):
                raise ValueError("fork parent Adam param-group lr differs from old_lr")
            before = _fork_state_identity(model, optimizer, sampler, device)
            source_state = {"optimizer_sha256": state_sha256(restored["optimizer_state_dict"]),
                            "sampler_sha256": state_sha256(previous_metadata["sampler_state"])}
            source_rng = dict(restored["rng_state"])
            if device.type != "cuda":
                source_rng.pop("cuda", None)
            elif "cuda" in source_rng:
                source_rng["cuda"] = {**source_rng["cuda"], "device_index": device.index}
            source_state["rng_sha256"] = state_sha256(source_rng)
            if any(before[key] != value for key, value in source_state.items()):
                raise ValueError("learning-rate fork restored state differs from its parent")
            for group in optimizer.param_groups:
                group["lr"] = float(fork.new_lr)
            actual_new_lr = [group["lr"] for group in optimizer.param_groups]
            after = _fork_state_identity(model, optimizer, sampler, device)
            if any(value != fork.new_lr for value in actual_new_lr) or any(before[key] != after[key] for key in before if key != "optimizer_sha256"):
                raise ValueError("learning-rate fork changed state beyond the requested lr")
            fork_record = {"format_version": 1, "kind": "learning_rate_fork", "task": fork.task,
                           "parent_checkpoint": str(parent_path), "parent_sha256": fork.parent_sha256,
                           "output_dir": str(output_path), "old_lr": fork.old_lr, "new_lr": fork.new_lr,
                           "actual_parent_param_group_lrs": actual_old_lr, "actual_child_param_group_lrs": actual_new_lr,
                           "parent_step": step, "parent_samples_seen": sampler.samples_seen,
                           "parent_elapsed_seconds": previous_elapsed, "parent_state": source_state,
                           "before_lr_change": before, "after_lr_change": after,
                           "parent_training_config": previous_config.to_dict(), "child_training_config": config.to_dict(),
                           "budget_scope": "new fork window; ordinary resume continues it; cumulative elapsed_seconds retains parent history"}
            run_metadata["learning_rate_fork"] = fork_record
    if step >= config.steps:
        raise ValueError(f"target steps ({config.steps}) must exceed saved step ({step})")
    if wall_limit is not None and (isinstance(wall_limit, bool) or not isinstance(wall_limit, (int, float)) or not math.isfinite(wall_limit) or wall_limit <= 0):
        raise ValueError("saved wall_time_limit_seconds must be finite and positive")
    deadline = None if wall_limit is None else started + wall_limit - previous_budget_elapsed
    output = prepare_output_directory(output_dir, ("checkpoint.pt", "training-log.json", "result.json", "learning-curve.jsonl", "validation.json", "learning-rate-fork.json"))
    for directory in (output / "checkpoints", output / "validation"):
        if directory.exists():
            raise FileExistsError(f"output already exists: {directory}; use a fresh output directory")
    if fork_record is not None:
        write_json(output / "learning-rate-fork.json", fork_record)
    checkpoint = output / "checkpoint.pt"
    model.train()
    logs: list[dict[str, Any]] = []
    checkpoint_paths: list[str] = []
    last_validation: dict[str, Any] | None = None
    last_validation_path: str | None = None
    last_validation_step: int | None = None
    final_validation_path: str | None = None
    samples_seen = sampler.samples_seen
    attempted_indices: list[int] = []
    curve_path = output / "learning-curve.jsonl"

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def elapsed():
        active = time.monotonic() - started
        return previous_elapsed + active, active

    def out_of_time():
        return bool(stop_requested is not None and stop_requested()) or (deadline is not None and time.monotonic() >= deadline)

    def snapshot_metadata(reason=None):
        total, active = elapsed()
        return {**run_metadata, "samples_seen": samples_seen, "sampler_state": sampler.state_dict(),
                "elapsed_seconds": total, "run_elapsed_seconds": active, "wall_time_limit_seconds": wall_limit,
                "wall_time_budget_scope": budget_scope, "wall_time_budget_elapsed_seconds": previous_budget_elapsed + active,
                "elapsed_scope": "active time at snapshot; external run ledger includes finalization and abandoned work",
                "stop_reason": reason, "numerical_reproducibility": "not asserted across devices or software environments"}

    with curve_path.open("x", encoding="utf-8") as stream:
        def event(kind, **values):
            total, active = elapsed()
            record = {"event": kind, "step": step, "samples_seen": samples_seen,
                      "elapsed_seconds": total, "run_elapsed_seconds": active, **values}
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

        def save(path, reason=None):
            synchronize()
            details = snapshot_metadata(reason)
            save_checkpoint(path, model, optimizer=optimizer, step=step, training_config=config.to_dict(), metadata=details)
            checkpoint_paths.append(str(path))
            event("checkpoint", checkpoint=str(path), snapshot_elapsed_seconds=details["elapsed_seconds"])
            return details

        def validate():
            nonlocal last_validation, last_validation_path, last_validation_step
            if validation is None or out_of_time():
                return False
            rng = capture_rng_state(device)
            try:
                report = evaluate(model, validation, batch_size=config.batch_size, energy_mode=config.energy_mode, e0=e0,
                                  forces=config.force_weight > 0, stress=config.stress_weight > 0, force_mode=config.force_mode,
                                  checkpoint_metadata={"metadata": run_metadata}, collect_tail=False,
                                  relative_grouping="comparison", deadline=deadline)
            finally:
                restore_rng_state(rng, device=device)
            synchronize()
            report["step"], report["samples_seen"] = step, samples_seen
            report["elapsed_seconds"], report["run_elapsed_seconds"] = elapsed()
            path = output / "validation" / f"step-{step:08d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, report)
            last_validation, last_validation_path, last_validation_step = report, str(path), step
            event("validation", status=report.get("status", "complete"), validation=report["metrics"],
                  evaluated_structures=report.get("evaluated_structures", report.get("structures", 0)),
                  requested_structures=len(validation), result=str(path))
            return report.get("status", "complete") == "complete" and not out_of_time()

        event("start", device=str(device), training_config=config.to_dict(), dataset_sha256=fingerprint,
              validation_dataset_sha256=validation_fingerprint, resumed=resume_checkpoint is not None,
              learning_rate_fork=fork_record, rng_restore=run_metadata.get("rng_restore"),
              effective_wall_time_limit_seconds=wall_limit, clear_wall_time_limit=clear_wall_time_limit)
        stop_reason = "max_steps"
        try:
            while step < config.steps:
                if out_of_time():
                    stop_reason = "wall_time_limit"
                    break
                indices = sampler.next_indices()
                attempted_indices = indices
                original_batch = collate_graphs([graphs[index] for index in indices])
                batch = original_batch.to(device=device, dtype=getattr(torch, config.dtype))
                want_forces = config.force_weight > 0 and bool(batch.forces_mask.any())
                want_stress = config.stress_weight > 0 and bool(batch.stress_mask.any())
                optimizer.zero_grad(set_to_none=True)
                batch_observer = getattr(model, 'training_batch_observer', None)
                if batch_observer is not None:
                    batch_observer('before_forward', step+1, batch)
                outputs = predict(model, batch, energy_mode=config.energy_mode, e0=e0, forces=want_forces, stress=want_stress,
                                  stress_structures=batch.stress_mask.flatten(1).any(1) if want_stress else None,
                                  create_graph=True, force_mode=config.force_mode)
                loss, components = compute_losses(batch, outputs, config)
                loss.backward()
                if batch_observer is not None:
                    batch_observer('after_backward', step+1, batch)
                if not any(parameter.grad is not None for parameter in model.parameters()):
                    raise ValueError("training loss produced no parameter gradients")
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise ValueError(f"non-finite parameter gradient: {name}")
                optimizer.step()
                for name, parameter in model.named_parameters():
                    if not torch.isfinite(parameter).all():
                        raise ValueError(f"non-finite updated parameter: {name}")
                synchronize()
                step += 1
                samples_seen = sampler.samples_seen
                entry = {"step": step, "loss": float(loss.detach()), "components": components, "sample_ids": list(batch.sample_ids)}
                logs.append(entry)
                metrics = MetricAccumulator(collect_tail=False, relative_grouping="comparison").update(original_batch, outputs).report()["metrics"]
                event("train", **{key: value for key, value in entry.items() if key != "step"}, train=metrics,
                      sample_indices=indices, epoch=sampler.epoch, cursor=sampler.cursor, metrics_phase="before_optimizer_update")
                if out_of_time():
                    stop_reason = "wall_time_limit"
                    break
                if validation is not None and config.validation_interval and step % config.validation_interval == 0:
                    if not validate():
                        stop_reason = "wall_time_limit"
                        break
                if config.checkpoint_interval and step % config.checkpoint_interval == 0:
                    save(output / "checkpoints" / f"step-{step:08d}.pt")
                    if out_of_time():
                        stop_reason = "wall_time_limit"
                        break
            if stop_reason == "max_steps" and validation is not None:
                if last_validation_step != step:
                    if not validate():
                        stop_reason = "wall_time_limit"
                if stop_reason == "max_steps" and last_validation is not None:
                    final_validation_path = str(output / "validation.json")
                    write_json(final_validation_path, last_validation)
            if stop_reason == "wall_time_limit" and stop_requested is not None and stop_requested():
                stop_reason = "requested_stop"
            details = save(checkpoint, stop_reason)
            write_json(output / "training-log.json", logs)
            total_elapsed, run_elapsed = elapsed()
            result = {"status": "complete" if stop_reason == "max_steps" else "stopped", "stop_reason": stop_reason,
                      "step": step, "steps_executed": len(logs), "samples_seen": samples_seen,
                      "elapsed_seconds": total_elapsed, "run_elapsed_seconds": run_elapsed, "device": str(device),
                      "checkpoint": str(checkpoint), "checkpoints": checkpoint_paths, "log": str(output / "training-log.json"),
                      "learning_curve": str(curve_path), "training_config": config.to_dict(), "metadata": details, "identity_checks": identity}
            if last_validation_path is not None:
                result.update({"last_validation": last_validation_path, "last_validation_step": last_validation_step})
            if final_validation_path is not None:
                result.update({"validation": final_validation_path, "validation_step": last_validation_step})
            event("stop", status=result["status"], stop_reason=stop_reason, checkpoint=str(checkpoint))
            write_json(output / "result.json", result)
            return result
        except (Exception, KeyboardInterrupt) as error:
            # Completed events and earlier checkpoints remain available. Never
            # publish an in-flight update as a successful recovery checkpoint.
            event("error", status="failed", exception=type(error).__name__, message=str(error),
                  completed_steps=len(logs), attempted_sample_indices=attempted_indices,
                  last_checkpoint=checkpoint_paths[-1] if checkpoint_paths else None)
            if not (output / "training-log.json").exists():
                write_json(output / "training-log.json", logs)
            raise
