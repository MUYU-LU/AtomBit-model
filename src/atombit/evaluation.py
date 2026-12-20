"""Scientific errors accumulated as sums and valid-component counts.

Energy errors and relative energies are in eV/atom, with one observation per
structure. Forces and stresses count observed tensor components. Group IDs are
user-provided identities; no molecule, polymorph, or trajectory is inferred.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

import torch

from .checkpoint import load_e0
from .data import UNITS, collate_graphs
from .prediction import predict


@dataclass
class ErrorTotals:
    """Mergeable sufficient statistics, without averaging batch means."""

    count: int = 0
    absolute_sum: float = 0.0
    squared_sum: float = 0.0

    def add(self, errors: torch.Tensor) -> None:
        values = errors.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if not torch.isfinite(values).all():
            raise ValueError("non-finite prediction or valid label in metrics")
        self.count += values.numel()
        self.absolute_sum += values.abs().sum().item()
        self.squared_sum += values.square().sum().item()

    def merge(self, other: "ErrorTotals") -> "ErrorTotals":
        self.count += other.count
        self.absolute_sum += other.absolute_sum
        self.squared_sum += other.squared_sum
        return self

    def report(self, unit: str) -> dict[str, Any]:
        return {
            "status": "ok" if self.count else "no_data",
            "count": self.count,
            "absolute_sum": self.absolute_sum,
            "squared_sum": self.squared_sum,
            "mae": self.absolute_sum / self.count if self.count else None,
            "rmse": math.sqrt(self.squared_sum / self.count) if self.count else None,
            "unit": unit,
        }


_UNITS = {"energy": "eV/atom", "forces": "eV/angstrom", "stress": "eV/angstrom^3"}


def _new_totals() -> dict[str, ErrorTotals]:
    return {name: ErrorTotals() for name in _UNITS}


def _errors(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("prediction, label, and explicit mask shapes must match")
    if mask.dtype != torch.bool:
        raise ValueError("label masks must have dtype bool")
    # Mask before arithmetic: missing labels may contain NaN placeholders.
    observed_pred, observed_target = prediction[mask], target[mask]
    if not torch.isfinite(observed_pred).all() or not torch.isfinite(observed_target).all():
        raise ValueError("non-finite prediction or valid label in metrics")
    return observed_pred.to(torch.float64) - observed_target.to(torch.float64)


def _metric_tensor(value: torch.Tensor | None) -> torch.Tensor | None:
    """Keep the represented prediction/label values at their original precision."""
    return None if value is None else value.detach().to(device="cpu", dtype=torch.float64)


def _energy_errors(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, natoms: torch.Tensor) -> torch.Tensor:
    # Subtract total energies first. Independently rounded E/N quotients can
    # discard small errors even if both divisions already use float64.
    return _errors(prediction, target, mask) / natoms[mask].to(torch.float64)


def _tail_report(values: list[float], unit: str) -> dict[str, Any]:
    """Exact nearest-rank absolute-error tails, with fixed 95/99 percentiles."""
    ordered = sorted(values)
    count = len(ordered)
    return {"status": "ok" if count else "no_data", "count": count, "unit": unit,
            "definition": "nearest rank ceil(q*n); absolute errors; energy per structure per atom, forces/stress per valid component",
            "p95": ordered[math.ceil(.95 * count) - 1] if count else None,
            "p99": ordered[math.ceil(.99 * count) - 1] if count else None,
            "max": ordered[-1] if count else None}


def _json_tensor(value: torch.Tensor | None) -> Any:
    if value is None:
        return None
    def finite(item):
        if isinstance(item, list):
            return [finite(part) for part in item]
        return None if isinstance(item, float) and not math.isfinite(item) else item
    return finite(value.detach().cpu().tolist())


def _prediction_records(batch: Any, outputs: Mapping[str, Any], first_ordinal: int):
    """Keep original label precision and explicit masks in streamed JSONL rows."""
    for index in range(batch.num_graphs):
        selection = batch.batch == index
        row = {"ordinal": first_ordinal + index, "sample_id": batch.sample_ids[index],
               "group_id": batch.group_ids[index], "comparison_group_id": batch.comparison_group_ids[index],
               "identities": batch.identities[index], "provenance": batch.provenance[index],
               "natoms": int(batch.natoms[index]), "z": _json_tensor(batch.z[selection]),
               "energy_mode": batch.energy_mode, "e0_identity": batch.e0_identity,
               "units": dict(batch.units), "prediction": {}, "target": {}, "mask": {}}
        for name in ("energy", "forces", "stress"):
            original_selection = selection if name == "forces" else index
            prediction = outputs.get(name)
            prediction_selection = selection.to(prediction.device) if name == "forces" and prediction is not None else index
            row["prediction"][name] = _json_tensor(prediction[prediction_selection] if prediction is not None else None)
            row["target"][name] = _json_tensor(getattr(batch, name)[original_selection])
            row["mask"][name] = _json_tensor(getattr(batch, name + "_mask")[original_selection])
        yield row


class MetricAccumulator:
    """Accumulate batches or merge disjoint shards, including group reports.

    A missing prediction (``None``) is skipped. A metric with no evaluated,
    valid labels has ``status='no_data'`` and null MAE/RMSE. Relative energies
    use all unordered within-group pairs. Ranking ignores reference ties;
    predicted ties on non-tied reference pairs count as incorrect.

    Inputs retain their supplied precision, and metric arithmetic uses float64.
    Energy errors divide the total-energy difference by atom count. Relative
    energy rows retain both totals and atom counts; exact ratios of represented
    floats prevent large per-atom baselines from erasing pair differences.
    """

    def __init__(self, *, collect_tail: bool = False, relative_grouping: str = "legacy") -> None:
        if relative_grouping not in {"legacy", "comparison"}:
            raise ValueError("relative_grouping must be legacy or comparison")
        if type(collect_tail) is not bool:
            raise TypeError("collect_tail must be bool")
        self.collect_tail = collect_tail
        self.relative_grouping = relative_grouping
        self.tail_errors = {name: [] for name in _UNITS}
        self.relative_compositions: dict[str, tuple] = {}
        self.totals = _new_totals()
        self.groups: dict[str, dict[str, ErrorTotals]] = {}
        self.energy_rows: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
        self.structures = 0
        self.identified_structures = 0
        self.energy_mode: str | None = None
        self.e0_identity: str | None = None

    def update(self, batch: Any, predictions: Mapping[str, Any]) -> "MetricAccumulator":
        if "energy_mode" in predictions and predictions["energy_mode"] != batch.energy_mode:
            raise ValueError("prediction energy_mode does not match dataset labels")
        if self.energy_mode is not None and (self.energy_mode != batch.energy_mode or self.e0_identity != batch.e0_identity):
            raise ValueError("cannot combine different energy modes or E0 identities")
        self.energy_mode, self.e0_identity = batch.energy_mode, batch.e0_identity
        natoms = batch.natoms.detach().to(device="cpu")
        atom_batch = batch.batch.detach().to(device="cpu")
        values = {
            "energy": (_metric_tensor(None if predictions.get("energy") is None else predictions["energy"].reshape(-1)), _metric_tensor(batch.energy), batch.energy_mask.detach().cpu()),
            "forces": (_metric_tensor(predictions.get("forces")), _metric_tensor(batch.forces), batch.forces_mask.detach().cpu()),
            "stress": (_metric_tensor(predictions.get("stress")), _metric_tensor(batch.stress), batch.stress_mask.detach().cpu()),
        }
        for name, (prediction, target, mask) in values.items():
            if prediction is not None:
                errors = _energy_errors(prediction, target, mask, natoms) if name == "energy" else _errors(prediction, target, mask)
                self.totals[name].add(errors)
                if self.collect_tail:
                    self.tail_errors[name].extend(errors.detach().abs().reshape(-1).tolist())
        for index in range(len(batch.natoms)):
            gid = batch.group_ids[index]
            self.structures += 1
            if gid is not None:
                gid = str(gid)
                self.identified_structures += 1
                group = self.groups.setdefault(gid, _new_totals())
                for name, (prediction, target, mask) in values.items():
                    if prediction is None:
                        continue
                    selection = atom_batch == index if name == "forces" else slice(index, index + 1)
                    errors = (_energy_errors(prediction[selection], target[selection], mask[selection], natoms[selection])
                              if name == "energy" else _errors(prediction[selection], target[selection], mask[selection]))
                    group[name].add(errors)
            relative_gid = gid if self.relative_grouping == "legacy" else batch.comparison_group_ids[index]
            energy_prediction, energy_target, energy_mask = values["energy"]
            if relative_gid is not None and energy_prediction is not None and bool(energy_mask[index]):
                relative_gid = str(relative_gid)
                if self.relative_grouping == "comparison":
                    composition = Counter(batch.z[batch.batch == index].detach().cpu().tolist())
                    divisor = math.gcd(*composition.values())
                    signature = tuple(sorted((z, count // divisor) for z, count in composition.items()))
                    previous = self.relative_compositions.setdefault(relative_gid, signature)
                    if previous != signature:
                        raise ValueError("comparison group contains incompatible chemical compositions")
                self.energy_rows[relative_gid].append((float(energy_prediction[index]), float(energy_target[index]), int(natoms[index])))
        return self

    def merge(self, other: "MetricAccumulator") -> "MetricAccumulator":
        if self.collect_tail != other.collect_tail or self.relative_grouping != other.relative_grouping:
            raise ValueError("cannot merge different metric collection settings")
        if self.energy_mode is not None and other.energy_mode is not None and (self.energy_mode != other.energy_mode or self.e0_identity != other.e0_identity):
            raise ValueError("cannot merge different energy modes or E0 identities")
        for gid, signature in other.relative_compositions.items():
            if gid in self.relative_compositions and self.relative_compositions[gid] != signature:
                raise ValueError("comparison group contains incompatible chemical compositions")
        if self.energy_mode is None:
            self.energy_mode, self.e0_identity = other.energy_mode, other.e0_identity
        for name in _UNITS:
            self.totals[name].merge(other.totals[name])
            self.tail_errors[name].extend(other.tail_errors[name])
        for gid, signature in other.relative_compositions.items():
            self.relative_compositions[gid] = signature
        for gid, source in other.groups.items():
            target = self.groups.setdefault(gid, _new_totals())
            for name in _UNITS:
                target[name].merge(source[name])
        for gid, rows in other.energy_rows.items():
            self.energy_rows[gid].extend(rows)
        self.structures += other.structures
        self.identified_structures += other.identified_structures
        return self

    @staticmethod
    def _relative(rows: list[tuple[float, float, int]]) -> dict[str, Any]:
        absolute_sum, squared_sum, pairs, ranked, correct, reference_ties = 0.0, 0.0, 0, 0, 0, 0
        # Fractions encode exactly the supplied floating-point values, without
        # claiming to recover precision absent from the original tensors. Keep
        # the ratios exact through pair subtraction; round only final errors.
        per_atom = [(Fraction.from_float(prediction) / count, Fraction.from_float(target) / count)
                    for prediction, target, count in rows]
        for i, (pred_i, target_i) in enumerate(per_atom):
            for pred_j, target_j in per_atom[i + 1:]:
                predicted, reference = pred_j - pred_i, target_j - target_i
                error = float(predicted - reference)
                pairs += 1
                absolute_sum += abs(error)
                squared_sum += error * error
                if reference == 0:
                    reference_ties += 1
                else:
                    ranked += 1
                    correct += int(predicted * reference > 0)
        report = ErrorTotals(pairs, absolute_sum, squared_sum).report("eV/atom")
        report.update({"ranking_pairs": ranked, "ranking_correct": correct, "ranking_accuracy": correct / ranked if ranked else None, "reference_ties": reference_ties})
        return report

    def report(self) -> dict[str, Any]:
        groups = {
            gid: {name: totals.report(_UNITS[name]) for name, totals in values.items()}
            for gid, values in sorted(self.groups.items())
        }
        relative = {gid: self._relative(rows) for gid, rows in sorted(self.energy_rows.items())}
        result = {
            "metrics": {name: totals.report(_UNITS[name]) for name, totals in self.totals.items()},
            "structures": self.structures,
            "grouped_structures": self.identified_structures,
            "group_identity_status": "available" if self.identified_structures else "unavailable",
            "energy_mode": self.energy_mode,
            "e0_identity": self.e0_identity,
            "groups": groups,
            "relative_energy": relative,
            "relative_grouping": self.relative_grouping,
        }
        if self.collect_tail:
            result["tail_metrics"] = {name: _tail_report(values, _UNITS[name]) for name, values in self.tail_errors.items()}
        return result


def check_split_overlap(train: Iterable[Any], validation: Iterable[Any] = (), *, raise_on_overlap: bool = True) -> dict[str, Any]:
    """Check only supplied identities; report missing coverage explicitly."""
    train, validation = list(train), list(validation)
    def identities(graphs: list[Any], field: str) -> list[str]:
        return [str(value) for graph in graphs if (value := getattr(graph, field)) is not None]
    train_samples, val_samples = identities(train, "sample_id"), identities(validation, "sample_id")
    train_groups, val_groups = identities(train, "group_id"), identities(validation, "group_id")
    result = {
        "duplicate_train_samples": sorted(key for key, count in Counter(train_samples).items() if count > 1),
        "duplicate_validation_samples": sorted(key for key, count in Counter(val_samples).items() if count > 1),
        "sample_overlap": sorted(set(train_samples) & set(val_samples)),
        "group_overlap": sorted(set(train_groups) & set(val_groups)),
        "missing_train_sample_ids": len(train) - len(train_samples),
        "missing_validation_sample_ids": len(validation) - len(val_samples),
        "missing_train_group_ids": len(train) - len(train_groups),
        "missing_validation_group_ids": len(validation) - len(val_groups),
    }
    result["identity_overlaps"] = {}
    for name in ("molecule_family", "trajectory", "parent"):
        left = {str(value) for graph in train if (value := getattr(graph, "identities", {}).get(name)) is not None}
        right = {str(value) for graph in validation if (value := getattr(graph, "identities", {}).get(name)) is not None}
        result["identity_overlaps"][name] = sorted(left & right)
    overlap = any(result[key] for key in ("duplicate_train_samples", "duplicate_validation_samples", "sample_overlap", "group_overlap"))
    overlap = overlap or any(result["identity_overlaps"].values())
    result["status"] = "overlap" if overlap else "incomplete_identity" if any(result[key] for key in result if key.startswith("missing_")) else "clear"
    if overlap and raise_on_overlap:
        raise ValueError(f"dataset identity overlap: {result}")
    return result


def validate_dataset_contract(graphs: list[Any], *, energy_mode: str) -> None:
    """Check every sample's metadata before a model call or optimizer update.

    The check spans the full declared dataset, so a conflicting identity in a
    later batch is rejected even when only the first batch would be consumed.
    """
    if not graphs:
        raise ValueError("dataset is empty")
    if energy_mode not in {"raw", "residual", "total"}:
        raise ValueError("energy_mode must be raw, residual, or total")
    e0_identity = graphs[0].e0_identity
    for index, graph in enumerate(graphs):
        if graph.energy_mode != energy_mode:
            raise ValueError(f"dataset energy_mode at sample {index} ({graph.energy_mode!r}) does not match configured mode {energy_mode!r}")
        if graph.e0_identity != e0_identity:
            raise ValueError(f"dataset E0 identity differs at sample {index}; one consistent E0 identity is required")
        if dict(graph.units) != UNITS:
            raise ValueError(f"dataset units at sample {index} must match the declared AtomBit units {UNITS}")


def check_energy_reference(graphs: list[Any], *, energy_mode: str, e0: Mapping[int, float] | None = None, checkpoint_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Reject known incompatible residual references; expose missing provenance.

    The core always outputs raw/residual energy. A checkpoint trained against
    total labels can also predict residual energy, or the converse, provided
    the explicit dataset contract and known E0 reference agree. This function
    never transforms labels or invents a reference for a historical checkpoint.
    """
    source = dict(checkpoint_metadata or {})
    recorded = source.get("metadata", {})
    if not isinstance(recorded, Mapping):
        raise ValueError("checkpoint reference metadata must be an object")
    dataset_identity = graphs[0].e0_identity
    source_identity = recorded.get("e0_identity")
    identity_status = "unknown"
    if dataset_identity is not None and source_identity is not None:
        if dataset_identity != source_identity:
            raise ValueError(f"checkpoint E0 identity {source_identity!r} does not match dataset E0 identity {dataset_identity!r}")
        identity_status = "matched"
    offset_status = "not_applied"
    if energy_mode == "total":
        if e0 is None:
            raise ValueError("total energy requires an explicit E0 mapping")
        offsets = load_e0(e0)
        missing = sorted({int(z) for graph in graphs for z in graph.z.tolist()} - offsets.keys())
        if missing:
            raise ValueError(f"E0 missing atomic numbers: {missing}")
        recorded_offsets = recorded.get("e0_values")
        offset_status = "unknown"
        if recorded_offsets:
            if offsets != load_e0(recorded_offsets):
                raise ValueError("explicit total-energy E0 values differ from the checkpoint reference")
            offset_status = "matched"
    source_mode = recorded.get("energy_mode", source.get("label_mode"))
    status = "matched" if identity_status == "matched" and offset_status in {"matched", "not_applied"} else "unknown"
    return {
        "reference_status": status,
        "reference_details": {
            "model_core_energy_mode": "residual",
            "prediction_energy_mode": energy_mode,
            "checkpoint_label_mode": source_mode,
            "dataset_e0_identity": dataset_identity,
            "checkpoint_e0_identity": source_identity,
            "identity_status": identity_status,
            "total_energy_offset_status": offset_status,
            "meaning": "known reference agrees" if status == "matched" else "reference identity or offset provenance is unavailable; no equivalence has been inferred",
        },
    }


def evaluate(model: torch.nn.Module, dataset: Iterable[Any], *, batch_size: int = 1, energy_mode: str = "residual", e0: Mapping[int, float] | None = None, forces: bool = True, stress: bool = False, force_mode: str = "gradient", checkpoint_metadata: Mapping[str, Any] | None = None, predictions_path: str | Path | None = None, collect_tail: bool = False, relative_grouping: str = "comparison", deadline: float | None = None) -> dict[str, Any]:
    """Predict at model precision; compare against untouched reference labels."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline)):
        raise ValueError("deadline must be a finite monotonic time or None")
    graphs = list(dataset)
    if not graphs:
        raise ValueError("evaluation dataset is empty")
    validate_dataset_contract(graphs, energy_mode=energy_mode)
    identity = check_split_overlap(graphs)
    reference = check_energy_reference(graphs, energy_mode=energy_mode, e0=e0, checkpoint_metadata=checkpoint_metadata)
    parameter = next(model.parameters())
    accumulator = MetricAccumulator(collect_tail=collect_tail, relative_grouping=relative_grouping)
    stream = None
    if predictions_path is not None:
        target = Path(predictions_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        stream = target.open("x", encoding="utf-8")
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(graphs), batch_size):
            if deadline is not None and time.monotonic() >= deadline:
                break
            batch = collate_graphs(graphs[start:start + batch_size])
            model_batch = batch.to(device=parameter.device, dtype=parameter.dtype)
            if batch.energy_mode != energy_mode:
                raise ValueError(f"dataset energy_mode {batch.energy_mode!r} does not match prediction mode {energy_mode!r}")
            outputs = predict(model, model_batch, energy_mode=energy_mode, e0=e0, forces=forces, stress=stress,
                              stress_structures=model_batch.stress_mask.flatten(1).any(1) if stress else None, force_mode=force_mode)
            accumulator.update(batch, outputs)
            if stream is not None:
                for record in _prediction_records(batch, outputs, start):
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
    finally:
        model.train(was_training)
        if stream is not None:
            stream.close()
    result = accumulator.report()
    result.update(status="complete" if accumulator.structures == len(graphs) else "incomplete_wall_time",
                  evaluated_structures=accumulator.structures, requested_structures=len(graphs))
    result.update({"identity_checks": identity, "force_mode": force_mode, "requested": {"energy": True, "forces": forces, "stress": stress}})
    result.update(reference)
    if predictions_path is not None:
        result["predictions"] = {"path": str(Path(predictions_path).resolve()), "format": "jsonl", "structures": accumulator.structures}
    return result
