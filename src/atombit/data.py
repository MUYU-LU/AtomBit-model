"""Validated research graphs, native manifests and the Architecture HDF5 adapter.

Edges are precomputed and directed. Cells contain lattice vectors in their rows;
an integer edge shift ``s`` has Cartesian displacement ``s @ cell``.
No missing-label decision uses a target's numerical value.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
import json
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor


UNITS = {
    "energy": "eV",
    "length": "angstrom",
    "forces": "eV/angstrom",
    "stress": "eV/angstrom^3",
}
_FLOAT_DTYPES = (torch.float32, torch.float64)
_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
_MODES = ("raw", "residual", "total")


def _check_metadata(identities: Mapping[str, str], provenance: Mapping[str, Any]) -> None:
    if not isinstance(identities, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v
                                                for k, v in identities.items()):
        raise TypeError("identities must map identity names to nonempty source identifiers")
    if not isinstance(provenance, dict):
        raise TypeError("provenance must be a JSON object")
    try:
        json.dumps(provenance, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TypeError("provenance must contain finite JSON values") from error


def _check_units(units: Mapping[str, str]) -> None:
    if dict(units) != UNITS:
        raise ValueError(f"units must be {UNITS}; convert source units explicitly")


def _check_identity(energy_mode: str, e0_identity: str | None) -> None:
    if energy_mode not in _MODES:
        raise ValueError(f"energy_mode must be one of {_MODES}")
    if e0_identity is not None and (not isinstance(e0_identity, str) or not e0_identity):
        raise ValueError("e0_identity must be a nonempty string or None")


def _tensor(name: str, value: Tensor, shape: tuple[int, ...], dtype: torch.dtype,
            device: torch.device) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
    if value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if value.device != device:
        raise ValueError(f"{name} must be on {device}, got {value.device}")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _shifts(value: Tensor) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError("shifts_int must be a torch.Tensor")
    if value.dtype in _INTEGER_DTYPES:
        return value.to(dtype=torch.long)
    if value.dtype not in _FLOAT_DTYPES or not bool(torch.isfinite(value).all()):
        raise ValueError("shifts_int must contain finite integers")
    if not bool((value == value.round()).all()):
        raise ValueError("shifts_int must contain integers, not fractional shifts")
    # Bound before casting, including the float64-rounded positive int64 limit.
    if bool((value < -(2**63)).any()) or bool((value >= 2**63).any()):
        raise ValueError("shifts_int values exceed int64 range")
    return value.to(dtype=torch.long)


def _record_shifts(value: Any) -> Tensor:
    """Validate stored numeric values before any tensor dtype inference.

    JSON lists can mix Python integers and floats; NumPy ``tolist`` preserves
    its integer values and the precision of its stored floats. Checking each
    original scalar prevents a float32 default or a mixed array from rounding
    fractions, large integers, or int64 boundaries before validation.
    """
    if isinstance(value, Tensor):
        return _shifts(value)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError("shifts_int must contain rows of numeric values")
    if not value:
        return torch.empty((0, 3), dtype=torch.long)
    rows = []
    for row in value:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("shifts_int must have shape [E, 3]")
        integers = []
        for component in row:
            if isinstance(component, bool):
                raise TypeError("shifts_int must contain numeric integers, not booleans")
            if isinstance(component, Integral):
                integer = int(component)
            elif isinstance(component, Real):
                if not math.isfinite(component):
                    raise ValueError("shifts_int must contain finite integers")
                integer = int(component)
                if component != integer:
                    raise ValueError("shifts_int must contain integers, not fractional shifts")
            else:
                raise TypeError("shifts_int must contain integer or real numeric values")
            # Compare exact Python integers, without rounding the bounds or the
            # value to floating point (notably for uint64 and mixed JSON rows).
            if not -(2**63) <= integer < 2**63:
                raise ValueError("shifts_int values exceed int64 range")
            integers.append(integer)
        rows.append(integers)
    return torch.tensor(rows, dtype=torch.long)


def _mask(value: Tensor | bool | None, shape: tuple[int, ...], pos: Tensor,
          present: bool, name: str) -> Tensor:
    if value is None:
        return torch.full(shape, present, dtype=torch.bool, device=pos.device)
    if isinstance(value, bool):
        value = torch.full(shape, value, dtype=torch.bool, device=pos.device)
    _tensor(name, value, shape, torch.bool, pos.device)
    if not present and bool(value.any()):
        raise ValueError(f"{name} cannot mark an absent target valid")
    return value


def _label(value: Tensor | float | None, shape: tuple[int, ...], pos: Tensor,
           name: str) -> Tensor:
    if value is None:
        return torch.zeros(shape, dtype=pos.dtype, device=pos.device)
    if not isinstance(value, Tensor):
        value = torch.as_tensor(value, dtype=pos.dtype, device=pos.device)
    _tensor(name, value, shape, pos.dtype, pos.device)
    return value


def _validate_geometry(z: Tensor, pos: Tensor, edge_index: Tensor, shifts_int: Tensor,
                       supported_elements: Sequence[int] | None = None) -> None:
    if not isinstance(pos, Tensor) or pos.dtype not in _FLOAT_DTYPES:
        raise TypeError("pos must be a float32 or float64 torch.Tensor")
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
        raise ValueError("pos must have shape [N, 3] with N > 0")
    n = pos.shape[0]
    _tensor("pos", pos, (n, 3), pos.dtype, pos.device)
    _tensor("z", z, (n,), torch.long, pos.device)
    if bool(((z < 1) | (z > 118)).any()):
        raise ValueError("z must contain atomic numbers in 1..118")
    if supported_elements is not None:
        allowed = torch.as_tensor(list(supported_elements), dtype=torch.long, device=z.device)
        if not bool(torch.isin(z, allowed).all()):
            raise ValueError("z contains elements unsupported by the model")
    if not isinstance(edge_index, Tensor) or edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    e = edge_index.shape[1]
    _tensor("edge_index", edge_index, (2, e), torch.long, pos.device)
    _tensor("shifts_int", shifts_int, (e, 3), torch.long, pos.device)
    if e and bool(((edge_index < 0) | (edge_index >= n)).any()):
        raise ValueError("edge_index contains an out-of-range atom index")


def _validate_cells(cell: Tensor, has_cell: Tensor) -> None:
    selected = cell[has_cell]
    if selected.numel():
        volume = torch.linalg.det(selected)
        if not bool(torch.isfinite(volume).all()) or bool((volume == 0).any()):
            raise ValueError("cell must be invertible with finite nonzero volume")


@dataclass
class AtomicGraph:
    """One structure; omitted labels are represented by zero data and false masks.

    Supplied energy/force labels default to fully valid. A supplied stress label
    always needs an explicit ``stress_mask``; ``True`` is a user declaration that
    every component is valid, including zero components.
    """

    z: Tensor
    pos: Tensor
    edge_index: Tensor
    shifts_int: Tensor
    cell: Tensor | None = None
    energy: Tensor | float | None = None
    forces: Tensor | None = None
    stress: Tensor | None = None
    energy_mask: Tensor | bool | None = None
    forces_mask: Tensor | bool | None = None
    stress_mask: Tensor | bool | None = None
    sample_id: str | None = None
    group_id: str | None = None
    energy_mode: str = "residual"
    units: dict[str, str] = field(default_factory=lambda: dict(UNITS))
    e0_identity: str | None = None
    comparison_group_id: str | None = None
    identities: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.shifts_int = _shifts(self.shifts_int)
        _validate_geometry(self.z, self.pos, self.edge_index, self.shifts_int)
        if self.stress is not None and self.stress_mask is None:
            raise ValueError("stress requires an explicit stress_mask; values do not encode validity")
        n = self.pos.shape[0]
        for name, shape in (("energy", ()), ("forces", (n, 3)), ("stress", (3, 3))):
            value = getattr(self, name)
            mask_name = f"{name}_mask"
            setattr(self, mask_name, _mask(getattr(self, mask_name), shape, self.pos,
                                          value is not None, mask_name))
            setattr(self, name, _label(value, shape, self.pos, name))
        self.validate()

    def validate(self, supported_elements: Sequence[int] | None = None) -> AtomicGraph:
        _validate_geometry(self.z, self.pos, self.edge_index, self.shifts_int, supported_elements)
        n = self.pos.shape[0]
        if self.cell is None:
            if bool(self.shifts_int.any()):
                raise ValueError("nonzero periodic shifts require cell")
            if bool(self.stress_mask.any()):
                raise ValueError("stress supervision requires cell")
        else:
            _tensor("cell", self.cell, (3, 3), self.pos.dtype, self.pos.device)
            _validate_cells(self.cell.unsqueeze(0), torch.ones(1, dtype=torch.bool, device=self.pos.device))
        for name, shape in (("energy", ()), ("forces", (n, 3)), ("stress", (3, 3))):
            _tensor(name, getattr(self, name), shape, self.pos.dtype, self.pos.device)
            _tensor(f"{name}_mask", getattr(self, f"{name}_mask"), shape, torch.bool, self.pos.device)
        for name in ("sample_id", "group_id", "comparison_group_id"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string or None")
        _check_metadata(self.identities, self.provenance)
        _check_units(self.units)
        _check_identity(self.energy_mode, self.e0_identity)
        return self

    def to(self, device: torch.device | str | None = None,
           dtype: torch.dtype | None = None) -> AtomicGraph:
        return _move(self, device, dtype)


@dataclass
class GraphBatch:
    z: Tensor
    pos: Tensor
    edge_index: Tensor
    shifts_int: Tensor
    cell: Tensor
    has_cell: Tensor
    batch: Tensor
    num_graphs: int
    natoms: Tensor
    energy: Tensor
    forces: Tensor
    stress: Tensor
    energy_mask: Tensor
    forces_mask: Tensor
    stress_mask: Tensor
    sample_ids: list[str | None]
    group_ids: list[str | None]
    energy_mode: str = "residual"
    units: dict[str, str] = field(default_factory=lambda: dict(UNITS))
    e0_identity: str | None = None
    comparison_group_ids: list[str | None] = field(default_factory=list)
    identities: list[dict[str, str]] = field(default_factory=list)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    # Optional collation hint. () denotes a batch with no periodic cells.
    cell_edge_counts: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.comparison_group_ids:
            self.comparison_group_ids = [None] * self.num_graphs
        if not self.identities:
            self.identities = [{} for _ in range(self.num_graphs)]
        if not self.provenance:
            self.provenance = [{} for _ in range(self.num_graphs)]
        self.shifts_int = _shifts(self.shifts_int)
        self.validate()

    def validate(self, supported_elements: Sequence[int] | None = None) -> GraphBatch:
        _validate_geometry(self.z, self.pos, self.edge_index, self.shifts_int, supported_elements)
        b, n = self.num_graphs, self.pos.shape[0]
        if not isinstance(b, int) or isinstance(b, bool) or b <= 0:
            raise ValueError("num_graphs must be a positive integer")
        d, t = self.pos.device, self.pos.dtype
        for name, shape, dtype in (("cell", (b, 3, 3), t), ("has_cell", (b,), torch.bool),
                                   ("batch", (n,), torch.long), ("natoms", (b,), torch.long),
                                   ("energy", (b,), t), ("forces", (n, 3), t), ("stress", (b, 3, 3), t),
                                   ("energy_mask", (b,), torch.bool), ("forces_mask", (n, 3), torch.bool),
                                   ("stress_mask", (b, 3, 3), torch.bool)):
            _tensor(name, getattr(self, name), shape, dtype, d)
        if bool(((self.batch < 0) | (self.batch >= b)).any()):
            raise ValueError("batch contains an out-of-range structure index")
        if bool((self.natoms <= 0).any()) or not torch.equal(torch.bincount(self.batch, minlength=b), self.natoms):
            raise ValueError("natoms must equal the positive atom counts in batch")
        source, target = self.edge_index
        counts = self.cell_edge_counts
        if counts:
            if (len(counts) != b or any(type(n) is not int or n < 0 for n in counts)
                    or sum(counts) != source.numel()):
                raise ValueError("invalid cell_edge_counts")
            expected = torch.cat([source.new_full((size,), i) for i, size in enumerate(counts)])
            if not torch.equal(self.batch[self.edge_index], expected.expand(2, -1)):
                raise ValueError("edges do not match cell_edge_counts")
        elif not torch.equal(self.batch[source], self.batch[target]):
            raise ValueError("edges may not connect different structures")
        if counts == ():
            if bool(self.has_cell.any() | self.shifts_int.any()):
                raise ValueError("empty cell_edge_counts requires a nonperiodic batch")
        elif bool(self.shifts_int[~self.has_cell[self.batch[source]]].any()):
            raise ValueError("nonzero periodic shifts require cell")
        if bool(self.stress_mask[~self.has_cell].any()):
            raise ValueError("stress supervision requires cell")
        _validate_cells(self.cell, self.has_cell)
        for name in ("sample_ids", "group_ids", "comparison_group_ids"):
            values = getattr(self, name)
            if len(values) != b or any(v is not None and not isinstance(v, str) for v in values):
                raise ValueError(f"{name} must contain one string or None per structure")
        if len(self.identities) != b or len(self.provenance) != b:
            raise ValueError("identities and provenance need one object per structure")
        for identities, provenance in zip(self.identities, self.provenance):
            _check_metadata(identities, provenance)
        _check_units(self.units)
        _check_identity(self.energy_mode, self.e0_identity)
        return self

    def to(self, device: torch.device | str | None = None,
           dtype: torch.dtype | None = None) -> GraphBatch:
        return _move(self, device, dtype)


def _move(graph: AtomicGraph | GraphBatch, device: torch.device | str | None,
          dtype: torch.dtype | None) -> Any:
    if dtype is not None and dtype not in _FLOAT_DTYPES:
        raise TypeError("dtype must be torch.float32 or torch.float64")
    changes = {}
    for spec in fields(graph):
        value = getattr(graph, spec.name)
        if isinstance(value, Tensor):
            changes[spec.name] = value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
    return replace(graph, **changes)


def collate_graphs(graphs: Sequence[AtomicGraph], *, group_cells: bool = False) -> GraphBatch:
    """Concatenate graphs and offset local edge indices without changing labels."""
    if not graphs:
        raise ValueError("cannot collate an empty sequence")
    first = graphs[0]
    for graph in graphs:
        graph.validate()
        if graph.pos.dtype != first.pos.dtype or graph.pos.device != first.pos.device:
            raise ValueError("all graphs must share floating dtype and device before collating")
        if (graph.energy_mode, graph.e0_identity, graph.units) != (first.energy_mode, first.e0_identity, first.units):
            raise ValueError("all graphs must share energy_mode, e0_identity and units")
    counts = [g.z.numel() for g in graphs]
    offsets, offset = [], 0
    for count in counts:
        offsets.append(offset)
        offset += count
    device, dtype = first.pos.device, first.pos.dtype
    edge_counts = None
    if group_cells:
        edge_counts = (tuple(g.edge_index.shape[1] for g in graphs)
                       if any(g.cell is not None for g in graphs) else ())
    return GraphBatch(
        cell_edge_counts=edge_counts,
        z=torch.cat([g.z for g in graphs]), pos=torch.cat([g.pos for g in graphs]),
        edge_index=torch.cat([g.edge_index + offset for g, offset in zip(graphs, offsets)], dim=1),
        shifts_int=torch.cat([g.shifts_int for g in graphs]),
        cell=torch.stack([g.cell if g.cell is not None else torch.eye(3, dtype=dtype, device=device) for g in graphs]),
        has_cell=torch.tensor([g.cell is not None for g in graphs], dtype=torch.bool, device=device),
        batch=torch.cat([torch.full((count,), i, dtype=torch.long, device=device) for i, count in enumerate(counts)]),
        num_graphs=len(graphs), natoms=torch.tensor(counts, dtype=torch.long, device=device),
        energy=torch.stack([g.energy for g in graphs]), forces=torch.cat([g.forces for g in graphs]),
        stress=torch.stack([g.stress for g in graphs]), energy_mask=torch.stack([g.energy_mask for g in graphs]),
        forces_mask=torch.cat([g.forces_mask for g in graphs]), stress_mask=torch.stack([g.stress_mask for g in graphs]),
        sample_ids=[g.sample_id for g in graphs], group_ids=[g.group_id for g in graphs],
        comparison_group_ids=[g.comparison_group_id for g in graphs],
        identities=[dict(g.identities) for g in graphs], provenance=[dict(g.provenance) for g in graphs],
        energy_mode=first.energy_mode, units=dict(first.units), e0_identity=first.e0_identity,
    )


def _json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _integer_data(value: Any, name: str) -> Tensor:
    tensor = torch.as_tensor(value)
    if tensor.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must be stored as integers")
    return tensor.to(torch.long)


def _graph_from_record(record: Mapping[str, Any], meta: Mapping[str, Any], dtype: torch.dtype) -> AtomicGraph:
    required = ("z", "pos", "edge_index", "shifts_int")
    if any(name not in record for name in required):
        raise ValueError(f"each structure needs {required}")
    # Empty JSON arrays have no inferred integer dtype; use a fixed empty shape.
    edges = torch.as_tensor(record["edge_index"])
    if edges.numel() == 0 and tuple(edges.shape) == (2, 0):
        edges = torch.empty((2, 0), dtype=torch.long)
    else:
        edges = _integer_data(record["edge_index"], "edge_index")
    shifts = _record_shifts(record["shifts_int"])
    kwargs: dict[str, Any] = dict(z=_integer_data(record["z"], "z"),
                                  pos=torch.as_tensor(record["pos"], dtype=dtype),
                                  edge_index=edges, shifts_int=shifts)
    for name in ("cell", "energy", "forces", "stress"):
        if record.get(name) is not None:
            kwargs[name] = torch.as_tensor(record[name], dtype=dtype)
    for name in ("energy_mask", "forces_mask", "stress_mask"):
        if name in record:
            if isinstance(record[name], bool):
                kwargs[name] = record[name]
            else:
                mask = torch.as_tensor(record[name])
                if mask.dtype != torch.bool:
                    raise TypeError(f"{name} must be stored as booleans")
                kwargs[name] = mask
    kwargs.update(sample_id=record.get("sample_id"), group_id=record.get("group_id"),
                  comparison_group_id=record.get("comparison_group_id"),
                  identities=record.get("identities", {}), provenance=record.get("provenance", {}),
                  energy_mode=meta["energy_mode"], units=dict(meta["units"]), e0_identity=meta.get("e0_identity"))
    return AtomicGraph(**kwargs)


def _text(value: Any) -> Any:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _hdf5_record(path: Path, group: str) -> dict[str, Any]:
    import h5py
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("format") != "atombit.dataset" or handle.attrs.get("format_version") != 1:
            raise ValueError("unsupported native HDF5 format/version")
        node = handle[group]
        record = {name: node[name][()] for name in node.keys()}
        record.update({name: _text(node.attrs[name]) for name in ("sample_id", "group_id", "comparison_group_id") if name in node.attrs})
        for name in ("identities", "provenance"):
            if name in node.attrs:
                record[name] = json.loads(_text(node.attrs[name]))
        return record


def read_dataset(manifest_path: str | Path) -> list[AtomicGraph]:
    """Read a native JSON manifest, including explicitly selected legacy inputs.

    Data is read eagerly. This small research interface does not decompress or
    scan a dataset tree and never loads an unrestricted Python pickle.
    """
    path = Path(manifest_path)
    meta = _json(path)
    selected = None
    locked_files: dict[Path, str] = {}
    if meta.get("format") == "atombit.subset":
        from .benchmark import validate_subset
        path, meta, selected, locked_files = validate_subset(path)
    if meta.get("format") != "atombit.dataset" or meta.get("format_version") != 1:
        raise ValueError("unsupported dataset manifest format/version")
    if "energy_mode" not in meta or "units" not in meta or "dtype" not in meta:
        raise ValueError("manifest requires explicit energy_mode, units and dtype")
    _check_identity(meta["energy_mode"], meta.get("e0_identity"))
    _check_units(meta["units"])
    if meta["dtype"] not in ("float32", "float64"):
        raise ValueError("manifest dtype must be float32 or float64")
    dtype = getattr(torch, meta["dtype"])
    if "legacy" in meta:
        if "structures" in meta:
            raise ValueError("choose structures or legacy, not both")
        if selected is not None:
            _require_locks([path.parent / meta["legacy"][key] for key in ("metadata", "stress_validity")
                            if isinstance(meta["legacy"].get(key), str)], locked_files)
        entries = _legacy_metadata(path.parent, meta["legacy"])
        if selected is not None:
            _validate_selection(selected, entries)
            required = []
            if "metadata" in meta["legacy"]:
                required.append(path.parent / meta["legacy"]["metadata"])
            if isinstance(meta["legacy"].get("stress_validity"), str):
                required.append(path.parent / meta["legacy"]["stress_validity"])
            for item in selected:
                filename = entries[item["source_index"]]["file_path"]
                if filename.endswith(".pt"):
                    filename = filename[:-3] + ".h5"
                required.append(path.parent / meta["legacy"].get("data_dir", ".") / filename)
            _require_locks(required, locked_files)
        return _read_legacy(path.parent, meta, dtype, entries=entries, selected=selected,
                            source_manifest=path, locked_files=locked_files if selected is not None else None)
    if not isinstance(meta.get("structures"), list):
        raise ValueError("manifest structures must be a list")
    entries = meta["structures"]
    if selected is not None:
        _validate_selection(selected, entries)
        _require_locks([path.parent / entries[item["source_index"]]["hdf5"] for item in selected
                        if "hdf5" in entries[item["source_index"]]], locked_files)
    else:
        selected = [{"source_index": index} for index in range(len(entries))]
    graphs = []
    for item in selected:
        index = item["source_index"]
        record = entries[index]
        if "hdf5" in record:
            record = _hdf5_record(path.parent / record["hdf5"], record["group"])
        record = _selected_record(record, item, path, index)
        if "sample_id" in item:
            from .benchmark import _provenance_references
            _require_locks(_provenance_references(path, record.get("provenance", {})), locked_files)
        graphs.append(_graph_from_record(record, meta, dtype))
    return graphs


def _require_locks(paths: Sequence[Path], locked: Mapping[Path, str]) -> None:
    for path in paths:
        if path.resolve() not in locked:
            raise ValueError(f"subset requires source file checksum: {path}")


def _validate_selection(selected: Sequence[Mapping[str, Any]], entries: Sequence[Mapping[str, Any]]) -> None:
    for item in selected:
        if item["source_index"] >= len(entries):
            raise ValueError("subset source_index is out of range")
        _selected_record(entries[item["source_index"]], item, Path("."), item["source_index"])


def _selected_record(record: Mapping[str, Any], item: Mapping[str, Any], path: Path,
                     index: int) -> dict[str, Any]:
    result = dict(record)
    if "sample_id" in item:
        for name in ("sample_id", "group_id", "comparison_group_id"):
            if name in item:
                if record.get(name) is not None and record[name] != item[name]:
                    raise ValueError(f"subset {name} disagrees with source")
                result[name] = item[name]
        for name in ("identities", "provenance"):
            result[name] = _merge_source_metadata(record.get(name, {}), item.get(name, {}), name)
        # Existing source locators keep their original meaning after migration.
        # The subset manifest itself binds the current intermediate source.
        result["provenance"].setdefault("source_manifest", str(path.resolve()))
        result["provenance"].setdefault("source_index", index)
    return result


def _merge_source_metadata(original: Mapping[str, Any], additions: Mapping[str, Any],
                           name: str) -> dict[str, Any]:
    """Fill missing metadata recursively; never replace declared source facts."""
    if not isinstance(original, dict) or not isinstance(additions, dict):
        raise TypeError(f"{name} must be an object")
    merged = deepcopy(original)
    for key, value in additions.items():
        if key not in merged:
            merged[key] = deepcopy(value)
        elif isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge_source_metadata(merged[key], value, f"{name}.{key}")
        elif merged[key] != value:
            raise ValueError(f"subset {name}.{key} disagrees with source")
    return merged


def _legacy_metadata(root: Path, legacy: Mapping[str, Any]) -> list[dict[str, Any]]:
    if "entries" in legacy and "metadata" in legacy:
        raise ValueError("choose legacy entries or metadata, not both")
    if "entries" in legacy:
        records = legacy["entries"]
    else:
        path = root / legacy["metadata"]
        if path.suffix == ".json":
            records = _json(path)
        elif path.suffix == ".pt":
            records = torch.load(path, map_location="cpu", weights_only=True)
        else:
            raise ValueError("legacy metadata must be JSON or restricted-load .pt")
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError("legacy metadata must be a list of dictionaries")
    return records


def _legacy_stress_validity(root: Path, legacy: Mapping[str, Any], count: int) -> list[Any] | None:
    value = legacy.get("stress_validity")
    if value is None:
        return None
    if isinstance(value, str):
        value = _json(root / value)
    if isinstance(value, dict):
        if set(value) != {"declaration"} or value["declaration"] not in ("all_valid", "all_missing"):
            raise ValueError("stress declaration must be all_valid or all_missing")
        return [value["declaration"] == "all_valid"] * count
    if not isinstance(value, list) or len(value) != count:
        raise ValueError("stress_validity must have one boolean/mask per metadata entry")
    return value


def _read_legacy(root: Path, meta: Mapping[str, Any], dtype: torch.dtype, *,
                 entries: list[dict[str, Any]] | None = None,
                 selected: Sequence[Mapping[str, Any]] | None = None,
                 source_manifest: Path | None = None,
                 locked_files: Mapping[Path, str] | None = None) -> list[AtomicGraph]:
    """Read acc512 Architecture's atom_ptr/edge_ptr flat arrays, with local edges."""
    import h5py

    legacy = meta["legacy"]
    if legacy.get("format") != "architecture-flat-hdf5-v1":
        raise ValueError("legacy format must explicitly be architecture-flat-hdf5-v1")
    if entries is None:
        entries = _legacy_metadata(root, legacy)
    validity = _legacy_stress_validity(root, legacy, len(entries))
    data_dir = root / legacy.get("data_dir", ".")
    graphs = []
    if selected is None:
        selected = [{"source_index": index} for index in range(len(entries))]
    for item in selected:
        ordinal = item["source_index"]
        info = entries[ordinal]
        filename = info["file_path"]
        if not isinstance(filename, str):
            raise TypeError("legacy file_path must be a string")
        if filename.endswith(".pt"):
            filename = filename[:-3] + ".h5"
        index = info["index_in_file"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("legacy index_in_file must be a nonnegative integer")
        with h5py.File(data_dir / filename, "r") as handle:
            ap, ep = handle["atom_ptr"][()], handle["edge_ptr"][()]
            if ap.ndim != 1 or ep.ndim != 1 or len(ap) != len(ep) or len(ap) < 2:
                raise ValueError("legacy atom_ptr/edge_ptr must have equal length >= 2")
            if ap.dtype.kind not in "iu" or ep.dtype.kind not in "iu":
                raise TypeError("legacy pointers must be integers")
            if ap[0] != 0 or ep[0] != 0 or (ap[1:] <= ap[:-1]).any() or (ep[1:] < ep[:-1]).any():
                raise ValueError("legacy pointers must start at zero and delimit valid structures")
            if ap[-1] != handle["z"].shape[0] or ap[-1] != handle["pos"].shape[0] or ap[-1] != handle["force"].shape[0]:
                raise ValueError("legacy atom_ptr does not match atom arrays")
            if handle["edge_index"].ndim != 2 or handle["edge_index"].shape[0] != 2 or ep[-1] != handle["edge_index"].shape[1] or ep[-1] != handle["shifts_int"].shape[0]:
                raise ValueError("legacy edge_ptr does not match edge arrays")
            if index + 1 >= len(ap):
                raise ValueError("legacy index_in_file is out of range")
            count = len(ap) - 1
            if handle["y"].shape[0] != count or handle["cell"].shape[0] != count:
                raise ValueError("legacy structure arrays do not match pointers")
            a, b, e, f = int(ap[index]), int(ap[index + 1]), int(ep[index]), int(ep[index + 1])
            stored_mode = _text(handle.attrs.get("energy_mode"))
            if stored_mode is not None and stored_mode != meta["energy_mode"]:
                raise ValueError("legacy energy_mode conflicts with manifest declaration")
            record: dict[str, Any] = {
                "z": handle["z"][a:b], "pos": handle["pos"][a:b],
                "forces": handle["force"][a:b], "edge_index": handle["edge_index"][:, e:f],
                "shifts_int": handle["shifts_int"][e:f], "energy": handle["y"][index],
                "cell": handle["cell"][index],
                "sample_id": info.get("sample_id"), "group_id": info.get("group_id"),
                "comparison_group_id": info.get("comparison_group_id"),
                "identities": info.get("identities", {}), "provenance": info.get("provenance", {}),
            }
            # Architecture stores y/cell/stress with optional singleton graph dimensions.
            energy = torch.as_tensor(record["energy"])
            if energy.numel() != 1:
                raise ValueError("legacy y must contain one energy per structure")
            record["energy"] = energy.reshape(())
            for name in ("cell",):
                value = torch.as_tensor(record[name])
                if tuple(value.shape) not in ((3, 3), (1, 3, 3)):
                    raise ValueError(f"legacy {name} must have shape [3,3] or [1,3,3]")
                record[name] = value.reshape(3, 3)
            for name in ("energy_mask", "forces_mask"):
                if name in info:
                    record[name] = info[name]
            has_stress = bool(handle.attrs.get("has_stress", False))
            external = validity[ordinal] if validity is not None else info.get("stress_mask")
            if has_stress:
                if external is None:
                    raise ValueError("legacy has_stress is file-level only; supply per-structure stress_validity or an explicit declaration")
                if "stress" not in handle or handle["stress"].shape[0] != count:
                    raise ValueError("legacy has_stress requires a matching stress array")
                value = torch.as_tensor(handle["stress"][index])
                if tuple(value.shape) not in ((3, 3), (1, 3, 3)):
                    raise ValueError("legacy stress must have shape [3,3] or [1,3,3]")
                record.update(stress=value.reshape(3, 3), stress_mask=external)
            elif external is not None:
                mask = torch.as_tensor(external)
                if mask.dtype != torch.bool or bool(mask.any()):
                    raise ValueError("stress validity cannot mark absent legacy stress valid")
        record = _selected_record(record, item, source_manifest or root, ordinal)
        if "sample_id" in item:
            from .benchmark import _provenance_references
            _require_locks(_provenance_references(source_manifest or root, record.get("provenance", {})),
                           locked_files or {})
            record["provenance"].setdefault("raw_file", str((data_dir / filename).resolve()))
            record["provenance"].setdefault("index_in_file", index)
        graphs.append(_graph_from_record(record, meta, dtype))
    return graphs


def write_dataset(manifest_path: str | Path, graphs: Sequence[AtomicGraph],
                  hdf5_path: str | Path | None = None) -> None:
    """Write a new native manifest; optionally place arrays in one HDF5 file.

    Existing paths are refused so fixed inputs are never silently overwritten.
    ``hdf5_path`` is resolved relative to the manifest directory when relative.
    """
    if not graphs:
        raise ValueError("write_dataset requires at least one graph")
    collate_graphs(graphs)  # Enforce a single dtype, energy convention and units.
    path = Path(manifest_path)
    if path.exists():
        raise FileExistsError(path)
    records = []
    for graph in graphs:
        record = {name: getattr(graph, name).detach().cpu().tolist() for name in (
            "z", "pos", "edge_index", "shifts_int", "energy", "forces", "stress",
            "energy_mask", "forces_mask", "stress_mask")}
        record["cell"] = None if graph.cell is None else graph.cell.detach().cpu().tolist()
        record.update(sample_id=graph.sample_id, group_id=graph.group_id,
                      comparison_group_id=graph.comparison_group_id,
                      identities=dict(graph.identities), provenance=dict(graph.provenance))
        records.append(record)
    first = graphs[0]
    meta: dict[str, Any] = {"format": "atombit.dataset", "format_version": 1,
                            "dtype": str(first.pos.dtype).removeprefix("torch."),
                            "energy_mode": first.energy_mode, "units": dict(first.units),
                            "e0_identity": first.e0_identity, "structures": records}
    if hdf5_path is not None:
        import h5py
        target = Path(hdf5_path)
        if not target.is_absolute():
            target = path.parent / target
        if target.exists() or target.resolve() == path.resolve():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(target, "x") as handle:
            handle.attrs.update(format="atombit.dataset", format_version=1)
            for index, graph in enumerate(graphs):
                node = handle.create_group(f"structures/{index:06d}")
                for name in ("z", "pos", "edge_index", "shifts_int", "cell", "energy", "forces", "stress",
                             "energy_mask", "forces_mask", "stress_mask"):
                    value = getattr(graph, name)
                    if value is not None:
                        node.create_dataset(name, data=value.detach().cpu().numpy())
                for name in ("sample_id", "group_id", "comparison_group_id"):
                    if getattr(graph, name) is not None:
                        node.attrs[name] = getattr(graph, name)
                for name in ("identities", "provenance"):
                    node.attrs[name] = json.dumps(getattr(graph, name), allow_nan=False)
        import os
        relative = os.path.relpath(target.resolve(), path.parent.resolve())
        meta["structures"] = [{"hdf5": relative, "group": f"structures/{i:06d}"} for i in range(len(graphs))]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
        stream.write("\n")
