"""Bounded, explicit MatPES-PBE ingestion; no network or implicit data discovery.

The raw JSONL is streamed. Only compact selection metadata and the chosen raw
records/graphs are retained. All scientific processing must use a committed
configuration and a preregistered run outside this module.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any, Mapping

import numpy as np

from .benchmark import sha256_file, write_subset_manifest
from .materials_selection import select_material_splits


HF_REVISION = "47d2cc020cf913b5a48a3480136a128dddc0a92c"
OFFICIAL_CODE_REVISION = "9e6003d97a8dd445f5288cc6e388433628ff2e44"
# 1 kbar = 1e8 Pa; 1 eV/Å³ = 1.602176634e11 Pa (exact SI charge).
# MatPES/VASP compression-positive -> tensile-positive. No volume factor.
KBAR_TO_TENSILE_EV_A3 = -0.0006241509074460763
STRESS_VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")
MAX_LINE_BYTES = 16 * 1024 * 1024


class RecordRejected(ValueError):
    """A source record cannot enter this explicitly declared E/F/S benchmark."""


def _finite(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    def numeric(item):
        if isinstance(item, np.ndarray):
            return item.dtype.kind in "iuf"
        if isinstance(item, (list, tuple)):
            return all(numeric(part) for part in item)
        return isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, (bool, np.bool_))
    if not numeric(value):
        raise RecordRejected(f"invalid_{name}")
    try:
        result = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise RecordRejected(f"invalid_{name}") from error
    if result.shape != shape or not np.isfinite(result).all():
        raise RecordRejected(f"invalid_{name}")
    return result


def normalize_parent(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"mp-[0-9]+", value.strip().lower()):
        raise RecordRejected("missing_or_invalid_original_mp_id")
    # Numeric normalization also merges any leading-zero representation.
    return "mp-" + str(int(value.strip().lower()[3:]))


def convert_stress(value: Any) -> np.ndarray:
    xx, yy, zz, yz, xz, xy = _finite(value, (6,), "stress")
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) * KBAR_TO_TENSILE_EV_A3


def geometry_fingerprint(z: np.ndarray, positions: np.ndarray, cell: np.ndarray) -> str:
    """Cell + unordered wrapped fractional sites rounded to 10 decimal places.

    This is a duplicate screen, not a parent identity or full crystallographic
    equivalence search (cell-basis/global-origin changes may remain distinct).
    """
    fractional = positions @ np.linalg.inv(cell)
    fractional = np.round(np.mod(fractional, 1.0), 10) % 1.0
    # JSON distinguishes -0.0 from 0.0 although they represent the same geometry.
    # Normalize after rounding, which can itself introduce signed zeros.
    fractional[fractional == 0.0] = 0.0
    rounded_cell = np.round(cell, 10)
    rounded_cell[rounded_cell == 0.0] = 0.0
    sites = sorted((int(number), *map(float, coordinate)) for number, coordinate in zip(z, fractional))
    payload = {"cell": rounded_cell.tolist(), "sites": sites}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class ParsedRecord:
    sample_id: str
    parent_id: str
    z: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    energy_total: float
    forces: np.ndarray
    stress: np.ndarray
    source_provenance: dict[str, Any]

    def metadata(self, source_index: int) -> dict[str, Any]:
        return {"source_index": source_index, "sample_id": self.sample_id,
                "parent_id": self.parent_id, "elements": sorted(set(map(int, self.z))),
                "num_atoms": len(self.z), "geometry_sha256": geometry_fingerprint(self.z, self.positions, self.cell),
                "provenance": dict(self.source_provenance)}


def parse_record(record: Mapping[str, Any], *, max_atoms: int = 64) -> ParsedRecord:
    from ase.data import atomic_numbers

    if not isinstance(record, dict) or record.get("functional") != "PBE":
        raise RecordRejected("not_explicit_PBE")
    sample_id = record.get("matpes_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise RecordRejected("missing_matpes_id")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise RecordRejected("missing_provenance")
    parent = normalize_parent(provenance.get("original_mp_id"))
    n = record.get("nsites")
    if type(n) is not int or n < 1:
        raise RecordRejected("invalid_nsites")
    if n > max_atoms:
        raise RecordRejected("above_max_atoms")
    structure = record.get("structure")
    if not isinstance(structure, dict) or not isinstance(structure.get("lattice"), dict):
        raise RecordRejected("invalid_structure")
    lattice = structure["lattice"]
    pbc = lattice.get("pbc")
    if not isinstance(pbc, list) or len(pbc) != 3 or any(type(value) is not bool or not value for value in pbc):
        raise RecordRejected("not_explicit_three_dimensional_periodic")
    cell = _finite(lattice.get("matrix"), (3, 3), "cell")
    if abs(float(np.linalg.det(cell))) <= 1e-8:
        raise RecordRejected("singular_cell")
    sites = structure.get("sites")
    if not isinstance(sites, list) or len(sites) != n:
        raise RecordRejected("invalid_sites")
    z, positions = [], []
    for site in sites:
        if not isinstance(site, dict):
            raise RecordRejected("invalid_site")
        species = site.get("species")
        if not isinstance(species, list) or len(species) != 1 or not isinstance(species[0], dict):
            raise RecordRejected("disordered_species")
        element, occupancy = species[0].get("element"), species[0].get("occu")
        if not isinstance(element, str) or element not in atomic_numbers or not 1 <= atomic_numbers[element] <= 118:
            raise RecordRejected("unknown_element")
        if isinstance(occupancy, bool) or not isinstance(occupancy, (int, float)) or not math.isfinite(occupancy) or abs(occupancy - 1.) > 1e-12:
            raise RecordRejected("partial_occupancy")
        xyz = _finite(site.get("xyz"), (3,), "positions")
        abc = _finite(site.get("abc"), (3,), "fractional_positions")
        if not np.allclose(abc @ cell, xyz, rtol=0., atol=1e-5):
            raise RecordRejected("inconsistent_cartesian_fractional_positions")
        z.append(atomic_numbers[element])
        positions.append(xyz)
    declared = record.get("elements")
    if not isinstance(declared, list) or not all(isinstance(symbol, str) for symbol in declared) or set(declared) != {sites[index]["species"][0]["element"] for index in range(n)}:
        raise RecordRejected("inconsistent_element_summary")
    energy = float(_finite(record.get("energy"), (), "energy"))
    forces = _finite(record.get("forces"), (n, 3), "forces")
    stress = convert_stress(record.get("stress"))
    return ParsedRecord(sample_id.strip(), parent, np.array(z, dtype=np.int64),
                        np.array(positions, dtype=np.float64), cell, energy, forces, stress, dict(provenance))


def _json_line(raw: bytes) -> Any:
    def invalid(value):
        raise ValueError(f"nonstandard JSON constant {value}")
    return json.loads(raw, parse_constant=invalid)


def read_atom_references(path: str | Path, *, expected_sha256: str) -> dict[int, float]:
    from ase.data import atomic_numbers

    if sha256_file(path) != expected_sha256:
        raise ValueError("PBE atomic reference checksum mismatch")
    result = {}
    with Path(path).open("rb") as stream:
        for line in stream:
            record = _json_line(line)
            elements = record.get("elements")
            if record.get("functional") != "PBE" or record.get("nsites") != 1 or not isinstance(elements, list) or len(elements) != 1 or elements[0] not in atomic_numbers:
                raise ValueError("atomic reference must be an explicit single-atom PBE record")
            z = atomic_numbers[elements[0]]
            if z in result:
                raise ValueError("duplicate atomic reference element")
            result[z] = float(_finite(record.get("energy"), (), "atomic_reference_energy"))
    if not result:
        raise ValueError("empty atomic reference")
    return result


def periodic_graph(parsed: ParsedRecord, references: Mapping[int, float], *, cutoff: float,
                   e0_identity: str, provenance: Mapping[str, Any], max_edges: int = 50000):
    import torch
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    from .data import AtomicGraph

    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    missing = set(map(int, parsed.z)) - references.keys()
    if missing:
        raise ValueError(f"missing PBE atomic references: {sorted(missing)}")
    atoms = Atoms(numbers=parsed.z, positions=parsed.positions, cell=parsed.cell, pbc=True)
    center, neighbor, shifts = neighbor_list("ijS", atoms, cutoff, self_interaction=False, max_nbins=100000)
    if len(center) > max_edges:
        raise ValueError("selected graph exceeds max_edges; revise and refreeze selection before running")
    # Both directed edges and nonzero periodic self images are retained. ASE S
    # gives D=r[j]-r[i]+S@cell; AtomBit uses the opposite vector with the same S.
    order = sorted(range(len(center)), key=lambda index: (int(center[index]), int(neighbor[index]), *map(int, shifts[index])))
    center, neighbor, shifts = center[order], neighbor[order], shifts[order]
    pairs = {(int(i), int(j), *map(int, s)) for i, j, s in zip(center, neighbor, shifts)}
    if len(pairs) != len(center) or any((j, i, -a, -b, -c) not in pairs for i, j, a, b, c in pairs):
        raise ValueError("periodic graph is not a unique symmetric directed edge set")
    total_e0 = math.fsum(references[int(z)] for z in parsed.z)
    residual = math.fsum([parsed.energy_total, *(-references[int(z)] for z in parsed.z)])
    details = {**dict(provenance), "raw_total_energy_eV": parsed.energy_total, "atomic_reference_sum_eV": total_e0,
               "label_energy_conversion": "float64 compensated sum: total minus per-atom PBE references",
               "source_provenance": dict(parsed.source_provenance), "stress_conversion_factor": KBAR_TO_TENSILE_EV_A3}
    return AtomicGraph(z=torch.from_numpy(parsed.z.copy()), pos=torch.from_numpy(parsed.positions.copy()),
                       cell=torch.from_numpy(parsed.cell.copy()), edge_index=torch.from_numpy(np.stack([center, neighbor]).astype(np.int64)),
                       shifts_int=torch.from_numpy(shifts.astype(np.int64)), energy=residual,
                       forces=torch.from_numpy(parsed.forces.copy()), stress=torch.from_numpy(parsed.stress.copy()),
                       energy_mask=True, forces_mask=True, stress_mask=True, energy_mode="residual", e0_identity=e0_identity,
                       sample_id=parsed.sample_id, group_id=parsed.parent_id, comparison_group_id=None,
                       identities={"parent": parsed.parent_id}, provenance=details)


def _dump(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def validate_selection_extension(chosen: Mapping[str, Any], previous: Mapping[str, Any]) -> None:
    """Reject selector drift before materializing an enlarged training prefix."""
    if chosen.get("status") != "selection_ready" or chosen.get("shortfalls"):
        raise ValueError("selection shortfall; no replacement selection is permitted")
    for name, old_rows in previous["splits"].items():
        current = chosen["splits"].get(name)
        if current is None or [row["sample_id"] for row in current] != [row["sample_id"] for row in old_rows]:
            raise ValueError(f"ordered prior split changed: {name}")
        # Original source positions and scientific metadata are fixed too.
        if current != old_rows:
            raise ValueError(f"prior split metadata changed: {name}")
    sizes = chosen["rules"]["train_sizes"]
    largest = chosen["splits"][f"train_{max(sizes)}"]
    if len({row["sample_id"] for row in largest}) != max(sizes):
        raise ValueError("training selection has duplicate IDs or a shortfall")
    for size in sizes:
        if chosen["splits"][f"train_{size}"] != largest[:size]:
            raise ValueError("training selections are not ordered prefixes")
    for overlaps in chosen["audits"]["cross_split_intersections"].values():
        if any(overlaps.values()):
            raise ValueError("selection has cross-split sample/parent/geometry leakage")


def _sealed_selection(chosen: Mapping[str, Any]) -> dict[str, Any]:
    """Persist only exclusion identities for holdout, with no holdout summary."""
    result = deepcopy(chosen)
    result["splits"]["holdout"] = [
        {key: row[key] for key in ("sample_id", "parent_id", "geometry_sha256")}
        for row in chosen["splits"]["holdout"]]
    result["coverage"]["splits"].pop("holdout", None)
    result["holdout_materialization"] = "sealed: protective identities only; no raw records, graphs or subset manifest"
    return result


def prepare_matpes(*, source_jsonl: str | Path, atom_reference: str | Path, output_dir: str | Path,
                   source_sha256: str, atom_reference_sha256: str, source_bytes: int,
                   model_config: str | Path, selection: Mapping[str, Any], max_atoms: int = 64,
                   cutoff: float = 6., max_edges: int = 50000,
                   materialize_holdout: bool = True, require_complete_selection: bool = False,
                   previous_selection: Mapping[str, Any] | None = None,
                   preserve_model_config: bool = False) -> dict[str, Any]:
    """Verify full source, choose parent-disjoint records, then build selected graphs.

    Source geometry arrays are discarded after each metadata row; the second
    streaming pass retains only the selected raw lines. Any source hash change
    aborts. Output must be a new directory and is never overwritten.
    """
    import ase
    import torch
    from ase.data import atomic_numbers
    from .config import AtomBitConfig
    from .data import write_dataset

    source, atom_reference, output = Path(source_jsonl).resolve(), Path(atom_reference).resolve(), Path(output_dir).resolve()
    if type(max_atoms) is not int or max_atoms < 1 or type(max_edges) is not int or max_edges < 1:
        raise ValueError("max_atoms and max_edges must be positive integers")
    if any(type(value) is not bool for value in (materialize_holdout, require_complete_selection, preserve_model_config)):
        raise ValueError("preparation policy flags must be bool")
    if type(source_bytes) is not int or source.stat().st_size != source_bytes:
        raise ValueError("source file byte count mismatch")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if any(part.lower() == "assets" for part in output.parts):
        raise ValueError("preparation output cannot be under assets")
    references = read_atom_references(atom_reference, expected_sha256=atom_reference_sha256)
    base_config = json.loads(Path(model_config).read_text(encoding="utf-8"))
    if base_config.get("cutoff") != cutoff:
        raise ValueError("graph cutoff differs from fixed architecture configuration")
    output.mkdir(parents=True)
    metadata, exclusions, versions = [], Counter(), Counter()
    complete_declared_elements, sized_declared_elements = Counter(), Counter()
    excluded_elements: dict[str, Counter] = {}
    declared_elements_missing = 0
    source_hash = hashlib.sha256()
    row_count = 0
    with source.open("rb") as stream:
        while raw := stream.readline(MAX_LINE_BYTES + 1):
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError("source JSONL record exceeds explicit line bound")
            source_hash.update(raw)
            index = row_count
            row_count += 1
            try:
                value = _json_line(raw)
            except (UnicodeDecodeError, ValueError):
                exclusions["invalid_json"] += 1
                continue
            # Whole-source coverage uses declared metadata, including records
            # excluded by size. It is not a claim that their arrays were validated.
            declared = value.get("elements") if isinstance(value, dict) else None
            if isinstance(declared, list) and declared and all(isinstance(symbol, str) and symbol in atomic_numbers for symbol in declared):
                observed_elements = {atomic_numbers[symbol] for symbol in declared}
                complete_declared_elements.update(observed_elements)
                nsites = value.get("nsites")
                if type(nsites) is int and 1 <= nsites <= max_atoms:
                    sized_declared_elements.update(observed_elements)
            else:
                observed_elements = set()
                declared_elements_missing += 1
            try:
                parsed = parse_record(value, max_atoms=max_atoms)
                if set(map(int, parsed.z)) - references.keys():
                    raise RecordRejected("missing_PBE_atomic_reference")
                metadata.append(parsed.metadata(index))
                versions[str(parsed.source_provenance.get("materials_project_version"))] += 1
            except RecordRejected as error:
                exclusions[str(error)] += 1
                excluded_elements.setdefault(str(error), Counter()).update(observed_elements)
            if row_count % 25000 == 0:
                print(json.dumps({"phase": "source_scan", "records_seen": row_count, "eligible": len(metadata)}), flush=True)
    if source_hash.hexdigest() != source_sha256:
        raise ValueError("complete source JSONL checksum mismatch")
    chosen = select_material_splits(metadata, **dict(selection))
    replay = select_material_splits(reversed(metadata), **dict(selection))
    if replay != chosen:
        raise ValueError("full-source selection changed when replayed in reverse input order")
    selection_replay = {"input_records": len(metadata), "input_order": "reversed",
                        "full_result_equal": True,
                        "result_sha256": hashlib.sha256(json.dumps(chosen, sort_keys=True, separators=(",", ":"),
                                                                  allow_nan=False).encode()).hexdigest()}
    del replay
    if require_complete_selection and (chosen.get("status") != "selection_ready" or chosen["shortfalls"]):
        raise ValueError("selection shortfall; no replacement selection is permitted")
    if previous_selection is not None:
        validate_selection_extension(chosen, previous_selection)
    materialized_splits = {name: rows for name, rows in chosen["splits"].items()
                           if materialize_holdout or name != "holdout"}
    selected_indices = {row["source_index"] for rows in materialized_splits.values() for row in rows}
    if not materialize_holdout and selected_indices & {row["source_index"] for row in chosen["splits"]["holdout"]}:
        raise ValueError("sealed holdout intersects materialized records")
    if not selected_indices:
        raise ValueError("selection produced no records")
    retained = {}
    check_hash = hashlib.sha256()
    with source.open("rb") as stream:
        index = 0
        while raw := stream.readline(MAX_LINE_BYTES + 1):
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError("source JSONL record exceeds explicit line bound")
            check_hash.update(raw)
            if index in selected_indices:
                retained[index] = raw
            index += 1
    if check_hash.hexdigest() != source_sha256 or set(retained) != selected_indices:
        raise ValueError("source changed between scan and selected-record copy")
    raw_name, atom_name = "selected-raw.jsonl", "MatPES-PBE-atoms.jsonl"
    ordered = sorted(selected_indices)
    with (output / raw_name).open("xb") as stream:
        for index in ordered:
            stream.write(retained[index])
            if not retained[index].endswith(b"\n"):
                stream.write(b"\n")
    shutil.copyfile(atom_reference, output / atom_name)
    if sha256_file(output / atom_name) != atom_reference_sha256:
        raise ValueError("atomic reference changed before source copy")
    _dump(output / "e0.json", {str(z): value for z, value in sorted(references.items())})
    e0_identity = "sha256:" + atom_reference_sha256
    graphs = []
    for local_index, index in enumerate(ordered):
        parsed = parse_record(_json_line(retained[index]), max_atoms=max_atoms)
        graph = periodic_graph(parsed, references, cutoff=cutoff, e0_identity=e0_identity, max_edges=max_edges,
            provenance={"source": "MatPES-PBE-2025.2", "source_revision": HF_REVISION,
                        "source_sha256": source_sha256, "matpes_source_index": index,
                        "raw_geometry": {"path": raw_name, "record_index": local_index, "schema": "MatPES structure MSON"},
                        "source_files": [atom_name, "e0.json"]})
        graphs.append(graph)
        if (local_index + 1) % 100 == 0:
            print(json.dumps({"phase": "graph_build", "completed": local_index + 1, "selected": len(ordered)}), flush=True)
    source_manifest = output / "dataset.json"
    write_dataset(source_manifest, graphs, "graphs.h5")
    local_indices = {original: local for local, original in enumerate(ordered)}
    manifest_files = {}
    for name, rows in materialized_splits.items():
        if not rows:
            continue
        records = [{"source_index": local_indices[row["source_index"]], "sample_id": row["sample_id"]} for row in rows]
        path = output / f"subset-{name}.json"
        write_subset_manifest(path, source_manifest, records, selection={"protocol": "MatPES parent-disjoint custom split", "split": name, "rules": chosen["rules"]},
                              source_files=[raw_name, atom_name, "e0.json"])
        manifest_files[name] = path.name
    elements = sorted({int(z) for graph in graphs for z in graph.z})
    if preserve_model_config and base_config.get("atom_types_map") != elements:
        raise ValueError("selected element map differs from the fixed model configuration")
    configured = dict(base_config) if preserve_model_config else {**base_config, "atom_types_map": elements}
    AtomBitConfig.from_dict(configured)
    _dump(output / "model.json", configured)
    persisted_selection = chosen if materialize_holdout else _sealed_selection(chosen)
    _dump(output / "selection.json", persisted_selection)
    report = {"format": "atombit.matpes-preparation", "format_version": 1, "status": "prepared",
              "source": {"file": source.name, "sha256": source_sha256, "bytes": source_bytes, "revision": HF_REVISION,
                         "records": row_count, "eligible_records": len(metadata), "excluded": dict(exclusions), "eligible_versions": dict(versions),
                         "exclusion_categories": {"selection_policy": ["above_max_atoms"], "reference_coverage": ["missing_PBE_atomic_reference"],
                                                  "schema_or_identity": sorted(set(exclusions) - {"above_max_atoms", "missing_PBE_atomic_reference"})},
                         "element_coverage": {"meaning": "source/size-qualified counts use raw elements declarations; eligible/split counts follow validated records",
                                              "complete_source_declared": dict(sorted(complete_declared_elements.items())),
                                              "size_qualified_declared": dict(sorted(sized_declared_elements.items())),
                                              "missing_or_unparseable_declarations": declared_elements_missing,
                                              "excluded_by_reason": {reason: dict(sorted(counts.items())) for reason, counts in sorted(excluded_elements.items())},
                                              "eligible": chosen["coverage"]["source_with_parent"]["element_structure_counts"],
                                              "selected_splits": {name: values["element_structure_counts"] for name, values in persisted_selection["coverage"]["splits"].items()}}},
              "atomic_reference": {"file": atom_name, "sha256": atom_reference_sha256, "element_count": len(references)},
              "labels": {"raw_energy": "PBE total eV", "stored_energy": "PBE total minus isolated-atom PBE references, eV",
                         "forces": "eV/angstrom", "stress_raw": "compression-positive kbar",
                         "stress_stored": "tensile-positive eV/angstrom^3", "stress_voigt_order": STRESS_VOIGT,
                         "stress_factor": KBAR_TO_TENSILE_EV_A3, "GPa_per_eV_A3": 160.2176634,
                         "stress_divide_volume": False, "shear_factor": 1, "validity": "explicit finite complete E/F/S required; missing records excluded",
                         "official_code_revision": OFFICIAL_CODE_REVISION},
              "graph": {"cutoff": cutoff, "builder": "ase.neighborlist.neighbor_list(ijS)", "directed": True,
                        "self_interaction_zero_shift": False, "periodic_self_images": True, "max_atoms": max_atoms, "max_edges": max_edges,
                        "geometry_duplicate_definition": "cell and unordered wrapped fractional sites rounded to 10 decimals, zero signs normalized; not full crystal equivalence"},
              "elements": elements, "manifests": manifest_files, "selection_rules": chosen["rules"], "selection_counts": chosen["counts"],
              "selection_replay": selection_replay,
              "environment": {"ase": ase.__version__, "numpy": np.__version__, "torch": torch.__version__},
              "files": {file.name: {"bytes": file.stat().st_size, "sha256": sha256_file(file)} for file in sorted(output.iterdir()) if file.is_file()}}
    if not materialize_holdout:
        report["holdout_materialization"] = persisted_selection["holdout_materialization"]
        report["materialized_graphs"] = len(graphs)
    _dump(output / "preparation.json", report)
    return {"status": "prepared", "output_dir": str(output), "report": str(output / "preparation.json"),
            "counts": chosen["counts"], "source_sha256": source_sha256}
