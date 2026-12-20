"""Deterministic, source-bound small dataset selections (standard library only).

Identity eligibility does not establish label units, DFT reference, or E0
validity. Those facts remain explicit provenance for scientific review.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _count(value: Any, name: str, *, zero: bool = True) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'} integer")
    return value


def _records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list of source records")
    result, indices, identifiers = [], set(), set()
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("each source record must be an object")
        index = _count(record.get("source_index"), "source_index")
        identifier = record.get("sample_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("each source record needs an explicit nonempty sample_id")
        if index in indices or identifier in identifiers:
            raise ValueError("source_index and sample_id must each be unique")
        indices.add(index)
        identifiers.add(identifier)
        identities, provenance = record.get("identities", {}), record.get("provenance", {})
        if not isinstance(identities, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v
                                                  for k, v in identities.items()):
            raise ValueError("identities must contain explicit nonempty source identifiers")
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be an object")
        for name in ("group_id", "comparison_group_id"):
            if record.get(name) is not None and (not isinstance(record[name], str) or not record[name]):
                raise ValueError(f"{name} must be a nonempty string or null")
        json.dumps(record, allow_nan=False)
        result.append(deepcopy(record))
    return result


def _identity_gap(record: Mapping[str, Any]) -> str | None:
    identities, provenance = record.get("identities", {}), record.get("provenance", {})
    evidence = provenance.get("identity_evidence", {})
    if not isinstance(evidence, dict):
        return "missing_identity_evidence"
    def evidenced(name: str) -> bool:
        return isinstance(evidence.get(name), str) and bool(evidence[name].strip())
    family = identities.get("molecule_family")
    if not family or not evidenced("molecule_family"):
        return "missing_molecule_family_identity_or_evidence"
    if record.get("group_id") != family:
        return "group_id_must_equal_evidenced_molecule_family"
    trajectory = identities.get("trajectory")
    if trajectory:
        if not evidenced("trajectory"):
            return "missing_trajectory_evidence"
    elif not (provenance.get("trajectory_status") == "not_applicable" and evidenced("trajectory_status")):
        return "unknown_trajectory_identity"
    if identities.get("parent") and not evidenced("parent"):
        return "missing_parent_evidence"
    return None


def select_splits(records: Sequence[Mapping[str, Any]], *, seed: int,
                  train_sizes: Sequence[int], validation_size: int, holdout_size: int,
                  development_size: int = 32, per_trajectory_limit: int = 8) -> dict[str, Any]:
    """Allocate disjoint source molecular families, then take nested train prefixes.

    Full trajectories and parents are required to belong to one family. The
    output records retain their original source indices and all provenance.
    Shortfalls are reported instead of replenishing from another split. The
    development set is drawn only from training when eligible splits exist;
    otherwise it is the sole output and has no chemical-extrapolation claim.
    """
    _count(seed, "seed")
    sizes = sorted({_count(size, "train_size", zero=False) for size in train_sizes})
    if not sizes:
        raise ValueError("train_sizes must not be empty")
    for name, value in (("validation_size", validation_size), ("holdout_size", holdout_size),
                        ("development_size", development_size)):
        _count(value, name)
    _count(per_trajectory_limit, "per_trajectory_limit", zero=False)
    rows = sorted(_records(records), key=lambda row: row["sample_id"])
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exclusions, identity_owners = [], {}
    for row in rows:
        gap = _identity_gap(row)
        if gap:
            exclusions.append({"sample_id": row["sample_id"], "source_index": row["source_index"], "reason": gap})
            continue
        family = row["group_id"]
        for key in ("trajectory", "parent"):
            identity = row.get("identities", {}).get(key)
            if identity is not None:
                owner = identity_owners.setdefault((key, identity), family)
                if owner != family:
                    raise ValueError(f"{key} {identity!r} is assigned to multiple molecular families")
        groups[family].append(row)
    capped = []
    for family, members in sorted(groups.items()):
        trajectories: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in members:
            # Each evidenced non-trajectory structure has an independent cap.
            key = row.get("identities", {}).get("trajectory", "sample:" + row["sample_id"])
            trajectories[key].append(row)
        kept = []
        for trajectory, frames in sorted(trajectories.items()):
            frames.sort(key=lambda row: row["sample_id"])
            rng.shuffle(frames)
            kept.extend(frames[:per_trajectory_limit])
            capped.extend({"sample_id": row["sample_id"], "source_index": row["source_index"],
                           "reason": "per_trajectory_limit"} for row in frames[per_trajectory_limit:])
        rng.shuffle(kept)
        groups[family] = kept
    keys = sorted(groups)
    rng.shuffle(keys)
    required_groups = 1 + int(validation_size > 0) + int(holdout_size > 0)
    splits: dict[str, list[dict[str, Any]]] = {}
    shortfalls: list[str] = []
    if len(keys) < required_groups:
        development = sorted(rows, key=lambda row: row["sample_id"])
        rng.shuffle(development)
        # A known trajectory still obeys its cap in development-only mode.
        counts: Counter[str] = Counter()
        kept = []
        for row in development:
            trajectory = row.get("identities", {}).get("trajectory")
            if trajectory is not None and counts[trajectory] >= per_trajectory_limit:
                continue
            kept.append(row)
            if trajectory is not None:
                counts[trajectory] += 1
        splits["development"] = kept[:development_size]
        shortfalls.append("insufficient evidenced molecular families for disjoint requested splits")
        status = "development_only"
    else:
        for name, target, reserve in (("validation", validation_size, 1 + int(holdout_size > 0)),
                                       ("holdout", holdout_size, 1)):
            chosen = []
            while target and len(chosen) < target and len(keys) > reserve:
                chosen.extend(groups[keys.pop(0)])
            splits[name] = chosen[:target]
            if len(chosen) < target:
                shortfalls.append(f"{name}: requested {target}, selected {len(chosen)}")
        training = [row for key in keys for row in groups[key]]
        rng.shuffle(training)
        for size in sizes:
            splits[f"train_{size}"] = training[:size]
            if len(training) < size:
                shortfalls.append(f"train_{size}: requested {size}, selected {len(training)}")
        splits["development"] = training[:min(development_size, sizes[-1])]
        status = "identity_ready"
    return {"format": "atombit.selection", "format_version": 1, "status": status,
            "rules": {"seed": seed, "train_sizes": sizes, "validation_size": validation_size,
                      "holdout_size": holdout_size, "development_size": development_size,
                      "per_trajectory_limit": per_trajectory_limit,
                      "grouping_definition": "evidenced molecule_family equals group_id",
                      "within_group_order": "seeded shuffle of sorted sample IDs; capped by trajectory",
                      "holdout_usage": "final evaluation only"},
            "label_qualification": "not established by identity selection; verify units, DFT reference, E0 and masks separately",
            "input_count": len(rows), "identity_ready_count": sum(map(len, groups.values())),
            "family_count": len(groups), "counts": {name: len(value) for name, value in splits.items()},
            "shortfalls": shortfalls, "excluded_from_scientific_splits": exclusions + capped, "splits": splits}


def _local_reference(root: Path, name: str | Path) -> Path:
    if isinstance(name, Path):
        name = str(name)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("source references must be nonempty local filesystem paths")
    # URI/Git locators are not local byte sources. Absolute Windows drive paths
    # are accepted on Windows; colon-based URI and Git revision syntax is not.
    if (":" in name and not re.match(r"^[A-Za-z]:[\\/]", name)) or name.startswith(("//", "\\\\")):
        raise ValueError("source references require local filesystem paths; URI/Git references are unsupported")
    return (root / name).resolve()


def _provenance_references(source: Path, provenance: Mapping[str, Any]) -> set[Path]:
    """Resolve explicitly declared local support files, never free-text evidence."""
    references = set()
    geometry = provenance.get("raw_geometry")
    if geometry is not None:
        if not isinstance(geometry, dict):
            raise ValueError("provenance.raw_geometry must be an object")
        if "path" in geometry:
            references.add(_local_reference(source.parent, geometry["path"]))
    files = provenance.get("source_files", [])
    if not isinstance(files, list):
        raise ValueError("provenance.source_files must be a list of local paths")
    references.update(_local_reference(source.parent, name) for name in files)
    return references


def _source_references(source: Path, meta: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> set[Path]:
    references: set[Path] = set()
    for row in records:
        references.update(_provenance_references(source, row.get("provenance", {})))
    if "legacy" in meta:
        legacy = meta["legacy"]
        entries = legacy.get("entries")
        if "metadata" in legacy:
            metadata = _local_reference(source.parent, legacy["metadata"])
            references.add(metadata)
            if metadata.suffix == ".json":
                entries = _json(metadata)
        if isinstance(legacy.get("stress_validity"), str):
            references.add(_local_reference(source.parent, legacy["stress_validity"]))
        if entries is not None:
            for row in records:
                entry = entries[row["source_index"]]
                name = entry["file_path"]
                if name.endswith(".pt"):
                    name = name[:-3] + ".h5"
                data_dir = _local_reference(source.parent, legacy.get("data_dir", "."))
                references.add(_local_reference(data_dir, name))
                references.update(_provenance_references(source, entry.get("provenance", {})))
        elif records:
            # Restricted .pt metadata is supported by the reader; this pure
            # stdlib writer requires explicit file references in index rows.
            for row in records:
                files = row.get("provenance", {}).get("source_files")
                if not isinstance(files, list) or not files or any(not isinstance(name, str) for name in files):
                    raise ValueError("non-JSON legacy metadata requires provenance.source_files per selected record")
                references.update(_local_reference(source.parent, name) for name in files)
    else:
        entries = meta.get("structures")
        if not isinstance(entries, list):
            raise ValueError("source manifest needs structures or legacy")
        for row in records:
            entry = entries[row["source_index"]]
            if "hdf5" in entry:
                references.add(_local_reference(source.parent, entry["hdf5"]))
            references.update(_provenance_references(source, entry.get("provenance", {})))
    return references


def write_subset_manifest(path: str | Path, source_manifest: str | Path,
                          records: Sequence[Mapping[str, Any]], *, selection: Mapping[str, Any],
                          source_files: Sequence[str | Path] = ()) -> None:
    """Freeze selected source records and every referenced raw file without copying arrays.

    All ``provenance.raw_geometry.path`` and ``provenance.source_files`` are
    local byte sources and are automatically locked. Relative paths resolve
    from the source manifest directory, including extra ``source_files``.
    Free-text ``identity_evidence`` is not interpreted as paths; local support
    files for it must be listed explicitly in ``provenance.source_files``.
    URI, Git revision and network share locators are unsupported in file fields.
    A later copy to staging must preserve that relative tree or regenerate and
    freeze the manifest before use. Existing output is never overwritten.
    """
    target, source = Path(path), _local_reference(Path.cwd(), source_manifest)
    if target.exists():
        raise FileExistsError(target)
    meta = _json(source)
    if meta.get("format") != "atombit.dataset" or meta.get("format_version") != 1:
        raise ValueError("subset source must be an atombit.dataset v1 manifest")
    chosen = _records(records)
    references = _source_references(source, meta, chosen)
    references.update(_local_reference(source.parent, name) for name in source_files)
    locked = [{"path": os.path.relpath(item, source.parent), "sha256": sha256_file(item)}
              for item in sorted(references)]
    value = {"format": "atombit.subset", "format_version": 1,
             "source_manifest": os.path.relpath(source, target.parent.resolve()),
             "source_manifest_sha256": sha256_file(source), "source_files": locked,
             "selection": dict(selection), "records": chosen}
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(text)


def validate_subset(path: str | Path) -> tuple[Path, dict[str, Any], list[dict[str, Any]], dict[Path, str]]:
    """Verify manifest and source file fingerprints without loading scientific arrays."""
    path = Path(path)
    subset = _json(path)
    if subset.get("format") != "atombit.subset" or subset.get("format_version") != 1:
        raise ValueError("unsupported subset format/version")
    source = _local_reference(path.parent, subset["source_manifest"])
    if sha256_file(source) != subset.get("source_manifest_sha256"):
        raise ValueError("subset source manifest checksum mismatch")
    meta = _json(source)
    if meta.get("format") != "atombit.dataset" or meta.get("format_version") != 1:
        raise ValueError("subset source must be an atombit.dataset v1 manifest")
    locked = {}
    for item in subset.get("source_files", []):
        file = _local_reference(source.parent, item["path"])
        if file in locked:
            raise ValueError("duplicate subset source file")
        if sha256_file(file) != item.get("sha256"):
            raise ValueError(f"subset source file checksum mismatch: {file}")
        locked[file] = item["sha256"]
    records = _records(subset.get("records"))
    for required in _source_references(source, meta, records):
        if required not in locked:
            raise ValueError(f"subset requires source file checksum: {required}")
    return source, meta, records, locked
