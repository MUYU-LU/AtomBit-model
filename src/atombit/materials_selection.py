"""Source-bound, parent-disjoint periodic-material selections using only stdlib.

This is a project-defined split protocol, not an official MatPES benchmark.
Labels and geometries are validated by the source adapter. This module selects
compact source records without consulting predictions, labels, or MD status.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Iterable, Mapping, Sequence


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _rank(seed: int, namespace: str, identity: str) -> tuple[str, str]:
    encoded = json.dumps([seed, namespace, identity], ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest(), identity


def _mp_version(row: Mapping[str, Any]) -> Any:
    provenance = row.get("provenance", {})
    # MatPES source records use materials_project_version. Preserve a declared
    # null value; the legacy shorthand is read only when that key is absent.
    if "materials_project_version" in provenance:
        return provenance["materials_project_version"]
    return provenance.get("mp_version")


def _read_records(records: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    rows, identifiers, indices = [], set(), set()
    count, missing_parent = 0, 0
    for record in records:
        count += 1
        if not isinstance(record, dict):
            raise TypeError("each material record must be an object")
        identifier = record.get("sample_id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("sample_id must be a nonempty string")
        index = _integer(record.get("source_index"), "source_index")
        if identifier in identifiers:
            raise ValueError(f"duplicate sample_id: {identifier}")
        if index in indices:
            raise ValueError(f"duplicate source_index: {index}")
        identifiers.add(identifier)
        indices.add(index)
        elements = record.get("elements")
        if not isinstance(elements, list) or not elements:
            raise ValueError("elements must be a nonempty list of atomic numbers")
        for element in elements:
            if _integer(element, "element", 1) > 118:
                raise ValueError("elements must be atomic numbers in 1..118")
        _integer(record.get("num_atoms"), "num_atoms", 1)
        if len(set(elements)) > record["num_atoms"]:
            raise ValueError("num_atoms cannot be smaller than the number of distinct elements")
        geometry = record.get("geometry_sha256")
        if not isinstance(geometry, str) or re.fullmatch(r"[0-9a-fA-F]{64}", geometry) is None:
            raise ValueError("geometry_sha256 must be a complete SHA256 hex digest")
        if not isinstance(record.get("provenance", {}), dict):
            raise ValueError("provenance must be an object")
        json.dumps(record, allow_nan=False)
        parent = record.get("parent_id")
        if parent is None or parent == "":
            missing_parent += 1
            continue
        if not isinstance(parent, str) or parent != parent.strip():
            raise ValueError("parent_id must be a normalized nonempty source identifier")
        copied = deepcopy(record)
        copied["elements"] = sorted(set(elements))
        copied["geometry_sha256"] = geometry.lower()
        rows.append(copied)
    return rows, count, missing_parent


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    elements, sizes, combinations, versions = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        elements.update(row["elements"])
        size = row["num_atoms"]
        bucket = "1-16" if size <= 16 else "17-32" if size <= 32 else "33-64" if size <= 64 else "65-128" if size <= 128 else "129+"
        sizes[bucket] += 1
        combinations["-".join(map(str, row["elements"]))] += 1
        version = _mp_version(row)
        versions[json.dumps(version, sort_keys=True, ensure_ascii=True)] += 1
    atom_counts = [row["num_atoms"] for row in rows]
    return {"structures": len(rows), "parents": len({row["parent_id"] for row in rows}),
            "elements": sorted(elements), "element_structure_counts": {str(z): elements[z] for z in sorted(elements)},
            "num_atoms": {"min": min(atom_counts) if atom_counts else None,
                          "max": max(atom_counts) if atom_counts else None,
                          "mean": sum(atom_counts) / len(atom_counts) if atom_counts else None,
                          "histogram": {key: sizes[key] for key in ("1-16", "17-32", "33-64", "65-128", "129+")}},
            "element_combination_count": len(combinations),
            "most_common_element_combinations": [{"elements": key, "count": value}
                                                  for key, value in sorted(combinations.items(), key=lambda item: (-item[1], item[0]))[:20]],
            "mp_versions": dict(sorted(versions.items())),
            "with_md_step": sum(row.get("provenance", {}).get("md_step") is not None for row in rows),
            "without_md_step": sum(row.get("provenance", {}).get("md_step") is None for row in rows)}


def select_material_splits(records: Iterable[Mapping[str, Any]], *, seed: int,
                           train_sizes: Sequence[int] = (512, 2048), validation_size: int = 256,
                           holdout_size: int = 256, development_size: int = 32,
                           per_parent_limit: int = 4) -> dict[str, Any]:
    """Select nested training and fixed validation/holdout from all compact records.

    Parent identity is exactly the adapter's normalized ``parent_id``; neither
    MP version nor missing MD information creates another parent or exclusion.
    Geometry duplicates keep the first seeded hash-ranked sample. Coverage is
    reserved greedily before frame capping and split assignment. Every element
    in validation/holdout must appear in the smallest training set. If capacity
    prevents coverage, the uncovered elements and affected evaluation candidates
    are reported; those candidates cannot silently enter evaluation.

    Complete parents are owned by one logical split even when a target truncates
    their selected frames. Development is a prefix of the smallest train set.
    Only final selected records and bounded duplicate examples are returned;
    unselected rows are summarized by reason counts.
    """
    _integer(seed, "seed")
    sizes = sorted({_integer(size, "train_size", 1) for size in train_sizes})
    if not sizes:
        raise ValueError("train_sizes must not be empty")
    for name, value in (("validation_size", validation_size), ("holdout_size", holdout_size),
                        ("development_size", development_size)):
        _integer(value, name)
    _integer(per_parent_limit, "per_parent_limit", 1)
    rows, input_count, missing_parent = _read_records(records)
    rows.sort(key=lambda row: _rank(seed, "sample", row["sample_id"]))
    source_summary = _summary(rows)
    by_geometry: dict[str, dict[str, Any]] = {}
    duplicate_count, cross_parent_duplicates, duplicate_examples = 0, 0, []
    unique = []
    for row in rows:
        original = by_geometry.get(row["geometry_sha256"])
        if original is None:
            by_geometry[row["geometry_sha256"]] = row
            unique.append(row)
            continue
        if (original["elements"], original["num_atoms"]) != (row["elements"], row["num_atoms"]):
            raise ValueError("geometry hash conflicts with elements or num_atoms")
        duplicate_count += 1
        cross_parent_duplicates += int(original["parent_id"] != row["parent_id"])
        if len(duplicate_examples) < 20:
            duplicate_examples.append({"geometry_sha256": row["geometry_sha256"], "kept_sample_id": original["sample_id"],
                                       "excluded_sample_id": row["sample_id"], "kept_parent_id": original["parent_id"],
                                       "excluded_parent_id": row["parent_id"]})
    eligible_elements = set().union(*(set(row["elements"]) for row in unique)) if unique else set()
    element_sets = [set(row["elements"]) for row in unique]
    covered, coverage_records, coverage_ids, coverage_per_parent = set(), [], set(), Counter()
    # Each iteration adds an element, so at most 118 passes are needed. Ties use
    # the existing seeded sample order and do not depend on source file order.
    while covered != eligible_elements and len(coverage_records) < sizes[0]:
        best_index, best_gain = None, 0
        for index, row in enumerate(unique):
            if row["sample_id"] in coverage_ids or coverage_per_parent[row["parent_id"]] >= per_parent_limit:
                continue
            gain = len(element_sets[index] - covered)
            if gain > best_gain:
                best_index, best_gain = index, gain
        if best_index is None:
            break
        row = unique[best_index]
        coverage_records.append(row)
        coverage_ids.add(row["sample_id"])
        coverage_per_parent[row["parent_id"]] += 1
        covered.update(row["elements"])

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in coverage_records:
        groups[row["parent_id"]].append(row)
    cap_excluded = 0
    for row in unique:
        if row["sample_id"] in coverage_ids:
            continue
        if len(groups[row["parent_id"]]) < per_parent_limit:
            groups[row["parent_id"]].append(row)
        else:
            cap_excluded += 1
    parent_order = sorted(groups, key=lambda parent: _rank(seed, "parent", parent))
    train_parents = set(coverage_per_parent)
    reserved_capacity = sum(len(groups[parent]) for parent in train_parents)
    for parent in parent_order:
        if reserved_capacity >= sizes[0]:
            break
        if parent not in train_parents:
            train_parents.add(parent)
            reserved_capacity += len(groups[parent])
    reserved_rows = sorted((row for parent in train_parents for row in groups[parent]
                            if row["sample_id"] not in coverage_ids),
                           key=lambda row: _rank(seed, "sample", row["sample_id"]))
    smallest_train = (coverage_records + reserved_rows)[:sizes[0]]
    smallest_ids = {row["sample_id"] for row in smallest_train}
    train_elements = set().union(*(set(row["elements"]) for row in smallest_train)) if smallest_train else set()
    owners = {parent: "train" for parent in train_parents}
    splits: dict[str, list[dict[str, Any]]] = {}
    blocked_evaluation_candidates = sum(not set(row["elements"]).issubset(train_elements)
                                        for parent in parent_order if parent not in train_parents for row in groups[parent])
    for split, target in (("validation", validation_size), ("holdout", holdout_size)):
        chosen = []
        for parent in parent_order:
            if len(chosen) >= target:
                break
            if parent in owners:
                continue
            candidates = [row for row in groups[parent] if set(row["elements"]).issubset(train_elements)]
            if not candidates:
                continue
            owners[parent] = split
            chosen.extend(candidates[:target - len(chosen)])
        splits[split] = chosen
    for parent in parent_order:
        owners.setdefault(parent, "train")
    extra_training = sorted((row for parent in parent_order if owners[parent] == "train" for row in groups[parent]
                             if row["sample_id"] not in smallest_ids),
                            key=lambda row: _rank(seed, "sample", row["sample_id"]))
    training = smallest_train + extra_training
    for size in sizes:
        splits[f"train_{size}"] = training[:size]
    splits["development"] = splits[f"train_{sizes[0]}"][:development_size]
    logical = {"train": splits[f"train_{sizes[-1]}"], "validation": splits["validation"], "holdout": splits["holdout"]}
    selected_ids = {row["sample_id"] for selected in logical.values() for row in selected}
    unused_counts: Counter[str] = Counter()
    for parent in parent_order:
        for row in groups[parent]:
            if row["sample_id"] not in selected_ids:
                reason = "split_parent_remainder" if owners[parent] != "train" else (
                    "unselected_and_uncovered_for_evaluation" if not set(row["elements"]).issubset(train_elements)
                    else "training_size_limit")
                unused_counts[reason] += 1
    intersections = {}
    for name in ("parent_id", "sample_id", "geometry_sha256"):
        sets = {split: {row[name] for row in selected} for split, selected in logical.items()}
        intersections[name] = {f"{left}__{right}": len(sets[left] & sets[right])
                               for left, right in (("train", "validation"), ("train", "holdout"), ("validation", "holdout"))}
    requested = {f"train_{size}": size for size in sizes}
    requested.update(validation=validation_size, holdout=holdout_size, development=development_size)
    shortfalls = [{"split": name, "requested": target, "selected": len(splits[name])}
                  for name, target in requested.items() if len(splits[name]) < target]
    uncovered = sorted(eligible_elements - train_elements)
    selected_summary = {name: _summary(selected) for name, selected in splits.items()}
    parent_versions: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        version = _mp_version(row)
        if version is not None:
            parent_versions[row["parent_id"]].add(json.dumps(version, sort_keys=True))
    exclusions = {"missing_parent_id": missing_parent, "duplicate_geometry": duplicate_count,
                  "per_parent_limit": cap_excluded, **dict(sorted(unused_counts.items()))}
    return {"format": "atombit.materials-selection", "format_version": 1,
            "status": "selection_ready" if not shortfalls and not uncovered else "selection_shortfall",
            "rules": {"protocol": "project-defined parent-disjoint MatPES selection", "seed": seed,
                      "train_sizes": sizes, "validation_size": validation_size, "holdout_size": holdout_size,
                      "development_size": development_size, "per_parent_limit": per_parent_limit,
                      "sample_order": "SHA256 JSON [seed, sample, sample_id], then sample_id",
                      "parent_order": "SHA256 JSON [seed, parent, parent_id], then parent_id",
                      "parent_identity": "normalized original_mp_id; merged across MP versions",
                      "geometry_duplicates": "keep earliest seeded sample globally",
                      "coverage": "greedy maximum new elements with seeded tie-break; reserve in smallest train before capping",
                      "allocation": "reserve smallest train capacity, validation parents, holdout parents, remaining train",
                      "evaluation_elements": "subset of smallest train elements; other candidates excluded from evaluation",
                      "development": "prefix of smallest training set", "md_requirement": "none",
                      "holdout_usage": "final evaluation only; never for early stopping or model selection"},
            "counts": {"input": input_count, "with_parent": len(rows), "geometry_unique": len(unique),
                       "after_parent_cap": sum(map(len, groups.values())), "selected_unique": len(selected_ids),
                       "splits": {name: len(selected) for name, selected in splits.items()}},
            "coverage": {"source_with_parent": source_summary, "eligible_elements": sorted(eligible_elements),
                         "reserve_sample_ids": [row["sample_id"] for row in coverage_records],
                         "smallest_train_elements": sorted(train_elements), "uncovered_eligible_elements": uncovered,
                         "evaluation_candidates_with_uncovered_elements": blocked_evaluation_candidates,
                         "splits": selected_summary},
            "exclusions": exclusions, "shortfalls": shortfalls,
            "audits": {"input_duplicate_sample_ids": 0, "cross_split_intersections": intersections,
                       "parents_with_multiple_mp_versions": sum(len(versions) > 1 for versions in parent_versions.values()),
                       "duplicate_geometry_across_parent_records": cross_parent_duplicates,
                       "duplicate_geometry_examples": duplicate_examples,
                       "count_balance": input_count == len(selected_ids) + sum(exclusions.values()),
                       "evaluation_ood_elements": sorted(set().union(*(set(row["elements"]) for name in ("validation", "holdout")
                                                                         for row in splits[name])) - train_elements)},
            "splits": splits}
