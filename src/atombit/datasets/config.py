"""Shared, path-relative recipe for prepare, train and evaluate."""
from pathlib import Path
import math
import re

from ..config import AtomBitConfig, read_config_file


def only(obj, names):
    if not isinstance(obj, dict):
        raise ValueError(f"expected a mapping with keys from {names}")
    extra = set(obj) - set(names.split())
    if extra:
        raise ValueError(f"unknown options: {sorted(extra)}")


def positive(n):
    if type(n) is not int or n < 1:
        raise ValueError(f"expected positive integer, got {n!r}")
    return n


def recipe(path):
    path = Path(path).resolve()
    cfg = read_config_file(path)
    only(cfg, "model datasets graph cache loader sampling acceleration training output_dir")
    model = AtomBitConfig.from_yaml(path.parent / cfg["model"])
    if model.layers is None or not model.atom_types_map:
        raise ValueError("supply a planned model with an explicit atom_types_map")
    graph = cfg.setdefault("graph", {})
    only(graph, "cutoff backend precompute directed self_interaction sort_edges")
    if (graph.setdefault("cutoff", model.cutoff) != model.cutoff or not math.isfinite(model.cutoff)
            or graph.setdefault("backend", "matscipy") not in ("ase","dense","legacy","matscipy")):
        raise ValueError("check graph backend and match graph.cutoff to model.cutoff")
    for k, v in (("precompute", True), ("directed", True), ("self_interaction", False), ("sort_edges", True)):
        if graph.setdefault(k, v) is not v:
            raise ValueError(f"graph.{k} must be {v}")
    cache = cfg["cache"]
    only(cache, "directory enabled shard_size")
    if cache.get("enabled", True) is not True:
        raise ValueError("this entry point requires a prepared cache")
    positive(cache.setdefault("shard_size", 2048))
    cache["directory"] = (path.parent / cache["directory"]).resolve()
    cfg["output_dir"] = (path.parent / cfg["output_dir"]).resolve()
    sources = cfg["datasets"]
    if not isinstance(sources, dict) or len(sources) not in (1, 2):
        raise ValueError("expected one dataset or SPICE and OMC heads")
    for name, d in sources.items():
        if not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9_-]+", name):
            raise ValueError("invalid dataset name")
        only(d, "format path splits head periodic global_batch_size seed targets e0 energy_key "
                "check_groups center_energy force_scale stress_scale source_e0 loss")
        d.setdefault("head", name)
        if not isinstance(d["head"], str) or any(type(d.get(k, False)) is not bool
                                               for k in ("check_groups", "center_energy")):
            raise ValueError("expected string head and boolean check_groups/center_energy")
        positive(d["global_batch_size"])
        if type(d["seed"]) is not int or type(d["periodic"]) is not bool:
            raise ValueError("expected integer seed and boolean periodic")
        if d["format"] not in ("extxyz","ase_db","hdf5","spice_hdf5","spice_sqlite","omc_sqlite","cache"):
            raise ValueError("unsupported dataset format")
        if "energy_key" in d and d["format"] not in ("spice_hdf5", "cache"):
            raise ValueError("energy_key selects a SPICE HDF5 field")
        if graph["backend"] == "dense" and d["periodic"]:
            raise ValueError("dense requires nonperiodic data")
        if d["format"] == "cache" and ("path" in d or "splits" in d):
            raise ValueError("offline cache uses cache.directory only")
        if "path" in d and "splits" in d:
            raise ValueError("choose path or explicit splits")
        if "path" in d:
            p = (path.parent / d.pop("path")).resolve()
            if d["format"] in ("spice_sqlite", "omc_sqlite"):
                d["splits"] = {"train": p, "validation": p}
            else:
                suffix = {"extxyz":"extxyz","ase_db":"db","hdf5":"h5","spice_hdf5":"h5"}[d["format"]]
                d["splits"] = {s: p/f"{s}.{suffix}" for s in ("train","validation","test")
                               if s == "train" or (p/f"{s}.{suffix}").is_file()}
        splits = d.get("splits", {})
        if d["format"] != "cache" and ("train" not in splits or set(splits)-{"train","validation","test"}):
            raise ValueError(f"{name}: supply train and optional validation/test files")
        d["splits"] = {s: (path.parent / p).resolve() for s, p in splits.items()}
        targets = d["targets"]
        if (not isinstance(targets, list) or not targets or len(set(targets)) != len(targets)
                or set(targets)-{"energy","forces","stress"} or ("stress" in targets and not d["periodic"])):
            raise ValueError(f"{name}: invalid targets or nonperiodic stress")
        if not isinstance(d.setdefault("e0", "zero"), dict) and d["e0"] not in ("fit","zero"):
            raise ValueError("e0 must be zero, fit, or an atomic-number mapping")
        if d["format"]=="spice_sqlite" and d["e0"]!="zero":
            raise ValueError("SPICE SQLite already stores residual energy")
        if "source_e0" in d:
            ref = d["source_e0"]
            if not isinstance(ref, dict) or d["e0"] != "zero":
                raise ValueError("source_e0 is for pre-subtracted targets with e0: zero")
            d["source_e0"] = {str(int(z)): float(v) for z, v in ref.items()}
            if (len(ref) != len(d["source_e0"]) or
                    set(d["source_e0"]) != set(map(str, model.atom_types_map)) or
                    not all(map(math.isfinite, d["source_e0"].values()))):
                raise ValueError("source_e0 needs a finite reference for every model element")
        if isinstance(d["e0"], dict):
            numbers = {int(z) for z in d["e0"]}
            if len(numbers) != len(d["e0"]) or not numbers.issubset(model.atom_types_map):
                raise ValueError("invalid or duplicate atomic number in e0")
        only(d.get("loss", {}), "energy forces stress")
        if set(d.get("loss", {}))-set(targets):
            raise ValueError("loss specified for a disabled target")
    if len(sources)==2 and {d["head"] for d in sources.values()} != {"spice","omc"}:
        raise ValueError("two datasets require distinct spice and omc heads")
    sampling = cfg.setdefault("sampling", {})
    only(sampling, "epoch_reference shuffle cycle_secondary")
    if sampling.setdefault("epoch_reference", next(iter(sources))) not in sources:
        raise ValueError("invalid epoch_reference")
    if sampling.setdefault("cycle_secondary", True) is not True:
        raise ValueError("secondary datasets must cycle continuously")
    if type(sampling.setdefault("shuffle", True)) is not bool:
        raise ValueError("shuffle must be boolean")
    only(cfg.setdefault("loader", {}), "num_workers pin_memory persistent_workers prefetch_factor")
    only(cfg.setdefault("acceleration", {}), "model_fusion cuda_graph compact buckets coverage")
    for options, keys in ((cfg["loader"], ("pin_memory", "persistent_workers")),
                          (cfg["acceleration"], ("cuda_graph", "compact"))):
        if any(type(options.get(k, False)) is not bool for k in keys):
            raise ValueError(f"expected true/false for {keys}")
    only(cfg.setdefault("training", {}), "epochs lr seed clip_grad_norm weight_decay device "
         "grad_accum save_every_steps phases two_stage")
    training = cfg["training"]
    if "two_stage" in training:
        if "phases" in training:
            raise ValueError("choose training.two_stage or explicit phases")
        positive(training.get("epochs"))
        lr = training.get("lr")
        if type(lr) not in (float, int) or not 0 < lr < math.inf:
            raise ValueError("two_stage needs a finite positive training.lr")
        opts = training["two_stage"]
        only(opts, "force_fraction energy_multiplier")
        fraction = opts.setdefault("force_fraction", 2 / 3)
        multiplier = opts.setdefault("energy_multiplier", 5.)
        if type(fraction) not in (float, int) or not 0 < fraction < 1:
            raise ValueError("force_fraction must be strictly between 0 and 1")
        if type(multiplier) not in (float, int) or not 1 <= multiplier < math.inf:
            raise ValueError("energy_multiplier must be finite and at least 1")
        for name, d in sources.items():
            for key in ("energy", "forces"):
                w = d.get("loss", {}).get(key, 1.)
                if key not in d["targets"] or type(w) not in (int, float) or not 0 < w < math.inf:
                    raise ValueError(f"{name}: two_stage requires positive energy and forces weights")
    return cfg, model
