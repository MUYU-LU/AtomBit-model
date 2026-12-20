"""JSON-configured research commands; all relative paths use the config folder."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import sys

import torch

from .checkpoint import file_sha256, load_checkpoint, load_e0
from .config import AtomBitConfig, read_config_file
from .data import read_dataset
from .evaluation import check_energy_reference, check_split_overlap, evaluate, validate_dataset_contract
from .model import AtomBit
from .training import LearningRateFork, TrainingConfig, dataset_fingerprint, prepare_output_directory, seed_everything, train, write_json


def _read_config(path, allowed, required=("dataset_manifest", "output_dir")):
    config_path = Path(path).expanduser().resolve()
    config = read_config_file(config_path)
    if not isinstance(config, dict):
        raise ValueError("command configuration must be a JSON object")
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f"unknown command options: {sorted(unknown)}")
    for key in required:
        if key not in config:
            raise ValueError(f"missing required configuration option: {key}")
    return config, config_path.parent


def _path(value, base):
    if not isinstance(value, str) or not value:
        raise ValueError("path configuration values must be nonempty strings")
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _bool(config, key, default=False):
    value = config.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"{key} must be a JSON boolean")
    return value


def _e0(config, base):
    source = config.get("e0")
    if source is not None and not isinstance(source, Mapping):
        source = _path(source, base)
    return load_e0(source, trusted_legacy=_bool(config, "trusted_legacy")) if source is not None else None


def _fingerprints(config_path, manifests):
    def file_hash(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    package = Path(__file__).resolve().parent
    code = {path.relative_to(package).as_posix(): file_hash(path) for path in sorted(package.rglob("*.py"))}
    return {"command_config_sha256": file_hash(config_path),
            "input_files_sha256": {str(Path(path).resolve()): file_hash(path) for path in manifests},
            "package_files_sha256": code,
            "package_sha256": hashlib.sha256(json.dumps(code, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def _evaluation_device(value):
    if not isinstance(value, str):
        raise ValueError("device must be a CPU or CUDA device string")
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and device.index is not None):
        raise ValueError("device must be cpu, cuda or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but CUDA is unavailable")
    return device


def train_command(path):
    return _train_command(path)


def fork_learning_rate_command(path):
    return _train_command(path, fork_mode=True)


def _train_command(path, *, fork_mode=False):
    allowed = {"dataset_manifest", "validation_manifest", "output_dir", "training", "e0", "trusted_legacy"}
    allowed |= {"learning_rate_fork"} if fork_mode else {"model", "checkpoint", "resume_checkpoint"}
    config, base = _read_config(path, allowed)
    options = TrainingConfig.from_dict(config.get("training", {}))
    seed_everything(options.seed)
    inputs = [key for key in ("model", "checkpoint", "resume_checkpoint", "learning_rate_fork") if key in config]
    if len(inputs) != 1:
        raise ValueError("fork-learning-rate requires learning_rate_fork" if fork_mode else "train requires exactly one of model, checkpoint, or resume_checkpoint")
    fork = None
    if fork_mode:
        declaration = config["learning_rate_fork"]
        required = {"parent_checkpoint", "parent_sha256", "task", "old_lr", "new_lr"}
        if not isinstance(declaration, dict) or set(declaration) != required:
            raise ValueError(f"learning_rate_fork requires exactly {sorted(required)}")
        fork = LearningRateFork(**{**declaration, "parent_checkpoint": _path(declaration["parent_checkpoint"], base)})
        if options.lr != fork.new_lr:
            raise ValueError("fork new_lr must equal the requested training lr")
    if inputs[0] == "model":
        model_config = config["model"]
        if isinstance(model_config, str):
            model_config = AtomBitConfig.from_yaml(_path(model_config, base)).to_dict()
        model = AtomBit(AtomBitConfig.from_dict(model_config))
        source_metadata = {}
    else:
        source_path = fork.parent_checkpoint if fork is not None else _path(config[inputs[0]], base)
        if fork is not None and file_sha256(source_path) != fork.parent_sha256:
            raise ValueError("fork parent checkpoint SHA256 does not match")
        model, source = load_checkpoint(source_path, trusted_legacy=_bool(config, "trusted_legacy") if inputs[0] == "checkpoint" else False)
        if fork is not None and source["source_sha256"] != fork.parent_sha256:
            raise ValueError("fork parent checkpoint SHA256 does not match")
        source_metadata = {"source_checkpoint_sha256": source["source_sha256"]}
    dataset_path = _path(config["dataset_manifest"], base)
    graphs = read_dataset(dataset_path)
    validate_dataset_contract(graphs, energy_mode=options.energy_mode)
    validation = read_dataset(_path(config["validation_manifest"], base)) if "validation_manifest" in config else None
    if validation is not None:
        source_metadata["split_identity_checks"] = check_split_overlap(graphs, validation)
    source_metadata["dataset_manifest"] = str(dataset_path)
    offsets = _e0(config, base)
    if inputs[0] != "model":
        source_metadata["initial_checkpoint_reference"] = check_energy_reference(graphs, energy_mode=options.energy_mode, e0=offsets, checkpoint_metadata=source)
    if validation is not None:
        validate_dataset_contract(validation, energy_mode=options.energy_mode)
        check_energy_reference(validation, energy_mode=options.energy_mode, e0=offsets,
                               checkpoint_metadata={"metadata": {"e0_identity": graphs[0].e0_identity, "e0_values": offsets or {}, "energy_mode": options.energy_mode}})
    output_dir = _path(config["output_dir"], base)
    manifests = [dataset_path]
    if inputs[0] == "model" and isinstance(config["model"], str):
        manifests.append(_path(config["model"], base))
    if validation is not None:
        manifests.append(_path(config["validation_manifest"], base))
    source_metadata["fingerprints"] = _fingerprints(path, manifests)
    if validation is not None:
        prepare_output_directory(output_dir, ("validation.json",))
    result = train(model, graphs, options, output_dir=output_dir, e0=offsets,
                   resume_checkpoint=_path(config["resume_checkpoint"], base) if "resume_checkpoint" in config else None,
                   learning_rate_fork=fork,
                   metadata=source_metadata, validation_dataset=validation)
    return result


def evaluate_command(path):
    allowed = {"checkpoint", "dataset_manifest", "output_dir", "batch_size", "energy_mode", "force_mode", "forces", "stress", "e0", "trusted_legacy", "train_manifest", "device", "export_predictions", "collect_tail", "relative_grouping"}
    config, base = _read_config(path, allowed)
    if "checkpoint" not in config:
        raise ValueError("evaluate requires checkpoint")
    model, source = load_checkpoint(_path(config["checkpoint"], base), trusted_legacy=_bool(config, "trusted_legacy"))
    model.to(device=_evaluation_device(config.get("device", "cpu")))
    graphs = read_dataset(_path(config["dataset_manifest"], base))
    overlap = check_split_overlap(read_dataset(_path(config["train_manifest"], base)), graphs) if "train_manifest" in config else None
    export = _bool(config, "export_predictions", True)
    output = prepare_output_directory(_path(config["output_dir"], base), ("evaluation.json", "predictions.jsonl") if export else ("evaluation.json",))
    result = evaluate(model, graphs, batch_size=config.get("batch_size", 1), energy_mode=config.get("energy_mode", "residual"), e0=_e0(config, base),
                      forces=_bool(config, "forces", True), stress=_bool(config, "stress"), force_mode=config.get("force_mode", "gradient"), checkpoint_metadata=source,
                      predictions_path=output / "predictions.jsonl" if export else None,
                      collect_tail=_bool(config, "collect_tail", True), relative_grouping=config.get("relative_grouping", "comparison"))
    result["checkpoint_sha256"] = source["source_sha256"]
    manifest_paths = [_path(config["dataset_manifest"], base)]
    if "train_manifest" in config:
        manifest_paths.append(_path(config["train_manifest"], base))
    result["fingerprints"] = _fingerprints(path, manifest_paths)
    result["dataset_sha256"] = dataset_fingerprint(graphs)
    result["device"] = str(next(model.parameters()).device)
    if overlap is not None:
        result["split_identity_checks"] = overlap
    write_json(output / "evaluation.json", result)
    return {"status": "complete", "result": str(output / "evaluation.json"), "metrics": result["metrics"],
            "reference_status": result["reference_status"], "reference_details": result["reference_details"]}


def select_subsets_command(path):
    from .benchmark import select_splits, write_subset_manifest
    allowed = {"dataset_manifest", "index_records", "output_dir", "selection", "source_files"}
    config, base = _read_config(path, allowed)
    if "index_records" not in config:
        raise ValueError("select-subsets requires index_records with explicit source identities")
    records_path = _path(config["index_records"], base)
    records = json.loads(records_path.read_text(encoding="utf-8"))
    source = _path(config["dataset_manifest"], base)
    selection = select_splits(records, **config.get("selection", {}))
    names = [f"subset-{name}.json" for name, rows in selection["splits"].items() if rows]
    output = prepare_output_directory(_path(config["output_dir"], base), ["selection.json", *names])
    files = []
    policy = {key: value for key, value in selection.items() if key != "splits"}
    for name, rows in selection["splits"].items():
        if not rows:
            continue
        target = output / f"subset-{name}.json"
        write_subset_manifest(target, source, rows, selection={**policy, "split": name},
                              source_files=[_path(value, base) for value in config.get("source_files", [])])
        files.append(str(target))
    selection["fingerprints"] = _fingerprints(path, [source, records_path])
    write_json(output / "selection.json", selection)
    return {"status": selection.get("status", "prepared"), "selection": str(output / "selection.json"), "manifests": files}


def prepare_matpes_command(path):
    from .matpes import prepare_matpes
    allowed = {"source_jsonl", "atom_reference", "output_dir", "source_sha256", "atom_reference_sha256",
               "source_bytes", "model_config", "selection", "max_atoms", "cutoff", "max_edges"}
    required = ("source_jsonl", "atom_reference", "output_dir", "source_sha256", "atom_reference_sha256",
                "source_bytes", "model_config", "selection")
    config, base = _read_config(path, allowed, required)
    for key in ("source_jsonl", "atom_reference", "output_dir", "model_config"):
        config[key] = _path(config[key], base)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    return prepare_matpes(**config)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m atombit", description="AtomBit single-device model research commands")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("architecture", "inspect a model YAML or JSON"),
                            ("train", "train or resume using a JSON or YAML configuration"),
                            ("fork-learning-rate", "fork a fixed training checkpoint with an explicit learning-rate declaration"),
                            ("evaluate", "write scientific errors using a JSON or YAML configuration"),
                            ("select-subsets", "freeze reusable subsets from an explicit identity index"),
                            ("prepare-matpes", "verify and prepare an explicit MatPES-PBE source")):
        subparser = commands.add_parser(name, help=help_text)
        subparser.add_argument("config", help="JSON/YAML config; paths resolve relative to this file")
    info = commands.add_parser("checkpoint-info", help="inspect a native or explicitly trusted legacy checkpoint")
    info.add_argument("checkpoint")
    info.add_argument("--trusted-legacy", action="store_true", help="allow pickle in a trusted historical checkpoint")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    try:
        if args.command == "architecture":
            result = AtomBit(AtomBitConfig.from_yaml(args.config)).get_coupling_summary()
        elif args.command == "train":
            result = train_command(args.config)
        elif args.command == "fork-learning-rate":
            result = fork_learning_rate_command(args.config)
        elif args.command == "evaluate":
            result = evaluate_command(args.config)
        elif args.command == "select-subsets":
            result = select_subsets_command(args.config)
        elif args.command == "prepare-matpes":
            result = prepare_matpes_command(args.config)
        else:
            model, result = load_checkpoint(args.checkpoint, trusted_legacy=args.trusted_legacy)
            result = {key: value for key, value in result.items() if key not in {"optimizer_state_dict", "rng_state", "state_key_mapping"}}
            result["model_config"] = model.cfg.to_dict()
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, FloatingPointError) as exc:
        print(f"atombit: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
