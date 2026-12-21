"""Immutable graph cache. Binary payloads, integer indexes, no Python pickles."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import tempfile
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import torch

from ..data import AtomicGraph, UNITS
from .graph import build
from .readers import records
from .statistics import Statistics

VERSION = 1
SPLITS = ("train", "validation", "test")


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def contract(cfg, model):
    def labels(d):
        ref = d["e0"]
        if isinstance(ref, dict):
            ref = {str(int(k)): float(v) for k, v in ref.items()}
        return dict(periodic=d["periodic"], targets=sorted(d["targets"]), e0=ref,
                    check_groups=d.get("check_groups", False), energy_key=d.get("energy_key"))
    return dict(version=VERSION, graph=cfg["graph"], elements=model.atom_types_map,
                dtype="float32", units=UNITS, shard_size=cfg["cache"]["shard_size"],
                domains={name: labels(d) for name, d in cfg["datasets"].items()})


def sources(cfg):
    seen = {}
    result = {}
    for name, spec in cfg["datasets"].items():
        hashes = {}
        for split, path in spec["splits"].items():
            if path not in seen:
                if Path(str(path)+"-wal").exists():
                    raise ValueError("close writers and checkpoint SQLite before preprocessing")
                seen[path] = digest(path)
            hashes[split] = seen[path]
        result[name] = dict(format=spec["format"], hashes=hashes)
    return result


def _write(f, g):
    start = f.tell()
    info = encode([g.sample_id, g.group_id])
    f.write(info)
    # Keep the unshifted energy in double precision until train-only E0 is known.
    for tensor, dtype in ((g.energy, "<f8"), (g.z,"<i4"), (g.pos,"<f4"), (g.forces,"<f4"),
                          (g.cell,"<f4"), (g.stress,"<f4"), (g.energy_mask,"?"),
                          (g.forces_mask,"?"), (g.stress_mask,"?"),
                          (g.edge_index,"<i4"), (g.shifts_int,"<i4")):
        if tensor is not None:
            a = tensor.numpy()
            if dtype == "<i4" and a.size and (a.min() < -2**31 or a.max() >= 2**31):
                raise OverflowError("index or shift exceeds int32")
            f.write(a.astype(dtype, copy=False).tobytes())
    return [start, len(info), len(g.z), g.edge_index.shape[1], int(g.energy_mask),
            int(g.forces_mask.sum()), int(g.stress_mask.sum())]


def _read(buf, index, periodic, offsets, identity):
    offset, length, n, e = map(int, index[:4])
    sid, group = json.loads(bytes(buf[offset:offset+length]))
    offset += length

    def take(dtype, *shape):
        nonlocal offset
        data = np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape)), offset=offset)
        offset += data.nbytes
        return torch.from_numpy(data.copy().reshape(shape))

    energy = take("<f8")
    z = take("<i4", n).long()
    pos = take("<f4", n, 3)
    forces = take("<f4", n, 3)
    cell = take("<f4", 3, 3) if periodic else None
    stress = take("<f4", 3, 3)
    em, fm, sm = take("?"), take("?", n, 3), take("?", 3, 3)
    energy = (energy - offsets[z].sum()).float() if em else torch.zeros(())
    return AtomicGraph(z=z, pos=pos, cell=cell, edge_index=take("<i4", 2, e).long(),
                       shifts_int=take("<i4", e, 3).long(), sample_id=sid, group_id=group,
                       energy=energy, forces=forces, stress=stress, energy_mask=em,
                       forces_mask=fm, stress_mask=sm, e0_identity=identity,
                       provenance={"pbc": [periodic]*3})


def _domain(root, name, spec, definition):
    from itertools import islice, chain
    stats = Statistics(definition["elements"])
    files = {}
    seen = {}
    for split in SPLITS:
        if split not in spec["splits"]:
            continue
        folder = root / name / split
        folder.mkdir(parents=True)
        stream = iter(records(spec["splits"][split], split, spec))
        files[split] = []
        while (first := next(stream, None)) is not None:
            prefix = folder / f"shard-{len(files[split]):06}"
            binary, index = prefix.with_suffix(".bin"), prefix.with_suffix(".npy")
            rows = []
            with binary.open("xb") as f:
                for row in chain([first], islice(stream, definition["shard_size"]-1)):
                    g = build(row, spec, definition["graph"])
                    g.validate(definition["elements"])
                    key = hashlib.sha256(g.z.numpy().tobytes()+g.pos.float().numpy().tobytes()
                                         + (g.cell.float().numpy().tobytes() if g.cell is not None else b"")).digest()
                    if seen.setdefault(key, split) != split:
                        raise ValueError(f"{name}: geometry repeated across splits: {g.sample_id}")
                    sid = ("sample", g.sample_id)
                    if sid in seen:
                        raise ValueError(f"{name}: duplicate sample id {g.sample_id}")
                    seen[sid] = split
                    if spec.get("check_groups"):
                        if not g.group_id or seen.setdefault(("group",g.group_id),split) != split:
                            raise ValueError(f"{name}: missing or overlapping group: {g.group_id}")
                    if split == "train":
                        stats.add(g)
                    elif not set(g.z.tolist()) <= stats.seen:
                        raise ValueError(f"{name}: element absent from training split")
                    rows.append(_write(f, g))
            np.save(index, np.asarray(rows, dtype="<i8"), allow_pickle=False)
            files[split].append(dict(count=len(rows), binary=digest(binary), index=digest(index)))
        if not files[split]:
            raise ValueError(f"{name}: empty {split} split")
    result = stats.finish(definition["domains"][name]["e0"])
    for key, count in zip(("energy","forces","stress"), result["counts"]):
        if key in spec["targets"] and not count:
            raise ValueError(f"{name}: no observed training labels for {key}")
    return files, result


def prepare(cfg, model):
    root = cfg["cache"]["directory"]
    if root.exists():
        return open_cache(cfg, model, verify=True, check_sources=True)
    if any(d["format"] == "cache" for d in cfg["datasets"].values()):
        raise FileNotFoundError(f"cache not prepared: {root}")
    try:
        deps = {k: version(k) for k in ("numpy","torch","ase","matscipy")
                if k != "matscipy" or cfg["graph"]["backend"] == "matscipy"}
    except PackageNotFoundError as exc:
        raise ImportError("Install the training dependencies: pip install -e '.[training]'") from exc
    definition = contract(cfg, model)
    original = sources(cfg)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp)/"payload"
        files, statistics = {}, {}
        for name, d in cfg["datasets"].items():
            files[name], statistics[name] = _domain(folder, name, d, definition)
        if original != sources(cfg):
            raise ValueError("source changed during preprocessing")
        stats = folder/"statistics.json"
        stats.write_bytes(encode(statistics))
        manifest = dict(contract=definition, sources=original, files=files,
                        statistics_sha256=digest(stats), dependencies=deps)
        (folder/"manifest.json").write_bytes(encode(manifest))
        folder.rename(root)
    return open_cache(cfg, model)


def open_cache(cfg, model, *, verify=True, check_sources=False):
    root = cfg["cache"]["directory"]
    raw = (root/"manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["contract"] != contract(cfg, model):
        raise ValueError("cache contract mismatch: choose a new directory and prepare again")
    if digest(root/"statistics.json") != manifest["statistics_sha256"]:
        raise ValueError("statistics checksum mismatch")
    if check_sources:
        for name, source in sources(cfg).items():
            if source["format"] != "cache" and source != manifest["sources"][name]:
                raise ValueError(f"{name}: source content or split changed")
    for name, d in cfg["datasets"].items():
        if d["format"] != "cache" and (d["format"] != manifest["sources"][name]["format"]
                or sorted(d["splits"]) != sorted(manifest["files"][name])):
            raise ValueError("cache source layout mismatch")
        if verify:
            for split, parts in manifest["files"][name].items():
                if split not in SPLITS:
                    raise ValueError("unexpected split")
                for i, part in enumerate(parts):
                    for ext, key in (("bin","binary"), ("npy","index")):
                        p = root/name/split/f"shard-{i:06}.{ext}"
                        if digest(p) != part[key]:
                            raise ValueError(f"cache checksum mismatch: {p}")
    return dict(**manifest, stats=json.loads((root/"statistics.json").read_bytes()),
                identity=hashlib.sha256(raw).hexdigest())


class CachedGraphs:
    """Map shards lazily per worker. Bound open mappings even on long epochs."""
    def __init__(self, root, manifest, name, split):
        self.folder = Path(root)/name/split
        self.periodic = manifest["contract"]["domains"][name]["periodic"]
        self.width = manifest["contract"]["shard_size"]
        self.offsets = torch.zeros(119, dtype=torch.float64)
        for z, value in manifest["stats"][name]["e0"].items():
            self.offsets[int(z)] = value
        self.identity = manifest["identity"] + "/" + name
        self.maps = OrderedDict()
        parts = manifest["files"][name][split]
        self.index = np.concatenate([np.load(self.folder/f"shard-{i:06}.npy", allow_pickle=False)
                                     for i in range(len(parts))])
        if self.index.shape != (sum(p["count"] for p in parts), 7):
            raise ValueError("invalid shard index")

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        return dict(self.__dict__, maps=OrderedDict())

    def close(self):
        """Release this worker's file mappings. Returned tensors own their data."""
        self.maps.clear()

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = int(i)//self.width
        buf = self.maps.pop(k, None)
        if buf is None:
            buf = np.memmap(self.folder/f"shard-{k:06}.bin", mode="r", dtype="u1")
        self.maps[k] = buf
        if len(self.maps) > 64:
            self.maps.popitem(last=False)
        return _read(buf, self.index[i], self.periodic, self.offsets, self.identity)
