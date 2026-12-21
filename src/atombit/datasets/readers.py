"""Streaming source adapters. Internal units are eV and Å, tensile stress."""
from contextlib import closing
import json
import sqlite3

import numpy as np


def _atoms(atoms, sid):
    from ase.stress import voigt_6_to_full_3x3_stress
    if atoms.pbc.any() and not atoms.pbc.all():
        raise ValueError("partial PBC is unsupported")
    fields = {**atoms.info, **atoms.arrays}
    if atoms.calc is not None:
        fields.update(atoms.calc.results)
    row = dict(z=atoms.numbers, pos=atoms.positions, id=fields.get("sample_id", sid),
               cell=atoms.cell.array if atoms.pbc.all() else None)
    if "group_id" in fields:
        row["group"] = str(fields["group_id"])
    for key in ("energy", "forces", "stress", "energy_mask", "forces_mask", "stress_mask"):
        if key in fields:
            row[key] = fields[key]
    if np.shape(row.get("stress")) == (6,):
        row["stress"] = voigt_6_to_full_3x3_stress(row["stress"])
    return row


def _sqlite(path, split, kind):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if kind == "spice_sqlite":
            rows = db.execute("SELECT id,payload FROM frames WHERE split=? ORDER BY id", (split,))
            for idx, text in rows:
                x = json.loads(text)
                yield dict(id=idx, z=x["z"], pos=x["positions"], energy=x["energy_residual"],
                           forces=x["forces"], group=x["molecule"])
        else:
            rows = db.execute("SELECT atoms_json,energy_mask,forces_mask,stress_mask "
                              "FROM samples WHERE split=? ORDER BY id", (split,))
            for text, e, f, s in rows:
                x = json.loads(text)
                if x["pbc"] != [True]*3:
                    raise ValueError("OMC requires full PBC")
                yield dict(id=x["sid"], group=x["molecule"], z=x["z"], pos=x["pos"],
                           cell=x["cell"], energy=x.get("raw_energy_eV"), energy_mask=bool(e),
                           forces=x.get("forces"), forces_mask=bool(f),
                           stress=x.get("stress"), stress_mask=bool(s))


def _hdf(path, split, spec):
    import h5py
    from ase.units import Bohr, Hartree
    with h5py.File(path, "r") as db:
        for name in sorted(db):
            group = db[name]
            if spec["format"] == "spice_hdf5":
                z = group["atomic_numbers"][:]
                energy = spec.get("energy_key", "dft_total_energy")
                for i, pos in enumerate(group["conformations"]):
                    row = dict(id=f"{name}/{i}", group=name, z=z, pos=pos.astype(float)*Bohr)
                    if energy in group:
                        row["energy"] = np.asarray(group[energy][i]).item()*Hartree
                    if "dft_total_gradient" in group:
                        row["forces"] = -group["dft_total_gradient"][i].astype(float)*Hartree/Bohr
                    yield row
            else:
                row = {k: group[k][()] for k in ("z", "pos", "cell", "energy", "forces", "stress",
                       "energy_mask", "forces_mask", "stress_mask") if k in group}
                row["id"] = group.attrs.get("sample_id", f"{split}/{name}")
                if "group_id" in group.attrs:
                    row["group"] = str(group.attrs["group_id"])
                yield row


def records(path, split, spec):
    kind = spec["format"]
    if kind in ("spice_sqlite", "omc_sqlite"):
        yield from _sqlite(path, split, kind)
    elif kind in ("hdf5", "spice_hdf5"):
        yield from _hdf(path, split, spec)
    elif kind == "extxyz":
        from ase.io import iread
        for i, atoms in enumerate(iread(path, index=":", format="extxyz")):
            yield _atoms(atoms, f"{split}/{i}")
    elif kind == "ase_db":
        from ase.db import connect
        with connect(str(path), type="db", use_lock_file=False) as db:
            for row in db.select(sort="id"):
                atoms = row.toatoms()
                atoms.info.update(row.key_value_pairs)
                atoms.info.update(dict(row.data))
                yield _atoms(atoms, f"{split}/{row.id}")
    else:
        raise ValueError(f"unknown source format {kind}")
