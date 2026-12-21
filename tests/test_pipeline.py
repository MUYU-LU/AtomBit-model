"""Small CPU regression fixtures. Install the training extra for all adapters."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
import torch

from atombit.datasets.cache import CachedGraphs, open_cache, prepare
from atombit.datasets.config import recipe
from atombit.datasets.graph import topology
from atombit.datasets.loader import make_loader
from atombit.datasets.readers import records
from atombit.datasets.sampler import GlobalBatches
from atombit.runtime.workflow import phases

ROOT = Path(__file__).resolve().parents[1]/"configs"/"training"


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_schedule(self):
        cfg, _ = recipe(ROOT/"spice-omc.yaml")
        stats = dict(energy_per_atom_mean=2., stress_rms=0.01)
        schedule = phases(cfg, {"spice": stats, "omc": stats}, 7093)
        self.assertEqual([p[1] for p in schedule], [7093*n for n in (35,40,50,60)])
        self.assertEqual(schedule[0][4]["spice"].energy_shift, 2.)
        self.assertEqual(schedule[0][4]["omc"].energy_shift, 0.)
        released = json.loads((ROOT.parents[1]/"inference/epoch060/model.json").read_text())
        self.assertEqual({str(k): v for k,v in cfg["datasets"]["omc"]["e0"].items()},
                         released["heads"]["omc"]["e0_eV"])
        self.assertEqual(schedule[0][4]["omc"].stress_scale, 0.0012402488857073703)
        self.assertEqual(schedule[2][4]["omc"].energy, 25.)
        self.assertEqual(schedule[-1][3], 0.)
        self.assertEqual(recipe(ROOT/"single.yaml")[0]["graph"]["backend"], "matscipy")

    @unittest.skipUnless(importlib.util.find_spec("matscipy"), "needs matscipy")
    def test_directed_images(self):
        for cell in (None, np.array([[2.,0,0],[.4,2.2,0],[0,.2,2.1]])):
            args = ([1, 8], np.array([[0.,0,0],[1.75, .2, .1]]), cell, 2.45)
            edges, shifts = topology(*args, "matscipy")
            if cell is not None:
                self.assertTrue(bool((edges[0] == edges[1]).any()))
                self.assertTrue(bool(shifts.any()))
            for backend in (["ase", "dense"] if cell is None else ["ase"]):
                expected = topology(*args, backend)
                self.assertTrue(torch.equal(edges, expected[0]))
                self.assertTrue(torch.equal(shifts, expected[1]))

    def test_global_counts_and_continuation(self):
        index = np.zeros((7,7), dtype=int)
        index[:,4:] = np.arange(21).reshape(7,3)
        def stream(rank, start=0):
            return list(GlobalBatches(index, 4, 59, rank=rank, world=2, accumulation=2,
                                      start=start, stop=5))
        a, b = stream(0), stream(1)
        self.assertEqual([int(t[0][0]) for t in stream(1, 2)], [int(t[0][0]) for t in b[4:]])
        for i, (ids, valid, totals) in enumerate(GlobalBatches(index, 4, 59, stop=5)):
            pieces = [a[i*2], b[i*2], a[i*2+1], b[i*2+1]]
            np.testing.assert_array_equal(ids, np.concatenate([x[0] for x in pieces]))
            np.testing.assert_array_equal(valid, np.concatenate([x[1] for x in pieces]))
            self.assertTrue(all(x[2] == totals for x in pieces))
            np.testing.assert_array_equal(totals, index[ids[valid],4:].sum(0))
        with self.assertRaises(ValueError):
            GlobalBatches(index, 3, 59, world=2)

    @unittest.skipUnless(importlib.util.find_spec("ase"), "needs ase")
    def test_cache_train_stats_and_masks(self):
        from ase import Atoms
        from ase.db import connect
        cfg, model = recipe(ROOT/"single.yaml")
        cfg["graph"]["backend"] = "dense"
        cfg["cache"]["directory"] = self.root/"cache"
        d = cfg["datasets"]["spice"]
        d.update(format="ase_db", splits={}, e0="fit")
        for split, values in (("train", [1.,2.,3.]), ("test", [800.])):
            path = self.root/(split+".db")
            d["splits"][split] = path
            with connect(str(path)) as db:
                for v in values:
                    a = Atoms("HH", positions=[[0,0,0],[.7+v/1000,0,0]])
                    db.write(a, data=dict(energy=v, forces=np.ones((2,3))*v,
                                          forces_mask=np.eye(2,3,dtype=bool)))
        manifest = prepare(cfg, model)
        self.assertAlmostEqual(manifest["stats"]["spice"]["e0"]["1"], 1.)
        self.assertEqual(manifest["stats"]["spice"]["counts"], [3,6,0])
        self.assertAlmostEqual(manifest["stats"]["spice"]["force_rms"], (14/3)**.5)
        root = cfg["cache"]["directory"]
        ds = CachedGraphs(root, manifest, "spice", "train")
        self.assertAlmostEqual(float(ds[2].energy), 1.)
        self.assertAlmostEqual(float(CachedGraphs(root, manifest, "spice", "test")[0].energy), 798.)
        entry = next(iter(make_loader(ds, GlobalBatches(ds.index, 4, 1), {})))
        self.assertEqual(int(entry.batch.forces_mask.sum()), 6)
        self.assertEqual(int(entry.batch.energy_mask.sum()), 3)
        self.assertEqual(entry.totals, (3,6,0))
        self.assertEqual(prepare(cfg, model)["identity"], manifest["identity"])
        cfg["graph"]["backend"] = "matscipy"
        with self.assertRaisesRegex(ValueError, "contract"):
            open_cache(cfg, model)
        cfg["graph"]["backend"] = "dense"
        d["splits"]["test"].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source content"):
            open_cache(cfg, model, check_sources=True)
        d.update(format="cache", splits={})
        open_cache(cfg, model, check_sources=True)
        ds.close()  # Windows forbids truncating memory-mapped files.
        self.assertEqual(int(entry.batch.forces_mask.sum()), 6)
        (root/"spice/train/shard-000000.bin").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            open_cache(cfg, model)

    def test_sqlite(self):
        path = self.root/"example.sqlite"
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        db.execute("CREATE TABLE frames(id,split,payload)")
        db.execute("CREATE TABLE samples(id,split,atoms_json,energy_mask,forces_mask,stress_mask)")
        data = dict(sid="sample", molecule="mol", z=[1], positions=[[0,0,0]], pos=[[0,0,0]],
                    cell=np.eye(3).tolist(), pbc=[True]*3, raw_energy_eV=12., energy_residual=2.,
                    forces=[[0,0,0]], stress=np.zeros((3,3)).tolist())
        db.execute("INSERT INTO frames VALUES (0,'train',?)", (json.dumps(data),))
        db.execute("INSERT INTO samples VALUES (0,'train',?,1,1,0)", (json.dumps(data),))
        db.commit()
        for fmt, energy in (("spice_sqlite", 2.), ("omc_sqlite", 12.)):
            row, = records(path, "train", {"format": fmt})
            self.assertEqual(row["energy"], energy)
            self.assertFalse(row.get("stress_mask", False))
            self.assertEqual(list(records(path, "test", {"format": fmt})), [])

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("ase"), "HDF5")
    def test_hdf5(self):
        import h5py
        from ase.units import Bohr, Hartree
        path = self.root/"mol.h5"
        with h5py.File(path, "w") as db:
            g = db.create_group("mol")
            g["conformations"] = [[[1.,0,0]]]
            g["atomic_numbers"] = [1]
            g["dft_total_gradient"] = [[[2.,0,0]]]
            g["dft_total_energy"] = [[-3.]]
            g["z"], g["pos"], g["energy"] = [1], [[1.,0,0]], -3.
        row, = records(path, "train", {"format": "spice_hdf5"})
        self.assertAlmostEqual(row["energy"], -3.*Hartree)
        self.assertAlmostEqual(row["pos"][0,0], Bohr)
        self.assertAlmostEqual(row["forces"][0,0], -2.*Hartree/Bohr)
        row, = records(path, "train", {"format": "hdf5"})
        self.assertEqual(row["energy"], -3.)
