"""Global optimizer-step schedule, legacy recipes, cost logging and exact resume."""
import contextlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from atombit.datasets.cache import contract, prepare
from atombit.datasets.config import recipe
from atombit.runtime.workflow import cosine_lr, phases, run
from tests._support import ROOT

CONFIGS = ROOT / "configs/training"


class TwoStage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "train.yaml"
        self.cfg = yaml.safe_load((CONFIGS / "single.yaml").read_text())
        self.cfg["model"] = str(CONFIGS / "example-model.yaml")
        self.cfg["training"]["two_stage"] = {}

    def load(self):
        self.path.write_text(yaml.safe_dump(self.cfg))
        return recipe(self.path)

    def test_default_and_historical(self):
        cfg, model = recipe(CONFIGS / "default.yaml")
        old, old_model = recipe(CONFIGS / "spice-omc.yaml")
        self.assertEqual(contract(cfg, model), contract(old, old_model))
        stats = {n: {"energy_per_atom_mean": .25} for n in cfg["datasets"]}
        early, late = phases(cfg, stats, 7093)
        self.assertEqual((early[:2], late[:2]), ((0, 283720), (283720, 425580)))
        legacy = phases(old, stats, 7093)
        self.assertEqual(early[4], legacy[0][4])
        self.assertEqual(late[4], legacy[-1][4])
        self.assertAlmostEqual(cosine_lr(.001, 0., early[1], late[1]), .00025)
        self.assertEqual(cosine_lr(.001, 0., late[1], late[1]), 0.)
        single, _ = recipe(CONFIGS / "single.yaml")
        self.assertEqual(phases(single, {"spice": {}}, 3)[0][:4], (0, 6, .001, .001))

    def test_fraction_rounding_and_overrides(self):
        self.cfg["training"].update(epochs=1, two_stage=dict(force_fraction=.5, energy_multiplier=3))
        cfg, _ = self.load()
        a, b = phases(cfg, {"spice": {}}, 7)
        self.assertEqual((a[1], b[0], b[1]), (4, 4, 7))
        self.assertEqual((b[4]["spice"].energy, b[4]["spice"].force), (3, 1))
        with self.assertRaisesRegex(ValueError, "at least two"):
            phases(cfg, {"spice": {}}, 1)

    def test_width_candidates(self):
        from atombit import AtomBitConfig
        from atombit.multihead import MultiHeadAtomBit
        from atombit.prediction import predict
        from tests._support import batch
        from tests.test_generic_inference import randomize

        for parity in ("natural", "full"):
            paths = None
            for width in (64, 96, 128, None):
                filename = "scalable-model.yaml" if width else "mixed-width.yaml"
                opts = yaml.safe_load((CONFIGS / filename).read_text())["model"]
                opts["parity_mode"] = parity
                if width:
                    opts["hidden_dim"] = width
                net = MultiHeadAtomBit(AtomBitConfig.from_dict(opts)).float()
                routes = [b.plan.routes for b in net.blocks]
                if paths is None:
                    paths = routes
                self.assertEqual(routes, paths)
                sizes = [sum((2*l+1)*b.plan.widths[l] for l, _ in b.plan.available[1])
                         for b in net.blocks]
                print(parity, width or "mixed", "parameters", sum(p.numel() for p in net.parameters()),
                      "density components per atom", sizes)
                if not width:
                    self.assertEqual(net.blocks[0].plan.widths, (128, 96, 64, 48, 32))
                    randomize(net)
                    result = predict(net.for_head("omc"), batch(torch.float32),
                                     forces=True, stress=True, create_graph=True)
                    loss = sum(result[k].square().mean() for k in ("energy", "forces", "stress"))
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(any(p.grad is not None for p in net.parameters()))
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()
                                        if p.grad is not None))

    def test_invalid(self):
        for bad in ({"force_fraction": 0}, {"force_fraction": 1}, {"force_fraction": float("nan")},
                    {"energy_multiplier": .5}, {"energy_multiplier": True}, {"typo": 1}):
            self.cfg["training"]["two_stage"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load()
        self.cfg["training"]["two_stage"] = {}
        self.cfg["datasets"]["spice"]["loss"]["forces"] = 0
        with self.assertRaisesRegex(ValueError, "positive energy and forces"):
            self.load()
        self.cfg["training"]["phases"] = []
        with self.assertRaisesRegex(ValueError, "explicit phases"):
            self.load()

    def prepare_pairs(self):
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.io import write

        self.cfg = yaml.safe_load((CONFIGS / "example.yaml").read_text())
        self.cfg.update(model=str(CONFIGS / "example-model.yaml"), output_dir="whole")
        self.cfg["cache"]["directory"] = "cache"
        self.cfg["training"].update(epochs=2, two_stage={}, save_every_steps=1)
        for name, d in self.cfg["datasets"].items():
            d.pop("path")
            d["splits"] = {"train": name + ".extxyz"}
            frames = []
            for i in range(3):
                r = .7 + i * .15
                atoms = Atoms("HH", positions=[[0, 0, 0], [r, 0, 0]], cell=[10]*3, pbc=d["periodic"])
                atoms.calc = SinglePointCalculator(atoms, energy=r*r,
                    forces=[[2*r, 0, 0], [-2*r, 0, 0]], stress=[r/10]*6)
                frames.append(atoms)
            write(self.root / d["splits"]["train"], frames)
        prepare(*self.load())

    @unittest.skipUnless(os.environ.get("ATOMBIT_TEST_GLOO") == "1", "opt-in two-process CPU test")
    def test_distributed_windows(self):
        self.prepare_pairs()
        del self.cfg["training"]["save_every_steps"]
        self.load()
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        "--nproc-per-node=2", str(ROOT/"training/train.py"), "--config", str(self.path)],
                       check=True, timeout=90)
        rows = [json.loads(line) for line in (self.root/"whole/metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["step"] for r in rows], [2, 3, 4])
        self.assertEqual([r["training_cost"]["steps"] for r in rows], [2, 1, 1])
        self.assertEqual([r["stage"] for r in rows], ["force", "force", "energy"])
        for row in rows:
            self.assertEqual(row["training_cost"]["world_size"], 2)
            self.assertGreater(row["training_cost"]["seconds"], 0)
        self.assertEqual(rows[-1]["next_lr"], 0.)

    @unittest.skipUnless(importlib.util.find_spec("ase") and importlib.util.find_spec("matscipy"),
                         "needs training dependencies")
    def test_switch_within_epoch_resume_and_logging(self):
        self.prepare_pairs()
        partial = self.root / "partial"
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.path)
            run(self.path, output_dir=partial, max_steps=2)
            run(self.path, output_dir=partial, checkpoint=partial / "last.pt")
        def records(path):
            return [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        rows = records(partial)
        self.assertEqual([r["stage"] for r in rows], ["force"]*3 + ["energy"])
        self.assertEqual([r["loss_weights"]["omc"]["energy"] for r in rows], [1, 1, 1, 5])
        self.assertEqual([r["lr"] for r in rows], [r["lr"] for r in records(self.root/"whole")])
        for i, row in enumerate(rows):
            self.assertAlmostEqual(row["lr"], .0005*(1 + math.cos(math.pi*i/4)))
            self.assertEqual(row["training_cost"]["steps"], 1)
            self.assertGreater(row["training_cost"]["ms_per_step"], 0)
            self.assertIsNone(row["training_cost"]["gpu_hours"])
            self.assertEqual(row["loss_weights"]["spice"]["forces"], 1)
            self.assertEqual(row["loss_weights"]["omc"]["stress"], .01)
        self.assertEqual(rows[-1]["next_lr"], 0.)
        ref, got = [torch.load(p/"last.pt", map_location="cpu", weights_only=True)
                    for p in (self.root/"whole", partial)]
        for key in ("model", "optimizer"):
            torch.testing.assert_close(ref[key], got[key], atol=0, rtol=0)
        self.cfg["training"]["two_stage"]["force_fraction"] = .5
        self.load()
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            run(self.path, output_dir=partial, checkpoint=partial/"last.pt")
