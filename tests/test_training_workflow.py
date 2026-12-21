"""Integration checks. Run after preparing configs/training/example.yaml."""
import os
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from atombit.runtime.workflow import run


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/training/example.yaml"


def state(folder):
    return torch.load(folder/"last.pt", map_location="cpu", weights_only=True)


@unittest.skipUnless(os.getenv("ATOMBIT_SYNTHETIC_TEST") == "1", "needs prepared synthetic fixture")
class Workflow(unittest.TestCase):
    def test_offline_worker_accumulation(self):
        config = yaml.safe_load(CONFIG.read_text())
        config["model"] = str(CONFIG.parent/config["model"])
        config["cache"]["directory"] = str(ROOT/"outputs/pipeline/dual-cache")
        for d in config["datasets"].values():
            d["format"] = "cache"
            del d["path"]
        config["loader"] = dict(num_workers=1, prefetch_factor=2)
        config["training"]["grad_accum"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"offline.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            dest = Path(tmp)/"fit"
            run(path, output_dir=dest, max_steps=2)
            report = run(path, checkpoint=dest/"last.pt", split="validation")
            reference = (ROOT/"outputs/pipeline/dual/metrics.jsonl").read_text().splitlines()[0]
            expected = yaml.safe_load(reference)["validation"]
            for domain in report:
                for key, result in report[domain].items():
                    self.assertEqual(result["count"], expected[domain][key]["count"])
                    for metric in ("rmse", "mae"):
                        torch.testing.assert_close(result[metric], float(expected[domain][key][metric]),
                                                   rtol=1.e-4, atol=1.e-6)

    def test_resume_and_two_ranks(self):
        # The two reference executions use the example config and the same four updates.
        ref = state(ROOT/"outputs/pipeline/dual")
        other = state(ROOT/"outputs/pipeline/gloo")
        self.assertEqual(other["step"], 4)
        self.assertEqual(ref["contract"], other["contract"])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"resume"
            run(CONFIG, output_dir=dest, max_steps=1)
            run(CONFIG, output_dir=dest, checkpoint=dest/"last.pt")
            resumed = state(dest)
            self.assertEqual(ref["step"], resumed["step"])
            for key, value in ref["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            for i, slot in ref["optimizer"]["state"].items():
                for k, value in slot.items():
                    torch.testing.assert_close(value, resumed["optimizer"]["state"][i][k],
                                               rtol=0, atol=0)
            # Different reduction orders can change Adam updates near zero gradients.
            for split in ("validation", "test"):
                a = run(CONFIG, checkpoint=ROOT/"outputs/pipeline/dual/last.pt", split=split)
                b = run(CONFIG, checkpoint=ROOT/"outputs/pipeline/gloo/last.pt", split=split)
                for domain in ("spice", "omc"):
                    self.assertEqual(a[domain]["forces"]["count"], 6)
                    for key, result in a[domain].items():
                        self.assertEqual(result["count"], b[domain][key]["count"])
                        for metric in ("rmse", "mae"):
                            torch.testing.assert_close(result[metric], b[domain][key][metric],
                                                       rtol=1.e-4, atol=1.e-6)
            self.assertEqual(a["omc"]["stress"]["count"], 9)
            config = yaml.safe_load(CONFIG.read_text())
            config["model"] = str(CONFIG.parent/config["model"])
            config["cache"]["directory"] = str(ROOT/"outputs/pipeline/dual-cache")
            for d in config["datasets"].values():
                d["format"] = "cache"
                del d["path"]
            config["datasets"]["spice"]["seed"] += 1
            path = Path(tmp)/"recipe.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                run(path, checkpoint=dest/"last.pt", split="validation")
