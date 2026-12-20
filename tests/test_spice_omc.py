"""Check both dual-head architectures without loading training assets."""
import unittest
from pathlib import Path

import torch
import yaml

from atombit import AtomBitConfig
from atombit.multihead import MultiHeadAtomBit
from atombit.prediction import predict
from tests._support import batch

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "spice-omc"


class DualHeadTests(unittest.TestCase):
    def test_architectures(self):
        torch.set_num_threads(2)
        recipe = yaml.safe_load((CONFIGS / "training-reference.yaml").read_text(encoding="utf8"))
        for path, modes, count in (
            ("default.yaml", ["gated", "scalar"], 692476),
            (recipe["architecture"], ["off", "off"], 609788),
        ):
            with self.subTest(path=path):
                cfg = AtomBitConfig.from_yaml(CONFIGS / path)
                net = MultiHeadAtomBit(cfg).float()
                self.assertEqual([b.plan.eqffn for b in net.blocks], modes)
                self.assertEqual(sum(p.numel() for p in net.parameters()), count)
                for head in net.HEADS:
                    out = predict(net.for_head(head), batch(torch.float32),
                                  forces=True, stress=head == "omc")
                    for key in ("energy", "forces", "stress") if head == "omc" else ("energy", "forces"):
                        self.assertTrue(torch.isfinite(out[key]).all())
