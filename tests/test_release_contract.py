"""Catch incompatible source or config edits without loading weights or Triton."""
import ast
import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "inference" / "epoch060"


def literal(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"Missing {name} in {path}")


class ReleaseContract(unittest.TestCase):
    def test_direct_source_and_substitution(self):
        adapter = ADAPTER / "gain_direct.py"
        model = (ROOT / "src" / "atombit" / "model.py").read_bytes()
        self.assertEqual(hashlib.sha256(model).hexdigest(), literal(adapter, "MODEL_SHA"))
        self.assertEqual(model.decode("utf-8").count(literal(adapter, "SOURCE")), 1)

    def test_inference_config(self):
        config = (ADAPTER / "model.json").read_bytes()
        self.assertEqual(hashlib.sha256(config).hexdigest(), literal(ADAPTER / "infer.py", "CONFIG_SHA256"))
