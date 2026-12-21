"""Checkpoint -> new configuration -> conservative ASE predictions."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch

from atombit import AtomBit, AtomBitConfig
from atombit.checkpoint import save_checkpoint
from atombit.datasets.config import recipe
from atombit.multihead import MultiHeadAtomBit
from atombit.data import collate_graphs
from atombit.prediction import predict
from atombit.datasets.graph import build
from tests._support import ROOT

CONFIG = ROOT / "configs/training/scalable-model.yaml"


def architecture(width, order, depth=2, mixed=False):
    from atombit.config import read_config_file
    opts = read_config_file(CONFIG)["model"]
    opts.update(hidden_dim=width, edge_lmax=order, atom_types_map=[1,6,8], correlation=2)
    opts["layers"] = [dict(opts["layers"][0]) for _ in range(depth-1)] + [opts["layers"][-1]]
    if mixed:
        opts["parity_mode"] = "full"
        opts["gate"]["include_pseudo"] = True
        opts["layers"][0].update(node_channels=[width, 13, 11],
                                 density_channels=[width-i for i in range(order+1)])
    return AtomBitConfig.from_dict(opts)


def randomize(net):
    # Exercise nonzero forces and gate derivatives even with zero-initialized heads.
    with torch.no_grad():
        for block in net.blocks:
            block.readout[-1].weight.normal_(std=.1)
            if block.message.gate is not None:
                block.message.gate.head[-1].weight.normal_(std=.1)
        for head in getattr(net, "omc_readouts", []):
            head[-1].weight.normal_(std=.1)


def fixture(net, source="extxyz"):
    names = ["spice","omc"] if isinstance(net, MultiHeadAtomBit) else ["sample"]
    domains = [dict(head=n, name=n, center_energy=True) for n in names]
    return dict(model=net.state_dict(), source_formats={n: source for n in names},
                contract=dict(version=1, domains=domains, model=net.cfg.to_dict()),
                stats={n: dict(energy_per_atom_mean=.25, e0={"1":1., "6":2., "8":3.}) for n in names})


@unittest.skipUnless(importlib.util.find_spec("ase"), "install training extra")
class GenericInference(unittest.TestCase):
    def setUp(self):
        from ase import Atoms
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"last.pt"
        torch.manual_seed(166)
        self.atoms = Atoms("HCO", positions=[[.2,.13,.12],[1.3,.4,.5],[.5,1.6,1.1]],
                           pbc=True, cell=[5.,6.2,7.])

    def test_scalable_defaults(self):
        base = AtomBitConfig.from_yaml(ROOT/"configs/spice-omc/default.yaml")
        new = AtomBitConfig.from_yaml(CONFIG)
        a, b = MultiHeadAtomBit(base), MultiHeadAtomBit(new)
        b.load_state_dict(a.state_dict(), strict=True)
        for x, y in zip(a.blocks, b.blocks):
            self.assertEqual(x.plan.routes, y.plan.routes)
        cfg, _ = recipe(ROOT/"configs/training/spice-omc.yaml")
        import json
        values = json.loads((ROOT/"inference/epoch060/model.json").read_text())["heads"]
        self.assertEqual(cfg["datasets"]["spice"]["source_e0"], values["spice"]["e0_eV"])

    def test_variants(self):
        from atombit.inference import AtomBitCalculator, Predictor
        from ase.calculators.calculator import PropertyNotImplementedError
        for width, order, depth, mixed in ((128,3,2,False),(16,4,3,True),(12,5,2,False)):
            with self.subTest(width=width, order=order, depth=depth):
                net = MultiHeadAtomBit(architecture(width, order, depth, mixed)).float().eval()
                randomize(net)
                torch.save(fixture(net), self.path)
                with self.assertRaisesRegex(ValueError, "head"):
                    Predictor(self.path)
                graph = build(dict(id="ref", z=self.atoms.numbers, pos=self.atoms.positions,
                                   cell=self.atoms.cell.array), dict(periodic=True,targets=[]),
                              dict(cutoff=net.cfg.cutoff, backend="ase"))
                for name in net.HEADS:
                    ref = predict(net.for_head(name), collate_graphs([graph.to(dtype=torch.float32)]),
                                  forces=True, stress=True)
                    self.atoms.calc = AtomBitCalculator(self.path, head=name, neighbors="ase")
                    self.assertAlmostEqual(self.atoms.get_potential_energy(), ref["energy"].item()+6.75)
                    torch.testing.assert_close(torch.tensor(self.atoms.get_forces()).float(), ref["forces"])
                    torch.testing.assert_close(torch.tensor(self.atoms.get_stress(voigt=False)).float(),
                                               ref["stress"][0])
                    self.assertGreater(float(ref["forces"].abs().max()), 0.)
        self.atoms.pbc = False
        self.assertEqual(self.atoms.get_forces().shape, (3,3))
        with self.assertRaises(PropertyNotImplementedError):
            self.atoms.get_stress()

    def test_native_and_references(self):
        from atombit.inference import Predictor
        net = AtomBit(architecture(12,2)).float()
        randomize(net)
        save_checkpoint(self.path, net, metadata={"energy_mode":"total","e0_values":{"1":1,"6":2,"8":3}})
        native = Predictor(self.path, neighbors="ase")(self.atoms)
        self.assertEqual(native["e0_energy_eV"], 6.)
        state = fixture(net, "spice_sqlite")
        state["stats"]["sample"]["e0"] = {"1":0.,"6":0.,"8":0.}
        torch.save(state, self.path)
        with self.assertRaisesRegex(ValueError, "source E0"):
            Predictor(self.path)
        ref = {"1":-5., "6":-6., "8":-7.}
        pred = Predictor(self.path, neighbors="ase", source_e0=ref)(self.atoms)
        self.assertAlmostEqual(pred["energy_eV"], native["model_energy_eV"] - 18. + .75)
        self.assertEqual(pred["forces_eV_per_angstrom"], native["forces_eV_per_angstrom"])
        state["contract"]["domains"][0]["source_e0"] = ref
        torch.save(state, self.path)
        self.assertEqual(Predictor(self.path, neighbors="ase")(self.atoms), pred)
        with self.assertRaisesRegex(ValueError, "External E0"):
            Predictor(self.path, source_e0=ref)
        state["energy_supervised"] = {"sample":False}
        torch.save(state, self.path)
        with self.assertRaisesRegex(ValueError, "No energy supervision"):
            Predictor(self.path)
        result = Predictor(self.path, neighbors="ase", energy_mode="core")(self.atoms)
        self.assertEqual(result["energy_eV"], native["model_energy_eV"])
        del state["energy_supervised"]
        del state["contract"]["domains"][0]["source_e0"]
        state["contract"]["domains"][0]["energy_key"] = "formation_energy"
        state["source_formats"]["sample"] = "spice_hdf5"
        torch.save(state, self.path)
        with self.assertRaisesRegex(ValueError, "source E0"):
            Predictor(self.path)

    def test_resume_with_external_reference(self):
        from atombit.runtime.workflow import _setup, _contract
        cfg, model = recipe(ROOT/"configs/training/spice-omc.yaml")
        manifest = dict(identity="same", stats={"spice":{"force_rms":1.}})
        contract = _contract(cfg, model, manifest)
        previous = contract["domains"][0].pop("source_e0")
        net = MultiHeadAtomBit(model)
        state = dict(contract=contract, model=net.state_dict())
        torch.save(state, self.path)
        _, new, _ = _setup(cfg, model, manifest, "cpu", self.path)
        self.assertEqual(new["domains"][0]["source_e0"], previous)
        new["domains"][0]["source_e0"]["1"] += 1.
        torch.save(dict(state, contract=new), self.path)
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            _setup(cfg, model, manifest, "cpu", self.path)

    @unittest.skipUnless(importlib.util.find_spec("matscipy"), "needs matscipy")
    def test_real_training_checkpoint(self):
        from ase.io import write
        from atombit.datasets.cache import prepare
        from atombit.runtime.workflow import run
        from atombit.inference import Predictor
        from ase.calculators.singlepoint import SinglePointCalculator
        import yaml
        cfg = dict(model="model.yaml", cache={"directory":"cache"}, output_dir="fit",
                   training=dict(epochs=1, lr=.001, device="cpu"),
                   acceleration=dict(model_fusion="auto"), datasets={})
        for head in ("spice","omc"):
            a = self.atoms.copy()
            a.pbc = head == "omc"
            a.calc = SinglePointCalculator(a, energy=-12., forces=a.positions*.01,
                                           stress=a.cell.array*.0001 if a.pbc.all() else None)
            write(self.root/(head+".extxyz"), a)
            cfg["datasets"][head] = dict(format="extxyz", splits={"train":head+".extxyz"},
                seed=1, periodic=bool(a.pbc.all()), global_batch_size=1, e0={1:-2.,6:-3.,8:-4.},
                center_energy=True, targets=["energy","forces"]+(["stress"] if a.pbc.all() else []))
        path = self.root/"config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        (self.root/"model.yaml").write_text(yaml.safe_dump(dict(model=architecture(16,3,3,True).to_dict())))
        prepare(*recipe(path))
        run(path)
        for name in ("spice","omc"):
            row = Predictor(self.root/"fit/last.pt", head=name)(self.atoms)
            self.assertEqual(row["e0_energy_eV"], -9.)
            self.assertEqual(row["mean_shift_eV"], -3.)
            self.assertTrue(abs(row["energy_eV"]+12.) < 1.)
