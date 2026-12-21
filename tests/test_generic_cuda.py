"""Opt-in small GPU forward, VJP, force/stress training and ASE contracts."""
import math
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from atombit.multihead import MultiHeadAtomBit
from atombit.model_ops import fusion, message_grad
from atombit.model_ops.edge_product import contract
from atombit.prediction import predict
from tests._support import batch
from tests.test_generic_inference import architecture, randomize, fixture


@unittest.skipUnless(os.environ.get("ATOMBIT_TEST_CUDA") == "1", "opt-in CUDA kernel check")
class GenericCUDA(unittest.TestCase):
    def setUp(self):
        old = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, old)
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(166)

    def compare(self, native, fused, tensors):
        ref = native(*tensors)
        fast = fused(*tensors)
        self.assertIsNotNone(fast)
        dy = torch.randn_like(ref, requires_grad=True)
        directions = tuple(torch.randn_like(t) for t in tensors)
        def derivatives(y):
            dx = torch.autograd.grad(y, tensors, dy, create_graph=True)
            dd = torch.autograd.grad(dx, (*tensors, dy), directions)
            return y, dx, dd
        target, result = derivatives(ref), derivatives(fast)
        torch.testing.assert_close(result, target, rtol=2e-4, atol=4e-5)
        return [max(float((x-y).detach().abs().max()) for x,y in zip(a,b))
                for a,b in zip(target, result)]

    def test_dynamic(self):
        def sample(*shape):
            return torch.randn(*shape, device="cuda", requires_grad=True)
        i, j = [torch.tensor(x, device="cuda") for x in ([1,0,2,0],[2,1,0,1])]
        for w,k,o in ((13,3,7),(64,5,9),(128,7,11),(256,5,13),(256,17,17)):
            with self.subTest(width=w, k=k, o=o):
                args = (sample(3,2,k,w),sample(4,2,o,k),sample(4,w),sample(4,2),sample(4,w))
                def native(x,m,r,c,g):
                    v = (m @ x[j]) * (r[:,None,:]/math.sqrt(w)*c[:,:,None]*g[:,None,:]).unsqueeze(2)
                    return v.new_zeros((3,2,o,w)).index_add(0, i, v)
                errors = self.compare(native, lambda *ts: fusion.aggregate(*ts,i,j,derivatives=True), args)
                edge = self.compare(torch.matmul, contract, (args[1],sample(4,2,k,w)))
                print("width/k/o", w,k,o, "max abs forward/VJP/double",errors, "edge",edge,flush=True)
        args = (sample(3,1,13),sample(3,7,31),sample(4,1),sample(4,7))
        def gate(x,y,a,b):
            return torch.cat([t for idx in (i,j) for t in (
                (x[idx]*a[...,None]).sum(1), (y[idx]*b[...,None]).sum(1).square())], -1)
        print("gate", self.compare(gate, lambda x,y,a,b: fusion.project_gate(
              (x,y),(a,b),i,j,(False,True)), args),flush=True)
        self.assertIsNone(fusion.project_gate((sample(3,3,257),),(sample(4,3),),i,j))

    def test_compiler_fallback(self):
        from triton.runtime.errors import OutOfResources
        def fail():
            return OutOfResources(2, 1, "synthetic compiler limit")
        def tensor(*shape):
            return torch.randn(*shape, requires_grad=True, device="cuda")
        i = torch.tensor([1,0,2,0], device="cuda")
        j = i.roll(1)
        tensors = tensor(3,2,3,15),tensor(4,2,7,3),tensor(4,15),tensor(4,2),tensor(4,15)
        x,m,r,c,g = tensors
        with patch.object(fusion._Gain, "apply", side_effect=fail()), self.assertWarns(RuntimeWarning):
            self.assertIsNone(fusion.aggregate(*tensors, i, j))
        with patch.object(fusion._Gain, "apply", side_effect=RuntimeError("kernel fault")):
            with self.assertRaisesRegex(RuntimeError, "kernel fault"):
                fusion.aggregate(*tensors, i, j)
        def native(x,m,r,c,g):
            v = (m @ x[j]) * (r[:,None,:]/math.sqrt(15)*c[:,:,None]*g[:,None,:]).unsqueeze(2)
            return v.new_zeros((3,2,7,15)).index_add(0, i, v)
        with patch.object(message_grad, "_launch", side_effect=fail()), self.assertWarns(RuntimeWarning):
            self.compare(native, lambda *ts: fusion.aggregate(*ts,i,j,derivatives=True),tensors)

    def test_network(self):
        from ase import Atoms
        from atombit.inference import Predictor
        for width, order, depth, mixed in ((16,3,3,True), (128,5,2,False)):
            net = MultiHeadAtomBit(architecture(width,order,depth,mixed)).float().cuda()
            randomize(net)
            b = batch(torch.float32).to("cuda")
            def execute(mode):
                fusion.configure(net, mode)
                net.zero_grad(set_to_none=True)
                res = predict(net.for_head("omc"),b,forces=True,stress=True,create_graph=True)
                values = tuple(res[key] for key in ("energy","forces","stress"))
                loss = sum((scale*t).square().mean() for t,scale in zip(values,(1.,10.,100.)))
                loss.backward()
                return (tuple(t.detach() for t in values),
                        {n:p.grad.detach() for n,p in net.named_parameters() if p.grad is not None})
            expected = execute("off")
            with patch.object(message_grad, "_launch", wraps=message_grad._launch) as calls:
                actual = execute("auto")
                self.assertGreater(calls.call_count, 0)
                print("width/order/depth",width, order, depth, "VJP calls",calls.call_count,
                      "max abs E/F/S", [float((x-y).abs().max()) for x,y in zip(expected[0],actual[0])],
                      "max abs grad",max(float((x-actual[1][n]).abs().max()) for n,x in expected[1].items()),
                      flush=True)
            torch.testing.assert_close(actual[0], expected[0], rtol=3e-4, atol=2e-5)
            torch.testing.assert_close(actual[1], expected[1], rtol=1e-3, atol=1.e-4)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"last.pt"
                torch.save(fixture(net), path)
                atoms = Atoms("HCO", positions=[[.2,.13,.12],[1.3,.4,.5],[.5,1.6,1.1]],
                              pbc=True, cell=[5.,6.2,7.])
                def infer(mode):
                    return Predictor(path, head="omc", backend=mode, device="cuda")(atoms)
                ref = infer("native")
                with patch.object(message_grad, "_launch", wraps=message_grad._launch) as calls:
                    pred = infer("auto")
                    self.assertGreater(calls.call_count,0)
                for key in ("energy_eV","forces_eV_per_angstrom","stress_eV_per_angstrom3"):
                    torch.testing.assert_close(pred[key], ref[key], rtol=3e-4, atol=2e-5)
