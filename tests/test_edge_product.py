import unittest
from unittest.mock import patch

import torch

from atombit.model_ops.edge_product import contract, _Mix
from atombit.model_ops.fusion import configure
from tests.test_coupling_plan import model


class EdgeProduct(unittest.TestCase):
    def test_bilinear_derivatives(self):
        torch.manual_seed(160)
        for o in (1,3,5,7,9):
            a = torch.randn(2,2,o,5,dtype=torch.float64,requires_grad=True)
            b = torch.randn(2,2,5,64,dtype=torch.float64,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(_Mix.apply,(a,b),fast_mode=True))
            self.assertTrue(torch.autograd.gradgradcheck(_Mix.apply,(a,b),fast_mode=True))

    def test_repeated_nodes_and_strided_adjoints(self):
        idx = torch.tensor([0, 2, 0, 1, 1, 2])
        a = torch.randn(6,3,7,5,dtype=torch.float64,requires_grad=True)
        x = torch.randn(3,3,5,64,dtype=torch.float64,requires_grad=True)
        seed = torch.randn(6,3,64,7,dtype=torch.float64).mT
        def outputs(fn):
            y = fn(a, x.index_select(0,idx))
            da, dx = torch.autograd.grad(y, (a,x), seed, create_graph=True)
            mixed = torch.autograd.grad(da.square().sum()+dx.square().sum(), (a,x))
            return y,da,dx,mixed
        torch.testing.assert_close(outputs(_Mix.apply), outputs(torch.matmul))
        with patch("atombit.model_ops.edge_product._kernels", side_effect=AssertionError):
            torch.testing.assert_close(contract(a,x[idx]),a @ x[idx])

    def test_switch_preserves_state(self):
        net = model(dict(hidden_dim=8,layers=[dict(node_lmax_out=2),dict(node_lmax_out=0)]))
        state = net.state_dict()
        for mode in ("B+T","T","B","off"):
            configure(net, mode)
            for block in net.blocks:
                self.assertTrue(all(group.fast_product==("T" in mode)
                                    for group in block.message.batches))
            net.load_state_dict(state,strict=True)
