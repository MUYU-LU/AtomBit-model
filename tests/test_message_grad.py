import unittest
import torch

from atombit.model_ops.fusion import configure
from atombit.model_ops.message_grad import FusedMessage
from tests.test_coupling_plan import model
from tests.test_training_fusion import GainCPU


class CPUMessage(FusedMessage):
    forward = staticmethod(GainCPU.forward)


class MessageGrad(unittest.TestCase):
    def test_first_and_mixed(self):
        torch.manual_seed(161)
        i,j = torch.tensor([0,1,0,0]),torch.tensor([1,0,1,2])
        tensors = tuple(torch.randn(*shape,dtype=torch.double,requires_grad=True)
                        for shape in ((3,3,5,64),(4,3,3,5),(4,64),(4,3),(4,64)))
        def fn(*args):
            return CPUMessage.apply(*args,i,j)
        self.assertTrue(torch.autograd.gradcheck(fn, tensors, fast_mode=True))
        self.assertTrue(torch.autograd.gradgradcheck(fn, tensors, fast_mode=True))

    def test_partial_and_higher_derivatives(self):
        i,j = torch.tensor([0,0,1]),torch.tensor([1,1,0])
        ts = tuple(torch.randn(*shape,dtype=torch.double,requires_grad=True)
                   for shape in ((2,3,5,64),(3,3,1,5),(3,64),(3,3),(3,64)))
        def run(op):
            x,m,r,c,g = ts
            y = op.apply(*ts,i,j)
            dx, = torch.autograd.grad(y.sum(),x,create_graph=True)
            dm, = torch.autograd.grad(dx.sum(),m,create_graph=True)
            return torch.autograd.grad(dm.sum(),(r,c,g))
        torch.testing.assert_close(run(CPUMessage),run(GainCPU))

    def test_select_and_clear(self):
        net = model(dict(hidden_dim=8,layers=[dict(node_lmax_out=2),dict(node_lmax_out=0)]))
        state = net.state_dict()
        for mode in ("B+F","F","C","B","off","BT"):
            configure(net,mode)
            for block in net.blocks:
                self.assertEqual(block.message.fuse_derivatives,mode in ("B+F","F"))
                self.assertEqual(block.message.fuse_gain,mode in ("B+F","F","C"))
            net.load_state_dict(state,strict=True)
        with self.assertRaises(ValueError):
            configure(net,"CF")
