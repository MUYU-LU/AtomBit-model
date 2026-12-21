"""Exercise the actual training VJPs on CPU with differentiable reference forwards."""
import os
import unittest
from unittest.mock import patch

import torch
from atombit import AtomBit, AtomBitConfig
from atombit.training_fusion import _GateProjection, _Gain, configure
from tests._support import batch


class GateCPU(_GateProjection):
    @staticmethod
    def forward(ctx, *args):
        ctx.save_for_backward(*args)
        return torch.cat([(args[k][idx] * args[k+3][:, :, None]).sum(1)
                          for idx in args[-2:] for k in range(3)], -1)


class GainCPU(_Gain):
    @staticmethod
    def forward(ctx, *args):
        ctx.save_for_backward(*args)
        x, m, r, c, g, i, j = args
        gain = r[:, None] / 8 * c[:, :, None] * g[:, None]
        v = (m @ x[j]) * gain.unsqueeze(2)
        return v.new_zeros((len(x), *v.shape[1:])).index_add(0, i, v)


class TrainingFusion(unittest.TestCase):
    def check(self, op, shapes):
        torch.manual_seed(155)
        vals = tuple(torch.randn(*s, dtype=torch.double, requires_grad=True) for s in shapes)
        i, j = torch.tensor([0, 1, 0, 2]), torch.tensor([1, 0, 1, 0])
        def f(*xs):
            return op.apply(*xs, i, j)
        self.assertTrue(torch.autograd.gradcheck(f, vals, fast_mode=True))
        self.assertTrue(torch.autograd.gradgradcheck(f, vals, fast_mode=True))

    def test_gate(self):
        self.check(GateCPU, [(3, d, 64) for d in (1, 3, 5)] + [(4, d) for d in (1, 3, 5)])

    def test_gain(self):
        self.check(GainCPU, [(3, 5, 5, 64), (4, 5, 3, 5), (4, 64), (4, 5), (4, 64)])

    def test_cpu_fallback_and_state(self):
        config = AtomBitConfig.from_dict(dict(hidden_dim=8, layers=[dict(node_lmax_out=2),
                                                                    dict(node_lmax_out=0)]))
        with patch.dict(os.environ, ATOMBIT_TRAIN_FUSION="B+C"):
            model = AtomBit(config).double()
        self.assertTrue(model.blocks[0].message.fuse_gain)
        self.assertTrue(model.blocks[0].message.gate.fuse_projection)
        for block in model.blocks:
            torch.nn.init.normal_(block.readout[-1].weight)
        data = batch()
        y = model(data)
        state = model.state_dict()
        configure(model, "off")
        model.load_state_dict(state, strict=True)
        torch.testing.assert_close(y, model(data), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "ATOMBIT_TRAIN_FUSION"):
            configure(model, "D")
