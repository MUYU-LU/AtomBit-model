import unittest
from dataclasses import replace

import torch
from atombit.bucket_training import (BucketTrainer, LossSpec, padded_batch, masked_batch,
                                      denominators, weighted_loss, _prediction)
from atombit.buckets import BucketPlan
from atombit.prediction import predict
from tests.test_coupling_plan import model
from tests._support import batch


class TestBucketTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(158)
        cls.net = model(dict(hidden_dim=8, layers=[dict(node_lmax_out=2),dict(node_lmax_out=0)]))

    def setUp(self):
        b = batch()
        self.b = replace(b, energy_mask=torch.ones_like(b.energy_mask),
                         forces_mask=torch.ones_like(b.forces_mask),
                         stress_mask=torch.ones_like(b.stress_mask))
        self.spec = LossSpec(2.,3.,1.,.3,.1)

    def test_partition_and_masks(self):
        b = masked_batch(self.b,[False,True])
        p = padded_batch(b,(8,20),6.)
        self.assertEqual(denominators(b), (1,9,9))
        self.assertEqual(denominators(p),denominators(b))
        self.assertTrue((p.edge_index[:,b.edge_index.shape[1]:] >= len(b.z)).all())
        self.assertEqual(p.natoms.tolist(),[2,3,5])
        with self.assertRaises(ValueError):
            padded_batch(b,(2,4),6.)
        with self.assertRaises(ValueError):
            masked_batch(b,[1,1])

    def test_values_and_second_derivatives(self):
        for valid in ([True,True], [False,True], [False,False]):
            b = masked_batch(self.b,valid)
            for cap in [(5,12),(8,29)]:
                p = padded_batch(b,cap,6.)
                self.net.zero_grad(set_to_none=True)
                pred = predict(self.net,b,forces=True,stress=True,create_graph=True)
                alt = _prediction(self.net,p,torch.linalg.det(p.cell).abs())
                for k in alt:
                    torch.testing.assert_close(pred[k],alt[k][:len(pred[k])],atol=1e-10,rtol=1e-9)
                den = torch.tensor(denominators(b))
                refs = []
                for x,t in [(pred,b),(alt,p)]:
                    loss = weighted_loss(x,t,self.spec,den)
                    grads = torch.autograd.grad(loss,tuple(self.net.parameters()),allow_unused=True)
                    refs.append((loss,grads))
                torch.testing.assert_close(*refs,atol=1e-9,rtol=1e-8)

    def test_zero_edges(self):
        x = replace(self.b,edge_index=self.b.edge_index[:,:0],shifts_int=self.b.shifts_int[:0])
        p = padded_batch(x,(7,5),6.)
        ref = predict(self.net,x,stress=True)
        pred = _prediction(self.net,p,torch.linalg.det(p.cell).abs())
        for k in pred:
            torch.testing.assert_close(ref[k],pred[k][:len(ref[k])])

    def test_compact_non_nested_eligibility(self):
        plan = BucketPlan(2, ((10, 30), (15, 20)))
        normal = BucketTrainer(self.net, self.spec, plan)
        small = BucketTrainer(self.net, self.spec, plan, compact=True, max_graphs=1)
        self.assertEqual(normal.capacity(2, 9, 22), (10, 30))
        self.assertEqual(small.capacity(2, 9, 22), (15, 30))
        small.cache[(15, 30)] = object()
        self.assertEqual(small.capacity(2, 15, 20), (15, 30))
        for shape in [(2, 15, 30), (1, 10, 12), (2, 12, 31)]:
            self.assertIsNone(small.capacity(*shape))
        small.clear()
        self.assertFalse(small.cache)
        self.assertEqual(small.capacity(2, 15, 20), (15, 30))

    def test_compact_disable_and_validation(self):
        plan = BucketPlan(2, ((10, 30), (15, 40)))
        for runner in (BucketTrainer(self.net, self.spec, None, compact=True),
                       BucketTrainer(self.net, self.spec, plan, max_graphs=0, compact=True)):
            self.assertIsNone(runner.capacity(2, 5, 20))
        with self.assertRaises(ValueError):
            BucketTrainer(self.net, self.spec, plan, compact="false")

    def test_eager_accumulation(self):
        runner=BucketTrainer(self.net,self.spec,BucketPlan(2,((10,20),)))
        self.net.zero_grad(set_to_none=True)
        runner.backward(self.b)
        grads=[p.grad.clone() for p in self.net.parameters() if p.grad is not None]
        runner.backward(self.b)
        actual=[p.grad for p in self.net.parameters() if p.grad is not None]
        torch.testing.assert_close([2*g for g in grads],actual)
        self.assertEqual(runner.stats["fallback"],2)
        self.assertFalse(runner.cache)
