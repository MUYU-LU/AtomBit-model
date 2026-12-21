"""Check the optional periodic collation hint on complete, strained batches."""
import unittest
from dataclasses import replace

import torch

from atombit.data import collate_graphs
from atombit.prediction import predict
from tests._support import graph
from tests.test_coupling_plan import model


class GroupedCells(unittest.TestCase):
    def test_predictions_and_gradients(self):
        torch.manual_seed(42)
        net = model(dict(hidden_dim=8, layers=[dict(node_lmax_out=2), dict(node_lmax_out=0)]))
        rows = [graph(0), graph(1)]

        def evaluate(grouped):
            batch = collate_graphs(rows, group_cells=grouped)
            out = predict(net, batch, forces=True, stress=True, create_graph=True)
            keys = ("energy", "forces", "stress")
            loss = sum(out[key].square().sum() for key in keys)
            net.zero_grad(set_to_none=True)
            loss.backward()
            grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
            self.assertTrue(grads)
            return [out[key].detach() for key in keys], grads

        torch.testing.assert_close(evaluate(False), evaluate(True), atol=1e-10, rtol=1e-8)

    def test_invalid_segments(self):
        batch = collate_graphs([graph(0), graph(1)], group_cells=True)
        self.assertEqual(batch.cell_edge_counts, (4, 8))
        with self.assertRaisesRegex(ValueError, "cell_edge_counts"):
            replace(batch, cell_edge_counts=(5, 7)).validate()
