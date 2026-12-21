import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from atombit.buckets import BucketPlan, batch_shapes, counts, fit, graph_counts, read_counts, shard, simulate
from atombit.distributed import epoch_batches
from tests._support import graph


class Buckets(unittest.TestCase):
    def test_input(self):
        gs = [graph(0), graph(1)]
        a = graph_counts(gs)
        np.testing.assert_array_equal(a, [[2,4],[3,8]])
        np.testing.assert_array_equal(a, graph_counts([{"n":2},{"n":3}],lambda d:(d["n"],4*d["n"]-4)))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"shapes.csv"
            p.write_text("atoms,edges\n2,4\n3,8\n")
            np.save(p.with_suffix(".npy"),a)
            for path in (p,p.with_suffix(".npy")):
                np.testing.assert_array_equal(read_counts(path), a)

    def test_invalid(self):
        for a in ([], [[1,-1]], [[0,2]], [[1.2,3]], [[2,3,4]]):
            with self.assertRaises(ValueError):
                counts(a)
        for kw in ({"buckets":0},{"coverage":0},{"coverage":1.1},{"alignment":(0,1)}):
            with self.assertRaises(ValueError):
                fit([[1,2]], 1, **kw)
        with self.assertRaises(ValueError):
            shard([[1,0]],[[0]],[[True]],2)

    def test_sampler_matches_resume_and_remainder(self):
        a = np.array([[i+1,i*4] for i in range(19)])
        ref = []
        for epoch in range(3):
            for ids, valid in epoch_batches(len(a),epoch,47,0,1,8):
                ref.append(a[ids].reshape(4,2,2).sum(1))
        np.testing.assert_array_equal(batch_shapes(a,local_batch=2,world=4,start=2,steps=6,seed=47),ref[2:8])

    def test_balance_keeps_step_and_validity(self):
        a = np.array([[i+1,7*i] for i in range(8)])
        ids = np.array([[0,1,2,3,4,5,6,7],[5,6,7,0,2,3,5,5]])
        valid = np.ones(ids.shape,bool)
        valid[1,-2:] = False
        x,y = shard(a,ids,valid,4,True)
        for k in range(2):
            self.assertEqual(sorted(zip(ids[k],valid[k])), sorted(zip(x[k].flatten(),y[k].flatten())))
        self.assertEqual(np.ptp(a[x[0],1].sum(1)),0)

    def test_two_dimensions_and_fallback(self):
        a = np.array([[5,100],[10,40],[11,37],[15,1],[4,0]])
        p = fit(a, 3, buckets=10, coverage=1,alignment=(2,4))
        self.assertTrue((p.assign(a)>=0).all())
        self.assertEqual(p, BucketPlan(**json.loads(json.dumps(p.as_dict()))))
        self.assertIsNone(p.select(3, 10, 100))
        self.assertIsNone(p.select(2, 1, 0))
        self.assertIsNone(p.select(3, 1000, 0))
        self.assertIsNone(p.select(3, 1, 1000))
        self.assertIsNotNone(p.select(3, 4, 0))
        self.assertTrue(all(n%2==e%4==0 for n,e in p.capacities))

    def test_cold_caches_and_overflow(self):
        p = BucketPlan(1, ((2,4),(5,10)))
        r = simulate(p, [[[2,3],[2,4]],[[2,4],[5,11]]])
        self.assertEqual(r["captures_per_rank"],[1,1])
        self.assertEqual(r["reuse"],0.25)
        self.assertEqual(r["all_rank_coverage"],0.5)
        self.assertAlmostEqual(r["padding_fraction"][1],1/23)
        self.assertEqual(fit([[1,0]]*3,1,8).capacities, ((1,0),))
        self.assertEqual(simulate(p, [[[10,22]]])["coverage"],0)
