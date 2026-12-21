import unittest
from atombit import training_fusion, buckets, bucket_training
from atombit.model_ops import fusion
from atombit.runtime import bucket_training as replay, buckets as planner



class Boundaries(unittest.TestCase):
    def test_imports(self):
        self.assertIs(training_fusion.configure, fusion.configure)
        self.assertIs(buckets.BucketPlan, planner.BucketPlan)
        self.assertIs(bucket_training.BucketTrainer, replay.BucketTrainer)
