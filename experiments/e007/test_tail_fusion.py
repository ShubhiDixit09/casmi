import unittest
from tail_fusion import fuse

class TailFusionTests(unittest.TestCase):
    def test_disabled_is_exact(self):
        self.assertEqual(fuse(['a','b','c'],['c','b','a'],0),['a','b','c'])
    def test_head_and_pool_are_invariant(self):
        for w in (.25,.5,.75,1):
            out=fuse(['a','b','c','d'],['x','d','c','b'],w)
            self.assertEqual(out[0],'a')
            self.assertEqual(set(out),{'a','b','c','d'})
    def test_reference_full_weight(self):
        self.assertEqual(fuse(['a','b','c'],['c','b','a'],1),['a','c','b'])
    def test_duplicate_baseline_rejected(self):
        with self.assertRaises(ValueError):fuse(['a','a'],[],.5)
