"""Regressions around final ranking actions and holdout contamination."""
import unittest
from evaluate import promote, rr, validate
from capture import identity


class RankingRegression(unittest.TestCase):
    def test_promotion_preserves_relative_order(self):
        self.assertEqual(promote(['a','b','c','d'], 'c'), ['c','a','b','d'])
        self.assertEqual(promote(['a','b'], 'z'), ['z','a','b'])

    def test_mrr_and_displacement(self):
        row = {'truth_key':'a'}
        self.assertEqual(rr(row,['a','b']),1)
        self.assertEqual(rr(row,promote(['a','b'],'b')),.5)
        self.assertEqual(rr(row,['b']),0)

    def test_scaffold_crossing_rejected(self):
        rows = [dict(molecule_id=str(i),connectivity=k,truth_key=k,scaffold='shared',split=s,
                     ordered_keys=[k],protected=False,challengers=[])
                for i,k,s in [(0,'a','fit'),(1,'b','locked')]]
        with self.assertRaises(ValueError):
            validate(rows,[])

    def test_official_identity_ignores_stereo(self):
        self.assertEqual(identity('C[C@H](O)C(=O)O'),identity('C[C@@H](O)C(=O)O'))


if __name__ == '__main__':
    unittest.main()
