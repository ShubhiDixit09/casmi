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

class LocalizationRegression(unittest.TestCase):
    def test_shift_and_unchanged_peaks_select_site(self):
        from localization import Peak, score_sites
        reference = [Peak(100,1,(frozenset({0}),)),Peak(200,1,(frozenset({1}),))]
        query = [Peak(116,1),Peak(200,1)]
        result = score_sites(query,reference,16,[0,1])
        self.assertGreater(result['sites']['0']['score'],result['sites']['1']['score'])
        self.assertEqual(result['matched_peaks'],2)

    def test_single_reference_peak_cannot_vote_twice(self):
        from localization import Peak, score_sites
        reference = [Peak(100,1,(frozenset({0}),))]
        result = score_sites([Peak(100,1),Peak(116,1)],reference,16,[0])
        self.assertEqual(result['matched_peaks'],1)

class AtomMappingRegression(unittest.TestCase):
    def test_single_substitution_and_same_structure(self):
        from atom_mapping import single_edit_sites
        self.assertEqual(single_edit_sites('c1ccccc1','c1ccccc1'),[])
        self.assertTrue(single_edit_sites('CCCO','CCCOC'))

    def test_precise_reference_annotation(self):
        from atom_mapping import annotate_reference,fragment_atoms,PROTON
        mass,atoms=fragment_atoms('CCCO')[0]
        peaks=annotate_reference('CCCO',[mass+PROTON],[1.0],'[M+H]+')
        self.assertIn(atoms,peaks[0].assignments)
