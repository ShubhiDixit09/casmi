import unittest
from audit_reserve import audit, splice
from fragment_evidence import score_view, choose


class RescueTests(unittest.TestCase):
    def test_reserve(self):
        s,r = audit({'x':'A;B','y':'E;F'}, {'x':{'smiles':['A','C','C']}},['x','y'],str,
                    {'x':'C','y':'E'})
        self.assertEqual((s['optimistic_delta_rank2'],s['baseline_mrr'],s['missing_source']),(.25,.5,1))
        self.assertEqual(list(r[0]['reserve']),['C'])

    def test_insertion(self):
        p=list(range(25))
        self.assertEqual(splice(p,30),[0,30]+p[1:24])
        self.assertEqual(splice(p,3),p)

    def test_peaks(self):
        v=score_view([(70,9),(80,25),(90,36)],{'A':[70,85],'B':[70,80,90]},200)
        self.assertEqual(v['A'][0],0)
        self.assertEqual(choose([v,v],{'B'},.03),'B')
        self.assertIsNone(choose([v],{'B'},.03))
        self.assertIsNone(choose([v,v],{'A'},.03))

    def test_input_alignment(self):
        with self.assertRaises(ValueError):
            audit({'x':'A'}, {}, ['x'], str, {'y':'B'})
