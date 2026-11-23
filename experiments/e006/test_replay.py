import base64
import json
from pathlib import Path
import unittest
from replay import adapt_frozen


class ReplayRouting(unittest.TestCase):
    def test_only_input_routing_changes(self):
        cells=[{'cell_type':'code','source':'sentinel = 3'} for _ in range(29)]
        cells[26]['source']="COMP = os.path.dirname(find('test.parquet'))\nranking_weight = 1.25"
        cells[28]['source']="assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
        encoded=base64.b64encode(json.dumps({'cells':cells}).encode()).decode()
        result,sha,changes=adapt_frozen(encoded,Path('/tmp/panel'))
        new=json.loads(base64.b64decode(result))
        self.assertEqual(new['cells'][25],cells[25])
        self.assertIn('ranking_weight = 1.25',new['cells'][26]['source'])
        self.assertEqual(len(changes),2)
        self.assertEqual(len(sha),64)
        with self.assertRaises(ValueError):
            adapt_frozen(result,Path('/tmp/panel'))
