"""Synthetic regression through the original overlay writer and E004 writer."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from mass_guard import ADDUCTS, decision, neutral_candidate

mass = neutral_candidate('CCO')
for adduct, (charge, count, delta) in ADDUCTS.items():
    scan = dict(adduct=adduct, prec=(count * mass + delta) / abs(charge),
                mode=1 if charge > 0 else -1)
    assert decision('CCO', [scan], scan)[0] is False
    assert decision('CCCCCCCC', [scan], scan)[0] is True
    assert decision('CCCCCCCC', [scan], scan, enabled=False)[0] is False
    assert decision('[Na+].CCO', [scan], scan)[0] is False
unknown = dict(adduct='unknown', prec=100)
assert decision('CCO', [unknown], unknown)[0] is False
good = dict(adduct='[M+H]+', prec=mass + 1.007276, mode=1)
conflict = dict(adduct='[M+H]+', prec=200, mode=1)
assert decision('CCCCCCCC', [good, conflict], good)[1]['reason'] == 'conflicting_neutral_views'


def run_fixture(source, enabled=True):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inp = root / 'input'
        inp.mkdir()
        # Same precursor and fragments, but candidate ethanol neutral mass cannot
        # explain a sodium-adduct query at protonated ethanol's precursor.
        pd.DataFrame([dict(molecule_id='q', precursor_mz=mass + 1.007276,
                           ionization_mode='positive', adduct='[M+Na]+',
                           ms2_mzs=[10., 15., 20., 25.],
                           ms2_normalized_intensities=[1., 1., 1., 1.])]).to_parquet(inp / 'test.parquet')
        pd.DataFrame([dict(ionization_mode='positive', precursor_mz=mass + 1.007276,
                           normalized_smiles='CCO', inchikey14='test')]).to_parquet(inp / 'ext_meta.parquet')
        np.save(inp / 'ext_mz.npy', np.array([[10., 15., 20., 25.]]))
        np.save(inp / 'ext_in.npy', np.ones((1, 4)))
        original = ';'.join('C' * i for i in range(1, 26))
        pd.DataFrame([dict(molecule_id='q', smiles=original)]).to_csv(root / 'submission.csv', index=False)
        namespace = {'E004_ENABLED': enabled}
        # Remove the notebook entry block, then invoke its normal function.
        definitions = source[:source.rindex('\ntry:\n    _apex_extlib_overlay()')]
        exec(compile(definitions, 'overlay', 'exec'), namespace)
        namespace['_apex_extlib_overlay'](str(root), str(inp))
        result = pd.read_csv(root / 'submission.csv').smiles.iloc[0]
        return original, result


root = Path(__file__).parent
baseline = (root / 'baseline_overlay.py').read_text()
changed = (root / 'overlay_cell.py').read_text()
before, baseline_result = run_fixture(baseline)
assert baseline_result.split(';')[0] == 'CCO'
assert len(baseline_result.split(';')) == 25
assert run_fixture(changed, enabled=False)[1] == baseline_result
assert run_fixture(changed)[1] == before
print('PASS: nine adducts, unknown/unsafe/conflicting inputs, disabled parity, full 25-slot restoration through E002 writer. Synthetic evidence only.')
