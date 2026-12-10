import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
source = Path('casmi26_gold/scripts/cell-29.py').read_text()
snippet = source.split('    # Source C:')[1].split('    if not refs:')[0]
snippet = snippet[snippet.index('\n')+1:]
from textwrap import dedent
data = pd.DataFrame(dict(source=['GNPS-NIST14-MATCHES']*3001+['GNPS']*397000, name=['']*400001, precursor_mz=[300.0]*400001, normalized_smiles=['']*400001, ionization_mode=['positive']*400001))
for i, name in enumerate(('Genistin', 'reference from NIST', 'Genistein', 'NIST14 record', 'outside window'), start=3001):
    data.loc[i,['name','precursor_mz','normalized_smiles']] = [name, 100.0 if i < 3005 else 101.0, f'C{i}']
with TemporaryDirectory(dir='work') as tmp:
    folder = Path(tmp) / 'casmi26-extlib2' / 'extlib2'
    folder.mkdir(parents=True)
    (folder/'ext2_meta.parquet').touch()
    off = np.zeros(len(data)+1, dtype=np.int64)
    off[3002:] = np.minimum(np.arange(len(off)-3002)+1, 5)*3
    for name, arr in [('offsets',off),('mz_flat',np.arange(15)+1),('in_flat',np.ones(15))]:
        np.save(folder/f'ext2_{name}.npy', arr)
    refs=[]
    scope=dict(Path=Path, inp=tmp, pd=pd, np=np, queries={'sample':[{'prec':100.0}]}, refs=refs, time=time, deadline=time.monotonic()+30)
    with patch.object(pd,'read_parquet',return_value=data):
        exec(compile(dedent(snippet), 'source-c', 'exec'),scope)
    assert [(r[2].tolist(),r[5],len(r)) for r in refs]==[([1.0,2.0,3.0],'C3001',7),([7.0,8.0,9.0],'C3003',7)]
    scope.clear()
print('Verified both NIST rules, Genistin and Genistein retention, precursor window and offset alignment')