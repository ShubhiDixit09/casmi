RDKIT_SHA='9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3'
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

START = time.monotonic()
ROOT = Path('/kaggle/input')
PREFLIGHT_ONLY = os.environ.get('PREFLIGHT_ONLY','0') == '1'
ASSETS = 'casmi26-attributed-v4g-reproduction-assets'


def one(name, slug, *, parent=None):
    paths = sorted(p for p in ROOT.rglob(name) if slug.casefold() in (part.casefold() for part in p.parts)
                   and (parent is None or parent in p.parts))
    if len(paths)!=1:
        raise FileNotFoundError(f'path={ROOT}/{slug} got={paths} expected=one {name}')
    return paths[0]


def pin(path, expected, prefix=None):
    with path.open('rb') as stream:
        got = hashlib.file_digest(stream,'sha256').hexdigest()
    if got!=expected or (prefix is not None and not got.startswith(prefix)):
        raise ValueError(f'path={path} got={got} expected={expected} prefix={prefix}')


TRAIN = one('train.parquet','enveda-CASMI26-molecule-id-mass-spectra')
POOL = one('pool_meta.parquet',ASSETS,parent='casmi26-v2-pool')
_wheel_roots = (ROOT/'datasets/metric/rdkit-2026-3-3-wheel', ROOT/'rdkit-2026-3-3-wheel')
_wheels = [p for root in _wheel_roots for p in root.glob('rdkit-2026.3.3-*cp313*.whl')]
if len(_wheels)!=1:
    raise FileNotFoundError(f'path={_wheel_roots} got={_wheels} expected=one wheel from metric mount')
WHEEL = _wheels[0]

for path,cols in [(TRAIN,{'inchikey14','normalized_smiles','adduct','precursor_mz','ms2_mzs'}),
                  (POOL,{'smiles','mass','key'})]:
    missing = cols-set(pq.ParquetFile(path).schema_arrow.names)
    if missing:
        raise ValueError(f'path={path} got=missing {missing} expected={cols}')
for module in ('torch','numpy','pandas','pyarrow','numba','lightgbm','sklearn'):
    if importlib.util.find_spec(module) is None:
        raise ImportError(f'path={module} got=missing expected=installed')
FOLD0=one('fpnet_fold0.pt','casmi26-fold-safe-fpnet')
VT_DIR=one('vt_mass.npy','casmi26-vt0').parent
VTLP=one('vt_lp_e1.npy','casmi26-vtlp')
CASMI=one('fpnet.py',ASSETS,parent='casmi26-v3-models').parent.parent
for path in [VT_DIR/'vt_off.npy', VT_DIR/'vt_smiles.npy', POOL.with_name('fp_bits.npy')]:
    if not path.is_file():
        raise FileNotFoundError(f'path={path} expected an attached baseline file')
with WHEEL.open('rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=RDKIT_SHA:
        raise ValueError(f'path={WHEEL} RDKit wheel hash mismatch')
print(f'M54|PREFLIGHT|train={TRAIN}|fold0={FOLD0}|vt={VT_DIR}|wheel={WHEEL.name}|secs={time.monotonic()-START:.2f}',flush=True)
