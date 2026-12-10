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
    paths = sorted(p for p in ROOT.rglob(name) if slug in p.parts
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
V80 = one('config_used.json','casmi26-scorer-train-v80',parent='casmi_spectrum_model_ours_v80').parent
V3 = one('final_model.pt','casmi26-simnp-scorer-450k-v3',parent='simnp_scorer_bundle').parent
ICE = one('ice_runner.py',ASSETS,parent='casmi26-iceberg').parent
GLACIER = one('gl_runner.py',ASSETS,parent='casmi26-glacier').parent
FIORA = one('manifest.json','casmi26-fiora-runtime-bundle',parent='fiora_runtime').parent
FIORA_FT = one('fiora_timstof_best.pt','casmi26-fiora-timstof-ft')
_wheel_roots = (ROOT/'datasets/metric/rdkit-2026-3-3-wheel', ROOT/'rdkit-2026-3-3-wheel')
_wheels = [p for root in _wheel_roots for p in root.glob('rdkit-2026.3.3-*cp313*.whl')]
if len(_wheels)!=1:
    raise FileNotFoundError(f'path={_wheel_roots} got={_wheels} expected=one wheel from metric mount')
WHEEL = _wheels[0]

ice_manifest = json.loads((ICE/'MANIFEST.json').read_text())['files']
pins = [
    (V3/'final_model.pt','4e77c66a952909638d0d514eccde2a4819623c2557257d4d80d4c7d6b307005a',None),
    (GLACIER/'ckpt/glacier.pt','9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12',None),
    (FIORA/'manifest.json','9fe12a1b8bcd3aad20916a607e7d6bd652dc3b49fa9a5210cb472d75ede45566',None),
    (FIORA_FT,'f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8',None),
    (WHEEL,RDKIT_SHA,None),
]
for name,prefix in [('gen.pt','deef0451'),('inten.pt','c49e330e')]:
    entry = ice_manifest['ckpt/'+name]
    pins.append((ICE/'ckpt'/name,entry['sha256'] if isinstance(entry,dict) else entry,prefix))

def check_key():
    code = '''from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
path = rdBase.__file__
got = (rdBase.rdkitVersion, Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(Chem.MolFromSmiles("CC(=O)O")))[:14])
expected = ("2026.03.3","QTBSBXVTEAMEQO")
if got != expected:
    raise ValueError(f"path={path} got={got} expected={expected}")
'''
    with tempfile.TemporaryDirectory() as site:
        with zipfile.ZipFile(WHEEL) as archive:
            archive.extractall(site)
        subprocess.run([sys.executable,'-c',code],check=True,timeout=10,
                       env=dict(os.environ,PYTHONPATH=site))

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
    jobs = [executor.submit(pin,*args) for args in pins]
    jobs.append(executor.submit(check_key))
    for job in jobs:
        job.result()
for p in (V80/'final_model.pt',V80/'features.py',V80/'model.py',V3/'features.py',V3/'model.py'):
    if not p.is_file():
        raise FileNotFoundError(f'path={p} got=missing expected=existing bundle file')
for path,cols in [(TRAIN,{'inchikey14','normalized_smiles','adduct','precursor_mz','ms2_mzs'}),
                  (POOL,{'smiles','mass','key'})]:
    missing = cols-set(pq.ParquetFile(path).schema_arrow.names)
    if missing:
        raise ValueError(f'path={path} got=missing {missing} expected={cols}')
for module in ('torch','numpy','pandas','pyarrow'):
    if importlib.util.find_spec(module) is None:
        raise ImportError(f'path={module} got=missing expected=installed')
text = {'query_id','true_smiles','smiles','cohort','blind_donor_smiles'}
arrays = {'mz','intensity','blind_mz','blind_intensity'}
EXPORT_SCHEMA = pa.schema([(k,pa.string() if k in text else pa.list_(pa.float64()) if k in arrays else
                            pa.bool_() if k=='upstream_oof' else pa.float64()) for k in CONTRACT['required_columns']])
if tuple(EXPORT_SCHEMA.names)!=tuple(CONTRACT['required_columns']) or len(CONTRACT['features'])!=36:
    raise ValueError(f'path=feature_contract.json got={EXPORT_SCHEMA.names} expected={CONTRACT["required_columns"]}')
print(f'JOB3A_PREFLIGHT_PASS secs={time.monotonic()-START:.2f} raw={len(EXPORT_SCHEMA)} features=36/36',flush=True)
