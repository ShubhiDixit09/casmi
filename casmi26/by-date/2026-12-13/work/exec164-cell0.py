
from pathlib import Path
import sys, subprocess, hashlib, time, signal
def stop_deadline(*args):
    raise TimeoutError('GUARD 90-minute hard deadline')
signal.signal(signal.SIGALRM,stop_deadline)
signal.alarm(5400)
root=Path('/kaggle/input')
abi=f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel,=[p for p in root.rglob(f'rdkit-2026.3.3-{abi}-{abi}-*x86_64.whl') if 'rdkit-2026-3-3-wheel' in p.parts and 'dmitriigluzdov' not in p.parts]
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
from rdkit import rdBase
assert rdBase.rdkitVersion=='2026.03.3'
_q1_mounts={}
for bundle,name,sha in [('v7-crossphys', 'final_crossphys.pt', 'c9743ffea68bb8e5e417ea3e7e5b80b51632c61713ab308c7d34789b1c71e818'), ('v7-xinst', 'v7_g_xinst_final/final_model.pt', 'ade221248aa58a2dafc3cc0db2a51b2ddc9aaa32a4b82177a20ad266f4b676ce'), ('v9-fwdfrag', 'final_v9_fwdfrag.pt', '34824f223cb349bab5bd91ffdf481815bfca3820a4fdf2e80da37a541c0fdd72'), ('v10-fwdfrag', 'final_v10_fwdfrag.pt', '64275fe972a2e47180866d695f7bcdc7dbbd5bb87d8fbc3f99e1a8b5496198db'), ('v10-fwdfrag', 'best_validation_v10_fwdfrag.pt', '40ca55569984f443db3ce755ef4120185a815a920b7b7013771056d1d7b4bef1')]:
    slug='casmi26-scorer-'+bundle
    choices=[root/slug,root/'datasets'/'jnliang'/slug]
    mount,=[p for p in choices if p.is_dir()]
    _q1_mounts[bundle]=mount
    with (mount/name).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==sha


import json
def one(file,slug):
    paths=[p for p in root.rglob(file) if slug in p.parts]
    if len(paths)!=1:raise ValueError((file,slug,paths))
    return paths[0]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

from functools import lru_cache
root=Path('/kaggle/input')

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
path=one('gl_fuse.py','casmi26-attributed-v4g-reproduction-assets')
entry=json.loads((path.parent/'MANIFEST.json').read_text())['files']['gl_fuse.py']
assert digest(path)==(entry['sha256'] if isinstance(entry,dict) else entry)
sys.path.insert(0,str(path.parent))
import gl_fuse
assert Path(gl_fuse.__file__).resolve()==path.resolve()
rerank_multi=gl_fuse.rerank_multi
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(None)
def identity(s):
    m=Chem.MolFromSmiles(s)
    return (Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None) if m is not None else None
@lru_cache(None)
def formula(s):
    m=Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None
print('RDKit',rdBase.rdkitVersion,'gl_fuse',digest(path))
