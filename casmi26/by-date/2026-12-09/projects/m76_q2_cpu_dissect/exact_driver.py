import sys, subprocess, json, hashlib
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import pandas as pd
root=Path('/kaggle/input')
def unique(name,scope):
    p=[x for x in root.rglob(name) if scope in x.parts]
    if len(p)!=1:raise ValueError(f'{scope}/{name}: {p}')
    return p[0]
wheel_name='rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl'
wheel_roots=(root/'rdkit-2026-3-3-wheel',root/'datasets/metric/rdkit-2026-3-3-wheel')
wheels=[p/wheel_name for p in wheel_roots if (p/wheel_name).is_file()]
if not wheels:raise FileNotFoundError(wheel_name)
wheel=wheels[0]
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
from rdkit import Chem,rdBase,RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
if rdBase.rdkitVersion!='2026.03.3':raise RuntimeError(rdBase.rdkitVersion)
RDLogger.DisableLog('rdApp.*')
fuse=unique('gl_fuse.py','casmi26-attributed-v4g-reproduction-assets')
manifest=json.loads((fuse.parent/'MANIFEST.json').read_text())['files']['gl_fuse.py']
if hashlib.sha256(fuse.read_bytes()).hexdigest()!=(manifest['sha256'] if isinstance(manifest,dict) else manifest):raise RuntimeError('GL fuse hash mismatch')
sys.path.insert(0,str(fuse.parent))
from gl_fuse import rerank_multi
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(None)
def identity(s):
    m=Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None if m is not None else None
@lru_cache(None)
def formula(s):
    m=Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None
cache=unique('ground_truth.parquet','casmi26-m76-live-k0-150-v3').parent
raw=pd.read_parquet(unique('m76_q2_raw_scores.parquet','casmi26-m76-q2-clean-ablation-gpu'))
raw=raw.astype(object).where(raw.notna(),None)
base=pd.read_csv(cache/'m1_submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.map(lambda s:s.split(';')[:25]).to_dict()
ground=pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id')
truth={q:identity(s) for q,s in ground.true_smiles.items()}
direct=json.loads((cache/'direct_lib_sim.json').read_text())
library=pd.read_parquet(cache/'pre_vt_state/frozen_candidate_evidence.parquet').groupby('molecule_id').library_max.max().to_dict()
obs=pd.read_parquet(cache/'test.parquet').groupby('molecule_id')
meta={str(q):(str('/'.join(sorted(set(g.ionization_mode)))),len(g),max(map(len,g.ms2_mzs))) for q,g in obs}
blind_ids=set(raw.loc[raw.blind.eq(True),'query_id'])
if len(base)!=150 or len(raw)!=65039 or len(blind_ids)!=64:raise RuntimeError('Unexpected cache version')
score_arms(base,truth,direct,library,ground.regime.to_dict(),blind_ids,raw.to_dict('records'),identity,formula,rerank_multi)
