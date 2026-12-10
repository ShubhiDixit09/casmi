import ast,json
from pathlib import Path
g=Path('casmi26_gold')
r=g/'m76_live_k0_backtest'
base=g/'m76_shadow_discovery_cpu'
n=json.loads((base/'notebook.ipynb').read_text(encoding='utf8'))
pre=''.join(n['cells'][0]['source'])
cfg=json.loads((g/'m07_outputs/fpnet/val_split_v2.json').read_text())
sources=json.loads((r/'arm_sources.json').read_text(encoding='utf-8-sig'))
arm_cells={k:[(c['index'],c['sha256'],c['source']) for c in v['cells']] for k,v in sources['arms'].items()}
# Keep the CPU notebook compact: compile packed source, never execute an arm.
import gzip,base64
packed=base64.b64encode(gzip.compress(json.dumps(arm_cells).encode(),mtime=0)).decode()
helpers='\n\n'.join((r/f).read_text(encoding='utf-8-sig') for f in ('panel_adapter.py','shadow_input.py','vt_branches.py','scorecard.py'))
body=r"""
import signal
from functools import lru_cache
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

start=time.monotonic()
def timeout(signum,frame):
    raise TimeoutError('M76 panel and mask guard exceeded 1200 s')
signal.signal(signal.SIGALRM,timeout)
signal.alarm(1200)
work=Path('/kaggle/working')
art=work/'backtest_k0_frozen'
art.mkdir()
raw=Path('/kaggle/input')
comp=_pf_mount('', 'enveda-CASMI26-molecule-id-mass-spectra','competitions')
wheel,=list(_pf_mount('metric','rdkit-2026-3-3-wheel','datasets').rglob(f'rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*x86_64.whl'))
if _pf_digest(wheel)!='9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3':
    raise ValueError('RDKit pin mismatch')
site=work/'m76_rdkit'
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',str(site),str(wheel)],check=True,timeout=90)
sys.path.insert(0,str(site))
from rdkit import Chem,rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
if rdBase.rdkitVersion!='2026.03.3':
    raise ValueError(rdBase.rdkitVersion)
rdBase.DisableLog('rdApp.*')
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=1_300_000)
def canonical(s):
    mol=Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] or None if mol is not None else None
@lru_cache(maxsize=120_000)
def formula_mass(s):
    mol=Chem.MolFromSmiles(s)
    return (rdMolDescriptors.CalcMolFormula(mol),rdMolDescriptors.CalcExactMolWt(mol)) if mol is not None else (None,np.nan)
np_keys=set(SPLIT['np_examples'])
hold=set(SPLIT['np_examples']+SPLIT['coconut'])
if len(hold)!=750:raise ValueError(f'750-key receipt differs: {len(hold)}')
train=comp/'train.parquet'
metadata=pd.read_parquet(train,columns=['inchikey14','normalized_smiles','adduct'])
multi=(metadata.groupby(['inchikey14','normalized_smiles','adduct'],sort=True).size()
       .rename('n_spectra').reset_index())
multi=multi[multi.n_spectra.ge(2)]
pool_dir=_pf_file(_pf_mount('dmitriigluzdov','casmi26-attributed-v4g-reproduction-assets','datasets')/'casmi26-v2-pool','pool_meta.parquet').parent if (_pf_assets/'casmi26-v2-pool').is_dir() else next(p.parent for p in _pf_assets.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
pool=pd.read_parquet(pool_dir/'pool_meta.parquet',columns=['mass','smiles']).sort_values('mass')
masses=pool.mass.to_numpy()
smi=pool.smiles.to_numpy()
held=multi[multi.inchikey14.isin(hold)].copy()
held['key']=held.normalized_smiles.map(canonical)
seen=multi[~multi.inchikey14.isin(hold)].head(1000).copy()
seen['key']=seen.normalized_smiles.map(canonical)
metadata_map=dict(zip(pd.concat([held,seen]).normalized_smiles,pd.concat([held,seen]).key))
def has_isomers(s):
    formula,mass=formula_mass(s)
    if formula is None or not np.isfinite(mass):return False
    lo,hi=np.searchsorted(masses,[mass*(1-10e-6),mass*(1+10e-6)])
    for x in smi[lo:hi]:
        if x!=s and isinstance(x,str) and formula_mass(x)[0]==formula and canonical(x)!=canonical(s):
            return True
    return False
held['has_isomers']=[a=='[M+H]+' and has_isomers(s) for a,s in zip(held.adduct,held.normalized_smiles)]
seen['has_isomers']=False
choices=pd.concat([held,seen],ignore_index=True).dropna(subset=['key'])
print('M76_PANEL_POOL|'+str(held.groupby(['adduct','has_isomers']).key.nunique().to_dict()),flush=True)
panel=select_panel(choices,hold,np_keys)
panel['true_smiles']=panel.normalized_smiles
panel['molecule_id']=[f'm76_{i:03}' for i in range(len(panel))]
spectra=pd.read_parquet(train,filters=[('inchikey14','in',sorted(set(panel.inchikey14)))])
spectra['key']=spectra.normalized_smiles.map(canonical)
export_queries(spectra,panel,comp/'test.parquet',art)
seen_keys=set(panel.loc[panel.regime.eq('Regime_A_seen80'),'key'])
train_receipt=mask_parquet(train,art/'train.parquet',smiles_column='normalized_smiles',
                           canonicalize=canonical,holdout=hold,seen=seen_keys)
ext=_pf_mount('taeyangg4','casmi26-extlib-gnps-full','datasets')
ext_dir=_pf_file(ext,'ext_meta.parquet').parent
ext_receipt=mask_extlib(ext_dir,art/'extlib',canonical,hold)
pid_file=_pf_file(_pf_mount('ishankarnick','casmi26-vtpid','datasets'),'vt_pid.npy')
parents=_pf_file(_pf_assets,'pool_meta.parquet') if False else pool_dir/'pool_meta.parquet'
allowed,blocked=audited_parent_ids(parents,pool_dir/'train_structs.parquet',canonical,hold)
vt_receipt=mask_vt_pid(pid_file,art/'vt_pid.npy',allowed,blocked)
if any(x['overlap'] for x in (train_receipt,ext_receipt,vt_receipt)):
    raise ValueError('Nonzero masked overlap')
print('M76_MASK_AUDIT|train_overlap=0|extlib_overlap=0|vtpid_overlap=0|regimeA_present=60/60|panel_rows=60/130/60',flush=True)
overrides={ (comp/name).relative_to(raw):art/name for name in ('test.parquet','sample_submission.csv','train.parquet')}
overrides.update({(ext_dir/p.name).relative_to(raw):p for p in (art/'extlib').iterdir()})
overrides[pid_file.relative_to(raw)]=art/'vt_pid.npy'
shadow=make_shadow(raw,SHADOW,overrides)
for original,target in overrides.items():
    if (shadow/original).resolve()!=target.resolve():raise ValueError(f'Override failed {original}')
for file in [wheel,_pf_best,_pf_gl/'ckpt/glacier.pt',_pf_ice/'ckpt/gen.pt',_pf_ice/'ckpt/inten.pt',_pf_v3,*[bundle/x for x in hashes]]:
    verify_discovery(shadow,{file.name:file})
frozen=redirect_frozen(FROZEN_B64)
arms=json.loads(gzip.decompress(base64.b64decode(ARM_PAYLOAD)))
for arm,sources in arms.items():
    for i,sha,source in sources:
        if hashlib.sha256(source.encode()).hexdigest()!=sha:raise ValueError(f'{arm}/{i} source changed')
        redirect_text(source,f'{arm}/{i}')
if len(frozen['cells'])!=59 or len(arms)!=7:raise ValueError('Source receipt mismatch')
print(f'M76_MASKED_INPUTS_PASS|shadow_root={shadow}|frozen_cells=59|arms_compiled=7/7|secs={time.monotonic()-start:.2f}',flush=True)
signal.alarm(0)
"""
body=body.replace("metadata_map=dict(zip(pd.concat([held,seen]).normalized_smiles,pd.concat([held,seen]).key))\n","").replace("parents=_pf_file(_pf_assets,'pool_meta.parquet') if False else pool_dir/'pool_meta.parquet'","parents=pool_dir/'pool_meta.parquet'")
all_code=helpers+'\nimport gzip\nSPLIT='+repr({k:cfg[k] for k in ('np_examples','coconut')})+'\nARM_PAYLOAD='+repr(packed)+'\n'+body
for x in (pre,all_code):compile(x,'<M76 real CPU>', 'exec')
def cell(x):return dict(cell_type='code',source=x,metadata={},execution_count=None,outputs=[])
n['cells']=[cell(pre),cell(all_code)]
(r/'notebook.ipynb').write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
m=json.loads((base/'kernel-metadata.json').read_text())
slug='casmi26-m76-backtest-cpu-preflight'
m.update(id='krishnaanchal/'+slug,title=slug,enable_gpu=False,enable_tpu=False,enable_internet=False)
(r/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
print('M76_REAL_PANEL_AST_PASS')
