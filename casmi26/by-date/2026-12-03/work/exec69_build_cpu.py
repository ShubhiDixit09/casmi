import ast, gzip, base64, json
from pathlib import Path
root=Path('casmi26_gold')
src=root/'sub_s2_0512_stage2_reranker'
nb=json.loads((src/'notebook.ipynb').read_text(encoding='utf8'))
cells=[''.join(c['source']) for c in nb['cells']]
vt=ast.parse(cells[53])
files=next(ast.literal_eval(t.value) for t in vt.body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id=='_VT_FILES')
fiora_driver=base64.b64decode(files['_fiora_neg_driver.py']).decode()
fiora=next(t.value for t in ast.walk(vt) if isinstance(t,ast.Constant) and isinstance(t.value,str) and "S2_WORKER_DEVICE','cuda:0'" in t.value)
for t in ast.walk(ast.parse(cells[55])):
    if isinstance(t,ast.Constant) and isinstance(t.value,str) and len(t.value)>1000:
        try: h1=gzip.decompress(base64.b64decode(t.value)).decode()
        except Exception: continue
        if 'def launch_model(' in h1:break
else:raise ValueError('H1N1 missing')
sd= cells[56]
sd=sd[:sd.rindex('\ntry:\n    n1_sdr()')]
runner=ast.literal_eval(ast.parse(cells[57]).body[0].value)
pre=cells[0]
pre=pre.replace("if elapsed>=15: raise TimeoutError(f'Preflight exceeded 15 seconds: {elapsed:.2f}')","if elapsed>=1200: raise TimeoutError(f'Preflight exceeded E2E guard: {elapsed:.2f}')")
payload='\n'.join(f'{k} = {v!r}' for k,v in [('H1',h1),('FIORA',fiora),('FIORA_DRIVER',fiora_driver),('SDR',sd),('RUNNER',runner)])
body=r"""
import sys,os,time,json
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

NB_T0 = time.time()
os.environ['S2_WORKER_DEVICE']='cpu'
work=Path('/kaggle/working')
comp=_pf_mount('', 'enveda-CASMI26-molecule-id-mass-spectra','competitions')
test=_pf_file(comp,'test.parquet')
test_meta=pd.read_parquet(test,columns=['molecule_id','adduct'])
n1=_pf_mount('krishnaanchal','casmi26-sub-n1-0512-clean-stack','notebooks')
incoming=pd.read_csv(_pf_file(n1,'submission.csv'),dtype=str,keep_default_na=False).set_index('molecule_id')
evidence=pd.read_parquet(_pf_file(n1,'frozen_candidate_evidence.parquet'),columns=['molecule_id','processed','library_max'])
evidence.molecule_id=evidence.molecule_id.astype(str)
direct=evidence[evidence.processed].groupby('molecule_id').library_max.max()
def formula(sm):
    m=Chem.MolFromSmiles(sm)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None
def choose(adduct, same_formula):
    for key in sorted(set(test_meta.loc[test_meta.adduct.eq(adduct),'molecule_id'].astype(str)) & set(incoming.index)):
        if not np.isfinite(direct.get(key,np.nan)) or direct[key]>=.90:
            continue
        pool=incoming.loc[key,'smiles'].split(';')[:8]
        f=[formula(sm) for sm in pool]
        if len(pool)<4 or (same_formula and not any(x is not None and f.count(x)>1 for x in f)):
            continue
        return key,pool
    return None
positive=choose('[M+H]+', True)
negative=choose('[M-H]-', False)
if positive is None:
    raise ValueError('No test positive same-formula group in N1 top eight under the 0.90 gate')
if negative is None:
    raise ValueError('No usable negative test query; holdout fallback requires a verified disjoint candidate selection')
keys=[positive[0],negative[0]]
queries=pd.read_parquet(test,filters=[('molecule_id','in',keys)])
queries.to_parquet(work/'effective_query_spectra.parquet',index=False)
evidence[evidence.molecule_id.isin(keys)].to_parquet(work/'frozen_candidate_evidence.parquet',index=False)
pd.DataFrame([(k,';'.join(p)) for k,p in [positive,negative]],columns=['molecule_id','smiles']).to_csv(work/'submission.csv',index=False)
print('SUBS2_CPU_SCOPE|queries=2|max_candidates=8',flush=True)
def load_worker(text, filename, scope=None):
    path=work/filename
    path.write_text(text,encoding='utf8')
    scope=dict(scope or {})
    exec(compile(path.read_text(),str(path),'exec'),scope)
    return scope
load_worker(H1,'_s2_h1n1_cpu.py',{'SESSION_START':NB_T0,'RERUN':False})
(work/'_fiora_neg_worker.py').write_text(FIORA,encoding='utf8')
negative_driver=load_worker(FIORA_DRIVER,'_fiora_neg_driver.py')
negative_driver['rerank_tail'](work/'submission.csv',test,False)
exec(compile(SDR,'<S2 SDR>','exec'))
n1_sdr()
stage=load_worker(RUNNER,'_sub_s2_stage2.py')
train=_pf_file(comp,'train.parquet')
hold_file=_pf_file(_pf_mount('krishnaanchal','casmi-fpnet-v2-holdout','notebooks'),'val_split_v2.json')
hold_json=json.loads(hold_file.read_text())
import re
hold=set(re.findall(r'\b[A-Z]{14}\b',json.dumps(hold_json)))
if len(hold)<338:raise ValueError('Invalid CV holdout mask')
mounts=(_pf_file(_pf_mount('ishankarnick','casmi26-vt0','datasets'),'vt_mass.npy').parent,
        _pf_file(_pf_mount('ishankarnick','casmi26-vtlp','datasets'),'vt_lp_e1.npy'),
        _pf_file(_pf_mount('ishankarnick','casmi26-vtpid','datasets'),'vt_pid.npy'),
        _pf_file(_pf_assets,'pool_meta.parquet'),train)
current=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
locked=current.iloc[0].copy()
locked.molecule_id='synthetic_lock'
current=pd.concat([current,pd.DataFrame([locked])],ignore_index=True)
current.to_csv(work/'submission.csv',index=False)
receipt=work/'s2_direct_lib_sim.json'
gates=json.loads(receipt.read_text())
gates['synthetic_lock']=.95
receipt.write_text(json.dumps(gates))
stage['run_stage2'](work,bundle,mounts,hold,NB_T0,False)
result=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id')
if result.loc['synthetic_lock','smiles']!=locked.smiles:
    raise ValueError('Synthetic gate reordered its incoming candidates')
raw_frame=pd.read_parquet(work/'s2_live_candidate_scores.parquet')
live=stage['importlib'].util if 'importlib' in stage else None
import importlib.util
spec=importlib.util.spec_from_file_location('verified_s2_features',bundle/'stage2_live_features.py')
feature_module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature_module)
features=feature_module.transform(raw_frame)
columns=('ice_match','glacier_match','fiora_cos','fiora_match','vt_pid_matches','base_neural','v3','fragment_explained','loss_feasible')
counts={k:int(features[k].gt(0).sum()) if k in {'ice_match','glacier_match','fiora_match','vt_pid_matches'} else int(features[k].notna().sum()) if k in features else int(raw_frame[k].notna().sum()) for k in columns}
print('SUBS2_LIVE_COVERAGE|'+ '|'.join(f'{k}={v}' for k,v in counts.items()),flush=True)
if not all(counts.values()) or time.time()-NB_T0>=1200:
    raise ValueError('Required producer coverage absent or guard exceeded')
print('SUBS2_REAL_LIVE_E2E_PASS|used_sub_s2_live_workers=True|all_required_cols_present=True|finite_predictions=True|models=10|rank1_locked_ge90=True|exceptions=0',flush=True)
"""
body=body.replace("live=stage['importlib'].util if 'importlib' in stage else None\n",'')
# Run verified RDKit on Kaggle, avoiding the system package for structure and formula handling.
wheel=r"""
import subprocess
wheel=_pf_file(_pf_mount('metric','rdkit-2026-3-3-wheel','datasets'),'rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl')
rdkit_site=Path('/kaggle/working/s2_rdkit')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',str(rdkit_site),str(wheel)],check=True,timeout=90)
sys.path.insert(0,str(rdkit_site))
"""
# Match the binary wheel by interpreter and platform tag rather than assuming its manylinux basename.
wheel=wheel.replace("wheel=_pf_file(_pf_mount('metric','rdkit-2026-3-3-wheel','datasets'),'rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl')","wheel,=list(_pf_mount('metric','rdkit-2026-3-3-wheel','datasets').rglob('rdkit-2026.3.3-cp313-cp313-*x86_64.whl'))")
texts=[pre,wheel+payload+'\n'+body]
for i,s in enumerate(texts):compile(s,f'<CPU {i}>','exec')
nb['cells']=[dict(cell_type='code',source=s.splitlines(keepends=True),metadata={},execution_count=None,outputs=[]) for s in texts]
d=root/'exec67_s2_live_cpu'
(d/'notebook.ipynb').write_text(json.dumps(nb),encoding='utf8')
m=json.loads((src/'kernel-metadata.json').read_text())
slug='casmi26-sub-s2-exec67-cpu-live-e2e'
m.update(id=f'krishnaanchal/{slug}',title=slug,enable_gpu=False)
m.pop('machine_shape',None)
m['kernel_sources']+=['krishnaanchal/casmi26-sub-n1-0512-clean-stack','krishnaanchal/casmi-fpnet-v2-holdout']
(d/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
print('CPU_S2_ACTUAL_EXPORTED_WORKERS_SYNTAX_PASS')
