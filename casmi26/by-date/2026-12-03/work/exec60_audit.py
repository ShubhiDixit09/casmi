import ast,json, numpy as np, pyarrow.parquet as pq
from pathlib import Path
s=json.loads(Path('casmi26_gold/unified_cv_evaluator/notebook.ipynb').read_text())['cells'][0]['source']
a={x.targets[0].id:set(ast.literal_eval(x.value)) for x in ast.parse(s).body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ('HOLDOUT','COHORT_KEYS','NP_KEYS')}
f=pq.read_table('work/exec60-fork3/m47_candidates.parquet').to_pandas()
print('empty',[(q,q in a['NP_KEYS']) for q in sorted(a['COHORT_KEYS']-set(f.query_id))])
print('paired',f.loc[f.blind_base_neural.notna() & f.blind_mz.map(len).gt(0),'query_id'].nunique())
for x,y in [('base_neural','blind_base_neural'),('v3','blind_v3'),('ice_cos','blind_ice_cos'),('glacier_cos','blind_glacier_cos'),('fiora_cos','blind_fiora_cos'),('vt_pid_cos','blind_vt_pid_cos'),('np_likeness','np_likeness'),('feature_fragment_explained','blind_feature_fragment_explained'),('feature_loss_feasible','blind_feature_loss_feasible')]:
 print(x,[(int((f[k].notna() & f[k].ne(0) & mask).sum()),f.loc[f[k].notna() & f[k].ne(0) & mask,'query_id'].nunique()) for k,mask in [(x,True),(y,f.blind_base_neural.notna())]])
print('fields', [c for c in f if 'library' in c or 'forward' in c])
