"""Audit saved E006 caches without rerunning expensive spectrum inference."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

root=next(Path('/kaggle/input').rglob('e006_saved_study_status.json')).parent
print('E006_ANALYSIS_ROOT',root,flush=True)
result={'source_status':json.loads((root/'e006_saved_study_status.json').read_text())}
key_by_smiles={}
for row in map(json.loads,(root/'e006_capture/final_candidates.jsonl').read_text().splitlines()):
    key_by_smiles.update(zip(row['smiles'],row['ordered_keys']))
for variant in ('base','site','shuffle'):
    folder=root/'e006_caches'/variant
    rows=[json.loads(x) for x in (folder/'cache.jsonl').read_text().splitlines()]
    manifest=json.loads((folder/'manifest.json').read_text())
    names=manifest['feature_names']
    matrix=np.array([c['features'] for r in rows for c in r['challengers']],dtype=float)
    for r in rows:
        key_by_smiles.update((c['smiles'],c['key']) for c in r['challengers'])
    coverage={n:dict(finite=int(np.isfinite(matrix[:,i]).sum()),
                     nonzero=int((np.isfinite(matrix[:,i])&(matrix[:,i]!=0)).sum()),
                     distinct=int(len(set(matrix[np.isfinite(matrix[:,i]),i])))) for i,n in enumerate(names)}
    details=[]
    for r in rows:
        rank=next((i for i,k in enumerate(r['ordered_keys'],1) if k==r['truth_key']),None)
        details.append(dict(molecule_id=r['molecule_id'],split=r['split'],rank=rank,protected=r['protected'],
                            challengers=len(r['challengers']),truth_in_challengers=any(c['key']==r['truth_key'] for c in r['challengers'])))
    rule=json.loads((folder/'evaluation/frozen_rule.json').read_text()) if (folder/'evaluation/frozen_rule.json').exists() else None
    summary=dict(manifest=manifest,features=coverage,queries=details,frozen_rule=rule,
                 protection_counts=dict(Counter(str(r['protected']) for r in rows)))
    result[variant]=summary
    print('E006_FEATURE_AUDIT',variant,json.dumps(summary),flush=True)
labels=pd.read_parquet(root/'e006_comp/labels.parquet').set_index('molecule_id')
# Truth in labels is already the official scorer key; no identity recomputation.
truth=labels.scorer_key.to_dict()
stages={}
for path in sorted(root.glob('*submission*.csv')):
    try:
        frame=pd.read_csv(path,dtype=str)
        if not {'molecule_id','smiles'}<=set(frame.columns): continue
        metrics=[];unknown=0
        for row in frame.itertuples():
            if row.molecule_id not in truth:continue
            smis=row.smiles.split(';');keys=[key_by_smiles.get(s) for s in smis]
            unknown+=sum(k is None for k in keys)
            rank=next((i for i,k in enumerate(keys,1) if k==truth[row.molecule_id]),None)
            metrics.append(dict(molecule_id=row.molecule_id,rank=rank,rr=1/rank if rank else 0))
        if metrics:
            stages[path.name]=dict(n=len(metrics),mrr=float(np.mean([r['rr'] for r in metrics])),unmapped_guesses=unknown,queries=metrics)
    except Exception as error:stages[path.name]={'error':repr(error)}
result['stages']=stages
print('E006_STAGE_AUDIT',json.dumps(stages),flush=True)
for name in ('neural_candidate_features.parquet','frozen_candidate_evidence.parquet'):
    f=pd.read_parquet(root/name)
    print('E006_EVIDENCE_SCHEMA',name,repr(list(f.columns)),flush=True)
    print('E006_EVIDENCE_HEAD',name,f.head(2).to_json(orient='records'),flush=True)
Path('/kaggle/working/e006_completed_diagnosis.json').write_text(json.dumps(result,indent=2))
print('E006_DIAGNOSIS_COMPLETE',flush=True)
