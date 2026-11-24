"""Exploratory grouped cross-validation after E006. Not an untouched holdout."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from tail_fusion import fuse

root=next(Path('/kaggle/input').rglob('e006_saved_study_status.json')).parent
rows=[json.loads(s) for s in (root/'e006_caches/base/cache.jsonl').read_text().splitlines()]
key_by_smiles={}
for row in map(json.loads,(root/'e006_capture/final_candidates.jsonl').read_text().splitlines()):
    key_by_smiles.update(zip(row['smiles'],row['ordered_keys']))
for row in rows:
    key_by_smiles.update((c['smiles'],c['key']) for c in row['challengers'])
ref=pd.read_csv(root/'submission_e006_control.csv',dtype=str).set_index('molecule_id').smiles
weights=[0,.25,.5,.75,1.]
records=[]
for row in rows:
    early=[key_by_smiles.get(s) for s in ref.loc[row['molecule_id']].split(';')]
    orders=[fuse(row['ordered_keys'],early,w) for w in weights]
    rr=lambda order: next((1/i for i,key in enumerate(order,1) if key==row['truth_key']),0.)
    records.append(dict(molecule_id=row['molecule_id'],scaffold=row['scaffold'],early_unmapped=sum(k is None for k in early),
                        head_agreement=early[0]==row['ordered_keys'][0],scores=[rr(o) for o in orders],
                        changed=[o!=row['ordered_keys'] for o in orders]))
scores=np.array([r['scores'] for r in records]);groups=np.array([r['scaffold'] for r in records]);base=scores[:,0]
folds=[];oof=base.copy()
for fold,(train,test) in enumerate(GroupKFold(n_splits=min(5,len(set(groups)))).split(scores,groups=groups)):
    # Favor less intervention on a tie. Each molecule contributes equally.
    chosen=max(range(len(weights)),key=lambda i:(scores[train,i].mean(),-weights[i]))
    oof[test]=scores[test,chosen]
    folds.append(dict(fold=fold,train_n=len(train),test_n=len(test),weight=weights[chosen],
                      delta=float((scores[test,chosen]-base[test]).mean())))
delta=oof-base
rng=np.random.default_rng(20261124);families=sorted(set(groups));draws=[]
for _ in range(10000):
    sampled=rng.choice(families,len(families),replace=True)
    values=np.concatenate([delta[groups==g] for g in sampled]);draws.append(float(values.mean()))
summary=dict(n=len(records),baseline=float(base.mean()),fixed_weights={str(w):dict(mrr=float(scores[:,i].mean()),
                  delta=float((scores[:,i]-base).mean()),wins=int((scores[:,i]>base).sum()),losses=int((scores[:,i]<base).sum())) for i,w in enumerate(weights)},
             nested_oof=dict(mrr=float(oof.mean()),delta=float(delta.mean()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                             gained_scaffolds=int(len(set(groups[delta>0]))),ci95=np.quantile(draws,[.025,.975]).tolist(),folds=folds),
             queries=records,caveat='Exploratory: this panel was already inspected. OOF is useful diagnostics, not a fresh test or leaderboard prediction.')
Path('/kaggle/working/e007_tail_fusion_cv.json').write_text(json.dumps(summary,indent=2))
print('E007_TAIL_CV',json.dumps(summary),flush=True)
