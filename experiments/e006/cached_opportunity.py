"""Measure an older public candidate cache; this is not the final 0.505 control."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
root=Path('/kaggle/input')
p=next(root.rglob('labelled_candidate_scores.parquet'))
df=pd.read_parquet(p).sort_values(['molecule_id','baseline_rank'])
summary={'source':str(p),'control':'older catalogue cache; final 0.505 parity unverified',
         'rows':len(df),'molecules':int(df.molecule_id.nunique())}
records=[]
for mid, group in df.groupby('molecule_id',sort=True):
    true=group.true_key.dropna().unique()
    assert len(true)==1, mid
    truth=true[0]
    # Multiple representations can match. Use the first metric-equivalent hit.
    hits=group[group.metric_key==truth]
    rank=int(hits.baseline_rank.min()) if len(hits) else None
    base=1/rank if rank is not None and rank<=25 else 0
    leader=group.iloc[0]
    protected=float(leader.library_max)>=.9
    eligible=group[(group.metric_key!=leader.metric_key)&(group.baseline_rank<=25)]
    can_correct=not protected and (eligible.metric_key==truth).any()
    records.append(dict(molecule_id=str(mid),rank=rank,baseline_rr=base,
                        protected=protected,eligible_gain=(1-base) if can_correct else 0))
summary['baseline_mrr']=float(np.mean([r['baseline_rr'] for r in records]))
summary['eligible_top25_ceiling']=float(np.mean([r['eligible_gain'] for r in records]))
summary['rank_counts']={str(k):sum(r['rank']==k for r in records) for k in [None,1,2,3,4,5]}
summary['provenance_matches']=[]
report=json.loads(Path('/kaggle/working/e006_resource_inventory.json').read_text())
for row in report['provenance']:
    if any(t in row['path'].lower() for t in ['catalogue','fr3','scorer-train']):
        summary['provenance_matches'].append(row)
Path('/kaggle/working/e006_cached_opportunity.json').write_text(json.dumps(summary,indent=2))
pd.DataFrame(records).to_csv('/kaggle/working/e006_cached_per_molecule.csv',index=False)
print(json.dumps({k:v for k,v in summary.items() if k!='provenance_matches'},indent=2))
for row in summary['provenance_matches']:
    print('PROVENANCE',row['path'],row['text'][:5000])
