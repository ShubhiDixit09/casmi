"""Report exact final-writer pilot ranks and retrieval coverage without fitting."""
import json
from pathlib import Path
import pandas as pd
from capture import identity


def report(work):
    receipt=json.loads((work/'e006_replay_receipt.json').read_text())
    labels=pd.read_parquet(work/'e006_comp/labels.parquet').set_index('molecule_id')
    predictions=pd.read_csv(work/'submission.csv',dtype=str)
    p5=json.loads((work/'p5tail_e1.json').read_text()) if (work/'p5tail_e1.json').exists() else {}
    external=pd.read_parquet(work/'e006_external_queries.parquet')
    quarantine=set(external.loc[external.in_train_structure.astype(bool),'scorer_key'])
    excluded=[]
    rows=[]
    for query in predictions.itertuples(index=False):
        if labels.loc[query.molecule_id,'scorer_key'] in quarantine:
            excluded.append(query.molecule_id)
            continue
        truth=identity(labels.loc[query.molecule_id,'smiles'])
        keys=[identity(s) for s in query.smiles.split(';')]
        rank=next((r for r,key in enumerate(keys,1) if key==truth),None)
        deeper=[identity(r[0]) for r in p5.get('molecules_data',{}).get(query.molecule_id,{}).get('base',[])]
        rows.append(dict(molecule_id=query.molecule_id,truth_key=truth,rank=rank,
                         reciprocal_rank=1/rank if rank else 0,
                         in_final=truth in keys,in_p5=truth in deeper))
    scores=pd.DataFrame(rows)
    scores.to_csv(work/'e006_pilot_per_molecule.csv',index=False)
    summary=dict(excluded_training_overlap=excluded,n=len(scores),baseline_mrr=float(scores.reciprocal_rank.mean()),
                 top1=int((scores['rank']==1).sum()),top25=int(scores.in_final.sum()),
                 p5_coverage=int(scores.in_p5.sum()),
                 max_unrestricted_promotion_gain=float((scores.in_final.astype(float)-scores.reciprocal_rank).mean()),
                 source_version=373056331,full_writer_receipt=receipt,
                 caveat='External validation panel; distribution and checkpoint exposure remain unverified.')
    (work/'e006_pilot_report.json').write_text(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    print(json.dumps(report(Path('/kaggle/working')),indent=2))
