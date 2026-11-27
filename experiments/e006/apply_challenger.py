"""Apply a frozen challenger to a complete inference feature cache atomically."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from capture import identity
from evaluate import predict


def apply(submission, cache, model_dir, output):
    rule=json.loads((model_dir/'frozen_rule.json').read_text())
    model_path=model_dir/'challenger.joblib'
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=rule['model_sha256']:
        raise ValueError('Challenger model hash differs from the frozen rule')
    model=joblib.load(model_path)
    frame=pd.read_csv(submission,dtype=str,keep_default_na=False)
    rows=[json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    if frame.molecule_id.duplicated().any() or len(rows)!=len(frame):
        raise ValueError('Incomplete or duplicated inference cache')
    by_id={row['molecule_id']:row for row in rows}
    if len(by_id)!=len(rows) or set(by_id)!=set(frame.molecule_id):
        raise ValueError('Inference cache IDs differ from the submission')
    answers=[]
    audit=[]
    for record in frame.itertuples(index=False):
        row=by_id[record.molecule_id]
        smiles=record.smiles.split(';')
        keys=[identity(s) for s in smiles]
        if keys!=row['ordered_keys']:
            raise ValueError('Feature cache is stale relative to the final writer')
        representatives=dict(zip(keys,smiles))
        for candidate in row['challengers']:
            if identity(candidate['smiles'])!=candidate['key']:
                raise ValueError('Candidate SMILES and canonical identity differ')
            values=candidate['features']
            if len(values)!=len(rule['feature_names']):
                raise ValueError('Frozen feature schema differs')
            if any(v is not None and not np.isfinite(v) for v in values):
                raise ValueError('Nonfinite inference feature')
            representatives.setdefault(candidate['key'],candidate['smiles'])
        order=predict(row,model,rule['threshold'])
        answers.append(';'.join(representatives[key] for key in order))
        audit.append(dict(molecule_id=record.molecule_id,changed=order!=keys,
                          old_leader=keys[0],new_leader=order[0]))
    frame['smiles']=answers
    temporary=output.with_suffix(output.suffix+'.tmp')
    frame.to_csv(temporary,index=False)
    temporary.replace(output)
    output.with_suffix('.audit.json').write_text(json.dumps(audit,indent=2))
    return dict(molecules=len(frame),changed=sum(r['changed'] for r in audit))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for option in ('submission','cache','model-dir','output'):
        parser.add_argument('--'+option,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(apply(args.submission,args.cache,args.model_dir,args.output)))
