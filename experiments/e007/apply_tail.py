"""Truth-free final tail fusion; retain the final leader and candidate set."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from capture import identity
from tail_fusion import fuse


def apply(work, weight=.5):
    work=Path(work)
    final=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    reference=pd.read_csv(work/'submission_e006_control.csv',dtype=str,keep_default_na=False)
    if list(final.columns)!=['molecule_id','smiles'] or list(reference.columns)!=list(final.columns):
        raise ValueError('Unexpected schema')
    if final.molecule_id.duplicated().any() or reference.molecule_id.duplicated().any() or set(final.molecule_id)!=set(reference.molecule_id):
        raise ValueError('Molecule coverage mismatch')
    early=reference.set_index('molecule_id').smiles
    records=[];audits=[]
    for row in final.itertuples(index=False):
        smis=row.smiles.split(';');keys=[identity(s) for s in smis]
        if not 1<=len(smis)<=25:
            raise ValueError('Invalid baseline width')
        if len(set(keys))!=len(keys):
            records.append((row.molecule_id,row.smiles))
            audits.append(dict(molecule_id=row.molecule_id,status='duplicate_baseline_identity_preserved',changed=False))
            continue
        reference_keys=[]
        for smi in early.loc[row.molecule_id].split(';'):
            try:reference_keys.append(identity(smi))
            except (ValueError,RuntimeError):reference_keys.append(None)
        order=fuse(keys,reference_keys,weight)
        assert order[0]==keys[0] and len(order)==len(keys) and set(order)==set(keys)
        bykey=dict(zip(keys,smis));new=[bykey[key] for key in order]
        assert new[0]==smis[0] and set(new)==set(smis)
        answer=';'.join(new)
        records.append((row.molecule_id,answer))
        audits.append(dict(molecule_id=row.molecule_id,status='ok',changed=answer!=row.smiles,
                           missing_reference_keys=sum(k is None for k in reference_keys)))
    before=(work/'submission.csv').read_bytes()
    (work/'submission_e007_before_tail.csv').write_bytes(before)
    output=pd.DataFrame(records,columns=final.columns)
    assert output.molecule_id.tolist()==final.molecule_id.tolist()
    temp=work/'submission.e007.tmp.csv';output.to_csv(temp,index=False)
    assert pd.read_csv(temp,dtype=str,keep_default_na=False).equals(output)
    temp.replace(work/'submission.csv')
    receipt=dict(weight=weight,k=3.,rows=len(output),changed=sum(r['changed'] for r in audits),
                 top1_changed=0,candidate_sets_changed=0,
                 before_sha256=hashlib.sha256(before).hexdigest(),
                 after_sha256=hashlib.sha256((work/'submission.csv').read_bytes()).hexdigest(),queries=audits)
    (work/'e007_tail_receipt.json').write_text(json.dumps(receipt,indent=2))
    print('E007_TAIL_APPLIED',json.dumps({k:v for k,v in receipt.items() if k!='queries'}),flush=True)
    return receipt
