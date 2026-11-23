"""Join final rankings with pre-truncation evidence and P5 selected analogs."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from capture import identity
from site_features import candidate_features, FEATURE_NAMES

BASE_FEATURES=['baseline_rank','neural_score','neural_cos','neural_fp','ice','gl','library_max','proxy_gl']


def views(frame):
    return [dict(mz=r.ms2_mzs,intensity=r.ms2_normalized_intensities,
                 precursor_mz=r.precursor_mz,adduct=r.adduct) for r in frame.itertuples()]


def finite(value):
    try:
        return float(value) if np.isfinite(float(value)) else None
    except (ValueError,TypeError):
        return None


def build(work,input_root,out,variant="site"):
    if variant not in ("site","base","shuffle"):
        raise ValueError("Unknown feature ablation")
    final=[json.loads(line) for line in (work/'e006_capture/final_candidates.jsonl').read_text().splitlines()]
    labels=pd.read_parquet(work/'e006_comp/labels.parquet').set_index('molecule_id')
    queries=pd.read_parquet(work/'e006_comp/test.parquet')
    evidence=pd.read_parquet(work/'frozen_candidate_evidence.parquet')
    parents=json.loads((work/'p5tail_e1.json').read_text())['molecules_data']
    structs=pd.read_parquet(next(input_root.rglob('train_structs.parquet'))).set_index('sid')
    needed={int(sid) for mid in parents.values() for sid in mid.get('p5',[])[:3]}
    raw_keys=set(structs.loc[structs.index.intersection(needed),'inchikey14'])
    train=next(p for p in input_root.rglob('train.parquet') if 'competitions' in str(p))
    refs=pq.read_table(train,filters=[('inchikey14','in',list(raw_keys))]).to_pandas() if raw_keys else pd.DataFrame()
    records=[]
    for row in final:
        mid=row['molecule_id'];label=labels.loc[mid];truth=identity(label.smiles)
        molecule=Chem.MolFromSmiles(label.smiles)
        scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=molecule,includeChirality=False) or 'acyclic_'+truth
        fold=int.from_bytes(hashlib.sha256(('e006:'+scaffold).encode()).digest()[:4],'little')%10
        split='fit' if fold<6 else 'dev' if fold<8 else 'locked'
        qviews=views(queries[queries.molecule_id==mid])
        references=[]
        for sid in parents.get(mid,{}).get('p5',[])[:3]:
            structure=structs.loc[int(sid)]
            matching=refs[refs.inchikey14==structure.inchikey14] if len(refs) else refs
            for _,ref in matching.groupby('adduct',sort=True):
                r=ref.iloc[0]
                references.append(dict(smiles=structure.smiles,mz=r.ms2_mzs,
                                       intensity=r.ms2_normalized_intensities,adduct=r.adduct))
        ev=evidence[evidence.molecule_id.astype(str)==mid]
        bykey={str(r.metric_key):r for r in ev.itertuples()}
        order=row['ordered_keys'];leader=bykey.get(order[0]);challengers=[]
        deadline=time.monotonic()+60
        kwargs=dict(shuffle_seed=20261124 if variant=="shuffle" else None,deadline=deadline)
        site_leader=candidate_features(row['smiles'][0],qviews,references,**kwargs) if variant!="base" else []
        candidates=dict(zip(order[:10],row['smiles'][:10]))
        for smi in ev.smiles.head(100):
            candidates.setdefault(identity(smi),smi)
        for entry in parents.get(mid,{}).get('base',[]):
            candidates.setdefault(identity(entry[0]),entry[0])
        candidates.pop(order[0],None)
        for key,smi in list(candidates.items())[:110]:
            candidate=bykey.get(key)
            base=[]
            for name in BASE_FEATURES:
                a=finite(getattr(candidate,name,None));b=finite(getattr(leader,name,None))
                base.append(a-b if a is not None and b is not None else None)
            site=candidate_features(smi,qviews,references,**kwargs) if variant!="base" else []
            delta=[a-b if a is not None and b is not None else None for a,b in zip(site,site_leader)]
            challengers.append(dict(key=key,features=base+delta))
        library=pd.to_numeric(ev.get('library_max',pd.Series(dtype=float)),errors='coerce').max()
        records.append(dict(molecule_id=mid,connectivity=truth,truth_key=truth,scaffold=scaffold,
                            split=split,ordered_keys=order,protected=bool(library>=.9),challengers=challengers))
    out.mkdir(parents=True,exist_ok=True)
    (out/'cache.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    manifest=dict(rdkit='2026.03.3',personal_control=.505,target_score=.524,
                  feature_names=BASE_FEATURES+(['delta_'+n for n in FEATURE_NAMES] if variant!='base' else []),
                  representative=False,reference_exclusions_verified=False,
                  training_exclusions_verified=False,final_writer_verified=True,
                  p5_executed=True,disabled_parity_verified=False,
                  note='External pilot only. Identity audit and full-control parity still required.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return dict(molecules=len(records),split_counts=pd.Series([r['split'] for r in records]).value_counts().to_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('/kaggle/input'));p.add_argument('--out',type=Path,required=True);p.add_argument('--variant',default='site')
    a=p.parse_args();print(json.dumps(build(a.work,a.inputs,a.out,a.variant),indent=2))
