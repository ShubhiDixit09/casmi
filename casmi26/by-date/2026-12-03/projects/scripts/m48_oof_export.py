"""Validate fold receipts, enrich already scored candidates, and export Job 3B inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def validated_input(path, identity):
    receipt_path = path.with_name('fold_receipts.json')
    receipts = json.loads(receipt_path.read_text())
    with path.open('rb') as f:
        got = hashlib.file_digest(f,'sha256').hexdigest()
    if got != receipts.get('candidate_sha256'):
        raise ValueError(f'path={path} got={got} expected={receipts.get("candidate_sha256")}')
    frame = pd.read_parquet(path)
    extra = {'fold','has_negative_spectrum'}
    missing = (set(CONTRACT['required_columns'])|extra)-set(frame.columns)
    if missing:
        raise ValueError(f'path={path} got=missing {sorted(missing)} expected=full OOF candidate schema')
    key = frame.true_smiles.map(lambda s:identity(s)[0])
    if key.isna().any() or frame.assign(metric_key=key).groupby('metric_key').fold.nunique().max()!=1:
        raise ValueError(f'path={path} got=invalid or split metric keys expected=one fold per canonical identity')
    if set(frame.fold)!={0,1,2,3,4}:
        raise ValueError(f'path={path} got={sorted(set(frame.fold))} expected=folds 0 through 4')
    for fold, part in frame.groupby('fold'):
        eval_ids = set(key.loc[part.index])
        for source in ('candidate_retrieval','v80','v3','ice','glacier','fiora'):
            train_ids = set(receipts['folds'][str(fold)][source]['training_metric_keys'])
            overlap = eval_ids&train_ids
            if overlap:
                raise ValueError(f'path={receipt_path}/{fold}/{source} got={len(overlap)} overlapping identities expected=0')
    counts = frame.groupby('cohort').query_id.nunique().to_dict()
    expected = {'seen_lib':200,'unseen_val_split_v2':338,'np_vt15':238}
    if counts!=expected:
        raise ValueError(f'path={path} got={counts} expected={expected}')
    frame['upstream_oof']=True
    return frame


def h1n1_sweep(frame):
    data=frame[frame.cohort.isin(['unseen_val_split_v2','np_vt15']) & frame.base_rank.le(25)]
    eligible=[]
    for _,g in data.groupby('query_id',sort=False):
        g=g.sort_values('base_rank',kind='stable').reset_index(drop=True)
        groups=[part.index.to_numpy() for _,part in g.groupby('formula',dropna=True)
                if part[['ice_cos','glacier_cos']].notna().all(axis=1).sum()>=2]
        if groups:
            eligible.append((g,groups))
    if not eligible:
        raise ValueError('path=unseen_same_formula got=0 covered queries expected=at least 1')
    def rr(g, order):
        hits=np.flatnonzero(g.label.to_numpy()[order])
        return 1/(1+hits[0]) if len(hits) else 0.
    rng=np.random.default_rng(49)
    for weight in (.25,.50,.75,1.):
        for dual_enabled in (False,True):
            for threshold in (.80,.90,.95,None):
                rows=[]
                for g,groups in eligible:
                    orders=[]
                    for prefix in ('','blind_'):
                        order=np.arange(len(g))
                        if dual_enabled or not bool(g.has_negative_spectrum.iloc[0]):
                            for ix in groups:
                                columns=[prefix+'ice_cos',prefix+'glacier_cos']
                                all_cols=['ice_cos','glacier_cos','blind_ice_cos','blind_glacier_cos']
                                ix=ix[np.isfinite(g.loc[ix,all_cols]).all(axis=1).to_numpy()]
                                if threshold is not None and float(g[prefix+'direct_lib_sim'].iloc[0])>=threshold:
                                    ix=ix[ix!=0]
                                if len(ix)>=2:
                                    raw=g.loc[ix,columns].to_numpy()
                                    z=(raw-raw.mean(0))/np.maximum(raw.std(0),1e-8)
                                    score=1/(1+ix)+weight*z.mean(1)
                                    order[ix]=ix[np.argsort(-score,kind='stable')]
                        orders.append(order)
                    rows.append((g.truth.iloc[0],rr(g,np.arange(len(g))),*(rr(g,o) for o in orders)))
                tissue=pd.DataFrame(rows,columns=['key','base','after','blind']).groupby('key').mean()
                delta=(tissue.after-tissue.base).to_numpy()
                lo,hi=np.quantile(delta[rng.integers(len(delta),size=(1000,len(delta)))].mean(1),[.025,.975])
                print(f'M48_H1N1_SWEEP|w={weight:.2f}|dual_polarity_enabled={int(dual_enabled)}'
                      f'|rank1_lock_thresh={threshold}|n={len(tissue)}|base={tissue.base.mean():.6f}'
                      f'|mrr={tissue.after.mean():.6f}|blind_mrr={tissue.blind.mean():.6f}'
                      f'|rescues={(delta>0).sum()}|damages={(delta<0).sum()}'
                      f'|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}',flush=True)


def export(source, identity, work):
    data=prepare(validated_input(source,identity),identity)
    sizes=data.groupby('query_id').size()
    if sizes.max()>60:
        raise ValueError(f'path={source} got=max {sizes.max()} candidates expected=at most 60 after dedup')
    donor=data.blind_donor_smiles.map(lambda s:identity(s)[0])
    ppm=abs(data.blind_donor_mass-data.neutral_mass)/data.neutral_mass*1e6
    if (donor.isna()|donor.eq(data.truth)|~np.isfinite(ppm)|(ppm>10)).any():
        raise ValueError(f'path={source} got=unmatched blind donor expected=different identity within 10 ppm')
    h1n1_sweep(data)
    x,blind=transform(data),transform(data,blind=True)
    for view in (x,blind):
        if list(view)!=CONTRACT['features']:
            raise ValueError(f'path=feature_contract.json got={list(view)} expected={CONTRACT["features"]}')
    out=data[CONTRACT['required_columns']].copy()
    out=out.join(x.add_prefix('feature_')).join(blind.add_prefix('blind_feature_'))
    for name in ('m47_oof_candidate_features.parquet','m47_candidates.parquet'):
        out.to_parquet(work/name,index=False)
    receipt=dict(rdkit='2026.03.3',baseline='0.512/M1',blind='matched-mass spectrum replacement',
                 grouping='tautomer-canonical InChIKey14',features=list(x),rows=len(out))
    for name in ('manifest.json','m47_manifest.json'):
        (work/name).write_text(json.dumps(receipt,indent=2))
