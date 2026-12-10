from functools import lru_cache
import numpy as np
import pandas as pd

SOURCE = ['direct_lib_sim','in_main','in_vt','in_analog','multi_source_count',
          'base_rank','inv_base_rank','vt_pid_cos','vt_pid_matches','np_likeness']
NEURAL = ('v80','v3')
PHYSICS = ('ice','glacier','fiora')
RAW = ['direct_lib_sim','in_main','in_vt','in_analog','base_rank',
       'vt_pid_cos','vt_pid_matches','np_likeness']
RAW += list(NEURAL)+[f'{k}_{field}' for k in PHYSICS for field in ('cos','match')]
FEATURES = SOURCE + [f'{k}_{f}' for k in NEURAL for f in ('raw','z','margin','formula_z')]
FEATURES += [f'{k}_{f}' for k in PHYSICS for f in ('cos','match','z','formula_rank','formula_z')]
FEATURES += ['abs_ppm','fragment_explained','loss_feasible']
MASS = np.array([12.,1.007825032,14.003074004,15.994914620,30.973761998,
                 31.972071174,18.998403163,34.968852683,78.9183376,126.904468])
ELEMENTS = ('C','H','N','O','P','S','F','Cl','Br','I')
DBE_COEFF = np.array([2,-1,1,0,1,0,-1,-1,-1,-1])


@lru_cache(maxsize=128)
def possible_masses(formula):
    counts = np.asarray(formula)
    states = int(np.prod(counts.astype(object)+1))
    # Missing feature for extreme formula sizes rather than approximate mass matching.
    if states > 2_000_000:
        return None
    ranges = np.indices(tuple(counts+1),dtype=np.int16).reshape(10,-1).T
    dbe2 = ranges @ DBE_COEFF
    if counts.size!=10:
        raise ValueError(f'path=formula got={counts.size} expected=10 elements')
    ok = (dbe2>=-3) & ((counts @ DBE_COEFF)-dbe2>=-3) & ranges.any(1)
    return np.sort(ranges[ok] @ MASS)


def matched(axis, targets):
    if not len(axis):
        return np.zeros(len(targets),dtype=bool)
    ix = np.searchsorted(axis,targets)
    left = np.clip(ix-1,0,len(axis)-1)
    right = np.clip(ix,0,len(axis)-1)
    return np.minimum(abs(axis[left]-targets),abs(axis[right]-targets))<=abs(targets)*15e-6


def explain(formula, precursor, sign, mz, intensity):
    mz,intensity = np.asarray(mz,float),np.asarray(intensity,float)
    valid = np.isfinite(mz)&np.isfinite(intensity)&(intensity>0)&(mz>0)&(mz<precursor)
    order = np.flatnonzero(valid)
    order = order[np.argsort(-intensity[order],kind='stable')[:20]]
    axis = possible_masses(formula) if formula else None
    if axis is None or not len(order):
        return np.nan,np.nan
    m,i = mz[order],intensity[order]
    explain_peaks = matched(axis,m-sign*1.0072764666)
    explain_losses = matched(axis,precursor-m[:10])
    return float(i[explain_peaks].sum()/i.sum()),float(explain_losses.mean())


def prepare(frame, identity):
    d = frame.copy()
    unique_truth = d[['query_id','true_smiles']].drop_duplicates()
    if unique_truth.query_id.duplicated().any():
        raise ValueError('path=candidate input got=multiple truth strings per query expected=one')
    truth_keys = unique_truth.set_index('query_id').true_smiles.map(lambda s:identity(s)[0])
    keys = d.smiles.map(identity)
    d['key'] = keys.map(lambda x:x[0])
    d['truth'] = d.query_id.map(truth_keys)
    d['formula'] = keys.map(lambda x:x[1])
    d['exact_mass'] = keys.map(lambda x:x[2])
    if d.truth.isna().any() or d.key.isna().any():
        raise ValueError('path=structures got=unparseable metric keys expected=valid SMILES')
    d['base_rank'] = d.base_rank.fillna(101)
    group = d.groupby(['query_id','key'],sort=False)
    flags = group[['in_main','in_vt','in_analog']].max()
    d = d.sort_values(['query_id','base_rank'],kind='stable').drop_duplicates(['query_id','key'])
    d = d.drop(columns=list(flags.columns)).join(flags,on=['query_id','key']).reset_index(drop=True)
    d['label'] = (d.key==d.truth).astype(int)
    return d


def transform(frame, blind=False):
    out = frame.copy()
    prefix = 'blind_' if blind else ''
    if blind:
        for key in ('direct_lib_sim','vt_pid_cos','vt_pid_matches'):
            out[key] = frame[prefix+key]
    def z(s):
        return (s-s.mean())/max(float(s.std(ddof=0)),1e-6)
    out['inv_base_rank'] = 1/out.base_rank
    out['multi_source_count'] = out[['in_main','in_vt','in_analog']].sum(axis=1)
    for key in NEURAL:
        raw = prefix+key
        out[key+'_raw'] = out[raw]
        out[key+'_z'] = out.groupby('query_id')[raw].transform(z)
        out[key+'_margin'] = out[raw]-out.groupby('query_id')[raw].transform('max')
        out[key+'_formula_z'] = out.groupby(['query_id','formula'],dropna=False)[raw].transform(z)
    for key in PHYSICS:
        raw = prefix+key+'_cos'
        out[key+'_z'] = out.groupby('query_id')[raw].transform(z)
        grp = out.groupby(['query_id','formula'],dropna=False)[raw]
        out[key+'_formula_z'] = grp.transform(z)
        out[key+'_formula_rank'] = grp.rank(ascending=False,method='average')
        out[key+'_cos'] = out[raw]
        out[key+'_match'] = out[prefix+key+'_match']
    out['abs_ppm'] = abs(out.exact_mass-out.neutral_mass)/out.neutral_mass*1e6
    exp = [explain(f,p,sign,m,i) for f,p,sign,m,i in zip(
        out.formula,out.precursor_mz,out.fragment_sign,out[prefix+'mz'],out[prefix+'intensity'])]
    out['fragment_explained'],out['loss_feasible'] = zip(*exp)
    return out[FEATURES].replace([np.inf,-np.inf],np.nan)


def cv(d, x, blind):
    import lightgbm as lgb
    from catboost import CatBoostRanker, Pool
    from sklearn.model_selection import GroupKFold
    p = np.full((len(d),4),np.nan)
    approved = d.upstream_oof.eq(True).all()
    if not approved:
        raise ValueError('path=feature receipt got=missing upstream OOF evidence expected=verified OOF features')
    for tr,va in GroupKFold(5).split(x,groups=d.truth):
        sizes = d.iloc[tr].groupby('query_id',sort=False).size().to_numpy()
        y = d.label.iloc[tr]
        lmodel=lgb.LGBMRanker(objective='lambdarank',max_depth=4,num_leaves=15,
                             min_child_samples=40,reg_lambda=5.,colsample_bytree=.7,
                             n_estimators=180,random_state=47,verbosity=-1)
        cmodel=CatBoostRanker(loss_function='YetiRank',depth=4,l2_leaf_reg=10.,
                              iterations=180,random_seed=47,verbose=False,allow_writing_files=False)
        lmodel.fit(x.iloc[tr],y,group=sizes)
        cmodel.fit(Pool(x.iloc[tr],y,group_id=d.query_id.iloc[tr].astype(str)))
        for offset, matrix in enumerate((x,blind)):
            p[va,2*offset]=lmodel.predict(matrix.iloc[va])
            p[va,2*offset+1]=cmodel.predict(matrix.iloc[va])
    result=d.copy()
    result[['lgb','cat','blind_lgb','blind_cat']]=p
    for name,cols in [('ens',['lgb','cat']),('blind',['blind_lgb','blind_cat'])]:
        result[name]=sum(result.groupby('query_id')[c].rank(pct=True) for c in cols)/2
    return result


def report(result):
    def rr(g, col, asc):
        ranked=g.sort_values(col,ascending=asc,kind='stable').head(25).label.to_numpy()
        hits=np.flatnonzero(ranked)
        return float(1/(hits[0]+1)) if len(hits) else 0.
    rng=np.random.default_rng(47)
    for label, subset in [('ALL',result),*result.groupby('cohort',sort=True)]:
        rows=[]
        for q,g in subset.groupby('query_id'):
            rows.append((g.truth.iloc[0],rr(g[g.base_rank<=25],'base_rank',True),
                         *(rr(g,k,False) for k in ('lgb','cat','ens','blind'))))
        v=pd.DataFrame(rows,columns=['truth','base','lgb','cat','ens','blind']).groupby('truth').mean()
        delta=(v.ens-v.base).to_numpy()
        lo,hi=np.quantile(delta[rng.integers(len(v),size=(1000,len(v)))].mean(1),[.025,.975])
        print(f'M47_STAGE2|cohort={label}|n={len(v)}|base_mrr25={v.base.mean():.6f}|lgb_mrr25={v.lgb.mean():.6f}'
              f'|cat_mrr25={v.cat.mean():.6f}|ens_mrr25={v.ens.mean():.6f}|blind_mrr25={v.blind.mean():.6f}'
              f'|delta_spec={(v.ens-v.blind).mean():.6f}|paired_boot95_lo={lo:.6f}|paired_boot95_hi={hi:.6f}'
              f'|rescues={(delta>0).sum()}|damages={(delta<0).sum()}',flush=True)
