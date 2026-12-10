def build_parent_lookup(lookup, vm, hold):
    import pandas as pd
    pids=np.load(VTPID,mmap_mode='r')
    if len(pids)!=len(vm):
        raise ValueError(f'path={VTPID} got={len(pids)} expected={len(vm)}')
    wanted=set()
    for (_,ad),(prec,_) in lookup.items():
        center=prec-(1.007276 if ad=='[M+H]+' else -1.007276)
        lo,hi=np.searchsorted(vm,[center*(1-5e-6),center*(1+5e-6)])
        wanted.update(int(x) for x in np.unique(pids[lo:hi]) if x>=0)
    table=pd.read_parquet(POOL,columns=['pid','train_sid'])
    table=table[table.pid.isin(wanted) & table.train_sid.notna() & table.train_sid.ge(0)]
    structures=pd.read_parquet(POOL.with_name('train_structs.parquet'),columns=['sid','inchikey14','key'])
    blocked=set(structures[structures.inchikey14.isin(hold)].key.dropna())
    filtered=structures[~structures.inchikey14.isin(hold) & ~structures.key.isin(blocked)]
    rows=table.merge(filtered,left_on='train_sid',right_on='sid',how='inner')
    mapping=dict(zip(rows.pid.map(int),rows.inchikey14))
    keys=set(mapping.values())
    cols=['inchikey14','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
    specs=pd.read_parquet(TRAIN,columns=cols,filters=[('inchikey14','in',sorted(keys)),
                                                    ('adduct','in',['[M+H]+','[M-H]-'])])
    overlap=set(specs.inchikey14)&hold
    if overlap:
        raise ValueError(f'path={TRAIN} got={len(overlap)} held parent identities expected=0')
    library={}
    for group,g in specs.dropna().groupby(['inchikey14','adduct']):
        spec=ps_consensus(list(g[['precursor_mz','ms2_mzs','ms2_normalized_intensities']]
                               .head(6).itertuples(index=False,name=None)))
        if spec is not None:
            library[group]=spec
    print(f'M51_VTPID|parent_pids={len(mapping)}|consensus={len(library)}|holdout_overlap=0',flush=True)
    return pids,mapping,library


def parent_features(query, pid_list, adduct, mapping, library):
    consensus=ps_consensus([(r['prec'],r['mz'],r['it']) for r in query])
    if consensus is None:
        return np.nan,np.nan
    candidates=[]
    for pid in pid_list:
        ref=library.get((mapping.get(int(pid)),adduct))
        if ref is not None:
            cosine,count=ps_modcos(consensus,ref)
            candidates.append((cosine,count))
    if not candidates:
        return np.nan,np.nan
    score,count=max(candidates,key=lambda x:(x[1]>=4,x[0],x[1]))
    return (score if count>=4 else 0.),count
