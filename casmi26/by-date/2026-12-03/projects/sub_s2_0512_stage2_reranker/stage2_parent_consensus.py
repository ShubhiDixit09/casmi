PS_TOL = .02
PS_TOPK = 60

import numpy as np

def ps_consensus(rows):
    """rows: [(precursor_mz, mzs, intensities)] of one structure and adduct -> (precursor, mz[], unit-norm sqrt weights[]) or None"""
    prec = float(np.median([r[0] for r in rows]))
    acc = {}
    for _, mz, it in rows:
        mz = np.asarray(mz, np.float64)
        it = np.asarray(it, np.float64)
        ok = (mz < prec - 1.5) & (it > 0)
        if not ok.any():
            continue
        mz, it = (mz[ok], np.sqrt(it[ok] / it[ok].max()))
        for b, v in zip(np.round(mz / 0.01).astype(np.int64), it):
            acc[b] = acc.get(b, 0.0) + float(v)
    if len(acc) < 3:
        return None
    b = np.array(sorted(acc))
    v = np.array([acc[x] for x in b])
    keep = np.sort(np.argsort(-v)[:PS_TOPK])
    b, v = (b[keep], v[keep])
    return (prec, b * 0.01, v / np.linalg.norm(v))

def ps_modcos(a, b):
    """greedy modified cosine of two consensus spectra -> (score, matched peaks)"""
    pa, ma, wa = a
    pb, mb, wb = b
    shift = pa - pb
    cand = []
    for d in (0.0, shift) if abs(shift) > PS_TOL else (0.0,):
        lo = np.searchsorted(mb, ma - d - PS_TOL, 'left')
        hi = np.searchsorted(mb, ma - d + PS_TOL, 'right')
        for i in np.flatnonzero(hi > lo):
            for j in range(lo[i], hi[i]):
                cand.append((wa[i] * wb[j], i, j))
    cand.sort(reverse=True)
    ua, ub = (set(), set())
    s = 0.0
    n = 0
    for p, i, j in cand:
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        s += p
        n += 1
    return (s, n)

def build_parent_lookup(lookup, vm, hold, VTPID, POOL, TRAIN):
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

def collect_parent_rows(queries, candidates, vt_dir, vt_prior, vt_pid, pool, train, holdout, identity):
    """Extract Fork 3 parent evidence for the incoming candidate identities."""
    import pandas as pd

    mass, offsets, smiles = (np.load(vt_dir / f'vt_{field}.npy', mmap_mode='r')
                             for field in ('mass', 'off', 'smiles'))
    prior = np.load(vt_prior, mmap_mode='r')
    lookup = {(query_id, adduct): (precursor, [])
              for query_id, (adduct, precursor, _) in queries.items()
              if adduct in ('[M+H]+', '[M-H]-')}
    if not lookup:
        return pd.DataFrame(columns=['query_id', 'smiles', 'vt_pid_cos', 'vt_pid_matches'])
    pids, mapping, library = build_parent_lookup(lookup, mass, set(holdout), vt_pid, pool, train)
    rows = []
    for (query_id, adduct), (precursor, _) in lookup.items():
        _, _, spectra = queries[query_id]
        center = precursor - (1.007276 if adduct == '[M+H]+' else -1.007276)
        low, high = np.searchsorted(mass, [center * (1 - 5e-6), center * (1 + 5e-6)])
        order = np.argsort(-np.nan_to_num(np.asarray(prior[low:high], float)), kind='stable')[:128]
        parent_ids = {}
        for row in low + order:
            structure = bytes(smiles[offsets[row]:offsets[row + 1]]).decode('ascii')
            key = identity(structure)[0]
            if key is not None:
                parent_ids.setdefault(key, []).append(int(pids[row]))
        for structure in candidates[query_id]:
            key = identity(structure)[0]
            cosine, matches = parent_features(spectra, parent_ids.get(key, ()), adduct, mapping, library)
            rows.append((query_id, structure, cosine, matches))
    return pd.DataFrame(rows, columns=['query_id', 'smiles', 'vt_pid_cos', 'vt_pid_matches'])
