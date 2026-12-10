PS_TOL = .02
PS_TOPK = 60

import numpy as np
import pandas as pd

RAW = ('query_id','smiles','formula','exact_mass','neutral_mass','precursor_mz','fragment_sign','mz',
       'intensity','base_neural','v3','vt_pid_cos','vt_pid_matches','ice_cos','ice_match','glacier_cos',
       'glacier_match','fiora_cos','fiora_match','direct_lib_sim')

def collect(frame, query_id, candidates, *, top25=True):
    """Align upstream raw candidate scores to the incoming ordered candidate list."""
    missing=set(RAW)-set(frame.columns)
    if missing:
        raise ValueError(f'Missing raw Stage-2 columns: {sorted(missing)}')
    if not candidates or (top25 and len(candidates)>25) or len(candidates)!=len(set(candidates)):
        raise ValueError(f'Invalid candidate list for {query_id}')
    frame=frame.loc[frame.query_id.astype(str).eq(str(query_id))]
    if frame.smiles.duplicated().any():
        raise ValueError(f'Duplicate raw Stage-2 score rows for {query_id}')
    if set(candidates)-set(frame.smiles):
        raise ValueError(f'Missing raw Stage-2 score rows for {query_id}')
    h=frame.set_index('smiles').loc[candidates].reset_index()
    for k in ('base_neural','v3','exact_mass','neutral_mass','precursor_mz','direct_lib_sim'):
        if not np.isfinite(h[k].to_numpy(dtype=float)).all():
            raise ValueError(f'Nonfinite required raw score {query_id}/{k}')
    return h

def residual_scores(h, transform, models):
    x=transform(h)
    ranks=[]
    for pair in models:
        for model in pair:
            scores=np.asarray(model.predict(x),float)
            if scores.shape!=(len(h),) or not np.isfinite(scores).all():
                raise ValueError('Invalid Stage-2 prediction')
            ranks.append(pd.Series(scores).rank(pct=True).to_numpy())
    if len(ranks)!=10:
        raise ValueError('Expected ten models')
    mean=np.mean(ranks,axis=0)
    z=(mean-mean.mean())/max(float(mean.std()),1e-8)
    return z

def assemble_live_raw(candidates, channels):
    """Join live raw channels on exact query and structure keys, preserving missing scores."""
    keys=['query_id','smiles']
    expected={
        'neural':('base_neural','v3'),
        'ice':('ice_cos','ice_match'),
        'glacier':('glacier_cos','glacier_match'),
        'fiora':('fiora_cos','fiora_match'),
        'parent':('vt_pid_cos','vt_pid_matches'),
    }
    out=candidates.copy()
    if out.duplicated(keys).any():
        raise ValueError('Duplicate live candidate identities')
    for name, cols in expected.items():
        if name not in channels:
            raise ValueError(f'Live channel unavailable: {name}')
        table=channels[name]
        if set(keys+list(cols))-set(table):
            raise ValueError(f'Live channel {name} lacks required raw columns')
        if set(cols)&set(out):
            raise ValueError(f'Live channel {name} repeats raw columns')
        out=out.merge(table[keys+list(cols)],on=keys,how='left',validate='one_to_one',sort=False)
        if len(cols)==2 and name in {'ice','glacier','fiora','parent'}:
            a,b=(out[k].notna() for k in cols)
            if (a!=b).any():
                raise ValueError(f'Partial cosine/match pair from live channel {name}')
    if out.loc[out.fragment_sign.gt(0),['fiora_cos','fiora_match']].notna().any().any():
        raise ValueError('Positive FIORA raw feature contamination')
    if set(RAW)-set(out):
        raise ValueError(f'Incomplete live raw schema: {sorted(set(RAW)-set(out))}')
    return out

def physics_sidecar(path, channel):
    """Read the matched-peak ratio expected by the trained feature transform."""
    import json
    from pathlib import Path

    if channel not in {'ice', 'glacier', 'fiora'}:
        raise ValueError(f'Unsupported physics channel: {channel}')
    records = []
    for query_id, scores in json.loads(Path(path).read_text()).items():
        for smiles, score in scores.items():
            values = [score['cosine'], score['ratio'], score['matches']]
            if score['covered']:
                if any(v is None for v in values) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid covered score: {channel}/{query_id}/{smiles}')
            elif any(v is not None for v in values):
                raise ValueError(f'Invalid uncovered score: {channel}/{query_id}/{smiles}')
            records.append((query_id, smiles, *values, score['covered']))
    return pd.DataFrame(records, columns=['query_id', 'smiles', f'{channel}_cos',
                                          f'{channel}_match', f'{channel}_match_count',
                                          f'{channel}_covered'])

def materialize_live_table(work, candidates, parent):
    """Materialize the raw table consumed by the pinned Stage 2 transform."""
    import os
    from pathlib import Path

    work = Path(work)
    channels = {
        'neural': pd.read_parquet(work / 's2_neural_raw.parquet'),
        'ice': physics_sidecar(work / 'ice_out.json.raw.json', 'ice'),
        'glacier': physics_sidecar(work / 'gl_out.json.raw.json', 'glacier'),
        'parent': parent,
    }
    # Tail scores describe the final candidate pool. VT fills any uncovered keys.
    fiora = [physics_sidecar(work / f's2_fiora_raw_{phase}.json', 'fiora')
             for phase in ('tail', 'vt') if (work / f's2_fiora_raw_{phase}.json').is_file()]
    if not fiora:
        raise FileNotFoundError('No live FIORA sidecars')
    channels['fiora'] = (pd.concat(fiora, ignore_index=True)
                         .sort_values('fiora_covered', ascending=False, kind='stable')
                         .drop_duplicates(['query_id', 'smiles']))
    table = assemble_live_raw(candidates, channels)
    output = work / 's2_live_candidate_scores.parquet'
    temporary = output.with_suffix('.tmp')
    table.to_parquet(temporary, index=False)
    os.replace(temporary, output)
    return table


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


def run_stage2(work, bundle, mounts, holdout, started, hidden):
    import importlib.util
    import json
    import os
    import time
    from collections import Counter
    from functools import lru_cache
    from pathlib import Path

    import lightgbm as lgb
    from catboost import CatBoostRanker
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from casmi import chem

    def check_time():
        if time.time() - started >= 8.5 * 3600:
            raise TimeoutError('S2 session ceiling')

    check_time()
    spec = importlib.util.spec_from_file_location('stage2_live_features', bundle/'stage2_live_features.py')
    features = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(features)
    contract = json.loads((bundle/'live_feature_contract.json').read_text())
    if list(features.FEATURES) != contract['features']:
        raise ValueError('Stage-2 ordered feature contract differs')
    tautomer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=12000)
    def identity(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None, np.nan
        counts = Counter(atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms())
        formula = tuple(counts[x] for x in features.ELEMENTS) if not counts.keys() - set(features.ELEMENTS) else None
        return Chem.MolToInchiKey(tautomer.Canonicalize(mol))[:14] or None, formula, rdMolDescriptors.CalcExactMolWt(mol)

    incoming = pd.read_csv(work/'submission.csv', dtype=str, keep_default_na=False)
    direct = json.loads((work/'s2_direct_lib_sim.json').read_text())
    physics={}
    for file,channel in [('ice_out.json.raw.json','ice'),('gl_out.json.raw.json','glacier')]:
        data=physics_sidecar(work/file,channel)
        good=data[data[f'{channel}_match'].gt(0)]
        for q,g in good.groupby('query_id'):
            physics.setdefault(q,[]).append(set(g.smiles))
    checked={}

    unprocessed = set(json.loads((work/'s2_unprocessed_queries.json').read_text()))
    if unprocessed & direct.keys():
        raise ValueError('S2 processed and placeholder query IDs overlap')
    spectra = pd.read_parquet(work/'effective_query_spectra.parquet')
    groups = {str(k): g for k, g in spectra.groupby('molecule_id', sort=False)}
    candidate_lists, queries, rows = {}, {}, []
    def query_rows(query_id, listing):
        if query_id not in direct:
            checked[query_id]={'branch':'missing'}
            return
        similarity = float(direct[query_id])
        if not np.isfinite(similarity):
            raise ValueError(f'Nonfinite library evidence for {query_id}')
        if similarity >= .80:
            checked[query_id]={'branch':'shield80'}
            return
        pool=set(listing.split(';')[:25])
        if not any(len(pool & covered)>=2 for covered in physics.get(query_id,[])):
            checked[query_id]={'branch':'uncovered'}
            return
        group = groups[query_id]
        adduct = str(group.adduct.iloc[0])
        group = group[group.adduct.eq(adduct)].head(16)
        precursor = float(group.precursor_mz.median())
        neutral = float(chem.neutral_mass(np.array([precursor]), np.array([adduct]))[0])
        if not np.isfinite(neutral) or neutral <= 0 or not adduct.endswith(('+','-')):
            raise ValueError(f'Invalid precursor/adduct for {query_id}')
        obs = []
        for row in group.itertuples(index=False):
            mz, intensity = np.asarray(row.ms2_mzs, float), np.asarray(row.ms2_normalized_intensities, float)
            ok = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
            if ok.sum() >= 3:
                obs.append(dict(prec=float(row.precursor_mz), mz=mz[ok], it=intensity[ok]))
        if not obs:
            raise ValueError(f'No valid spectra for {query_id}')
        candidates = listing.split(';')[:25]
        if not all(candidates) or len(candidates) != len(set(candidates)):
            raise ValueError(f'Invalid candidate membership for {query_id}')
        queries[query_id] = adduct, precursor, obs
        candidate_lists[query_id] = candidates
        for sm in candidates:
            _, formula, mass = identity(sm)
            rows.append(dict(query_id=query_id, smiles=sm, formula=formula, exact_mass=mass,
                             precursor_mz=precursor, neutral_mass=neutral,
                             fragment_sign=1 if adduct.endswith('+') else -1,
                             mz=obs[0]['mz'], intensity=obs[0]['it'], direct_lib_sim=similarity))

    for query_id, listing in incoming[['molecule_id','smiles']].itertuples(index=False,name=None):
        check_time()
        if query_id in unprocessed:
            continue
        try:
            query_rows(query_id, listing)
        except (KeyError, ValueError, TypeError) as error:
            if not hidden:
                raise
            print(f'[s2] {query_id} retained N1: {error}', flush=True)
    if not rows:
        print(f'[p2] eligible=0 preserved={len(incoming)}',flush=True)
        return checked
    parent = collect_parent_rows(queries, candidate_lists, *mounts, holdout, identity)
    table = materialize_live_table(work, pd.DataFrame(rows), parent)
    groups = {str(k): g for k,g in table.groupby('query_id', sort=False)}
    models = [(lgb.Booster(model_file=str(bundle/f'lgb_f{i}.txt')),
               CatBoostRanker().load_model(str(bundle/f'cat_f{i}.cbm'))) for i in range(5)]
    updated = []
    for query_id, listing in incoming[['molecule_id','smiles']].itertuples(index=False,name=None):
        check_time()
        if query_id in candidate_lists:
            try:
                values = collect(groups[query_id], query_id, candidate_lists[query_id])
                tail = listing.split(';')[25:]
                z=residual_scores(values, features.transform, models)
                scores=1/(np.arange(len(z))+1)+.50*z
                order=np.argsort(-scores,kind='stable')
                old=values.smiles.tolist()
                listing=';'.join([old[i] for i in order]+tail)
                checked[query_id]={'branch':'covered','z':z.tolist(),'old':old}
            except (KeyError, ValueError, TypeError, RuntimeError) as error:
                if not hidden:
                    raise
                print(f'[s2] {query_id} retained N1: {error}', flush=True)
        updated.append(listing)
    temp = work/'s2_submission.tmp'
    incoming.assign(smiles=updated).to_csv(temp, index=False)
    os.replace(temp, work/'submission.csv')
    print(f'[p2] eligible={len(candidate_lists)} residual_applied={sum(v["branch"]=="covered" for v in checked.values())}',flush=True)
    return checked
