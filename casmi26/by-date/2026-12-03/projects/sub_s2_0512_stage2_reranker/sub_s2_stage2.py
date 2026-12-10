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
    unprocessed = set(json.loads((work/'s2_unprocessed_queries.json').read_text()))
    if unprocessed & direct.keys():
        raise ValueError('S2 processed and placeholder query IDs overlap')
    spectra = pd.read_parquet(work/'effective_query_spectra.parquet')
    groups = {str(k): g for k, g in spectra.groupby('molecule_id', sort=False)}
    candidate_lists, queries, rows = {}, {}, []
    def query_rows(query_id, listing):
        similarity = float(direct[query_id])
        if not np.isfinite(similarity):
            raise ValueError(f'Nonfinite library evidence for {query_id}')
        if similarity >= .90:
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
        return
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
                listing = ';'.join(predict_order(values, features.transform, models) + tail)
            except (KeyError, ValueError, TypeError, RuntimeError) as error:
                if not hidden:
                    raise
                print(f'[s2] {query_id} retained N1: {error}', flush=True)
        updated.append(listing)
    temp = work/'s2_submission.tmp'
    incoming.assign(smiles=updated).to_csv(temp, index=False)
    os.replace(temp, work/'submission.csv')
