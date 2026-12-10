"""CPU analog fitting and paired retrieval evaluation."""
from functools import lru_cache


def analog_cv(records, keys, identity, spectra_cache, hold_canonical):
    import hashlib
    import lightgbm as lgb
    import pyarrow as pa
    import pyarrow.parquet as pq
    from sklearn.model_selection import GroupKFold
    import analog_core as core

    columns = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct',
               'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    source = pq.ParquetFile(TRAIN)
    clean = WORK / 'analog_train_clean.parquet'
    canonical = lru_cache(maxsize=None)(lambda sm: identity(sm)[0] if isinstance(sm, str) else None)
    schema = pa.schema([source.schema_arrow.field(c) for c in columns])
    with pq.ParquetWriter(clean, schema) as writer:
        for batch in source.iter_batches(columns=columns, batch_size=32768):
            frame = batch.to_pandas()
            ck = frame.normalized_smiles.map(canonical)
            ok = ck.notna() & ~ck.isin(hold_canonical) & ~frame.inchikey14.isin(HOLDOUT)
            frame = frame.loc[ok].copy()
            frame['inchikey14'] = ck[ok]
            writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))
    lib = core.library_from_parquet(str(clean), skip_libs=())
    clean.unlink()
    overlap = set(lib.structs.ik14) & hold_canonical
    if overlap:
        raise ValueError(f'analog library contains held-out identities: {sorted(overlap)[:8]}')
    features = list(core.FEATS)
    if len(features) != 15 or features[-1] != 'atoms':
        raise ValueError(f'Expected exact 15 CC0 features, got {features}')
    print(f'M54_ANALOG15|INDEX|n_structures={len(lib.structs)}|holdout_overlap=0|features={",".join(features)}',flush=True)

    inverse_adduct = {i: ad for ad, i in lib.add_codes.items()}
    row_groups = {}
    for i, structure in enumerate(lib.struct):
        slots = row_groups.setdefault(int(structure), [])
        if len(slots) < core.MAX_QUERY_SPECTRA:
            slots.append(i)

    def train_specs(i):
        return [(inverse_adduct[lib.add[r]], lib.prec[r], *lib.peaks(r)) for r in row_groups[i]]

    def eval_specs(obs):
        result = []
        for s in obs:
            mz, it = core.top_peaks(s['mz'], s['it'], s['prec'])
            if len(mz) >= 3:
                result.append((s['adduct'], s['prec'], mz, it))
        return result

    def generate(specs, excluded=frozenset()):
        direct, _ = core.direct_match(lib, specs, exclude_struct=excluded)
        near = core.neighbours(lib, specs, exclude_struct=excluded)
        cands = core.generate_candidates(lib, near)
        if cands.empty:
            return direct, None
        return direct, core.features(cands, specs)

    groups = lib.structs.ik14.to_numpy()
    positions = np.arange(len(groups))
    folds = list(GroupKFold(5).split(positions, groups=groups))
    parts = []
    for fold, (_, val) in enumerate(folds):
        excluded = frozenset(map(int, val))
        rows = []
        for i in val:
            _, candidates = generate(train_specs(i), excluded)
            if candidates is not None:
                candidates['target'] = (candidates.ik14 == groups[i]).astype(int)
                candidates['query'] = i
                candidates['fold'] = fold
                rows.append(candidates[['query','fold','target',*features]])
        if not rows:
            raise ValueError(f'Fold {fold} generated no candidate rows')
        parts.append(pd.concat(rows, ignore_index=True))
        print(f'M54_ANALOG15|FEATURE_FOLD|fold={fold}|query_count={len(val)}|candidate_rows={len(parts[-1])}',flush=True)
    table = pd.concat(parts, ignore_index=True)

    def fit(frame):
        frame = frame.sort_values('query', kind='stable')
        if frame.target.nunique() != 2:
            raise ValueError('LightGBM requires positive and negative candidates')
        ranker = lgb.LGBMRanker(max_depth=4, num_leaves=15, min_child_samples=40,
                              reg_lambda=5., n_estimators=120, random_state=54,
                              verbosity=-1, n_jobs=4)
        ranker.fit(frame[features], frame.target, group=frame.groupby('query',sort=False).size())
        return ranker

    oof = np.full(len(table), np.nan)
    for fold in range(5):
        mask = table.fold == fold
        oof[mask] = fit(table[~mask]).predict(table.loc[mask,features])
    if not np.isfinite(oof).all():
        raise ValueError('Nonfinite out-of-fold LightGBM predictions')
    oof_path = WORK/'analog_ranker_15f_oof.txt'
    full_path = WORK/'analog_ranker_15f_full.txt'
    table.assign(oof_raw=oof)[['query','fold','target','oof_raw']].to_parquet(WORK/'analog_oof_predictions.parquet')
    model = fit(table)
    model.booster_.save_model(str(oof_path))

    def merge(incoming, pred, direct, count):
        if direct >= .80:
            return incoming
        qualifying = {key: score for key, score in pred.items() if score >= -1 and key is not None}
        if count == 0:
            base = {k: 1 / (i + 1) for i,k in enumerate(incoming)}
            return sorted(incoming, key=lambda k: -(base[k] + (
                .5 * (1 + np.clip(qualifying[k], -3, 3) / 3) if k in qualifying else 0)))
        present = set(incoming)
        novel = sorted((k for k in qualifying if k not in present), key=lambda k: -qualifying[k])
        return (novel[:count] + incoming)[:25]

    def predict(specs):
        direct, candidates = generate(eval_specs(specs))
        if candidates is None:
            return direct, {}
        pred = model.predict(candidates[features])
        if not np.isfinite(pred).all():
            raise ValueError('Nonfinite holdout LightGBM predictions')
        return direct, dict(zip(candidates.ik14,pred))

    by_query = {k: g for k,g in pd.DataFrame(records).groupby('query_id')}
    needed = [('ALL_UNSEEN',set(keys)), ('NP_VT15',set(NP_KEYS)&keys)]
    if [len(cohort) for _,cohort in needed] != [338,238]:
        raise ValueError(f'Unexpected cohort sizes: {[(n,len(ids)) for n,ids in needed]}')
    evaluations = {}
    start = time.monotonic()
    for k in sorted(keys):
        if k not in by_query:
            evaluations[k] = {view: (0.,0.,[0.]*4,[np.nan]*4) for view in range(2)}
            continue
        frame = by_query[k]
        truth = identity(frame.true_smiles.iloc[0])[0]
        real, blind = spectra_cache[k]
        direct, pred = predict(real)
        bdirect, bpred = predict(blind) if blind else (0.,{})
        result = {}
        for view in range(2):
            slice_frame = frame
            if view:
                vt = frame[frame.in_vt]
                head = frame[frame.in_main & ~frame.in_vt].sort_values('base_rank').head(1)
                slice_frame = pd.concat([vt,head])
            incoming = list(dict.fromkeys(slice_frame.sort_values('base_rank').smiles.map(lambda s: identity(s)[0])))[:25]
            blind_in = list(dict.fromkeys(slice_frame.sort_values('blind_base_neural',ascending=False,kind='stable').smiles.map(lambda s: identity(s)[0])))[:25]
            rr = lambda ranking: 1./(ranking.index(truth)+1) if truth in ranking[:25] else 0.
            result[view] = (rr(incoming),rr(blind_in) if blind else np.nan,
                           [rr(merge(incoming,pred,direct,n)) for n in [0,1,3,5]],
                           [rr(merge(blind_in,bpred,bdirect,n)) if blind else np.nan for n in [0,1,3,5]])
        evaluations[k] = result
    elapsed = time.monotonic()-start
    rng = np.random.default_rng(54)
    for view,(cohort,ids) in enumerate(needed):
        base, _, real, blind = zip(*(evaluations[k][view] for k in sorted(ids)))
        base, real, blind = np.asarray(base),np.asarray(real),np.asarray(blind)
        boot_rows = rng.integers(len(base),size=(1000,len(base)))
        for i,count in enumerate([0,1,3,5]):
            rr = real[:,i]
            delta = rr-base
            lo, hi = np.quantile(delta[boot_rows].mean(1),[.025,.975])
            bm = np.nanmean(blind[:,i])
            print(f'M54_ANALOG15|cohort={cohort}|n={len(ids)}|k={count}|base_mrr25={base.mean():.6f}'
                  f'|agree_mrr25={real[:,0].mean():.6f}|insert_mrr25={rr.mean():.6f}'
                  f'|recall25_base={(base>0).mean():.6f}|recall25_insert={(rr>0).mean():.6f}'
                  f'|blind_mrr25={bm:.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}'
                  f'|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}|secs_per_query={elapsed/len(keys):.4f}',flush=True)

    # Refit on leave-one-molecule-out features from the same clean training population.
    full_parts = []
    for i in positions:
        _, candidates = generate(train_specs(i),frozenset([int(i)]))
        if candidates is not None:
            candidates['target'] = (candidates.ik14==groups[i]).astype(int)
            candidates['query'] = i
            full_parts.append(candidates[['query','target',*features]])
    fit(pd.concat(full_parts,ignore_index=True)).booster_.save_model(str(full_path))
    manifest = dict(features=features,holdout_overlap=0,training_structures=len(groups),
                    insertion_threshold=-1,refit_scope='all eligible non-holdout competition structures',files={})
    for p in (oof_path,full_path,WORK/'analog_oof_predictions.parquet'):
        with p.open('rb') as stream:
            manifest['files'][p.name] = dict(sha256=hashlib.file_digest(stream,'sha256').hexdigest(),bytes=p.stat().st_size)
    (WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))
