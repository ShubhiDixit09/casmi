"""M76 panel and mask helpers. Chemistry canonicalization is injected on Kaggle."""
from pathlib import Path


def select_panel(molecules, holdout, np_keys):
    """Select from unique canonical, multispectrum molecules with an audited isomer flag."""
    import pandas as pd

    if len(holdout) != 750:
        raise ValueError('Expected exactly 750 canonical holdout keys')
    required = {'key', 'adduct', 'n_spectra', 'has_isomers'}
    if not required <= set(molecules):
        raise ValueError(f'Missing panel columns {required-set(molecules)}')
    data = molecules.loc[molecules.n_spectra.ge(2)].sort_values(
        ['key','adduct'],kind='stable')
    masked = data[data.key.isin(holdout)]
    seen = data[~data.key.isin(holdout)]
    positive = masked[masked.adduct.eq('[M+H]+')]
    isomers = positive[positive.has_isomers.eq(True)]
    sparse = positive[positive.has_isomers.eq(False)]
    selected, used = [], set()

    def take(pool, n, regime):
        pool = pool[~pool.key.isin(used)].drop_duplicates('key').head(n).copy()
        if len(pool) != n:
            raise ValueError(f'{regime}: {len(pool)} eligible, expected {n}')
        pool['regime'] = regime
        selected.append(pool)
        used.update(pool.key)

    take(seen,60,'Regime_A_seen80')
    take(isomers[isomers.key.isin(np_keys)],65,'Regime_B_iso_lt80')
    take(isomers[~isomers.key.isin(np_keys)],65,'Regime_B_iso_lt80')
    take(sparse,30,'Regime_C_uncov_pos')
    take(masked[masked.adduct.eq('[M-H]-')],30,'Regime_C_neg')
    return pd.concat(selected,ignore_index=True)


def mask_parquet(source, destination, *, smiles_column, canonicalize, holdout, seen=()):
    """Strictly mask an identified tabular spectral source, preserving its schema."""
    import os
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(holdout) != 750 or set(seen) & holdout:
        raise ValueError('Invalid mask or seen controls')
    original = pq.ParquetFile(source)
    schema = original.schema_arrow
    if smiles_column not in schema.names:
        raise ValueError(f'Cannot audit {source}: missing structure column {smiles_column}')
    path = Path(destination)
    temporary = path.with_suffix('.part')
    retained_seen = set()
    removed = retained = unidentified = 0
    with pq.ParquetWriter(temporary,schema) as writer:
        for rows in original.iter_batches(batch_size=32768):
            keys = [canonicalize(s) if isinstance(s,str) else None
                    for s in rows.column(schema.get_field_index(smiles_column)).to_pylist()]
            include = [key is not None and key not in holdout for key in keys]
            retained_seen.update(key for key,ok in zip(keys,include) if ok and key in seen)
            removed += sum(key in holdout for key in keys)
            unidentified += sum(key is None for key in keys)
            retained += sum(include)
            writer.write_batch(rows.filter(pa.array(include,type=pa.bool_())))
    if set(seen)-retained_seen:
        temporary.unlink(missing_ok=True)
        raise ValueError(f'{source}: seen controls missing after masking')
    overlap = 0
    for batch in pq.ParquetFile(temporary).iter_batches(columns=[smiles_column]):
        overlap += sum(canonicalize(s) in holdout for s in batch.column(0).to_pylist())
    if overlap:
        temporary.unlink(missing_ok=True)
        raise ValueError(f'{source}: {overlap} masked rows remain')
    os.replace(temporary,path)
    return dict(retained=retained,removed=removed,unidentified=unidentified,
                overlap=overlap,seen_present=len(retained_seen))


def export_queries(rows, panel, test_reference, destination):
    """Project unlabeled raw spectra to the mounted test schema and aligned ID CSV."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd

    dest = Path(destination)
    dest.mkdir(parents=True,exist_ok=True)
    schema = pq.read_schema(test_reference)
    if not {'key','adduct','molecule_id','true_smiles'} <= set(panel):
        raise ValueError('Panel rows lack labels or generated query IDs')
    if panel.molecule_id.duplicated().any() or len(panel)!=250:
        raise ValueError('Expected 250 unique query IDs')
    selected = rows.drop(columns=['molecule_id'],errors='ignore').merge(
        panel[['key','adduct','molecule_id']],on=['key','adduct'],validate='many_to_one')
    if 'spectrum_id' in schema.names and 'spectrum_id' not in selected:
        dtype = schema.field('spectrum_id').type
        if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
            selected['spectrum_id'] = [f'm76_spectrum_{i:08d}' for i in range(len(selected))]
        elif pa.types.is_integer(dtype):
            selected['spectrum_id'] = range(len(selected))
        else:
            raise ValueError(f'Unsupported spectrum_id dtype: {dtype}')
    absent = set(schema.names)-set(selected)
    if absent:
        raise ValueError(f'Cannot project test schema, missing {sorted(absent)}')
    counts = selected.groupby('molecule_id').size()
    if set(counts.index)!=set(panel.molecule_id) or counts.lt(2).any():
        raise ValueError('Panel must retain at least two spectra per query')
    pq.write_table(pa.Table.from_pandas(selected[schema.names],schema=schema,
                                      preserve_index=False),dest/'test.parquet')
    pd.DataFrame({'molecule_id':panel.molecule_id,'smiles':''}).to_csv(
        dest/'sample_submission.csv',index=False)
    panel[['molecule_id','regime','true_smiles','key']].rename(
        columns={'molecule_id':'query_id'}).to_parquet(dest/'ground_truth.parquet',index=False)


def mask_extlib(source, destination, canonicalize, holdout):
    """Filter ExtLib metadata and its position-aligned spectra and masses together."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(holdout) != 750:
        raise ValueError('ExtLib requires all 750 canonical holdout keys')
    source, destination = Path(source), Path(destination)
    meta = pq.read_table(source/'ext_meta.parquet')
    if 'normalized_smiles' not in meta.column_names:
        raise ValueError('ExtLib has no auditable normalized_smiles column')
    mz, intensity = (np.load(source/name,mmap_mode='r') for name in ('ext_mz.npy','ext_in.npy'))
    if len(meta)!=len(mz) or mz.shape!=intensity.shape:
        raise ValueError('ExtLib metadata and spectra are misaligned')
    mass_path = source/'ext_mass.parquet'
    mass = pq.read_table(mass_path) if mass_path.is_file() else None
    if mass is not None and len(mass)!=len(meta):
        raise ValueError('ExtLib metadata and mass rows are misaligned')
    structures = meta['normalized_smiles'].to_pylist()
    by_smiles = {s: canonicalize(s) for s in dict.fromkeys(structures) if isinstance(s,str)}
    keys = [by_smiles.get(s) for s in structures]
    keep = np.array([k is not None and k not in holdout for k in keys])
    indices = np.flatnonzero(keep)
    destination.mkdir(parents=True,exist_ok=False)
    # Arrow take and NPY writes use the same positional index.
    pq.write_table(meta.take(pa.array(indices)).replace_schema_metadata(None),
                   destination/'ext_meta.parquet')
    if mass is not None:
        pq.write_table(mass.take(pa.array(indices)).replace_schema_metadata(None),
                       destination/'ext_mass.parquet')
    for name, arr in [('ext_mz.npy',mz),('ext_in.npy',intensity)]:
        out = np.lib.format.open_memmap(destination/name,mode='w+',dtype=arr.dtype,
                                       shape=(len(indices), *arr.shape[1:]))
        for i in range(0,len(indices),16384):
            out[i:i+16384]=arr[indices[i:i+16384]]
        out.flush()
        del out
    written = pq.read_table(destination/'ext_meta.parquet',columns=['normalized_smiles'])
    overlap = sum(canonicalize(s) in holdout for s in written['normalized_smiles'].to_pylist())
    if overlap or len(written)!=len(indices):
        raise ValueError(f'ExtLib write audit failed: overlap={overlap}')
    return dict(overlap=overlap,retained=len(indices),removed=len(keys)-len(indices))


def mask_vt_pid(source, destination, allowed_parent_ids, blocked_parent_ids):
    """Disable masked and unauditable parents without shifting the VT row index."""
    import numpy as np

    allowed = np.asarray(sorted(set(allowed_parent_ids)),dtype=np.int64)
    blocked = np.asarray(sorted(set(blocked_parent_ids)),dtype=np.int64)
    if np.intersect1d(allowed,blocked).size:
        raise ValueError('Conflicting VT parent identities')
    original = np.load(source,mmap_mode='r')
    if original.ndim!=1 or original.dtype.kind not in 'iu':
        raise ValueError('Expected a flat integer VT parent lookup')
    destination = Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    result = np.lib.format.open_memmap(destination,mode='w+',dtype=np.int64,shape=original.shape)
    for i in range(0,len(original),1_000_000):
        values = original[i:i+1_000_000].astype(np.int64,copy=False)
        result[i:i+len(values)] = np.where(np.isin(values,allowed),values,-1)
    result.flush()
    del result
    written = np.load(destination,mmap_mode='r')
    retained = overlap = 0
    for i in range(0,len(written),1_000_000):
        chunk = written[i:i+1_000_000]
        overlap += int(np.isin(chunk,blocked).sum())
        retained += int((chunk>=0).sum())
    if overlap or written.shape!=original.shape:
        raise ValueError(f'VT parent write audit failed: overlap={overlap}')
    return dict(overlap=overlap,retained=retained)


def audited_parent_ids(pool_meta, train_structs, canonicalize, holdout):
    """Resolve PID to canonical training identity before masking the VT array."""
    import pandas as pd

    if len(holdout)!=750:
        raise ValueError('VT parent audit requires all 750 canonical holdout keys')
    pool = pd.read_parquet(pool_meta,columns=['pid','train_sid'])
    structures = pd.read_parquet(train_structs)
    smicol = next((c for c in ('normalized_smiles','smiles','canonical_smiles')
                   if c in structures),None)
    if smicol is None:
        raise ValueError('train_structs lacks a structure column for canonical parent audit')
    refs = pool.loc[pool.train_sid.notna() & pool.train_sid.ge(0),['pid','train_sid']]
    resolved = refs.merge(structures[['sid',smicol]],left_on='train_sid',right_on='sid',
                          how='left',validate='many_to_one')
    if resolved.pid.duplicated().any():
        raise ValueError('Ambiguous VT PID to structure mapping')
    keys = resolved[smicol].map(lambda s:canonicalize(s) if isinstance(s,str) else None)
    blocked = set(resolved.loc[keys.isin(holdout),'pid'].astype(int))
    allowed = set(resolved.loc[keys.notna() & ~keys.isin(holdout),'pid'].astype(int))
    return allowed,blocked


def make_formula_mask_key(holdout_smiles, seen_smiles, parse, formula, canonicalize):
    from functools import lru_cache
    refs = [parse(s) for s in sorted(set(holdout_smiles))]
    if not refs or any(mol is None for mol in refs):
        raise ValueError('Cannot establish verified formula mask references')
    formulas = {formula(mol) for mol in refs}
    seen = {s: canonicalize(s) for s in set(seen_smiles)}

    @lru_cache(maxsize=None)
    def partition(s):
        mol = parse(s)
        if mol is None:
            return None, False
        return True, formula(mol) in formulas

    @lru_cache(maxsize=None)
    def mask_key(s):
        if s in seen:
            return seen[s]
        parsed, matches = partition(s)
        if not parsed:
            return None
        return canonicalize(s) if matches else 'OUTSIDE_MASK_FORMULA'

    return mask_key, formulas, partition


M76_ADDUCTS = (
    '[M+H]+','[M+NH4]+','[M-H2O+H]+','[M-2H2O+H]+','[M+Na]+','[M+K]+',
    '[M-H]-','[M-H2O-H]-','[M+CH2O2-H]-','[M+Cl]-',
)


def select_test_matched_panel(molecules, holdout, np_keys):
    """Choose unique canonical identities and preserve the realized C polarity."""
    import pandas as pd

    if len(holdout) != 750:
        raise ValueError('Expected 750 canonical holdout identities')
    eligible = molecules[molecules.adduct.isin(M76_ADDUCTS)].sort_values(
        ['key', 'adduct', 'normalized_smiles'], kind='stable')
    held = eligible[eligible.key.isin(holdout)]
    positive = held[held.adduct.eq('[M+H]+')]
    isomers = positive[positive.has_isomers.eq(True)]
    sparse = positive[positive.has_isomers.eq(False)]
    negative = held[held.adduct.eq('[M-H]-')]
    picked, used = [], set()

    def take(rows, count, label, *, strict=True):
        rows = rows[~rows.key.isin(used)].drop_duplicates('key').head(count).copy()
        if strict and len(rows) != count:
            raise ValueError(f'{label}: need {count}, found {len(rows)}')
        rows['regime'] = label
        picked.append(rows)
        used.update(rows.key)
        return len(rows)

    take(eligible[~eligible.key.isin(holdout)],80,'Regime_A_seen80')
    take(isomers[isomers.key.isin(np_keys)],110,'Regime_B_iso_lt80')
    take(isomers[~isomers.key.isin(np_keys)],110,'Regime_B_iso_lt80')
    pos = take(sparse,50,'Regime_C_uncov_pos',strict=False)
    neg = take(negative,50,'Regime_C_neg',strict=False)
    left = 100-pos-neg
    if left:
        left -= take(sparse,left,'Regime_C_uncov_pos',strict=False)
    if left:
        take(negative,left,'Regime_C_neg')
    return pd.concat(picked,ignore_index=True)


def match_spectrum_counts(spectra, panel, reference):
    """Select spectra without inspecting peak values."""
    import numpy as np
    import pandas as pd

    observed = reference.groupby('molecule_id').size().clip(1,16).sort_values().to_numpy()
    if not len(observed):
        raise ValueError('Empty test spectrum histogram')
    rng = np.random.default_rng(816)
    targets = observed[np.minimum(((np.arange(len(panel))+.5)*len(observed)/len(panel)).astype(int),len(observed)-1)]
    targets = rng.permutation(targets)
    groups = dict(tuple(spectra[spectra.adduct.isin(M76_ADDUCTS)].groupby('key',sort=False)))
    selected = []
    for row, target in zip(panel.itertuples(index=False),targets):
        g = groups[row.key].reset_index(drop=True)
        ce = pd.to_numeric(g.collision_energy_ev,errors='coerce').to_numpy(dtype=float)
        instrument = g['instrument_type'] if 'instrument_type' in g else pd.Series('',index=g.index)
        prefer = instrument.astype(str).str.contains('timsTOF|Q.?TOF',case=False,regex=True)
        sign = g.adduct.str[-1]
        primary = np.flatnonzero(g.adduct.eq(row.adduct))
        if not len(primary):
            raise ValueError(f'Missing selected query adduct for {row.key}')
        first = min(primary,key=lambda i:(not prefer[i],i))
        chosen = [first]
        while len(chosen)<min(int(target),len(g)):
            remaining = [i for i in range(len(g)) if i not in chosen]
            used_signs = set(sign.iloc[chosen])
            known = [ce[i] for i in chosen if np.isfinite(ce[i])]
            def priority(i):
                separation = min((abs(ce[i]-x) for x in known),default=0.) if np.isfinite(ce[i]) else -1.
                return sign.iloc[i] not in used_signs, bool(prefer[i]), separation, -i
            chosen.append(max(remaining,key=priority))
        selected.append(g.iloc[chosen].assign(molecule_id=row.molecule_id))
    return pd.concat(selected,ignore_index=True)
