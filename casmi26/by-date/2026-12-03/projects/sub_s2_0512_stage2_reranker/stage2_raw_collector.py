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

def predict_order(h, transform, models, *, protect_high=True):
    old=h.smiles.tolist()
    if protect_high and float(h.direct_lib_sim.iloc[0])>=.90:
        return old
    x=transform(h)
    ranks=[]
    for pair in models:
        for model in pair:
            z=np.asarray(model.predict(x),dtype=float)
            if z.shape!=(len(h),) or not np.isfinite(z).all():
                raise ValueError('Invalid live Stage-2 prediction')
            ranks.append(pd.Series(z).rank(pct=True).to_numpy())
    if len(ranks)!=10:
        raise ValueError('Expected all ten Stage-2 model outputs')
    order=[old[i] for i in np.argsort(-np.mean(ranks,axis=0),kind='stable')]
    if set(order)!=set(old) or len(order)>25 or any(not s or ';' in s for s in order):
        raise ValueError('Invalid Stage-2 CSV formatting')
    return order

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
