from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path('/kaggle/input')
def find(name,slug):
    matches=[p for p in root.rglob(name) if slug in p.parts]
    if len(matches)!=1:
        raise ValueError(f'{slug}/{name}: {matches}')
    return matches[0]
q2='casmi26-m76-q2-clean-ablation-gpu'
m76='casmi26-m76-live-k0-150-v3'
analog='casmi26-analog-n12-clean-refit'
raw=pd.read_parquet(find('m76_q2_raw_scores.parquet',q2))
cache=find('ground_truth.parquet',m76).parent
direct=json.loads((cache/'direct_lib_sim.json').read_text())
m1=pd.read_csv(cache/'m1_submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.str.split(';')
if len(raw)!=65039 or len(m1)!=150:
    raise RuntimeError('Unexpected source cache version')
phys=raw.loc[raw.view.eq('spectrum') & ~raw.blind].copy()
for channel,frame in phys.groupby('channel'):
    rich=frame.n_peaks_strong.ge(5).groupby(frame.query_id).transform('any')
    weights=np.where(rich & frame.n_peaks_strong.lt(5),.25,1.)
    def pool(col,weighted):
        f=frame.loc[frame[col].notna()].copy()
        f['w']=weights[frame[col].notna()] if weighted else 1.
        f['wx']=f[col]*f.w
        g=f.groupby(['query_id','smiles'])[['wx','w']].sum()
        return g.wx/g.w
    base=pool('native',False)
    sparse=pool('native',True)
    changed=abs(sparse-base)>1e-12
    entropy=pool('entropy',False)
    changed_entropy=abs(entropy-base)>1e-12
    print(f'M76_POOL_CHANGE|channel={channel}|candidate_groups={len(base)}|sparse_changed={changed.sum()}|sparse_queries={changed[changed].index.get_level_values(0).nunique()}|entropy_changed={changed_entropy.sum()}|entropy_queries={changed_entropy[changed_entropy].index.get_level_values(0).nunique()}',flush=True)

covered=set(phys.loc[phys.channel.isin(['iceberg','glacier'])&phys.native.notna(),'query_id'])
neural=raw.loc[raw.view.eq('all') & ~raw.blind].pivot(index=['query_id','smiles'],columns='channel',values='native')
eligible=[q for q in m1.index if q in direct and direct[q]<.80 and q not in covered]
checked=[]
for q in eligible:
    if q not in neural.index.get_level_values(0) or not m1[q]:continue
    data=neural.loc[q].reindex(m1[q]).astype(float)
    z=(data-data.mean())/data.std(ddof=0).replace(0,np.nan)
    margins=(z-z.iloc[0]).iloc[1:]
    strict=margins.gt(0).all(axis=1)
    checked.append((bool(strict.any()),bool((strict & margins.ge(.15).all(axis=1)).any())))
print(f'M76_NOICEGL_FUNNEL|lt80_no_icegl={len(eligible)}|has_same_formula_challenger=NA|unanimous_4of4_gt0_upper={sum(a for a,b in checked)}|unanimous_4of4_ge015_upper={sum(b for a,b in checked)}',flush=True)
print('M76_REPLAY_STATUS|exact=unavailable|reason=mounted_outputs_lack_complete_candidate_identity_formula_and_pinned_gl_fuse',flush=True)

paths=[p for p in root.rglob('analog_manifest.json') if analog in p.parts]
if len(paths)!=1:raise ValueError(paths)
files=sorted(str(p.relative_to(paths[0].parent)) for p in paths[0].parent.rglob('*')
             if p.is_file() and p.suffix in {'.parquet','.csv','.json','.txt'})
print('ANALOG_OUTPUTS|'+json.dumps(files),flush=True)
oof=pd.read_parquet(paths[0].with_name('analog_oof_predictions.parquet'),columns=['n','blind','oof'])
def quantiles(name,values):
    values=np.asarray(values,dtype=float)
    values=values[np.isfinite(values)]
    if not len(values):return
    quants=np.quantile(values,[0,.10,.50,.90,.95,.99,1])
    out='|'.join(f'{k}={v:.6f}' for k,v in zip(('min','p10','p50','p90','p95','p99','max'),quants))
    out+='|'+ '|'.join(f'ge_{x:.1f}={(values>=x).sum()}' for x in (-3,-2,-1.5,-1,-.5,0))
    print(f'ANALOG_QUANTILES|cohort={name}|n={len(values)}|'+out,flush=True)
for (k,blind),frame in oof.groupby(['n','blind']):
    quantiles(f'N{k}_'+('blind' if blind else 'real'),frame.oof)
if not any('m76' in f.lower() and f.endswith(('.parquet','.csv')) for f in files):
    print('ANALOG_SCALE=M76_PREDS_NOT_SAVED',flush=True)
