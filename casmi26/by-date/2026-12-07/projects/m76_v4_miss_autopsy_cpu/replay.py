import time
from collections import Counter

started = time.monotonic()
truth = pd.read_parquet(cache/'ground_truth.parquet').assign(query_id=lambda x: x.query_id.astype(str)).set_index('query_id', verify_integrity=True)
ids = list(truth.index)
direct = json.loads((cache/'direct_lib_sim.json').read_text())
spectra = pd.read_parquet(cache/'test.parquet')
obs = {str(q): g for q, g in spectra.groupby('molecule_id')}
def load_rank(name):
    frame = pd.read_csv(cache/f'{name}_submission.csv', dtype=str, keep_default_na=False)
    return frame.set_index('molecule_id', verify_integrity=True).smiles.str.split(';').to_dict()
k0, k2, m1 = (load_rank(name) for name in ('k0','k2','m1'))
if len(ids) != 150 or any(set(ids) != set(rows) for rows in (obs,k0,k2,m1)):
    raise ValueError('Unexpected cache query alignment')
target = {q: canonical(s) for q,s in truth.true_smiles.items()}
if not all(target.values()):
    raise ValueError('Malformed ground truth identity')
@lru_cache(None)
def formula(s):
    mol = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None

def rank(q, smiles):
    unique = list(dict.fromkeys(k for s in smiles if s and (k := canonical(s))))
    return unique.index(target[q])+1 if target[q] in unique else None

def rr(q, smiles):
    r = rank(q,smiles[:25])
    return 1/r if r else 0.

def read_json(path):
    return json.loads((cache/path).read_text())

pools = {
    'prevt_engine2': read_json('pre_vt_state/eng_lists.json'),
    'vt': read_json('k2_live_state/vt_lists.json'),
}
def candidates(record):
    if isinstance(record, dict):
        record = next((record[k] for k in ('smiles','candidates','list') if k in record), None)
    if not isinstance(record,list) or not all(isinstance(s,str) for s in record):
        raise ValueError(f'Unknown candidate state schema: {str(record)[:160]}')
    return record

base = np.array([rr(q,m1[q]) for q in ids])
misses = [q for q,v in zip(ids,base) if v==0]
if len(misses)!=20:
    raise ValueError(f'Expected 20 M1 misses, got {len(misses)}')
details=[]
counts=Counter()
for q in misses:
    g=obs[q]
    adducts=sorted(set(g.adduct.dropna().astype(str)))
    instruments=sorted(set(g.instrument_type.dropna().astype(str)))
    n_peaks=max((len(v) for v in g.ms2_mzs if v is not None), default=0)
    true_formula=formula(truth.at[q,'true_smiles'])
    formula_hit=bool(true_formula and any(formula(s)==true_formula for s in m1[q][:25] if s))
    pool_ranks={f'{name}_rank': rank(q,candidates(rows[q])) if q in rows else None for name,rows in pools.items()}
    pool_ranks['k2_rank']=rank(q,k2[q])
    prev=pool_ranks['prevt_engine2_rank']
    classification=('IN_PREVT_OUTSIDE25' if prev and prev>25 else
                    'IN_SAVED_POOL' if any(pool_ranks.values()) else 'ABSENT_FROM_SAVED_POOLS')
    counts.update({'in_prevt_gt25':bool(prev and prev>25),'same_formula_in_top25':formula_hit,
                   'formula_miss':not formula_hit,'neg_mode':any(a.endswith('-') for a in adducts),
                   'sparse_lt5peaks':n_peaks<5,'timstof':any('timstof' in i.casefold() for i in instruments)})
    mass=rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(truth.at[q,'true_smiles']))
    offsets={'[M+H]+':1.0072764666,'[M-H]-':-1.0072764666}
    ppm=[1e6*(mz/(mass+offsets[a])-1) for a,mz in zip(g.adduct,g.precursor_mz)
         if a in offsets and np.isfinite(mz)]
    item=dict(molecule_id=q,regime=truth.at[q,'regime'],n_spectra=len(g),adducts=adducts,
              instrument=instruments,direct_lib_sim=direct.get(q),n_peaks_max=n_peaks,**pool_ranks,
              pool=classification,formula='SAME_FORMULA_HIT' if formula_hit else 'FORMULA_MISS',
              true_formula=true_formula,median_signed_ppm=float(np.median(ppm)) if ppm else None)
    details.append(item)
    print('MISS_ROW|'+json.dumps(item),flush=True)
print('MISS_SUMMARY|total=20'+''.join(f'|{k}={v}' for k,v in counts.items()),flush=True)
pd.DataFrame(details).to_csv('/kaggle/working/m76_miss_details.csv',index=False)

fiora={}
for filename in ('s2_fiora_raw_vt.json','s2_fiora_raw_tail.json'):
    for q,rows in read_json('p2_capture/'+filename).items():
        scores=fiora.setdefault(q,{})
        for s,value in rows.items():
            if value['covered'] and np.isfinite(value['cosine']):
                scores[s]=float(value['cosine'])
eligible={q for q,g in obs.items() if g.adduct.eq('[M-H]-').any()}
cneg=truth.regime.eq('Regime_C_neg').to_numpy()
low=np.array([q in direct and direct[q]<.80 for q in ids])
draws=np.random.default_rng(76).integers(len(ids),size=(1000,len(ids)))
print(f'M76_FIORA_UNLOCK|arm=M1|MRR25={base.mean():.6f}|C_neg={base[cneg].mean():.6f}|live_lt80={base[low].mean():.6f}',flush=True)
for gate in (.80,.70):
    matches={}
    for q in eligible:
        if q not in direct or not direct[q]<gate:
            continue
        scores=fiora.get(q,{})
        keyed={}
        for s,v in scores.items():
            if k:=canonical(s):
                keyed[k]=max(v,keyed.get(k,-math.inf))
        raw=[scores.get(s,keyed.get(canonical(s))) if s else None for s in m1[q][:25]]
        if sum(x is not None for x in raw)>=2:
            matches[q]=raw
    for weight in (.25,.40,.60,.80):
        rows=dict(m1)
        for q,raw in matches.items():
            row=m1[q][:25]
            prior=np.array(zscores([1/(i+1) for i in range(len(row))]))
            fused=prior+weight*np.array(zscores(raw))
            rows[q]=[row[i] for i in sorted(range(len(row)),key=lambda i:(-fused[i],i))]
        vals=np.array([rr(q,rows[q]) for q in ids])
        delta=vals-base
        lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
        flips=sum(canonical(rows[q][0])!=canonical(m1[q][0]) for q in matches)
        print(f'M76_FIORA_UNLOCK|gate={gate:.2f}|w={weight:.2f}|covered={len(matches)}|MRR25={vals.mean():.6f}|C_neg={vals[cneg].mean():.6f}|live_lt80={vals[low].mean():.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|top1_flips={flips}|lo={lo:.6f}|hi={hi:.6f}',flush=True)
print(f'M76_MISS_DONE|secs={time.monotonic()-started:.2f}',flush=True)
