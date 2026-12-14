np_slug='casmi26-np234-timstof-cache-gpu'
specs=[
 ('NP234',np_slug,np_slug,'np234_timstof_raw_scores.parquet',234,114943,
  'a1e246787f558fa4c34dfd3d358cd880c1225b588629393eb219c52792605052'),
 ('M76','casmi26-m76-live-k0-150-v3','casmi26-m76-q2-clean-ablation-gpu',
  'm76_q2_raw_scores.parquet',150,65039,
  '50cc5569e9b304d4863f1286d424b8c4e0d234bc99967bd95e736392b77fd959')]
def data_maps(raw):
    neural=defaultdict(dict); physics=defaultdict(list); rich=set()
    for r in raw.itertuples(index=False):
        if r.view not in ('all','spectrum') or pd.isna(r.native) or not isfinite(r.native):continue
        k=(str(r.query_id),bool(r.blind),r.channel)
        if r.view=='all' and r.channel in NET:
            neural[k][r.smiles]=float(r.native)
        elif r.view=='spectrum' and r.channel in PHYS:
            strong=r.n_peaks_strong>=5
            if strong:rich.add(k)
            physics[k,r.smiles].append((float(r.native),strong))
    sparse=defaultdict(dict); dense=defaultdict(dict)
    for (k,s),vals in physics.items():
        w=[1. if strong or k not in rich else .25 for u,strong in vals]
        sparse[k][s]=sum(t*u for t,(u,_) in zip(w,vals))/sum(w)
        dense[k][s]=fmean(u for u,_ in vals)
    def produce(q,b,order):
        d={c:{s:x for s,x in (neural if c in NET else sparse)[q,b,c].items() if s in order} for c in NET+PHYS}
        return d,{s:x for s,x in dense[q,b,'fiora'].items() if s in order}
    return produce

STATE={}
ORIGINAL_K2={}
LIB_GATE={}

def replay(tag,slug,rslug,filename,n,nr,sha):
    cache=one('ground_truth.parquet',slug).parent
    path=one(filename,rslug)
    h=digest(path); print(tag,'raw cache',h)
    if h!=sha:raise ValueError('Raw score SHA differs from tracker. Check mount versions.')
    raw=pd.read_parquet(path)
    assert len(raw)==nr
    make=data_maps(raw)
    def read(which):
        f=pd.read_csv(cache/(which+'_submission.csv'),dtype=str,keep_default_na=False)
        return f.set_index('molecule_id',verify_integrity=True).smiles.map(lambda s:s.split(';')[:25]).to_dict()
    m1,k2=read('m1'),read('k2')
    gt=pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id',verify_integrity=True)
    keys={str(q):identity(sm) for q,sm in gt.true_smiles.items()}
    assert len(keys)==len(set(keys.values()))==n and None not in keys and set(m1)==set(k2)==set(keys)
    direct=json.loads((cache/'direct_lib_sim.json').read_text())
    ev=pd.read_parquet(cache/'pre_vt_state/frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
    lib=ev.groupby('molecule_id').library_max.max().to_dict()
    obs=pd.read_parquet(cache/'test.parquet')
    pairs=set(raw.loc[raw.blind.eq(True),'query_id'].astype(str))
    assert len(pairs)==(107 if tag=='NP234' else 64)
    counts=Counter(); results=[]
    for q,g in obs.groupby('molecule_id'):
        q=str(q); pol=set(g.ionization_mode.astype(str).str.lower())
        has_pos=g.adduct.astype(str).str.endswith('+').any()
        neg=pol=={'negative'}; mixed=pol=={'positive','negative'}
        sim=direct.get(q); lm=lib.get(q,0.)
        if Counter(m1[q])!=Counter(k2[q]):raise ValueError(f'Pool changed at {q}. Rescore missing candidates first.')
        counts['order_diff']+=m1[q]!=k2[q]; counts['head_diff']+=identity(m1[q][0])!=identity(k2[q][0])
        for b in ([False,True] if q in pairs else [False]):
            all_scores,dense=make(q,b,m1[q])
            h=keep1(m1[q],all_scores,lm)
            if tag=='M76' and eligible(sim):h=m76_delta(h,dense,all_scores['fiora'])
            hist=fuse(h,all_scores,sim,neg)
            # Isolate input order, M76 delta and channel availability, in this order.
            start=keep1(k2[q],all_scores,lm)
            h2=m76_delta(start,dense,all_scores['fiora']) if tag=='M76' and eligible(sim) else start
            k2only=fuse(h2,all_scores,sim,neg)
            nodouble=fuse(start,all_scores,sim,neg)
            masked={**all_scores,'fiora':{} if has_pos else all_scores['fiora']}
            masked_rank=fuse(start,masked,sim,neg)
            active=eligible(sim) and lm<.825 and all(masked[c] for c in NET)
            # Legacy KEEP1 can still change the protected tail in the archive.
            ref=masked_rank if active else (start if sim is not None and isfinite(sim) and sim>=.80 else k2[q])
            ORIGINAL_K2[tag,q,b]=k2[q]
            LIB_GATE[tag,q,b]=lm
            STATE[tag,q,b]=(start,ref,masked,sim,neg,keys[q],active)
            arms={'history':hist,'K2_input':k2only,'remove_delta':nodouble,
                  'mask_mixed':masked_rank,'proxy':ref,'compact':compact(ref)}
            arms['single_pass']=fuse(k2[q],masked,sim,neg) if active else ref
            arms['two_formula']=fuse(start,masked,sim,neg,soft=True) if active else ref
            arms['mixed_all']=nodouble if active and mixed else ref
            arms['mixed_pair']=both_polarities(ref,all_scores,sim,mixed) if active else ref
            arms['family_pair']=family_pair(ref,masked,sim) if active else ref
            if not b:
                counts['mixed_FIORA_available']+=bool(mixed and all_scores['fiora'])
                counts['mixed_FIORA_eligible']+=bool(mixed and all_scores['fiora'] and active)
                counts['two_formula_eligible']+=bool(active and len(set(map(formula,start)))==2)
                counts['dup_rows']+=len(ref)!=len(arms['compact'])
            rec=dict(panel=tag,q=q,key=keys[q],blind=b,polarity='/'.join(sorted(pol)),sim=sim,
                     spectra=len(g),instrument='/'.join(sorted(set(g.instrument_type.astype(str)))),
                     k2_m1_changed=m1[q]!=k2[q],fiora=bool(all_scores['fiora']),active=active,
                     duplicate_slots=len(ref)-len(arms['compact']))
            for arm,x in arms.items():
                if arm!='compact':assert Counter(x)==Counter(ref)
                rec[arm]=rr(x,keys[q]);rec[arm+'_head']=identity(x[0])
                rec[arm+'_order']=' '.join(map(identity,x))
            assert rec['compact']>=rec['proxy']
            for arm in ('single_pass','two_formula','mixed_all','mixed_pair','family_pair'):
                if not eligible(sim):assert arms[arm]==ref
            results.append(rec)
    print(tag,dict(counts))
    return pd.DataFrame(results)

df=pd.concat([replay(*args) for args in specs],ignore_index=True)
assert not df.duplicated(['panel','key','blind']).any()
npkeys=set(df[df.panel=='NP234'].key)
df['cohort']=np.where(df.panel=='NP234','NP234',np.where(df.key.isin(npkeys),'overlap','M76_disjoint'))
real=df[~df.blind]
assert len(real)==384 and (real.cohort=='overlap').sum()==49
# Optional exact natural-product slice, using the archive's key definitions.
# No fallback to guessing membership when the products are absent.
df['natural_slice']=False
def natural_subsets():
    p=one('ground_truth.parquet',specs[1][1]).parent/'train.parquet'
    if not p.is_file():return
    labs=pd.read_parquet(p,columns=['inchikey14','ingest_lib'])
    natural=set(labs.loc[labs.ingest_lib=='enveda-np-examples','inchikey14'])
    for p in root.rglob('pool_meta.parquet'):
        tab=pd.read_parquet(p,columns=['key','src'])
        natural.update(tab.loc[tab.src>=2,'key'])
    for p in root.rglob('natural_products.parquet'):
        tab=pd.read_parquet(p)
        for col in ('ik14','scorer_key'):
            if col in tab:natural.update(tab[col].dropna())
    sel=(df.panel=='M76')&df.key.isin(natural)
    t=df[sel&~df.blind];d=t[t.cohort=='M76_disjoint']
    if (len(t),len(d))!=(123,75) or abs(t.history.mean()-.778172704)>1e-7 or abs(d.history.mean()-.803877493)>1e-7:
        print('NP123 membership or parity unresolved. Omit optional NP slices.',len(t),len(d))
        return
    df.loc[sel,'natural_slice']=True
try:
    natural_subsets()
except (ValueError,OSError,KeyError) as err:
    print('Optional NP123 inputs unavailable',str(err)[:300])
print('M76 natural rows verified by counts and aggregate checks',int((df.natural_slice&~df.blind).sum()))

df.to_csv('casmi_query_audit.csv',index=False)
parity=True
for name,subset,expected in [('NP234',real[real.panel=='NP234'],.922845803),
                             ('M76',real[real.panel=='M76'],.702331247),
                             ('M76_disjoint',real[real.cohort=='M76_disjoint'],.682428281)]:
    v=subset.history.mean()
    print('Historical replay',name,len(subset),round(v,9),'expected',expected)
    parity &= abs(v-expected)<1e-7
if not parity:raise ValueError('Historical aggregate mismatch. Inspect query audit and V13 source before interpreting any arms.')
