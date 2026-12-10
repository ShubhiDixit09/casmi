import json
from pathlib import Path

p=Path('casmi26_gold/np234_m76_unlock_lab_cpu/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][0]['source'])
s=s.replace("cohorts={'NP234':panels['NP234']['ids'],'M76':panels['M76']['np_ids']}",
            "cohorts={'NP234':panels['NP234']['ids'],'M76':panels['M76']['np_ids']}")
s=s.replace("    for p,qs in cohorts.items():\n        for q in qs:", "    for p,qs in [('NP234',cohorts['NP234'])]:\n        for q in qs:",1)
a=s.index("    transfer=[k for k in np_rows")
b=s.index("    def swap(",a)
s=s[:a]+'''    models={'joint_C0.05':{}}
    for f in range(10):
        w=fit([k for k in np_rows if groups[keys[k]]!=f],None,.05)
        for negative in (False,True):models['joint_C0.05'][f,negative]=w
'''+s[b:]
a=s.index('    refs={}\n',s.index('def lab'))
b=s.index('\nfrom math import isfinite',a)
s=s[:a]+'''    p='NP234'
    d=panels[p]
    config=('sqrt',2.,.8,False,.30,.80,'none',0.,.70,False,'meanmax',None)
    predictions={q:predict('joint_C0.05',p,q,False,config) for q in cohorts[p]}
    mrr=fmean(reciprocal(row,keys[p,q],identity) for q,row in predictions.items())
    print(f'NP234_Q4_PARITY|mrr={mrr:.9f}|expected=.922387927',flush=True)
    if abs(mrr-.922387927)>=1e-6:raise RuntimeError('Q4 recall audit parity failed')
    vt=json.loads((np_cache/'vt_lists.json').read_text())
    before=pd.read_csv(np_cache/'submission_before_vt.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.to_dict()
    truth_smiles=pd.read_parquet(np_cache/'ground_truth.parquet').set_index('query_id').true_smiles.to_dict()
    from collections import Counter
    cnt=Counter();gaps=Counter();ceiling=defaultdict(Counter)
    lens=[min(50,len(vt.get(q,{}).get('smiles',[]))) for q in predictions]
    for q,row in predictions.items():
        rr=reciprocal(row,keys[p,q],identity)
        target=keys[p,q]
        form=formula(truth_smiles[q])
        form_present=any(formula(t)==form for t in row[:25])
        bucket='rank1' if rr==1 else 'outside_top25' if rr==0 else 'rank2_25_same_formula' if formula(row[0])==form else 'rank2_25_diff_formula'
        cnt[bucket]+=1
        gaps[bucket]+=1-rr
        v=vt.get(q,{}).get('smiles',[])[:50]
        # Use the stored canonical VT keys when aligned; fall back to pinned RDKit.
        saved_keys=vt.get(q,{}).get('keys',[])[:50]
        vk=saved_keys if len(saved_keys)==len(v) else [identity(t) for t in v]
        vr=next((i for i,k in enumerate(vk,1) if k==target),None)
        pr=next((i for i,t in enumerate(before.get(q,'').split(';'),1) if t and identity(t)==target),None)
        group='lt70' if sim(p,q)<.70 else 'ge70'
        for g in ('all',group):
            c=ceiling[g]
            c['n']+=1
            c['vt_nonempty']+=bool(v)
            if not rr:
                c['miss_in_vt_top50']+=vr is not None
                c['miss_in_prevt_sub']+=pr is not None
                c['truly_absent_from_both']+=vr is None and pr is None
            elif rr<1:
                c['rank2_25_in_vt_rank2_50']+=vr is not None and vr>=2
        if not rr:
            print(f'NP234_MISS|id={q}|direct={sim(p,q):.8f}|polarity={d["meta"][q][0]}|in_vt_rank={vr}|in_prevt_rank={pr}|formula_in_top25={form_present}',flush=True)
    size=len(predictions)
    print(f'NP234_GAP_TAXONOMY|n={size}|q4_rank1={cnt["rank1"]}|q4_rank2_25_same_formula={cnt["rank2_25_same_formula"]}'
          f'|q4_rank2_25_diff_formula={cnt["rank2_25_diff_formula"]}|q4_outside_top25={cnt["outside_top25"]}'
          f'|recall25={1-cnt["outside_top25"]/size:.9f}',flush=True)
    print('NP234_MRR_GAP|'+'|'.join(f'{k}_mrr_gap={gaps[k]/size:.9f}' for k in
          ('rank2_25_same_formula','rank2_25_diff_formula','outside_top25')),flush=True)
    c=ceiling['all']
    print(f'NP234_VT_CEILING|vt_nonempty={c["vt_nonempty"]}|median_vt_len={np.median(lens):g}'
          f'|miss_in_vt_top50={c["miss_in_vt_top50"]}|miss_in_prevt_sub={c["miss_in_prevt_sub"]}'
          f'|truly_absent_from_both={c["truly_absent_from_both"]}|rank2_25_in_vt_rank2_50={c["rank2_25_in_vt_rank2_50"]}'
          f'|lt70_miss_in_vt={ceiling["lt70"]["miss_in_vt_top50"]}',flush=True)
    for g in ('lt70','ge70'):
        print('NP234_VT_STRATUM|'+g+'|'+ '|'.join(f'{k}={ceiling[g][k]}' for k in
             ('n','vt_nonempty','miss_in_vt_top50','miss_in_prevt_sub','truly_absent_from_both','rank2_25_in_vt_rank2_50')),flush=True)
'''+s[b:]
a=s.index('panels={}')
s=s[:a]+'''panels={}
cache=unique('ground_truth.parquet','casmi26-m76-live-k0-150-v3').parent
g=pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id')
labels=pd.read_parquet(cache/'train.parquet',columns=['inchikey14','ingest_lib'])
natural=set(labels.loc[labels.ingest_lib.eq('enveda-np-examples'),'inchikey14'])
for path in root.rglob('pool_meta.parquet'):
    tab=pd.read_parquet(path,columns=['key','src'])
    natural.update(tab.loc[tab.src.ge(2),'key'])
for path in root.rglob('natural_products.parquet'):
    tab=pd.read_parquet(path)
    for col in ('ik14','scorer_key'):
        if col in tab:natural.update(tab[col].dropna())
m76truth={q:identity(sm) for q,sm in g.true_smiles.items()}
np_ids=[q for q,k in m76truth.items() if k in natural]
if len(np_ids)!=123:raise RuntimeError('NP123 grouping parity failed')
panels['M76']=dict(truth=m76truth,np_ids=np_ids)
for tag,cache_slug,raw_slug,raw_name,nq,nr in [
    ('NP234','casmi26-np234-timstof-cache-gpu','casmi26-np234-timstof-cache-gpu','np234_timstof_raw_scores.parquet',234,114943)]:
'''+s[s.index("    cache=unique('ground_truth.parquet'",a):]
s=s.replace("lab(panels)\n","np_cache=cache\nlab(panels)\n")
compile(s,'exec128','exec')
n['cells'][0]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,indent=1),encoding='utf8')
print('EXEC128_CPU_COMPILE_PASS')
