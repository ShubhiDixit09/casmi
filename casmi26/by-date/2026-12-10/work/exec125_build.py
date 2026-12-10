import ast,base64,json,zlib
from pathlib import Path

root=Path('casmi26_gold')
read=lambda f:json.loads((root/f/'notebook.ipynb').read_text(encoding='utf8'))
n=read('m76_q2_cpu_dissect')
s=''.join(n['cells'][0]['source'])
s=s[:s.index('def eval_linear_v7(')]
s=s.replace('def score_arms(baseline,','def score_arms(tag,baseline,')
a=s.index("    arms={'M1':simulate")
b=s.index('\nimport sys',a)
s=s[:a]+'''
    m1=simulate(as_base=True)
    anchor=simulate(physics=sparse_native,adjust=(tag=='M76'))
    ids=sorted(baseline)
    np_ids=ids
    if tag=='M76':
        labels=pd.read_parquet(cache/'train.parquet',columns=['inchikey14','ingest_lib'])
        natural=set(labels.loc[labels.ingest_lib.eq('enveda-np-examples'),'inchikey14'])
        for path in root.rglob('pool_meta.parquet'):
            tab=pd.read_parquet(path,columns=['key','src'])
            natural.update(tab.loc[tab.src.ge(2),'key'])
        for path in root.rglob('natural_products.parquet'):
            tab=pd.read_parquet(path)
            for col in ('ik14','scorer_key'):
                if col in tab:natural.update(tab[col].dropna())
        np_ids=[q for q in ids if truth[q] in natural]
        if len(np_ids)!=123:raise RuntimeError(f'Expected NP123, got {len(np_ids)}')
    oof={}
    if tag=='M76':
        from sklearn.linear_model import LogisticRegression
        tables={};pairs={}
        names=(*NEURAL,'iceberg','glacier','fiora')
        for q in ids:
            if direct.get(q,1.)>=.8:continue
            order=anchor[False][q]
            keys=[identify(t) for t in order];forms=[get_formula(t) for t in order];counts=Counter(forms)
            eligible=[i for i,f in enumerate(forms) if f and keys[i] and counts[f]>=2]
            if not eligible:continue
            for blind in (False,True):
                if blind and q not in blind_ids:continue
                tail=anchor[blind][q]
                z=[standardize(tail,channels_for(q,blind,'all',sparse_native)[k]) for k in names]
                tables[q,blind]={sm:np.array([v.get(sm,0.) for v in z]) for sm in order}
            x=tables[q,False]
            d=[x[order[i]]-x[order[j]] for i in eligible for j in eligible
               if keys[i]==truth[q] and keys[i]!=keys[j] and forms[i]==forms[j]]
            if d:pairs[q]=np.asarray(d)
        folds={q:i%10 for i,q in enumerate(sorted(q for q,b in tables if not b))}
        for f in range(10):
            d=np.concatenate([v for q,v in pairs.items() if folds[q]!=f])
            w=LogisticRegression(C=.01,solver='liblinear',fit_intercept=False,max_iter=1000).fit(
                np.r_[d,-d],np.r_[np.ones(len(d)),np.zeros(len(d))]).coef_[0]
            for (q,b),x in tables.items():
                if folds[q]!=f:continue
                order=anchor[b][q]
                z=standardize(order,{sm:float(x[sm]@w) for sm in order})
                prior=standardize(order,{sm:1/(i+1) for i,sm in enumerate(order)})
                grouped=defaultdict(list)
                for i,sm in enumerate(order):
                    if get_formula(sm):grouped[get_formula(sm)].append(i)
                result=list(order)
                for ix in grouped.values():
                    for dst,src in zip(ix,sorted(ix,key=lambda i:(-(prior.get(order[i],0.)+z.get(order[i],0.)),i))):
                        result[dst]=order[src]
                oof[q,b]=result
    ref={}
    for blind in (False,True):
        ref[blind]={}
        for q in (blind_ids if blind else ids):
            order=anchor[blind][q]
            d=channels_for(q,blind,'all',sparse_native)
            sim=direct.get(q,1.)
            neg=meta[q][0]=='negative'
            if tag=='NP234':
                order=_q3_stack(order,d,sim,get_formula,identify,neg,True,None)
            else:
                order=oof.get((q,blind),order)
                if sim<.70 and d['iceberg'] and d['glacier']:
                    order=unanimous_swap(order,d,sim,.30,identify,get_formula,allow_physics=True)
            ref[blind][q]=order
    score=lambda qs:fmean(reciprocal(ref[False][q],truth[q],identify) for q in qs)
    actual=score(ids),score(np_ids)
    want=(.692581,.766283) if tag=='M76' else (.8982664,.8982664)
    delta=max(abs(a-b) for a,b in zip(actual,want))
    print(f'UNLOCK_PARITY|panel={tag}|all={actual[0]:.9f}|np={actual[1]:.9f}|max_diff={delta:.9f}',flush=True)
    if delta>=1e-6:raise RuntimeError('Q3 parity failed')
    if tag=='NP234':
        ds=[direct.get(q,float('nan')) for q in ids]
        print(f'NP234_STRATA|ge80={sum(x>=.80 for x in ds)}|70to80={sum(.70<=x<.80 for x in ds)}'
              f'|50to70={sum(.50<=x<.70 for x in ds)}|lt50={sum(x<.50 for x in ds)}|missing={sum(not np.isfinite(x) for x in ds)}',flush=True)
    return dict(ids=ids,np_ids=np_ids,truth=truth,direct=direct,blind=blind_ids,
                anchor=anchor,m1=m1,ref=ref,channels=channels_for,physics=sparse_native,meta=meta.copy())

'''+s[b:]
a=s.index("cache=unique('ground_truth.parquet'")
s=s[:a]
q=read('sub_q3_msagg_sparse_swap70')
qcell=''.join(q['cells'][32]['source'])
v=next(ast.literal_eval(x.value) for x in ast.parse(qcell).body if isinstance(x,ast.Assign) and any(getattr(t,'id','')=='_Q1_FUSION_Z' for t in x.targets))
f=zlib.decompress(base64.b64decode(v)).decode()
q3='\n'.join(ast.get_source_segment(f,x) for x in ast.parse(f).body if
 (isinstance(x,ast.FunctionDef) and x.name in ('_q3_rank','_q3_stack')) or
 (isinstance(x,ast.Assign) and any(getattr(t,'id','') in ('MSAGG_WEIGHTS','MSAGG_SHIELD','MSAGG_ALPHA','SWAP_SIM_SHIELD','SWAP_TAU') for t in x.targets)))
main='''
from math import isfinite
import math

panels={}
for tag,cache_slug,raw_slug,raw_name,nq,nr in [
    ('M76','casmi26-m76-live-k0-150-v3','casmi26-m76-q2-clean-ablation-gpu','m76_q2_raw_scores.parquet',150,65039),
    ('NP234','casmi26-np234-timstof-cache-gpu','casmi26-np234-timstof-cache-gpu','np234_timstof_raw_scores.parquet',234,114943)]:
    cache=unique('ground_truth.parquet',cache_slug).parent
    raw=pd.read_parquet(unique(raw_name,raw_slug))
    raw=raw.astype(object).where(raw.notna(),None)
    base=pd.read_csv(cache/'m1_submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.map(lambda s:s.split(';')[:25]).to_dict()
    ground=pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id')
    truth={q:identity(s) for q,s in ground.true_smiles.items()}
    direct=json.loads((cache/'direct_lib_sim.json').read_text())
    library=pd.read_parquet(cache/'pre_vt_state/frozen_candidate_evidence.parquet').groupby('molecule_id').library_max.max().to_dict()
    obs=pd.read_parquet(cache/'test.parquet').groupby('molecule_id')
    meta={str(q):(str('/'.join(sorted(set(g.ionization_mode)))),len(g),max(map(len,g.ms2_mzs))) for q,g in obs}
    blind_ids=set(raw.loc[raw.blind.eq(True),'query_id'])
    if len(base)!=nq or len(raw)!=nr:raise RuntimeError('Unexpected cache version')
    result=score_arms(tag,base,truth,direct,library,ground.regime.to_dict(),blind_ids,raw.to_dict('records'),identity,formula,rerank_multi)
    offsets={'[M+H]+':1.007276467,'[M-H]-':-1.007276467,'[M+Na]+':22.989218,
             '[M+NH4]+':18.033825553,'[M+CH2O2-H]-':44.998202851,'[M+K]+':38.963158}
    result['mass']={q:float(np.median([r.precursor_mz-offsets[r.adduct] for r in g.itertuples() if r.adduct in offsets]))
                    for q,g in obs if any(a in offsets for a in g.adduct)}
    panels[tag]=result
lab(panels)
'''
s+='\n'+q3+'\n'+Path('work/exec125_lab.py').read_text()+main
compile(s,'exec125','exec')
slug='casmi26-np234-m76-unlock-lab-cpu'
d=root/'np234_m76_unlock_lab_cpu';d.mkdir(exist_ok=True)
n['cells'][0]['source']=s.splitlines(keepends=True)
(d/'notebook.ipynb').write_text(json.dumps(n,indent=1))
m=json.loads((root/'m76_q2_cpu_dissect/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/'+slug,title=slug)
m['kernel_sources'].append('krishnaanchal/casmi26-np234-timstof-cache-gpu')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
print('EXEC125_CPU_COMPILE_PASS')
