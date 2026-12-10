import json
from pathlib import Path
root=Path('casmi26_gold')
src=root/'m64_chained_cpu'
n=json.loads((src/'notebook.ipynb').read_text(encoding='utf8'))
m=json.loads((src/'kernel-metadata.json').read_text())
s=''.join(n['cells'][1]['source']).split("names=['Base'",1)[0]
s=s.replace("lock=float(s[prefix+'direct_lib_sim'])>=threshold","direct=float(s[prefix+'direct_lib_sim'])\n    lock=not np.isfinite(direct) or direct>=threshold")
s+="""
def soft_formula(h,prefix,shield):
    row=h.iloc[0]
    direct=float(row[prefix+'direct_lib_sim'])
    if shield and (not np.isfinite(direct) or direct>=.80):
        return h
    mass=float(row.blind_donor_mass if prefix else row.neutral_mass)
    sign=1 if row.fragment_sign>0 else -1
    precursor=mass+sign*1.007276 if prefix else float(row.precursor_mz)
    probe=pd.DataFrame([dict(adduct='[M+H]+' if sign>0 else '[M-H]-',precursor_mz=precursor,
                           ms2_mzs=row[prefix+'mz'],ms2_normalized_intensities=row[prefix+'intensity'])])
    old=h.smiles.tolist()
    scores,strength=nlc_scores(_nlc_spectra(probe),old)
    if scores is not None:
        order,_=nlc_rerank(old,scores,strength,protect=True)
        h=h.iloc[[old.index(sm) for sm in order]].reset_index(drop=True)
    ix=evidence_order([molecule(sm)[1] for sm in h.smiles],mass)
    return h.iloc[[0]+[i for i in ix if i!=0]].reset_index(drop=True)

def residual(h,prefix,q):
    direct=float(h[prefix+'direct_lib_sim'].iloc[0])
    physics=any(h[prefix+c].gt(0).any() for c in ('ice_match','glacier_match'))
    if not np.isfinite(direct) or direct>=.80 or not physics:
        return [h]*4,False
    a,b=models[fold_for[q]]
    x=transform(h,blind=bool(prefix))
    p=.5*(pd.Series(a.predict(x)).rank(pct=True).to_numpy()+pd.Series(b.predict(x)).rank(pct=True).to_numpy())
    if not np.isfinite(p).all():raise ValueError(f'Nonfinite residual scores {q}')
    prior=1/(1+np.arange(len(h)))
    return [h.iloc[np.argsort(-(prior+coef*z(p)),kind='stable')] for coef in (.25,.5,.75,1.)],True

arms=['tail_all','tail_shield80','0.25','0.50','0.75','1.00']
results={}
for q,g in d.groupby('query_id',sort=False):
    views=[]
    for blind in (False,True):
        if blind and q not in paired:break
        prefix='blind_' if blind else ''
        h=(g.sort_values('blind_base_neural',ascending=False,kind='stable') if blind else g).head(25).reset_index(drop=True)
        p1=h1(fiora(h,prefix),prefix,1.,True,.80)
        form=[soft_formula(p1,prefix,s) for s in (False,True)]
        if any(v.key.iloc[0]!=p1.key.iloc[0] for v in form):
            raise ValueError('Formula tail changed Rank 1')
        r,eligible=residual(p1,prefix,q)
        truth=h.truth.iloc[0]
        views.append(([next((1/(i+1) for i,k in enumerate(t.key) if k==truth),0.)
                       for t in [p1,*form,*r]],eligible))
    results[q]=views
rng=np.random.default_rng(73)
for label,ids in [('ALL_338',COHORT_KEYS),('NP_238',NP_KEYS),('NON_NP_100',set(COHORT_KEYS)-set(NP_KEYS))]:
    ids=sorted(ids)
    vals=np.array([results[q][0][0] if q in results else [0.]*7 for q in ids])
    bkeys=[q for q in ids if q in paired]
    real_pair=np.array([results[q][0][0] for q in bkeys])
    blind=np.array([results[q][1][0] for q in bkeys])
    draws=rng.integers(len(ids),size=(1000,len(ids)))
    active=sum(q in results and results[q][0][1] for q in ids)
    for i,name in enumerate(arms,1):
        delta=vals[:,i]-vals[:,0]
        lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        prefix='M73_SAFE_FORM' if i<=2 else 'M73_RESID_S2'
        eligibility='|rank1_changed=0' if i<=2 else f'|physics_eligible={active}'
        print(f'{prefix}|cohort={label}|arm={name}|n={len(ids)}|p1_mrr25={vals[:,0].mean():.6f}'
              f'|mrr25={vals[:,i].mean():.6f}|blind_n={len(bkeys)}|blind_mrr25={blind[:,i].mean():.6f}'
              f'|delta_spec={(real_pair[:,i]-blind[:,i]).mean():.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}'
              f'|lo={lo:.6f}|hi={hi:.6f}'+eligibility,flush=True)
"""
n['cells'][1]['source']=s
for i,c in enumerate(n['cells']):
 if c['cell_type']=='code':compile(''.join(c['source']),f'<safe {i}>','exec')
d=root/'m73_safe_layers_cpu'; d.mkdir(exist_ok=True)
(d/'notebook.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
slug='casmi26-m73-safe-layers-cpu'
m.update(id='krishnaanchal/'+slug,title=slug,enable_gpu=False,enable_internet=False)
m.pop('id_no',None)
(d/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
