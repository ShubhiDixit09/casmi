from pathlib import Path
import json,ast,copy
r=Path('casmi26_gold')
d=r/'m61_stage2_stress';d.mkdir(exist_ok=True)
n=json.loads((r/'exec60_stage2/notebook.ipynb').read_text())
s=n['cells'][1]['source']
s=s.replace("('NP_VT15',NP_KEYS)]","('NP_VT15',NP_KEYS),('NON_NP_100',sorted(set(COHORT_KEYS)-set(NP_KEYS)))]")
main=s.index('report_metrics=globals()')
s=s[:main]+'''
variants={
 'full_36f':list(FEATURES),
 'no_np_likeness':[k for k in FEATURES if k!='np_likeness'],
 'proxy_reduced':[k for k in FEATURES if k not in {'np_likeness','direct_lib_sim','in_main','in_vt','in_analog','multi_source_count','base_rank'}],
}
arms={}
for name,cols in variants.items():
    out=cv(d,x[cols],b[cols])
    mixes=[(name,'ens','blind')]
    if name=='proxy_reduced':
        for prefix in ('','blind_'):
            out[prefix+'cat_heavy']=sum(w*out.groupby('query_id')[prefix+m].rank(pct=True) for m,w in [('lgb',.30),('cat',.70)])
        mixes.append(('proxy_reduced_cat_heavy','cat_heavy','blind_cat_heavy'))
    for arm,real_col,blind_col in mixes:
        arms[arm]={}
        for q,g in out.groupby('query_id'):
            truth=g.truth.iloc[0]
            base_rr=rr(g.key.tolist(),truth)
            real=rr(g.sort_values(real_col,ascending=False,kind='stable').key.tolist(),truth)
            blind=rr(g.sort_values(blind_col,ascending=False,kind='stable').key.tolist(),truth)
            arms[arm][q]=(base_rr,real,blind,0,0)
report(arms,'M61_S2_AUDIT')
'''
contract={'deployable':False,'status':'LIVE_PARITY_UNVERIFIED','base_neural':'Fork 3 Fold0 only; K0 live channels have different models and score scales','simnp_v3':'Not wired into K0 live candidates','physics':'Representative candidate export coverage differs from live stage availability','vt_pid':'Holdout-excluded reference index differs from K0 live index','mass_feasibility':'Stage-2 feature extractor absent in K0','inv_base_rank':'Same mathematical transform; upstream order differs'}
s+='\nPath("/kaggle/working/live_feature_contract.json").write_text(json.dumps('+repr(contract)+',indent=2))\n'
n['cells'][1]['source']=s
for c in n['cells']:
    compile(c['source'],'<m61>','exec')
(d/'notebook.ipynb').write_text(json.dumps(n))
m=json.loads((r/'exec60_stage2/kernel-metadata.json').read_text())
slug='casmi26-m61-stage2-stress-and-export-cpu'
m.update(id='krishnaanchal/'+slug,title=slug)
(d/'kernel-metadata.json').write_text(json.dumps(m))
