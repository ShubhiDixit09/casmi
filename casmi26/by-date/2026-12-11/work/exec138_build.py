import json
from pathlib import Path
dst=Path('casmi26_gold/np234_m76_unlock_lab_cpu')
n=json.loads(next(Path('work/exec137-remote').glob('*.ipynb')).read_text(encoding='utf8'))
s=''.join(n['cells'][0]['source'])
i=s.index('    arms=[]',s.index('def evaluate_listwise'))
j=s.index('\ndef lab(',i)
s=s[:i]+'''    for label in labels:
        p,qs=cohorts[label]
        value=fmean(rr(p,q,refs[label][q,False]) for q in qs)
        want={'NP234':.922387927,'NP123':.784928415,'ALL150':.707870930}[label]
        assert abs(value-want)<1e-6,(label,value,want)
        print(f'V10_PAIR_PARITY|{label}|{value:.9f}',flush=True)
    for mode,new_panels in VARIANTS.items():
        _,_,rerank,_=lab(new_panels)
        for label in labels:
            p,qs=cohorts[label]
            alt={q:rr(p,q,rerank(p,q,False,.80,True,False)) for q in qs}
            draw=np.random.default_rng(138).integers(len(qs),size=(1000,len(qs)))
            blind=[q for q in qs if (p,q,True) in prepared]
            for name in ('DEPLOYED','PAIR'):
                ref=lambda q,b: deployed[p,q,b] if name=='DEPLOYED' else refs[label][q,b]
                delta=np.asarray([alt[q]-rr(p,q,ref(q,False)) for q in qs])
                lo,hi=np.quantile(delta[draw].mean(axis=1),[.025,.975])
                bd=fmean(rr(p,q,rerank(p,q,True,.80,True,False))-rr(p,q,ref(q,True)) for q in blind)
                print(f'V10_SPEC|{mode}|{label}|{name}|mrr={fmean(alt.values()):.9f}|delta={delta.mean():+.9f}|ci=[{lo:+.9f},{hi:+.9f}]|rd={sum(delta>0)}/{sum(delta<0)}|blind={bd:+.9f}',flush=True)
    print('V10_SPEC_PASS',flush=True)

'''+s[j:]
s=s.replace('    evaluate_listwise(panels,cohorts,prepared,rank,rr)','    return cohorts,prepared,rank,rr')
i=s.index('def score_arms(')
s=s[:i]+'''def spectrum_pool(records,mode,bpi):
    groups=defaultdict(list)
    for row in records:
        if row['channel'] not in (*PHYSICS,'fiora') or row['view']!='spectrum' or row['native'] is None or not isfinite(row['native']):
            continue
        key=(row['query_id'],row['blind'],row['channel'],int(row['spectrum_id']))
        groups[key].append(row)
    rich={k[:3] for k,rows in groups.items() if rows[0]['n_peaks_strong']>=5}
    totals=defaultdict(lambda:[0.,0.])
    for key,rows in groups.items():
        row=rows[0]
        peaks=row['n_peaks_strong']
        weight=.25 if key[:3] in rich and peaks<5 else 1.
        if mode in ('SPEC_ADDUCT','SPEC_COMBO'):
            weight*= {'[M+Na]+':.25,'[M+NH4]+':.50}.get(row['adduct'],1.)
        if mode in ('SPEC_PEAK_ENTROPY','SPEC_COMBO'):
            weight*=math.sqrt(max(1,min(peaks,50)))
        if mode=='SPEC_BPI':
            weight*=math.log1p(bpi[key[:2]+key[3:]])
        scores={r['smiles']:r['native'] for r in rows}
        if mode in ('SPEC_ZSCORE_FIRST','SPEC_COMBO'):
            scores=standardize(list(scores),scores)
        for sm,val in scores.items():
            pair=totals[key[:3]+(sm,)]
            pair[0]+=weight*val
            pair[1]+=weight
    return {k:a/b for k,(a,b) in totals.items() if b>0}


'''+s[i:]
s=s.replace('get_formula, rerank):','get_formula, rerank, override=None):',1)
s=s.replace("sparse_native=pool_physics(physical,'native',.25)","sparse_native=pool_physics(physical,'native',.25) if override is None else override")
s=s.replace('panels={}\nfor tag','panels={}\nVARIANTS=defaultdict(dict)\nfor tag')
i=s.index('    result=score_arms(')
j=s.index('\nnp_cache=cache',i)
s=s[:i]+'''    print(f'V10_SCHEMA|{tag}|columns={list(raw.columns)}|views={raw.groupby(["view","channel"]).size().to_dict()}|test_metadata={list(obs.obj.columns)}',flush=True)
    records=raw.to_dict('records')
    args=(tag,base,truth,direct,library,ground.regime.to_dict(),blind_ids,records,identity,formula,rerank_multi)
    panels[tag]=score_arms(*args)
    frame=obs.obj
    adduct=frame.adduct.astype(str).tolist()
    mids=frame.molecule_id.astype(str).tolist()
    spectral=[r for r in records if r['view']=='spectrum']
    assert spectral and all(mids[int(r['spectrum_id'])]==r['query_id'] and adduct[int(r['spectrum_id'])]==r['adduct'] for r in spectral)
    print(f'V10_JOIN|{tag}|source=panel_test_row_index|rows={len(spectral)}|matched={len(spectral)}|competition_train_has_no_spectrum_id=True',flush=True)
    modes=['SPEC_ADDUCT','SPEC_PEAK_ENTROPY','SPEC_ZSCORE_FIRST','SPEC_COMBO']
    bpi={}
    if 'base_peak_intensity' in frame:
        buckets=defaultdict(list)
        for idx,row in enumerate(frame.itertuples(index=False)):
            if np.isfinite(row.precursor_mz):buckets[(str(row.adduct),str(row.ionization_mode))].append(idx)
            value=float(row.base_peak_intensity)
            if np.isfinite(value) and value>0:bpi[str(row.molecule_id),False,idx]=value
        for idx in {int(r['spectrum_id']) for r in spectral if r['blind']}:
            row=frame.iloc[idx]
            peers=[j for j in buckets[str(row.adduct),str(row.ionization_mode)] if mids[j]!=mids[idx] and abs(frame.iloc[j].precursor_mz-row.precursor_mz)<=2]
            if peers:
                peer=min(peers,key=lambda j:(abs(frame.iloc[j].precursor_mz-row.precursor_mz),j))
                if (mids[peer],False,peer) in bpi:bpi[mids[idx],True,idx]=bpi[mids[peer],False,peer]
        if all((r['query_id'],bool(r['blind']),int(r['spectrum_id'])) in bpi for r in spectral):modes.append('SPEC_BPI')
    if 'SPEC_BPI' not in modes:print(f'V10_SPEC_BPI_HELD|{tag}|reason=absolute_BPI_missing_or_incomplete',flush=True)
    for mode in modes:
        VARIANTS[mode][tag]=score_arms(*args,override=spectrum_pool(records,mode,bpi))
'''+s[j:]
s=s.replace('lab(panels)\n','cohorts,prepared,rank,rr=lab(panels)\nevaluate_listwise(panels,cohorts,prepared,rank,rr)\n')
s=s.replace('    for mode,new_panels in VARIANTS.items():\n        _,_,rerank,_=lab(new_panels)','    for mode,new_panels in VARIANTS.items():\n        _,_,rerank,_=lab({**panels,**new_panels})').replace('        for label in labels:\n            p,qs=cohorts[label]\n            alt={','        for label in labels:\n            p,qs=cohorts[label]\n            if p not in new_panels:continue\n            alt={')
compile(s,'v10','exec')
n['cells'][0]['source']=s.splitlines(keepends=True)
m=json.loads((dst/'kernel-metadata.json').read_text())
m['competition_sources']=['enveda-CASMI26-molecule-id-mass-spectra']
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,2,3]
assert m['enable_gpu'] is False and m['enable_internet'] is False
(dst/'notebook.ipynb').write_text(json.dumps(n,indent=1),encoding='utf8')
(dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('V10_COMPILE_PASS')

