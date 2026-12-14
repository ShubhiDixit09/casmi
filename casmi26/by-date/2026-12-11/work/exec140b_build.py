import json,ast,builtins,symtable
from pathlib import Path
w=Path('work');p=Path('casmi26_gold/np234_m76_unlock_lab_cpu')
r=w/'exec137-remote'
nb=json.loads(next(r.glob('*.ipynb')).read_text(encoding='utf8'))
s=''.join(nb['cells'][0]['source'])
i=s.index('    arms=[]',s.index('def evaluate_listwise'))
j=s.index('\ndef lab(',i)
s=s[:i]+'''    for label in labels:
        p,qs=cohorts[label]
        value=fmean(rr(p,q,refs[label][q,False]) for q in qs)
        assert abs(value-dict(NP234=.922387927,NP123=.784928415,ALL150=.707870930)[label])<1e-6
        print(f'NEON_V11_PAIR_PARITY|{label}|{value:.9f}',flush=True)
    neon_experiment(panels,cohorts,prepared,rank,rr,deployed,folds)

'''+s[j:]
s=s.replace('def swap_low(result,data,sim,formula,identity,negative_only,audit=None):','def swap_low(result,data,sim,formula,identity,negative_only,audit=None,voter=None):')
s=s.replace("    keys=(*NEURAL,*physics)","    keys=(*NEURAL,*physics,*(['neon_voter'] if voter else []))")
s=s.replace("    panels[tag]=result","    result['k0']=pd.read_csv(cache/'k0_submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.map(lambda row:row.split(';')[:25]).to_dict()\n    panels[tag]=result")
add=r'''
def neon_experiment(panels,cohorts,prepared,rank,rr,deployed,folds):
    from scipy.optimize import minimize
    from scipy.special import expit
    from scipy.stats import rankdata
    cache_slug='casmi26-neon-np234-m76-cache-gpu'
    raw=pd.read_parquet(unique('neon_np234_m76_scores.parquet',cache_slug))
    names=('em_fpformer','specconv','cross_attn','isoset_crossattn','molgraph_2d',
           'atompeak_bridge','fragdiff_emformer','fragdiff_bridge')
    assert len(raw)==9577 and np.isfinite(raw[list(names)+['neon_mean']].to_numpy()).all()
    assert raw.groupby('panel').mol_id.nunique().to_dict()=={'M76':150,'NP234':234}
    assert not raw.duplicated(['panel','mol_id','cand_rank']).any()
    raw['ortho4']=raw[['atompeak_bridge','fragdiff_emformer','fragdiff_bridge','isoset_crossattn']].mean(axis=1)
    models=(*names,'neon_mean','ortho4')
    lookup={}
    for (panel,q),g in raw.groupby(['panel','mol_id']):
        assert g.smiles.is_unique
        lookup[panel,q]=g.set_index('smiles')
    shared=set(panels['NP234']['truth'].values()) & set(panels['M76']['truth'].values())
    test={k:(p,[q for q in qs if p=='NP234' or panels[p]['truth'][q] not in shared]) for k,(p,qs) in cohorts.items() if k in ('NP234','NP123','ALL150')}
    assert [len(qs) for p,qs in test.values()]==[234,75,101]
    base_channels=(*NEURAL,'iceberg','glacier','fiora')
    W=np.array(FROZEN_Q4_WEIGHTS)
    features={}
    shuffled={}
    qscore={}
    rho={}
    for (p,q,b),(order,data,pred,prior,groups,_,_,z) in prepared.items():
        x=np.array([[ch.get(sm,0.) for ch in z] for sm in order]).reshape(-1,7)
        if b:
            features[p,q,b]=x
            continue
        g=lookup[p,q]
        assert set(g.index)==set(order),(p,q)
        values=g.loc[order,list(models)].to_numpy()
        v=np.column_stack([[standardize(order,dict(zip(order,col))).get(sm,0.) for sm in order] for col in values.T])
        features[p,q,b]=np.column_stack([x,v])
        seed=int(hashlib.sha256(f'{p}/{q}'.encode()).hexdigest()[:8],16)
        shuffled[p,q]=np.random.default_rng(seed).permutation(len(order))
        qscore[p,q]=np.array([pred.get(sm,0.) for sm in order])
        k0={identity(sm):1/math.sqrt(i+1) for i,sm in reversed(list(enumerate(panels[p]['k0'][q]))) if identity(sm)}
        kp=np.array([k0.get(identity(sm),np.nan) for sm in order])
        def corr(a,b):
            good=np.isfinite(a)&np.isfinite(b)
            if good.sum()<3 or np.ptp(a[good])==0 or np.ptp(b[good])==0:return np.nan
            return float(np.corrcoef(rankdata(a[good]),rankdata(b[good]))[0,1])
        rho[p,q]=[(corr(values[:,i],qscore[p,q]),corr(values[:,i],kp)) for i in range(len(models))]
    def rerank(p,q,b,config,noise=False):
        order,data,pred,prior,groups,_,_,_=prepared[p,q,b]
        sim=panels[p]['direct'].get(q)
        if sim is None or not np.isfinite(sim) or sim>=.8 or len(order)<2:return order
        x=features[p,q,b]
        mode,weights,channel,beta,swap=config
        if mode=='refit':
            key=folds[panels[p]['truth'][q]] if p=='NP234' else 'TRANSFER'
            raw=(x[:,:7]@weights[key][:7]) if b else x[:,:15]@weights[key] if not noise else x[:,:7]@weights[key][:7]+x[shuffled[p,q],7:15]@weights[key][7:]
            score=standardize(order,dict(zip(order,raw)))
        elif mode=='solo':
            score=dict(zip(order,x[:,7+channel]))
        else:
            score=pred.copy()
            if not b:
                vector=x[:,7+channel] if not noise else x[shuffled[p,q],7+channel]
                score={sm:pred.get(sm,0.)+beta*v for sm,v in zip(order,vector)}
        if mode=='fusion' and b and swap=='BASE':
            return deployed[p,q,b]
        revised=list(order)
        for slots in groups.values():
            order2=sorted(slots,key=lambda i:(-(prior.get(order[i],0.)+2*score.get(order[i],0.)),i))
            for dst,src in zip(slots,order2):revised[dst]=order[src]
        if mode!='solo':
            ev={f:(fmean(score.get(order[i],0.) for i in ix)+max(score.get(order[i],0.) for i in ix))/2 for f,ix in groups.items()}
            sd=pstdev(ev.values()) if len(ev)>1 else 0.
            if sd>1e-9:
                mu=fmean(ev.values())
                revised=[revised[i] for i in sorted(range(len(revised)),key=lambda i:(-(1/(i+1)+.30*(ev.get(formula(revised[i]),mu)-mu)/sd),i))]
        if swap=='OFF':return revised
        extra=swap=='NEON' and not b
        if extra:data={**data,'neon_voter':dict(zip(order,x[shuffled[p,q],15] if noise else x[:,15]))}
        return swap_low(revised,data,sim,formula,identity,panels[p]['meta'][q][0]=='negative',voter=extra)
    for i,name in enumerate(models):
        solo={}
        for label,(p,qs) in test.items():
            vals=np.array([rho[p,q][i] for q in qs])
            solo[label]=dict(mrr=fmean(rr(p,q,rerank(p,q,False,('solo',None,i,0,'OFF'))) for q in qs),
                             spearman=[float(np.nanmean(v)) for v in vals.T])
        print('NEON_V11_SOLO|'+json.dumps([name,solo]),flush=True)
    qs=cohorts['NP234'][1]
    pairs={}
    truth=panels['NP234']['truth']
    for q in qs:
        p='NP234';sim=panels[p]['direct'].get(q)
        if sim is None or not np.isfinite(sim) or sim>=.8:continue
        order,_,_,_,groups,_,_,_=prepared[p,q,False]
        x=features[p,q,False][:,:15]
        diffs=[x[i]-x[j] for slots in groups.values() for i in slots if identity(order[i])==truth[q]
               for j in slots if identity(order[j]) not in (None,truth[q])]
        if diffs:pairs[q]=np.asarray(diffs)
    def fit(ids,c):
        diff=np.concatenate([pairs[q] for q in ids])
        def loss(w):
            y=diff@w
            return 2*np.logaddexp(0,-y).sum()+np.dot(w,w)/(2*c),-2*diff.T@expit(-y)+w/c
        opt=minimize(loss,np.zeros(15),jac=True,bounds=[(0,None)]*15,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12})
        assert opt.success and (opt.x>=0).all(),opt.message
        return opt.x
    def measure(name,config,weights=None):
        results={}
        for label,(p,qs) in test.items():
            baseline=np.array([rr(p,q,deployed[p,q,False]) for q in qs])
            candidates=[rerank(p,q,False,config) for q in qs]
            values=np.array([rr(p,q,row) for q,row in zip(qs,candidates)])
            d=values-baseline
            drawn=np.random.default_rng(140).integers(len(qs),size=(1000,len(qs)))
            blind=[q for q in qs if (p,q,True) in prepared]
            noise=fmean(rr(p,q,rerank(p,q,False,config,True)) for q in qs)-baseline.mean()
            bd=fmean(rr(p,q,rerank(p,q,True,config))-rr(p,q,deployed[p,q,True]) for q in blind)
            flips=sum(row!=deployed[p,q,False] for q,row in zip(qs,candidates) if panels[p]['direct'].get(q,0.)>=.8)
            assert flips==0
            results[label]=dict(n=len(qs),mrr=float(values.mean()),base=float(baseline.mean()),delta=float(d.mean()),ci=np.quantile(d[drawn].mean(axis=1),[.025,.975]).tolist(),
                                rd=[int(sum(d>0)),int(sum(d<0))],noise=float(noise),scrambled7=bd,ge80=flips)
        return dict(name=name,stats=results,weights=weights)
    def key(a):
        d=[v['delta'] for v in a['stats'].values()]
        return min(d),fmean(d)
    configs=[(f'{models[i]}_B{b:g}',('fusion',None,i,b,'BASE')) for i,bs in [(8,[.5,1,1.5,2,3]),(9,[.5,1,1.5,2])] for b in bs]
    arms=[measure(name,c) for name,c in configs]
    top=max(arms,key=key)
    best=dict(configs)[top['name']]
    for toggle in ('NEON','OFF'):
        arms.append(measure(top['name']+'_'+toggle,(*best[:-1],toggle)))
    for c in (.01,.05):
        fits={f:fit([q for q in pairs if folds[truth[q]]!=f],c) for f in range(10)}
        fits['TRANSFER']=fit([q for q in pairs if truth[q] not in shared],c)
        arms.append(measure(f'REFIT_C{c}',('refit',fits,None,0,'BASE'),fit(list(pairs),c).tolist()))
    def passes(a):
        return all(v['delta']>0 and v['noise']<=0 for v in a['stats'].values())
    arms.sort(key=lambda a:(passes(a),*key(a)),reverse=True)
    print('NEON_V11_PROXY|TRUE_NEON_SCRAMBLED_BLIND=PENDING_GPU_CHECK|noise=one_fixed_within_molecule_candidate_permutation',flush=True)
    for a in arms[:8]:print('NEON_V11_ARM|'+json.dumps(a),flush=True)
    winner=next((a for a in arms if passes(a) and not a['name'].startswith('REFIT')),arms[0])
    print('NEON_V11_WINNER|'+json.dumps(winner),flush=True)
    print('NEON_V11_VERDICT|'+('PROCEED_TO_NEON_BLIND_AND_Q7' if passes(winner) else 'NEON_DROP_FREEZE_AT_Q6_Q4'),flush=True)

'''
s=s.replace('def lab(panels):',add+'def lab(panels):',1)
assert "result['k0']" in s and 'voter=None' in s
compile(s,'v11','exec')
t=symtable.symtable(s,'v11','exec')
known=set(dir(builtins))|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_namespace() or x.is_imported()}
def missing(t):return {x.get_name() for x in t.get_symbols() if x.is_global() and x.is_referenced() and x.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
meta=json.loads((r/'kernel-metadata.json').read_text())
meta['kernel_sources'].append('krishnaanchal/casmi26-neon-np234-m76-cache-gpu')
meta['code_file']='notebook.ipynb'
for k in ('id_no','docker_image'):meta.pop(k,None)
assert meta['enable_gpu'] is False and meta['enable_internet'] is False
assert [len(meta[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,2,4]
nb['cells'][0]['source']=s.splitlines(keepends=True)
(p/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
(p/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print('NEON_V11_AST_PASS|mounts=0/2/4')

