import json,symtable,builtins
from pathlib import Path
r=Path('work/exec140b-remote');d=Path('casmi26_gold/np234_m76_unlock_lab_cpu')
nb=json.loads(next(r.glob('*.ipynb')).read_text(encoding='utf8'))
s=''.join(nb['cells'][0]['source'])
s=s.replace('audit=None,voter=None):','audit=None,voter=None,tau=.30,limit=.70,strict_six=False):',1)
s=s.replace('if sim >= .70 or len(result) < 2:','if sim >= limit or len(result) < 2:',1)
s=s.replace("    if negative_only and covered('fiora'):", "    if strict_six and len(physics)!=2:return result\n    if not strict_six and negative_only and covered('fiora'):",1)
s=s.replace('if min(margins)>=.30 and min(margins)>0:', 'if min(margins)>=tau and min(margins)>0:',1)
a=s.index('def neon_experiment(');b=s.index('\ndef lab(',a)
s=s[:a]+r'''
def neon_experiment(panels,cohorts,prepared,rank,rr,deployed,folds):
    raw=pd.read_parquet(unique('neon_np234_m76_scores.parquet','casmi26-neon-np234-m76-cache-gpu'))
    assert len(raw)==9577
    raw['top2']=raw[['fragdiff_emformer','cross_attn']].mean(axis=1)
    cols=['neon_mean','top2','fragdiff_emformer','cross_attn']
    assert np.isfinite(raw[cols].to_numpy()).all()
    lookup={(p,q):g.set_index('smiles') for (p,q),g in raw.groupby(['panel','mol_id'])}
    shared=set(panels['NP234']['truth'].values()) & set(panels['M76']['truth'].values())
    labels=('NP234','NP123','ALL150')
    full={k:cohorts[k] for k in labels}
    disjoint={k:(p,[q for q in qs if p=='NP234' or panels[p]['truth'][q] not in shared]) for k,(p,qs) in full.items()}
    for label,n,want in [('NP123',75,.803877493),('ALL150',101,.682428281)]:
        p,qs=disjoint[label]
        val=fmean(rr(p,q,deployed[p,q,False]) for q in qs)
        assert len(qs)==n and abs(val-want)<1e-6
        print(f'V12_DISJOINT_PARITY|{label}|n={n}|mrr={val:.9f}',flush=True)
    channels=(*NEURAL,'iceberg','glacier','fiora')
    w=FROZEN_Q4_WEIGHTS
    neon={}
    for (p,q,b),(order,*_) in prepared.items():
        if b:continue
        frame=lookup[p,q]
        assert set(frame.index)==set(order)
        neon[p,q]={c:standardize(order,frame[c].to_dict()) for c in cols}
    def weighted(order,z):
        norm=sum(wi for wi,zi in zip(w,z) if zi)
        return {t:sum(wi*zi.get(t,0.) for wi,zi in zip(w,z))/norm for t in order} if norm>0 else {}
    def score_rank(order,prior,groups,score,formula_on):
        out=list(order)
        for slots in groups.values():
            sorted_slots=sorted(slots,key=lambda i:(-(prior.get(order[i],0.)+2*score.get(order[i],0.)),i))
            for dst,source in zip(slots,sorted_slots):out[dst]=order[source]
        if formula_on:
            ev={f:(fmean(score.get(order[i],0.) for i in ix)+max(score.get(order[i],0.) for i in ix))/2 for f,ix in groups.items()}
            sd=pstdev(ev.values()) if len(ev)>1 else 0.
            if sd>1e-9:
                mu=fmean(ev.values())
                out=[out[i] for i in sorted(range(len(out)),key=lambda i:(-(1/(i+1)+.30*(ev.get(formula(out[i]),mu)-mu)/sd),i))]
        return out
    def polarity(p,q):
        modes=panels[p]['meta'][q][0].split('/')
        return 'mixed' if len(modes)>1 else 'neg' if modes[0]=='negative' else 'pos'
    def alternate(p,q,b,mode,channel='',beta=0.,tau=.30,override=False):
        order,data,pred,prior,groups,_,_,z=prepared[p,q,b]
        baseline=deployed[p,q,b]
        sim=panels[p]['direct'].get(q)
        if sim is None or not np.isfinite(sim):return baseline
        guard=all(any(v is not None and isfinite(v) for v in data[k].values()) for k in NEURAL)
        neg=polarity(p,q)=='neg'
        if sim>=.8:
            if override and sim<.90 and guard:
                return swap_low(baseline,data,sim,formula,identity,neg,tau=.30,limit=.90,strict_six=True)
            return baseline
        if mode=='SWAP':
            if not guard:return baseline
            return swap_low(rank(p,q,b,.80,False,False),data,sim,formula,identity,neg,tau=tau)
        if mode=='SOLO':
            scores=z[channels.index(channel)] if channel in channels else neon[p,q][channel]
            return score_rank(order,prior,groups,scores,False) if scores else order
        if mode in ('CLIP20','CLIP25','TANH20'):
            cut=2.5 if mode=='CLIP25' else 2.
            zz=[{k:float(2*np.tanh(v/2) if mode=='TANH20' else np.clip(v,-cut,cut)) for k,v in ch.items()} for ch in z]
            scores=standardize(order,weighted(order,zz))
            revised=score_rank(order,prior,groups,scores,True) if scores else order
            return swap_low(revised,data,sim,formula,identity,neg,tau=tau if guard else .30)
        if b or (mode=='POS' and polarity(p,q)!='pos'):return baseline
        nv=neon[p,q][channel]
        if mode=='TAIL':
            if len(baseline)<3:return baseline
            rest=baseline[1:]
            by=defaultdict(list)
            for i,t in enumerate(rest):
                if f:=formula(t):by[f].append(i)
            pr=standardize(rest,{t:1/math.sqrt(i+2) for i,t in enumerate(rest)})
            return baseline[:1]+score_rank(rest,pr,by,standardize(rest,nv),False)
        signal=weighted(order,z) if mode=='PRE' else pred
        scores={sm:signal.get(sm,0.)+beta*nv.get(sm,0.) for sm in order}
        if mode=='PRE':scores=standardize(order,scores)
        out=score_rank(order,prior,groups,scores,True)
        return swap_low(out,data,sim,formula,identity,neg)
    p='NP234';queries=full[p][1]
    bins={k:[q for q in queries if polarity(p,q)==k] for k in ('pos','neg','mixed')}
    bins.update(single=[q for q in queries if panels[p]['meta'][q][1]==1],multi=[q for q in queries if panels[p]['meta'][q][1]>=2])
    for tag,qs in bins.items():
        scores={'Q6':fmean(rr(p,q,deployed[p,q,False]) for q in qs)} if qs else {}
        for c in ('v10','fiora','neon_mean','fragdiff_emformer','cross_attn'):
            if qs:scores[c]=fmean(rr(p,q,alternate(p,q,False,'SOLO',c)) for q in qs)
        print('V12_SPLIT|'+json.dumps(dict(group=tag,n=len(qs),mrr=scores)),flush=True)
    def mean_sd(qs,kind):
        vals=[]
        for q in qs:
            order,_,pred,_,_,_,_,z=prepared['NP234',q,False]
            if kind=='q6_raw':a=weighted(order,z)
            elif kind=='q6_z':a=pred
            elif kind=='neon_z':a=neon['NP234',q]['neon_mean']
            else:a=lookup['NP234',q]['neon_mean'].to_dict()
            if a:vals.append(pstdev(a.values()))
        return fmean(vals)
    print('V12_SCALE|'+json.dumps({k:mean_sd(queries,k) for k in ('q6_raw','q6_z','neon_raw','neon_z')})+'|v11_post_z=True',flush=True)
    def measure(name,cfg,cohort,clean):
        stats={}
        for label,(p,qs) in cohort.items():
            base=[deployed[p,q,False] for q in qs]
            out=[alternate(p,q,False,*cfg) for q in qs]
            d=np.array([rr(p,q,b)-rr(p,q,a) for q,a,b in zip(qs,base,out)])
            rng=np.random.default_rng(141)
            ci=np.quantile(d[rng.integers(len(qs),size=(1000,len(qs)))].mean(axis=1),[.025,.975])
            threshold=.90 if cfg[-1] is True else .80
            flips=sum(a[0]!=b[0] for q,a,b in zip(qs,base,out) if a and b and (panels[p]['direct'].get(q) or 0.)>=threshold)
            assert flips==0
            blind=None
            if clean:
                ids=[q for q in qs if (p,q,True) in prepared]
                blind=fmean(rr(p,q,alternate(p,q,True,*cfg))-rr(p,q,deployed[p,q,True]) for q in ids)
            stats[label]=dict(n=len(qs),mrr=fmean(rr(p,q,v) for q,v in zip(qs,out)),delta=float(d.mean()),ci=ci.tolist(),rd=[int(sum(d>0)),int(sum(d<0))],blind=blind,protected_flips=flips)
        return dict(name=name,stats=stats)
    def key(a):
        vals=[v['delta'] for v in a['stats'].values()]
        return min(vals),fmean(vals)
    neon_arms=[]
    for c in ('neon_mean','top2'):
        for mode,betas in [('PRE',(.05,.10,.15,.25)),('POST',(.05,.10,.15,.25)),('POS',(.10,.20)),('TAIL',(0.,))]:
            for beta in betas:neon_arms.append(measure(f'{mode}_{c}_{beta:g}',(mode,c,beta),disjoint,False))
    neon_arms.sort(key=key,reverse=True)
    for arm in neon_arms:print('V12_NEON|'+json.dumps(arm),flush=True)
    nv='NEON_SMALL_BETA_WINS' if key(neon_arms[0])[0]>0 else 'NEON_DEAD_ON_TIMSTOF'
    print('NEON_AUTOPSY_VERDICT='+nv+'|scope=tested_cache_no_adapter_bug_established',flush=True)
    simple=[(name,(mode,'',0,tau,high)) for name,mode,tau,high in [
        ('CLIP_20','CLIP20',.30,False),('CLIP_25','CLIP25',.30,False),('TANH_20','TANH20',.30,False),
        ('Q6_TAU20','SWAP',.20,False),('Q6_TAU25','SWAP',.25,False),('Q6_UNAN_80_90','SWAP',.30,True)]]
    arms=[measure(name,cfg,full,True) for name,cfg in simple]
    outlier=max(arms[:3],key=key)
    swap=max(arms[3:],key=key)
    cfg=dict(simple)[swap['name']]
    if key(outlier)[0]>0:cfg=(dict(simple)[outlier['name']][0],*cfg[1:])
    arms.append(measure('Q6_COMBO',cfg,full,True))
    for arm in arms:print('V12_CLEAN|'+json.dumps(arm),flush=True)
    promote=[a for a in arms if all(v['delta']>0 and v['blind']<=0 and (k=='NP234' or v['rd'][1]==0) for k,v in a['stats'].items())]
    print('CLEAN_Q7_VERDICT='+('BUILD_SUB_Q7_'+max(promote,key=key)['name'] if promote else 'HOLD_FOR_Q6_LB'),flush=True)
'''+s[b:]
s=s.replace("if mode=='SWAP':\n            if not guard:return baseline","if mode=='SWAP':\n            if not guard or tau==.30:return baseline")
compile(s,'v12','exec')
t=symtable.symtable(s,'v12','exec')
known=set(dir(builtins))|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_namespace() or x.is_imported()}
def missing(t):return {x.get_name() for x in t.get_symbols() if x.is_global() and x.is_referenced() and x.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
m=json.loads((r/'kernel-metadata.json').read_text())
m['code_file']='notebook.ipynb'
for k in ('id_no','docker_image'):m.pop(k,None)
assert not m['enable_gpu'] and not m['enable_internet'] and [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,2,4]
nb['cells'][0]['source']=s.splitlines(keepends=True)
(d/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('V12_AST_PASS|mounts=0/2/4|CPU|offline')

