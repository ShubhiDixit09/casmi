import json
from pathlib import Path
r=Path('work/exec141-remote');d=Path('casmi26_gold/np234_m76_unlock_lab_cpu')
nb=json.loads(next(r.glob('*.ipynb')).read_text(encoding='utf8'))
s=''.join(nb['cells'][0]['source'])
i=s.index('def evaluate_listwise(');j=s.index('def lab(',i)
s=s[:i]+'''def evaluate(panels,cohorts,prepared,rank,rr):
    labels=('NP234','NP123','ALL150')
    deployed={k:rank(*k,.80,True,False) for k in prepared}
    def sim(p,q):return panels[p]['direct'].get(q)
    for label,want in zip(labels,(.922845803,.778172704,.702331247)):
        p,qs=cohorts[label]
        assert abs(fmean(rr(p,q,deployed[p,q,False]) for q in qs)-want)<1e-6
        bands=[]
        for lo,hi in ((-np.inf,.60),(.60,.70),(.70,.80),(.80,np.inf)):
            group=[q for q in qs if sim(p,q) is not None and np.isfinite(sim(p,q)) and lo<=sim(p,q)<hi]
            bands.append([len(group),fmean(rr(p,q,deployed[p,q,False]) for q in group) if group else None])
        print('V13_BANDS|'+json.dumps([label,bands]),flush=True)
    def rerank(p,q,b,low,mid):
        order,data,pred,prior,groups,pooled,spread,_=prepared[p,q,b]
        base=deployed[p,q,b]
        v=sim(p,q)
        if v is None or not np.isfinite(v) or v>=.80 or not pred:return base
        cfg=low if v<.70 else mid
        if cfg is None:return base
        alpha,power,fw,keep=cfg
        if power!=.5:prior=standardize(order,{t:1/(i+1)**power for i,t in enumerate(order)})
        if keep:
            slots_by_group={k:[i for i in ix if order[i]!=base[0]] for k,ix in groups.items()}
            slots_by_group={k:ix for k,ix in slots_by_group.items() if ix}
        else:
            slots_by_group=groups
        out=list(order)
        for slots in slots_by_group.values():
            sorted_slots=sorted(slots,key=lambda i:(-(prior.get(order[i],0.)+alpha*pred.get(order[i],0.)),i))
            for dst,src in zip(slots,sorted_slots):out[dst]=order[src]
        if keep:
            out=[base[0]]+[t for t in out if t!=base[0]]
        if spread>1e-9:
            mu=fmean(pooled.values())
            start=int(keep)
            out=out[:start]+[out[i] for i in sorted(range(start,len(out)),key=lambda i:(-(1/(i+1)+fw*(pooled.get(formula(out[i]),mu)-mu)/spread),i))]
        return swap_low(out,data,v,formula,identity,panels[p]['meta'][q][0]=='negative')
    def evaluate_arm(name,low=None,mid=None):
        stats={}
        for label in labels:
            p,qs=cohorts[label]
            out=[rerank(p,q,False,low,mid) for q in qs]
            assert all(row==deployed[p,q,False] for q,row in zip(qs,out) if (sim(p,q) or 0.)>=.8)
            vals=[rr(p,q,row) for q,row in zip(qs,out)]
            d=np.array([value-rr(p,q,deployed[p,q,False]) for q,value in zip(qs,vals)])
            draws=np.random.default_rng(147).integers(len(qs),size=(1000,len(qs)))
            ci=np.quantile(d[draws].mean(axis=1),[.025,.975])
            blind=[q for q in qs if (p,q,True) in prepared]
            assert all(rerank(p,q,True,low,mid)==deployed[p,q,True] for q in blind if (sim(p,q) or 0.)>=.8)
            bd=fmean(rr(p,q,rerank(p,q,True,low,mid))-rr(p,q,deployed[p,q,True]) for q in blind)
            stats[label]=dict(mrr=fmean(vals),d=float(d.mean()),ci=ci.tolist(),rd=[int(sum(d>0)),int(sum(d<0))],blind=bd,ge80=0)
        return dict(name=name,stats=stats)
    low={k:(a,p,f,False) for k,a,p,f in [('LOW_A25',2.5,.5,.3),('LOW_A30',3,.5,.3),('LOW_A40',4,.5,.3),('LOW_P33',2,.33,.3),('LOW_P25',2,.25,.3),('LOW_FW45',2,.5,.45),('LOW_A30_FW45',3,.5,.45)]}
    mid={k:(a,.5,.3,keep) for k,a,keep in [('MID_A10',1,False),('MID_A15',1.5,False),('MID_KEEP1',2,True)]}
    def passes(a):return all(s['d']>0 and s['blind']<=0 and s['rd'][0]>s['rd'][1] for s in a['stats'].values())
    def key(a):
        vals=[s['d'] for s in a['stats'].values()]
        return passes(a),min(vals),fmean(vals)
    aa=[evaluate_arm(k,low=v) for k,v in low.items()]
    bb=[evaluate_arm(k,mid=v) for k,v in mid.items()]
    a=max(aa,key=key)['name'];b=max(bb,key=key)['name']
    arms=sorted(aa+bb+[evaluate_arm('TWO_REGIME_BEST',low[a],mid[b])],key=key,reverse=True)
    print(f'V13_COMBO|low={a}|mid={b}',flush=True)
    for rec in arms:print('V13_ARM|'+json.dumps(rec),flush=True)
    print('V13_VERDICT='+('BUILD_SUB_Q8_'+arms[0]['name'] if passes(arms[0]) else 'HARD_FREEZE_SLOT1_Q6_59692608'),flush=True)

'''+s[j:]
s=s.replace('evaluate_listwise(panels,cohorts,prepared,rank,rr)','evaluate(panels,cohorts,prepared,rank,rr)')
compile(s,'v13','exec')
m=json.loads((r/'kernel-metadata.json').read_text())
m['code_file']='notebook.ipynb'
for k in ('id_no','docker_image'):m.pop(k,None)
assert not m['enable_gpu'] and not m['enable_internet'] and not m['enable_tpu']
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,2,4]
nb['cells'][0]['source']=s.splitlines(keepends=True)
(d/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('V13_COMPILE_PASS')

