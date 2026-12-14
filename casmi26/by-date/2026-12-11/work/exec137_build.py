import json,ast
from pathlib import Path
p=Path('casmi26_gold/np234_m76_unlock_lab_cpu/notebook.ipynb')
n=json.loads(next(Path('work/exec134-cpu-remote').glob('*.ipynb')).read_text(encoding='utf8'))
s=''.join(n['cells'][0]['source'])
i=s.index('    anchor={k:rank(');j=s.index('\nfrom math import isfinite\nimport math',i)
s=s[:i]+'''    evaluate_listwise(panels,cohorts,prepared,rank,rr)
'''+s[j:]
s=s.replace('prepared[p,q,b]=(order,data,pred,prior,groups,pooled,spread)','prepared[p,q,b]=(order,data,pred,prior,groups,pooled,spread,z)')
s=s.replace('def rank(p,q,b,shield,swap,tier):','def rank(p,q,b,shield,swap,tier,weights=None,joint=False):')
s=s.replace('order,data,pred,prior,groups,pooled,spread=prepared[p,q,b]','order,data,pred,prior,groups,pooled,spread,z=prepared[p,q,b]')
key='        if s is None or not np.isfinite(s) or s>=shield or not pred:return order'
assert s.count(key)==1
s=s.replace(key,'''        if s is None or not np.isfinite(s) or s>=shield:return order
        if weights is not None:
            raw={t:sum(w*ch.get(t,0.) for w,ch in zip(weights,z)) for t in order}
            pred=standardize(order,raw)
            evidence=raw if joint else pred
            pooled={f:(fmean(evidence[order[i]] for i in slots)+max(evidence[order[i]] for i in slots))/2 for f,slots in groups.items()}
            spread=pstdev(pooled.values()) if len(pooled)>1 else 0.
            if joint:pred=raw
        if not pred:return order''')
s=s.replace('alpha=1. if tier and s>=.70 else 2.','alpha=1. if joint or (tier and s>=.70) else 2.')
a='''
def evaluate_listwise(panels,cohorts,prepared,rank,rr):
    from scipy.optimize import minimize
    from scipy.special import logsumexp,expit
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    labels=('NP234','NP123','ALL150')
    expected=(.922845803,.778172704,.702331247)
    deployed={k:rank(*k,.80,True,False) for k in prepared}
    for label,want in zip(labels,expected):
        p,qs=cohorts[label]
        value=fmean(rr(p,q,deployed[p,q,False]) for q in qs)
        assert abs(value-want)<1e-6,(label,value,want)
        print(f'Q6_V9_PARITY|{label}|{value:.9f}',flush=True)
    truth=panels['NP234']['truth']
    folds={k:i%10 for i,k in enumerate(sorted(set(truth.values())|{panels['M76']['truth'][q] for q in cohorts['NP123'][1]}))}
    records={}
    for q,key in truth.items():
        sim=panels['NP234']['direct'].get(q)
        if sim is None or not np.isfinite(sim) or sim>=.80:continue
        order,_,_,prior,groups,_,_,z=prepared['NP234',q,False]
        for ix in groups.values():
            hits=[i for i in ix if identity(order[i])==key]
            others=[i for i in ix if identity(order[i]) not in (None,key)]
            if not hits or not others:continue
            inds=hits[:1]+others
            records[q]=(np.array([[ch.get(order[i],0.) for ch in z] for i in inds]),np.array([prior.get(order[i],0.) for i in inds]))
            break
    training={f:[q for q in records if folds[truth[q]]!=f] for f in range(10)}
    for label in labels[1:]:
        p,qs=cohorts[label]
        excluded={panels[p]['truth'][q] for q in qs}
        training[label]=[q for q in records if truth[q] not in excluded]
        assert not ({truth[q] for q in training[label]} & excluded)
        print(f'Q6_V9_TRANSFER|{label}|shared={len(set(truth.values()) & excluded)}|fit_overlap=0',flush=True)
    training['FULL']=list(records)
    def weights(qs,mode,temp,lam):
        matrices=[records[q][0] for q in qs]
        priors=[records[q][1] for q in qs]
        if mode=='PAIR':
            d=np.concatenate([x[0]-x[1:] for x in matrices])
            def loss(w):
                m=d@w
                return 2*np.logaddexp(0,-m).sum()+10*np.dot(w,w),-2*d.T@expit(-m)+20*w
        else:
            k=max(map(len,matrices))
            x=np.zeros((len(qs),k,7))
            offset=np.full((len(qs),k),-np.inf)
            for i,(mat,prior) in enumerate(zip(matrices,priors)):
                x[i,:len(mat)]=mat
                offset[i,:len(mat)]=prior if mode=='JOINT' else 0.
            def loss(w):
                logits=(x@w+offset)/temp
                norm=logsumexp(logits,axis=1)
                probs=np.exp(logits-norm[:,None])
                grad=(np.einsum('ij,ijk->k',probs,x)-x[:,0].sum(axis=0))/temp+lam*w
                return (norm-logits[:,0]).sum()+lam*np.dot(w,w)/2,grad
        opt=minimize(loss,np.zeros(7),jac=True,method='L-BFGS-B',bounds=[(0.,None)]*7,options={'maxiter':1000,'ftol':1e-12})
        assert opt.success and (opt.x>=0).all(),opt.message
        return opt.x
    def predictions(models,label,joint):
        p,qs=cohorts[label]
        return {(q,b):rank(p,q,b,.80,True,False,models[folds[truth[q]] if p=='NP234' else label],joint)
                for q in qs for b in (False,True) if (p,q,b) in prepared}
    pair={f:weights(qs,'PAIR',1,1) for f,qs in training.items() if f!='FULL'}
    refs={l:predictions(pair,l,False) for l in labels}
    arms=[]
    for mode in ('CHANNEL','JOINT'):
        for temp in (.5,1.):
            for lam in (1.,5.,15.,30.):
                models={f:weights(qs,mode,temp,lam) for f,qs in training.items()}
                stats={}
                for label in labels:
                    p,qs=cohorts[label]
                    alt=predictions(models,label,mode=='JOINT')
                    obs=np.array([rr(p,q,alt[q,False]) for q in qs])
                    blind=[q for q in qs if (q,True) in alt]
                    def summary(ref):
                        d=obs-np.array([rr(p,q,ref[q,False]) for q in qs])
                        draws=np.random.default_rng(137).integers(len(qs),size=(1000,len(qs)))
                        bd=fmean(rr(p,q,alt[q,True])-rr(p,q,ref[q,True]) for q in blind)
                        return dict(delta=float(d.mean()),ci=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist(),rd=[int(sum(d>0)),int(sum(d<0))],blind=bd)
                    stats[label]=dict(mrr=float(obs.mean()),pair=summary(refs[label]),deployed=summary({(q,b):deployed[p,q,b] for q,b in alt}))
                arm=dict(mode=mode,temp=temp,lam=lam,stats=stats,weights=models['FULL'].tolist())
                arm['pass']=all(v['pair']['delta']>0 and v['pair']['blind']<=0 for v in stats.values())
                arms.append(arm)
    arms.sort(key=lambda a:(a['pass'],min(v['pair']['delta'] for v in a['stats'].values()),fmean(v['pair']['delta'] for v in a['stats'].values())),reverse=True)
    for label in labels:
        p,qs=cohorts[label]
        print(f'Q6_V9_PAIR|{label}|{fmean(rr(p,q,refs[label][q,False]) for q in qs):.9f}',flush=True)
    for arm in arms[:6]:print('Q6_V9_ARM|'+json.dumps(arm),flush=True)
    print('Q6_V9_VERDICT|'+('PROMOTE_LISTWISE_TO_Q7' if arms[0]['pass'] else 'FREEZE_CLEAN_LINE_AT_Q6_Q4'),flush=True)

'''
s=s.replace('def lab(panels):',a+'def lab(panels):',1)
compile(s,'v9','exec')
m=json.loads((p.parent/'kernel-metadata.json').read_text())
assert m['enable_gpu'] is False and m['enable_internet'] is False and [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,2,3]
n['cells'][0]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,indent=1),encoding='utf8')

