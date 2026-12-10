def lab(panels):
    from scipy.optimize import minimize
    from scipy.special import expit
    from scipy.stats import rankdata

    cohorts={'NP234':('NP234',panels['NP234']['ids']),
             'NP123':('M76',panels['M76']['np_ids']),
             'ALL150':('M76',panels['M76']['ids'])}
    channels=(*NEURAL,'iceberg','glacier','fiora')
    keys={(p,q):d['truth'][q] for p,d in panels.items() for q in d['ids']}
    fit_keys={keys[p,q] for p,qs in (cohorts['NP234'],cohorts['NP123']) for q in qs}
    folds={k:i%10 for i,k in enumerate(sorted(fit_keys))}
    foreign123={keys['M76',q] for q in cohorts['NP123'][1]}
    foreign150={keys['M76',q] for q in cohorts['ALL150'][1]}
    sim=lambda p,q:panels[p]['direct'].get(q,1.)
    prepared={};pairs={}
    for p,d in panels.items():
        for b,qs in ((False,d['ids']),(True,d['blind'])):
            for q in qs:
                order=d['anchor'][b][q]
                raw=d['channels'](q,b,'all',d['physics'])
                x=np.asarray([[np.nan if raw[c].get(t) is None else raw[c][t] for c in channels]
                              for t in order],dtype=float)
                forms=[formula(t) for t in order];ids=[identity(t) for t in order]
                groups=defaultdict(list)
                for i,f in enumerate(forms):
                    if f:groups[f].append(i)
                standardized=[standardize(order,raw[c]) for c in channels]
                z=np.asarray([[v.get(t,0.) for v in standardized] for t in order])
                prepared[p,q,b]=(order,x,groups,z,raw)
                if p!='NP234' or b or sim(p,q)>=.80:continue
                match=[(i,j) for i,k in enumerate(ids) if k==keys[p,q] and forms[i]
                       for j,h in enumerate(ids) if h not in (None,k) and forms[j]==forms[i]]
                if match:pairs[q]=np.asarray(match).T
    qnp=cohorts['NP234'][1]
    training={f:[q for q in qnp if q in pairs and folds[keys['NP234',q]]!=f] for f in range(10)}
    training[-1]=[q for q in qnp if q in pairs and keys['NP234',q] not in foreign123]
    training[-2]=[q for q in qnp if q in pairs and keys['NP234',q] not in foreign150]
    if set(training[-1])==set(training[-2]):training[-2]=training[-1]
    print(f'NP234_TRANSFER_GROUPS|excluded_np123={sum(keys["NP234",q] in foreign123 for q in qnp)}'
          f'|excluded_all150={sum(keys["NP234",q] in foreign150 for q in qnp)}',flush=True)
    def fold_for(p,q):
        return folds[keys[p,q]] if p=='NP234' else -1 if q in foreign_query_ids else -2
    foreign_query_ids=set(cohorts['NP123'][1])
    def channel_sd(qs):
        x=np.concatenate([prepared['NP234',q,False][1] for q in qs])
        return np.array([np.std(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in x.T])
    sds={f:channel_sd(qs) for f,qs in training.items()}
    def matrix(p,q,b,k,blend,f):
        _,raw,groups,z,_=prepared[p,q,b]
        if not k:return z
        out=z.copy()
        for slots in groups.values():
            if not 2<=len(slots)<=5:continue
            for c in range(len(channels)):
                vals=raw[slots,c];ok=np.isfinite(vals)
                if ok.sum()<2:continue
                a=vals[ok]
                denom=np.hypot(a.std(),k*sds[f][c])
                local=(a-a.mean())/denom if denom>1e-9 else np.zeros(len(a))
                if blend:
                    ranks=rankdata(a)
                    pct=(ranks-ranks.mean())/ranks.std() if ranks.std()>1e-9 else np.zeros(len(a))
                    local=.5*local+.5*pct
                out[slots,c]=0.
                out[np.asarray(slots)[ok],c]=local
        return out
    def fit(f,k=0.,blend=False):
        d=np.concatenate([x[i]-x[j] for q in training[f] for i,j in [pairs[q]]
                          for x in [matrix('NP234',q,False,k,blend,f)]])
        def loss(w):
            m=d@w
            return 2*np.logaddexp(0,-m).sum()+10*np.dot(w,w),-2*d.T@expit(-m)+20*w
        opt=minimize(loss,np.zeros(7),jac=True,method='L-BFGS-B',bounds=[(0.,None)]*7,
                     options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
        if not opt.success or not np.isfinite(opt.x).all():raise RuntimeError(opt.message)
        return opt.x
    base_models={f:fit(f) for f in training}
    def rank(p,q,b,gate=.8,override=None,k=0.,blend=False,model=None,pure=False):
        order,_,groups,_,data=prepared[p,q,b]
        s=sim(p,q)
        if not pure and s>=gate:return order
        if override=='six' and s>=.80:
            lead=order[0]
            z=[standardize(order,data[c]) for c in channels[:6]]
            picks=[]
            for i,t in enumerate(order[1:],1):
                if not formula(lead) or formula(t)!=formula(lead) or identity(t) in (None,identity(lead)):continue
                if not all(lead in v and t in v for v in z):continue
                margins=[v[t]-v[lead] for v in z]
                if min(margins)>=.30:picks.append((min(margins),-i))
            if not picks:return order
            i=-max(picks)[1]
            return [order[i],lead,*order[1:i],*order[i+1:]]
        f=fold_for(p,q)
        x=matrix(p,q,b,k,blend,f)
        z=standardize(order,dict(zip(order,x@(base_models if model is None else model)[f])))
        base=standardize(order,{t:1/math.sqrt(i+1) for i,t in enumerate(order)})
        alpha=1. if override=='alpha' and s>=.8 else 2.
        result=list(order)
        for slots in groups.values():
            for dst,src in zip(slots,sorted(slots,key=lambda i:(-(z.get(order[i],0.) if pure else base.get(order[i],0.)+alpha*z.get(order[i],0.)),i))):
                result[dst]=order[src]
        if pure or (override is not None and s>=.80):return result
        pooled={k:(fmean(z.get(order[i],0.) for i in v)+max(z.get(order[i],0.) for i in v))/2 for k,v in groups.items()}
        if len(pooled)>1 and pstdev(pooled.values())>1e-9:
            mu,sd=fmean(pooled.values()),pstdev(pooled.values())
            result=[result[i] for i in sorted(range(len(result)),key=lambda i:(-(1/(1+i)+.30*(pooled.get(formula(result[i]),mu)-mu)/sd),i))]
        return result
    rank_base={(p,q,b):rank(p,q,b) for p,q,b in prepared}
    rr=lambda p,q,row:reciprocal(row,keys[p,q],identity)
    vals={label:fmean(rr(p,q,rank_base[p,q,False]) for q in qs) for label,(p,qs) in cohorts.items()}
    print(f'NP234_V5_PARITY|NP234={vals["NP234"]:.9f}|NP123={vals["NP123"]:.9f}|ALL150={vals["ALL150"]:.9f}',flush=True)
    if abs(vals['NP234']-.922387927)>=1e-6 or abs(vals['NP123']-.780863374)>=1e-6:
        raise RuntimeError('Q4 parity failed')
    def truth_rank(q,row):
        return next((i for i,t in enumerate(row[:25],1) if identity(t)==keys['NP234',q]),None)
    cnt=Counter()
    k0=pd.read_csv(np_cache/'k0_submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.to_dict()
    for q in qnp:
        order=rank_base['NP234',q,False]
        actual=truth_rank(q,order)
        if actual==1:continue
        if actual is None or formula(order[0])!=formula(order[actual-1]):raise RuntimeError(f'Unexpected recall miss {q}')
        s=sim('NP234',q)
        n=sum(formula(t)==formula(order[actual-1]) for t in order)
        pure=truth_rank(q,rank('NP234',q,False,pure=True))
        cnt['total']+=1
        cnt['sim_ge90' if s>=.9 else 'sim_80_90' if s>=.8 else 'sim_70_80' if s>=.7 else 'sim_lt70']+=1
        cnt['q4_pure_linear_puts_truth_rank1']+=pure==1
        cnt['group_size_2_to_4' if n<5 else 'group_size_ge5']+=1
        if s>=.80 or pure==1:
            print(f'NP234_27MISS|{q}|{panels["NP234"]["meta"][q][0]}|sim={s:.8f}|group={n}'
                  f'|k0_rank={truth_rank(q,k0[q].split(";"))}|q4_rank={actual}|pure_msagg_rank={pure}',flush=True)
    print('NP234_27MISS_SUMMARY|'+'|'.join(f'{k}={cnt[k]}' for k in
          ('total','sim_ge90','sim_80_90','sim_70_80','sim_lt70','q4_pure_linear_puts_truth_rank1','group_size_2_to_4','group_size_ge5')),flush=True)
    if cnt['total']!=27:raise RuntimeError('27-miss parity failed')
    def evaluate(name,**kwargs):
        for label,(p,qs) in cohorts.items():
            b=np.asarray([rr(p,q,rank_base[p,q,False]) for q in qs])
            result=[rank(p,q,False,**kwargs) for q in qs]
            v=np.asarray([rr(p,q,r) for q,r in zip(qs,result)])
            delta=v-b
            draws=np.random.default_rng(129).integers(len(qs),size=(1000,len(qs)))
            lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
            flips=np.asarray([identity(r[0])!=identity(rank_base[p,q,False][0]) for q,r in zip(qs,result)])
            mask=np.asarray([sim(p,q)>=.80 for q in qs])&flips
            fixed=sum(f and sim(p,q)>=.90 for f,q in zip(flips,qs))
            if fixed:raise RuntimeError('Class-1 shield was broken')
            paired=[q for q in qs if (p,q,True) in prepared]
            blind=fmean(rr(p,q,rank(p,q,True,**kwargs))-rr(p,q,rank_base[p,q,True]) for q in paired)
            print(f'NP234_V5|{name}|{label}|MRR={v.mean():.9f}|delta={delta.mean():+.9f}|ci={lo:+.9f},{hi:+.9f}'
                  f'|rd={sum(delta>0)}/{sum(delta<0)}|blind={blind:+.9f}|blind_n={len(paired)}'
                  f'|class1_ge90_flips={fixed}|ge80_flips={sum(mask)}|ge80_rd={sum(mask&(delta>0))}/{sum(mask&(delta<0))}',flush=True)
    for name,opts in [('SHIELD_85',dict(gate=.85)),('SHIELD_90',dict(gate=.90)),
                      ('TIERED_ALPHA1',dict(gate=.90,override='alpha')),('TIERED_6OF6',dict(gate=.90,override='six'))]:
        evaluate(name,**opts)
    for k in (.10,.25,.40,.60):
        for blend in (False,True):
            evaluate(f'SHRINK_{k:g}_{"BLEND" if blend else "Z"}_FIXED',k=k,blend=blend)
            evaluate(f'SHRINK_{k:g}_{"BLEND" if blend else "Z"}_REFIT',k=k,blend=blend,
                     model={f:fit(f,k,blend) for f in training})
