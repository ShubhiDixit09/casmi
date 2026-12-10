def lab(panels):
    from sklearn.linear_model import LogisticRegression
    cohorts={'NP234':panels['NP234']['ids'],'M76':panels['M76']['np_ids']}
    names=(*NEURAL,'iceberg','glacier','fiora')
    keys={(p,q):panels[p]['truth'][q] for p,qs in cohorts.items() for q in qs}
    groups={k:i%10 for i,k in enumerate(sorted(set(keys.values())))}
    sim=lambda p,q:panels[p]['direct'].get(q,1.)
    print(f'UNLOCK_GROUPS|rows={len(keys)}|unique={len(groups)}|shared={len(set(panels["NP234"]["truth"].values())&{keys["M76",q] for q in cohorts["M76"]})}',flush=True)
    def neg(p,q):
        return panels[p]['meta'][q][0]=='negative'
    pairs={}
    features={}
    def get_features(p,q,b):
        d=panels[p]
        order=d['anchor'][b][q]
        values=d['channels'](q,b,'all',d['physics'])
        z=[standardize(order,values[k]) for k in names]
        return order,{s:np.array([v.get(s,0.) for v in z]) for s in order},values
    for p,qs in cohorts.items():
        for q in qs:
            if sim(p,q)>=.8:continue
            order,x,_=features[p,q,False]=get_features(p,q,False)
            if q in panels[p]['blind']:
                features[p,q,True]=get_features(p,q,True)
            dif=[x[s]-x[t] for s in order if identity(s)==keys[p,q] for t in order
                 if identity(t) not in (None,keys[p,q]) and formula(s) and formula(s)==formula(t)]
            if dif:pairs[p,q]=np.asarray(dif)
    # The transfer model excludes every target identity, even when it also occurs in NP234.
    foreign={keys['M76',q] for q in cohorts['M76']}
    def fit(training,negative):
        chunks=[pairs[p,q] for p,q in training if (p,q) in pairs and neg(p,q)==negative]
        if not chunks:return None
        d=np.concatenate(chunks)
        return LogisticRegression(C=.05,solver='liblinear',fit_intercept=False,max_iter=1000).fit(
            np.r_[d,-d],np.r_[np.ones(len(d)),np.zeros(len(d))]).coef_[0]
    fit_sets={
        'NP_OOF':{f:[(p,q) for p,q in keys if p=='NP234' and groups[keys[p,q]]!=f] for f in range(10)},
        'TRANSFER':{-1:[(p,q) for p,q in keys if p=='NP234' and keys[p,q] not in foreign]},
        'POOL':{f:[(p,q) for p,q in keys if groups[keys[p,q]]!=f] for f in range(10)},
    }
    models={mode:{(f,n):fit(t,n) for f,t in folds.items() for n in (False,True)}
            for mode,folds in fit_sets.items()}
    if any(w is None for d in models.values() for w in d.values()):raise RuntimeError('A grouped training slice has no usable pairs')
    for mode,trained in models.items():
        for n in (False,True):
            vectors=[v for (_,negative),v in trained.items() if negative==n]
            print(f'UNLOCK_WEIGHTS|mode={mode}|neg={n}|mean='+','.join(f'{v:.9f}' for v in np.mean(vectors,axis=0)),flush=True)
    for n in (False,True):
        w=fit(list(keys),n)
        print(f'UNLOCK_POOLED_FULL|neg={n}|weights='+','.join(f'{v:.9f}' for v in w),flush=True)
    def swap(order,data,p,q,mode,threshold,gate):
        if not threshold or sim(p,q)>=gate or len(order)<2:return order
        phys=[k for k in ('iceberg','glacier') if data[k]]
        if mode=='4of4':
            if phys:return order
        elif neg(p,q) and data['fiora']:
            phys=['fiora']
        elif len(phys)==1 and mode=='unanimous':
            return order
        z=[standardize(order,data[k]) for k in (*NEURAL,*phys)]
        leader=order[0]
        picks=[]
        for i,s in enumerate(order[1:],1):
            if not formula(s) or formula(s)!=formula(leader) or identity(s)==identity(leader):continue
            m=[d[s]-d[leader] if s in d and leader in d else None for d in z]
            if any(v is None or v<threshold for v in m[:4]):continue
            if mode=='unanimous' and any(v is None or v<threshold for v in m):continue
            if mode=='super' and any(v is not None and v<-.5 for v in m[4:]):continue
            picks.append((min(v for v in m if v is not None),-i))
        if not picks:return order
        i=-max(picks)[1]
        return [order[i],leader,*order[1:i],*order[i+1:]]
    @lru_cache(None)
    def mass(s):
        m=Chem.MolFromSmiles(s)
        return rdMolDescriptors.CalcExactMolWt(m) if m else None
    @lru_cache(None)
    def pred(mode,p,q,b):
        order,x,data=features[p,q,b]
        w=models[mode][-1 if mode=='TRANSFER' else groups[keys[p,q]],neg(p,q)]
        return standardize(order,{s:float(v@w) for s,v in x.items()})
    def predict(mode,p,q,b,config):
        prior,alpha,gate,lock,fw,fg,swap_mode,tau,sg,massfit=config
        if (p,q,b) not in features:return panels[p]['anchor'][b][q]
        order,_,data=features[p,q,b]
        s=sim(p,q)
        if s>=gate:return order
        if prior=='two':
            alpha=alpha if s<.50 else 1.
        ranks=np.arange(1,len(order)+1,dtype=float)
        v=1/np.sqrt(ranks) if prior=='sqrt' else np.log1p(1/ranks) if prior=='log' else 1/ranks
        z=standardize(order,dict(zip(order,v)))
        spectral=pred(mode,p,q,b)
        grouped=defaultdict(list)
        for i,t in enumerate(order):
            if (i or not lock or s<.70) and formula(t):grouped[formula(t)].append(i)
        def mass_key(t):
            target=panels[p]['mass'].get(q)
            m=mass(t)
            return -abs(1e5*(target/m-1)) if target and m else -float('inf')
        result=list(order)
        for slots in grouped.values():
            for dst,src in zip(slots,sorted(slots,key=lambda i:(-(spectral.get(order[i],0.) if math.isinf(alpha) else z.get(order[i],0.)+alpha*spectral.get(order[i],0.)),
                                                             -mass_key(order[i]) if massfit else 0,i))):
                result[dst]=order[src]
        if fw and s<fg:
            evidence=defaultdict(list)
            for t in result:
                if formula(t):evidence[formula(t)].append(spectral.get(t,0.))
            vals={f:(fmean(v)+max(v))/2 for f,v in evidence.items()}
            if len(vals)>1 and pstdev(vals.values())>1e-9:
                mu,sd=fmean(vals.values()),pstdev(vals.values())
                start=int(lock and s>=.70)
                result=result[:start]+[result[i] for i in sorted(range(start,len(result)),
                    key=lambda i:(-(1/(i+1)+fw*(vals.get(formula(result[i]),mu)-mu)/sd),i))]
        return swap(result,data,p,q,swap_mode,tau,sg)
    refs={}
    for p,qs in cohorts.items():
        d=panels[p]
        refs[p]={label:np.asarray([reciprocal(table[False][q],keys[p,q],identity) for q in qs])
                 for label,table in [('Q3',d['ref']),('Sparse',d['anchor']),('M1',d['m1'])]}
    def evaluate(mode,p,label,config):
        d=panels[p];qs=cohorts[p]
        v=np.array([reciprocal(predict(mode,p,q,False,config),keys[p,q],identity) for q in qs])
        ix=np.random.default_rng(125).integers(len(qs),size=(1000,len(qs)))
        paired=[q for q in qs if q in d['blind']]
        fields=[]
        for name,base in refs[p].items():
            delta=v-base
            ci=np.quantile(delta[ix].mean(1),[.025,.975])
            fields.append(f'{name}={delta.mean():+.8f}[{ci[0]:+.8f},{ci[1]:+.8f}]/{sum(delta>0)}/{sum(delta<0)}')
        blind=fmean(reciprocal(predict(mode,p,q,True,config),keys[p,q],identity)-
                    reciprocal(d['ref'][True][q],keys[p,q],identity) for q in paired)
        print(f'UNLOCK|{mode}|{p}|{label}|MRR={v.mean():.8f}|blind_n={len(paired)}|blind_Q3={blind:+.8f}|'+ '|'.join(fields),flush=True)
        return v.mean()
    def go(label,conf):
        return evaluate('NP_OOF','NP234',label,conf),evaluate('TRANSFER','M76',label,conf)
    candidates=[]
    for prior,k in [('recip',a) for a in (1.,1.5,2.,3.,5.,float('inf'))]+[(p,a) for p in ('sqrt','log') for a in (1.,1.5,2.)]+[('two',a) for a in (2.5,float('inf'))]:
        for gate,lock in ((.7,False),(.8,True),(.8,False)):
            conf=(prior,k,gate,lock,0.,0.,'none',0.,0.,False)
            label=f'PRIOR_{prior}_A{k:g}_G{gate:g}_L{int(lock)}'
            a,b=go(label,conf)
            candidates.append((a,b,label,conf))
    # Select on NP234 OOF only. The target transfer results do not pick the grid anchor.
    best=max(candidates,key=lambda s:s[0])
    first=best[3][:4]
    overlays=[(0.,0.,'none',0.,0.,True)]
    overlays += [(w,g,'none',0.,0.,False) for w in (.15,.20,.30) for g in (.7,.8)]
    overlays += [(0.,0.,m,t,g,False) for m in ('unanimous','super','4of4') for t in (.15,.20,.25,.30)
                 for g in ((.8,) if m=='4of4' else (.7,.75))]
    overlays += [(.20,g,'unanimous',t,.70,False) for g in (.70,.80) for t in (.15,.20,.25,.30)]
    for ov in overlays:
        conf=first+ov
        label='OVERLAY_'+','.join(map(str,ov))
        a,b=go(label,conf)
        candidates.append((a,b,label,conf))
    for a,b,label,conf in sorted(candidates,key=lambda s:s[0],reverse=True)[:6]:
        print(f'UNLOCK_SELECTED|label={label}|config={conf}|NP234={a:.8f}|M76={b:.8f}',flush=True)
        evaluate('POOL','NP234',label,conf)
        evaluate('POOL','M76',label,conf)
