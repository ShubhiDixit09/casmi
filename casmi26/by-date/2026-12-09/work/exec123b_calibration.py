def calibrate_np234(baseline, truth, direct, library, blind_ids, records, identify, get_formula, rerank):
    from sklearn.linear_model import LogisticRegression
    neural = defaultdict(dict)
    physical = []
    for row in records:
        if row['view']=='spectrum':
            physical.append(row)
        elif row['native'] is not None:
            neural[row['query_id'],row['blind'],row['view'],row['channel']][row['smiles']]=row['native']
    native = pool_physics(physical,'native')
    sparse_native = pool_physics(physical,'native',.25)
    names=(*NEURAL,'iceberg','glacier','fiora')
    ids=sorted(baseline)
    blind_ids=sorted(blind_ids)
    negatives={q for q,rows in source_groups.items() if all(str(r.ionization_mode).lower()=='negative' for r in rows)
               and any(str(r.adduct)=='[M-H]-' for r in rows)}
    def data(q,b,view,p):
        return {**{k:neural[q,b,view,k] for k in NEURAL},
                **{k:{s:p[q,b,k,s] for s in baseline[q] if (q,b,k,s) in p} for k in PHYSICS}}
    sparse_data={(q,b):data(q,b,'all',sparse_native) for b,qs in ((False,ids),(True,blind_ids)) for q in qs}
    def keep(q,values,exact):
        order=baseline[q]
        if len(order)<3 or library.get(q,0.)>=.825 or not all(values[k] for k in NEURAL):return order
        ice,gl=bool(values['iceberg']),bool(values['glacier'])
        if exact and not (ice and gl):return order
        if ice and gl:
            channels=('iceberg','glacier',*NEURAL);weights=(.25,.25,.22,.10,.10,.08)
        elif ice or gl:
            channels=('iceberg' if ice else 'glacier',*NEURAL);weights=(.34,.26,.14,.14,.12)
        else:
            channels=NEURAL;weights=(.48,.22,.16,.14)
        tail=order[1:]
        idx=rerank(tail,None,[1/(j+2) for j in range(len(tail))],[get_formula(s) or '' for s in tail],
                   [values[k] for k in channels],list(weights),top_n=len(tail),min_covered=2)
        return [order[0],*[tail[i] for i in idx]]
    refs={k:read_ranks(k.lower()) for k in ('K0','K2','M1')}
    rr=lambda q,row:reciprocal(row,truth[q],identify)
    base_rr={k:np.asarray([rr(q,table[q]) for q in ids]) for k,table in refs.items()}
    draws=np.random.default_rng(123).integers(len(ids),size=(1000,len(ids)))
    def evaluate(label,rank):
        real={q:rank(q,False) for q in ids}
        blind={q:rank(q,True) for q in blind_ids}
        v=np.array([rr(q,real[q]) for q in ids])
        chunks=[]
        for k,base in base_rr.items():
            d=v-base
            lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
            bg=fmean(rr(q,blind[q])-rr(q,refs[k][q]) for q in blind_ids)
            chunks.append(f'{k}_delta={d.mean():+.7f}|{k}_ci={lo:+.7f},{hi:+.7f}|{k}_rd={sum(d>0)}/{sum(d<0)}|{k}_blind={bg:+.7f}')
        print(f'NP234_CAL|arm={label}|MRR25={v.mean():.7f}|Recall25={(v>0).mean():.7f}'
              f'|n={len(ids)}|blind_n={len(blind_ids)}|'+ '|'.join(chunks),flush=True)
    for label,table in refs.items():
        evaluate(label,lambda q,b:table[q])
    evaluate('Q1_replay',lambda q,b:keep(q,data(q,b,'positive',native),True))
    anchor={(q,b):keep(q,v,False) for (q,b),v in sparse_data.items()}
    evaluate('ALLPOL_sparse025',lambda q,b:anchor[q,b])
    for flag in (False,True):
        evaluate('Q3_transfer' if flag else 'Q3_SAFE_transfer',
                 lambda q,b:_q3_stack(anchor[q,b],sparse_data[q,b],direct.get(q,1.),get_formula,identify,q in negatives,flag,None))
    eligible=[q for q in ids if direct.get(q,1.)<.80]
    folds={q:i%10 for i,q in enumerate(eligible)}
    features={}
    for q,b in anchor:
        order=anchor[q,b]
        z=[standardize(order,sparse_data[q,b][k]) for k in names]
        features[q,b]={s:np.array([v.get(s,0.) for v in z]) for s in order}
    pairs={}
    for q in eligible:
        x=features[q,False];order=anchor[q,False]
        differences=[x[s]-x[t] for s in order if identify(s)==truth[q] for t in order
                     if identify(t) not in (None,truth[q]) and get_formula(s)==get_formula(t)]
        if differences:pairs[q]=np.asarray(differences)
    def fit(c,fold,mode):
        chunks=[x for q,x in pairs.items() if folds[q]!=fold and
                (mode=='joint' or (q in negatives)==(mode=='neg'))]
        if not chunks:return None
        d=np.concatenate(chunks)
        model=LogisticRegression(C=c,solver='liblinear',fit_intercept=False,max_iter=1000)
        return model.fit(np.r_[d,-d],np.r_[np.ones(len(d)),np.zeros(len(d))]).coef_[0]
    def rerank_oof(q,b,w,alpha,fg,tau):
        order=anchor[q,b]
        sim=direct.get(q,1.)
        if w is None or sim>=.8:return order
        pred=standardize(order,{s:float(x@w) for s,x in features[q,b].items()})
        prior=standardize(order,{s:1/(i+1) for i,s in enumerate(order)})
        groups=defaultdict(list)
        for i,s in enumerate(order):
            if get_formula(s):groups[get_formula(s)].append(i)
        result=list(order)
        for slots in groups.values():
            for dst,src in zip(slots,sorted(slots,key=lambda i:(-(prior.get(order[i],0.)+alpha*pred.get(order[i],0.)),i))):
                result[dst]=order[src]
        if fg and sim<fg:
            ev={f:(fmean(pred[s] for s in (order[i] for i in slots))+max(pred[order[i]] for i in slots))/2
                for f,slots in groups.items()}
            if len(ev)>1 and pstdev(ev.values())>1e-9:
                mu,sd=fmean(ev.values()),pstdev(ev.values())
                result=[result[i] for i in sorted(range(len(result)),key=lambda i:(-(1/(i+1)+.20*(ev.get(get_formula(result[i]),mu)-mu)/sd),i))]
        if tau and sim<.70:
            result=_q3_stack(result,sparse_data[q,b],sim,get_formula,identify,q in negatives,True,None,rank_first=False,swap_tau=tau)
        return result
    for c in (.01,.05):
        weights={m:[fit(c,f,m) for f in range(10)] for m in ('joint','pos','neg')}
        for m,rows in weights.items():
            for fold,w in enumerate(rows):
                print(f'NP234_WEIGHTS|C={c:g}|mode={m}|fold={fold}|weights='+
                      (','.join(f'{v:.9f}' for v in w) if w is not None else 'UNAVAILABLE'),flush=True)
        for mode in ('joint','polarity'):
            for alpha in (.75,1.):
                for fg,tau in ((None,None),(.7,None),(.8,None),*((gate,t) for gate in (None,.7,.8) for t in (.20,.25,.30,.40))):
                    def rank(q,b):
                        k=mode if mode=='joint' else ('neg' if q in negatives else 'pos')
                        return rerank_oof(q,b,weights[k][folds[q]] if q in folds else None,alpha,fg,tau)
                    evaluate(f'OOF_{mode}_C{c:g}_A{alpha:g}_FORM{fg}_SWAP{tau}',rank)
