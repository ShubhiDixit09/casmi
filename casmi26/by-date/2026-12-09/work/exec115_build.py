import ast,json
from pathlib import Path
p=Path('casmi26_gold/m76_q2_cpu_dissect/notebook.ipynb')
n=json.loads(p.read_text());s=''.join(n['cells'][0]['source'])
a=s.index("    arms['SPARSE_COS']=simulate")
b=s.index('\nimport sys',a)
s=s[:a]+"""    arms['SPARSE_COS']=simulate(physics=sparse_native,adjust=True)
    if abs(vector(arms['SPARSE_COS']).mean()-.681887)>=1e-6:raise RuntimeError('Sparse reference parity failed')
    eval_linear_v5(ids,identify,get_formula,truth,direct,blind_ids,channels_for,sparse_native,arms['SPARSE_COS'],arms['Q1'])
"""+s[b:]
a=s.index('def eval_e180(')
b=s.index('score_arms(base,truth,direct,library,ground.regime',a)
s=s[:a]+"""
def eval_linear_v5(ids,identify,formula,truth,direct,blind_ids,channels_for,physics,anchor,q1):
    from sklearn.linear_model import LogisticRegression
    names=(*NEURAL,'iceberg','glacier','fiora')
    labels=pd.read_parquet(cache/'train.parquet',columns=['inchikey14','ingest_lib'])
    natural=set(labels.loc[labels.ingest_lib.eq('enveda-np-examples'),'inchikey14'])
    for path in root.rglob('pool_meta.parquet'):
        tab=pd.read_parquet(path,columns=['key','src'])
        natural.update(tab.loc[tab.src.ge(2),'key'])
    for path in root.rglob('natural_products.parquet'):
        tab=pd.read_parquet(path)
        for col in ('ik14','scorer_key'):
            if col in tab:natural.update(tab[col].dropna())
    np_ids=[q for q in ids if truth[q] in natural]
    if len(np_ids)!=123:raise RuntimeError(f'Expected NP123, got {len(np_ids)}')
    tables={};pairs={}
    for q in ids:
        if direct.get(q,1.)>=.80:continue
        order=anchor[False][q]
        keys=[identify(x) for x in order];forms=[formula(x) for x in order]
        counts=Counter(forms)
        eligible=[i for i,f in enumerate(forms) if f and keys[i] and counts[f]>=2]
        if not eligible:continue
        for blind in (False,True):
            if blind and q not in blind_ids:continue
            tail=anchor[blind][q]
            z=[standardize(tail,channels_for(q,blind,'all',physics)[c]) for c in names]
            tables[q,blind]={sm:np.array([v.get(sm,0.) for v in z]) for sm in order}
        x=tables[q,False]
        d=[x[order[i]]-x[order[j]] for i in eligible for j in eligible if keys[i]==truth[q] and keys[i]!=keys[j] and forms[i]==forms[j]]
        if d:pairs[q]=np.asarray(d)
    eligible_ids=sorted({q for q,b in tables if not b})
    folds={q:i%10 for i,q in enumerate(eligible_ids)}
    def fit(train_ids):
        d=np.concatenate([pairs[q] for q in train_ids])
        model=LogisticRegression(C=.01,solver='liblinear',fit_intercept=False,max_iter=1000)
        return model.fit(np.r_[d,-d],np.r_[np.ones(len(d)),np.zeros(len(d))]).coef_[0]
    models=[]
    for fold in range(10):
        training=[q for q in pairs if folds[q]!=fold]
        val=[q for q in eligible_ids if folds[q]==fold]
        if set(training)&set(val) or not training:raise ValueError('Invalid grouped fold')
        models.append(fit(training))
    full=fit(list(pairs))
    vec=lambda v:','.join(f'{x:.9f}' for x in v)
    print(f'MSAGG_V5_WEIGHTS|features={",".join(names)}|training_groups={len(pairs)}|mean={vec(np.mean(models,axis=0))}|std={vec(np.std(models,axis=0,ddof=1))}|full={vec(full)}',flush=True)
    def predict(q,blind,shield,alpha,w=None,swap=False):
        order=anchor[blind][q]
        if (q,blind) not in tables:return order
        raw={sm:float(tables[q,blind][sm]@models[folds[q]]) for sm in order}
        z=standardize(order,raw)
        prior=standardize(order,{sm:1/(i+1) for i,sm in enumerate(order)})
        grouped=defaultdict(list)
        for i,sm in enumerate(order):
            f=formula(sm)
            if f and (i or (alpha is not None and direct.get(q,1.)<shield)):grouped[f].append(i)
        result=list(order)
        for idx in grouped.values():
            if len(idx)<2:continue
            scores={i:raw[order[i]] if alpha is None else prior.get(order[i],0.)+alpha*z.get(order[i],0.) for i in idx}
            for dst,src in zip(idx,sorted(idx,key=lambda i:(-scores[i],i))):result[dst]=order[src]
        if w is not None and direct.get(q,1.)<shield:
            by_form=defaultdict(list)
            for sm in result:
                if formula(sm) and sm in z:by_form[formula(sm)].append(z[sm])
            ev={f:(fmean(v)+max(v))/2 for f,v in by_form.items()}
            if len(ev)>1 and pstdev(ev.values())>1e-9:
                mu,sd=fmean(ev.values()),pstdev(ev.values())
                result=[result[i] for i in sorted(range(len(result)),key=lambda i:(-(1/(1+i)+w*(ev.get(formula(result[i]),mu)-mu)/sd),i))]
        if swap and direct.get(q,1.)<.70:
            data=channels_for(q,blind,'all',physics)
            if data['iceberg'] and data['glacier']:
                result=unanimous_swap(result,data,direct[q],.30,identify,formula,allow_physics=True)
        return result
    def rr(q,pred):return reciprocal(pred,truth[q],identify)
    def report(name,shield,alpha,w=None,swap=False):
        real={q:rr(q,predict(q,False,shield,alpha,w,swap)) for q in ids}
        blind={q:rr(q,predict(q,True,shield,alpha,w,swap)) for q in blind_ids}
        for cohort,keys in [('ALL150',ids),('NP123',np_ids)]:
            v=np.array([real[q] for q in keys])
            draws=np.random.default_rng(115).integers(len(keys),size=(1000,len(keys)))
            paired=sorted(set(keys)&blind_ids)
            fields=[]
            for ref,values in [('sparse',anchor),('Q1',q1)]:
                d=v-np.asarray([rr(q,values[False][q]) for q in keys])
                lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
                bg=fmean(blind[q]-rr(q,values[True][q]) for q in paired)
                fields.append(f'd_{ref}={d.mean():.6f}|ci_{ref}={lo:.6f},{hi:.6f}|rescues_{ref}={(d>0).sum()}|damages_{ref}={(d<0).sum()}|blind_{ref}={bg:.6f}')
            print(f'MSAGG_V5|arm={name}|cohort={cohort}|n={len(keys)}|blind_n={len(paired)}|mrr={v.mean():.6f}|'+ '|'.join(fields),flush=True)
        return real,blind
    options=[]
    for name,shield,alpha in [('A_KEEP1',.80,None)]+[(f'{label}{alpha:.2f}',shield,alpha) for label,shield in [('B_SH80_',.8),('C_SH70_',.7)] for alpha in (.50,.75,1.)]:
        real,blind=report(name,shield,alpha)
        options.append((fmean(real.values()),fmean(real[q] for q in np_ids),name,shield,alpha,real,blind))
    _,_,name,shield,alpha,best,bblind=max(options,key=lambda x:x[:2])
    print(f'MSAGG_V5_BEST|arm={name}|shield={shield:.2f}|alpha={alpha}',flush=True)
    for q in ids:
        before=rr(q,anchor[False][q]);after=best[q]
        if before!=after:print(f'MSAGG_V5_CHANGE|id={q}|NP={int(q in np_ids)}|sim={direct.get(q,0.):.6f}|polarity={meta[q][0]}|old_rr={before:.6f}|new_rr={after:.6f}',flush=True)
    for w in (.10,.15,.20):
        real,blind=report(f'D_FORM_{w:.2f}',shield,alpha,w)
        a=np.array([real[q]-best[q] for q in ids])
        nv=fmean(real[q]-best[q] for q in np_ids)
        bg=fmean(blind[q]-bblind[q] for q in blind_ids)
        passed=a.mean()>0 and nv>0 and (a>0).sum()>(a<0).sum() and bg<=0
        print(f'MSAGG_V5_FORM_GATE|w={w:.2f}|delta_all={a.mean():.9f}|delta_np={nv:.9f}|rescues={(a>0).sum()}|damages={(a<0).sum()}|blind_gain={bg:.9f}|pass={passed}',flush=True)
    report('E_SWAP70',shield,alpha,swap=True)

"""+s[b:]
compile(ast.parse(s),'cpu-v5','exec');n['cells'][0]['source']=s.splitlines(keepends=True);p.write_text(json.dumps(n,indent=1))
print('EXEC115_CPU_AST_PASS')
