import ast,json
from pathlib import Path
p=Path('casmi26_gold/m76_q2_cpu_dissect/notebook.ipynb')
n=json.loads(p.read_text())
s=''.join(n['cells'][0]['source'])
a=s.index("    arms.update(FIORA_entropy_only")
b=s.index("    for k,arm in arms.items():",a)
s=s[:a]+"""    arms['SPARSE_COS']=simulate(physics=sparse_native,adjust=True)
    assert abs(vector(arms['SPARSE_COS']).mean()-.681887)<1e-6
    references['ENT']=vector(arms['SPARSE_COS'])
    for mode,values in [('unanimous',(.15,.25,.30,.40)),('formula_unlock',(.10,.20))]:
        for value in values:
            arms[f'{mode}_{value:.2f}']=simulate(physics=sparse_native,adjust=True,rule=(mode,value))
"""+s[b:]
s=s.replace("    for k,arm in arms.items():","    paired=sorted(blind_ids)\n    base_b=fmean(reciprocal(arms['M1'][True][q],truth[q],identify) for q in paired)\n    base_r=fmean(reciprocal(arms['M1'][False][q],truth[q],identify) for q in paired)\n    for k,arm in arms.items():")
a=s.index("        anchor=arms[")
b=s.index("\nimport sys",a)
s=s[:a]+"""        anchor=arms['SPARSE_COS' if k.startswith(('unanimous','formula')) else 'M1'][False]
        flips=sum(identify(arm[False][q][0])!=identify(anchor[q][0]) for q in ids)
        blind_mrr=fmean(reciprocal(arm[True][q],truth[q],identify) for q in paired)
        paired_real=fmean(reciprocal(arm[False][q],truth[q],identify) for q in paired)
        bg=blind_mrr-base_b; rg=paired_real-base_r
        gate=('PASS' if bg<=.25*rg else 'FAIL') if k.startswith('formula') else 'NA'
        print(f'M76_V4|arm={k}|MRR25={v.mean():.6f}|'+ '|'.join(fields)+f'|blind_mrr_arm={blind_mrr:.6f}|blind_mrr_M1={base_b:.6f}|blind_gain={bg:.6f}|real_gain_paired={rg:.6f}|real_minus_blind={blind_delta:.6f}|blind_gate={gate}|flips={flips}',flush=True)
    eval_e180(ids,identify,truth,direct)
    eval_linear(ids,identify,get_formula,truth,direct,blind_ids,channels_for,sparse_native,arms['SPARSE_COS'],draws)

"""+s[b:]
a=s.index('score_arms(base,truth,direct,library,ground.regime.to_dict()')
s=s[:a]+'''
def eval_e180(ids,identify,truth,direct):
    state=cache/'pre_vt_state'
    def ranks(path):
        return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('molecule_id').smiles.str.split(';').to_dict()
    before=ranks(state/'submission_pre_e180x.csv')
    after=ranks(state/'submission.csv')
    engine=json.loads((state/'eng_lists.json').read_text())
    labels=pd.read_parquet(cache/'train.parquet',columns=['inchikey14','ingest_lib']).drop_duplicates()
    e180=set(labels.loc[labels.ingest_lib.eq('enveda-180'),'inchikey14'])
    natural=set(labels.loc[labels.ingest_lib.eq('enveda-np-examples'),'inchikey14'])
    for path in root.rglob('pool_meta.parquet'):
        pool=pd.read_parquet(path,columns=['key','src'])
        natural.update(pool.loc[pool.src.ge(2),'key'])
    for path in root.rglob('natural_products.parquet'):
        data=pd.read_parquet(path)
        for col in ('ik14','scorer_key'):
            if col in data:natural.update(data[col].dropna())
    stats=defaultdict(Counter);delta={};np_ids=[]
    for q in ids:
        left,right=before[q],after[q]
        old=reciprocal(left,truth[q],identify);new=reciprocal(right,truth[q],identify)
        cat='natural' if truth[q] in natural else ('e180_unconfirmed_natural' if truth[q] in e180 else 'unknown')
        if cat=='natural':np_ids.append(q)
        score=direct.get(q,0.)
        if left!=right:
            key=('ge90' if score>=.9 else 'lt90',cat)
            stats[key]['touched']+=1
            stats[key]['helped']+=new>old
            stats[key]['harmed']+=new<old
            stats[key]['rank1_changed']+=identify(left[0])!=identify(right[0])
        eng=(engine.get(q) or {}).get('smiles',[])
        exempt=bool(eng and score>=.9 and identify(eng[0])==identify(left[0]))
        # Keep the protected leader and retain all other E180X ordering decisions.
        restored=([left[0]]+[sm for sm in right if identify(sm)!=identify(left[0])]) if exempt else right
        delta[q]=reciprocal(restored,truth[q],identify)-new
    for (bucket,cat),counts in sorted(stats.items()):
        print(f'E180X_AUDIT|bucket={bucket}|class={cat}|'+ '|'.join(f'{k}={counts[k]}' for k in ('touched','helped','harmed','rank1_changed')),flush=True)
    dp=fmean(delta[q] for q in np_ids) if np_ids else np.nan
    print(f'E180X_SHIELD|state=preVT|n={len(ids)}|natural_n={len(np_ids)}|delta={fmean(delta.values()):.6f}|natural_delta={dp:.6f}|rescues={sum(v>0 for v in delta.values())}|damages={sum(v<0 for v in delta.values())}|verdict={"PROMOTE_E180X_SHIELD_90" if dp>0 and fmean(delta.values())>0 else "PANEL_ARTIFACT_DO_NOTHING"}',flush=True)

def eval_linear(ids,identify,formula,truth,direct,blind_ids,channels_for,physics,anchor,draws):
    from sklearn.linear_model import LogisticRegression
    names=(*NEURAL,'iceberg','glacier','fiora')
    tables={};pairs={}
    for q in ids:
        if direct.get(q,1.)>=.80:continue
        order=anchor[False][q]
        keys=[identify(x) for x in order];form=[formula(x) for x in order]
        counts=Counter(form)
        eligible=[i for i,f in enumerate(form) if f and keys[i] and counts[f]>=2]
        if not eligible:continue
        for blind in (False,True):
            if blind and q not in blind_ids:continue
            tail=anchor[blind][q]
            data=channels_for(q,blind,'all',physics)
            z=[standardize(tail,data[c]) for c in names]
            tables[q,blind]={sm:np.array([v.get(sm,0.) for v in z]) for sm in order}
        x=tables[q,False]
        d=[x[order[i]]-x[order[j]] for i in eligible for j in eligible
           if keys[i]==truth[q] and keys[i]!=keys[j] and form[i]==form[j]]
        if d:pairs[q]=np.asarray(d)
    eligible_ids=sorted({q for q,b in tables if not b})
    folds={q:i%10 for i,q in enumerate(eligible_ids)}
    anchor_v=np.array([reciprocal(anchor[False][q],truth[q],identify) for q in ids])
    paired=sorted(blind_ids)
    for C in (.01,.05,.1,.5):
        models=[]
        for fold in range(10):
            train_ids=[q for q in pairs if folds[q]!=fold]
            valid_ids=[q for q in eligible_ids if folds[q]==fold]
            if set(train_ids)&set(valid_ids) or not train_ids:raise ValueError('Invalid grouped fold')
            positive=np.concatenate([pairs[q] for q in train_ids])
            model=LogisticRegression(C=C,solver='liblinear',fit_intercept=False,max_iter=1000)
            model.fit(np.r_[positive,-positive],np.r_[np.ones(len(positive)),np.zeros(len(positive))])
            models.append(model.coef_[0])
        for alpha in (None,.35,.50,.75):
            def predict(q,blind):
                order=anchor[blind][q]
                if (q,blind) not in tables:return order
                model=models[folds[q]]; data=tables[q,blind]
                raw={sm:float(data[sm]@model) for sm in order}
                z=standardize(order,raw)
                prior=standardize(order,{sm:1/(i+1) for i,sm in enumerate(order)})
                grouped=defaultdict(list)
                for i,sm in enumerate(order):
                    f=formula(sm)
                    if f and (alpha is not None or i):grouped[f].append(i)
                output=list(order)
                for idx in grouped.values():
                    if len(idx)<2:continue
                    scores={i:raw[order[i]] if alpha is None else prior.get(order[i],0.)+alpha*z.get(order[i],0.) for i in idx}
                    for dst,src in zip(idx,sorted(idx,key=lambda i:(-scores[i],i))):output[dst]=order[src]
                return output
            out=np.array([reciprocal(predict(q,False),truth[q],identify) for q in ids])
            delta=out-anchor_v;lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
            blind_gain=fmean(reciprocal(predict(q,True),truth[q],identify)-reciprocal(anchor[True][q],truth[q],identify) for q in paired)
            real_gain=fmean(reciprocal(predict(q,False),truth[q],identify)-reciprocal(anchor[False][q],truth[q],identify) for q in paired)
            ratio=blind_gain/real_gain if real_gain>0 else float('nan')
            weight=','.join(f'{v:.6f}' for v in np.mean(models,axis=0))
            arm='KEEP1' if alpha is None else f'alpha{alpha:.2f}'
            print(f'MS_AGG_LITE|C={C}|arm={arm}|mrr={out.mean():.6f}|delta={delta.mean():.6f}|ci={lo:.6f},{hi:.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|blind_gain={blind_gain:.6f}|paired_real_gain={real_gain:.6f}|ratio={ratio:.6f}|training_groups={len(pairs)}|weights={weight}',flush=True)

'''+s[a:]
compile(ast.parse(s),'cpu-v4','exec')
n['cells'][0]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,indent=1))
print('EXEC114_CPU_AST_PASS')
