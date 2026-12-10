import json
from pathlib import Path

p=Path('casmi26_gold/m76_q2_cpu_dissect/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][0]['source']).replace('eval_linear_v6','eval_linear_v7')
a=s.index('    fw=replay(w=.20)')
b=s.index('\nscore_arms(base,truth',a)
s=s[:a]+'''
    cohorts=(('ALL150',ids),('NP123',np_ids))
    k2=pd.read_csv(cache/'k2_submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.to_dict()
    prevt=pd.read_csv(cache/'k2_live_state/submission_before_vt.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.to_dict()
    vt=json.loads((cache/'k2_live_state/vt_lists.json').read_text())
    def present(q,seq):
        return any(identify(sm)==truth[q] for sm in seq)
    final_hits={q for q in ids if present(q,k2[q].split(';')[:25])}
    seen={q for q in ids if present(q,prevt[q].split(';')+vt.get(q,{}).get('smiles',[]))}
    recovered=sorted(seen-final_hits)
    np_recovered=sorted(set(recovered)&set(np_ids))
    print(f'PRETRUNC_RECALL_AUDIT|final_top25_hits={len(final_hits)}|in_prevt_or_vtlists_hits={len(seen)}'
          f'|recoverable_misses_total={len(recovered)}|recoverable_misses_np123={len(np_recovered)}'
          f'|vt_median_pool_size={np.median([len(vt.get(q,{}).get("smiles",[])) for q in ids]):g}'
          f'|np123_ids={",".join(np_recovered)}|all_ids={",".join(recovered)}',flush=True)
    scored={}
    for q in ids:
        data=channels_for(q,False,'all',physics)
        order=anchor[False][q]
        scored[q]={sm for sm in order if any(ch.get(sm) is not None and np.isfinite(ch[sm]) for ch in data.values())}
    multi={q for q,v in scored.items() if len({f for sm in v if (f:=formula(sm))})>=2}
    for cohort,queries in cohorts:
        top1=same=diff=low=0
        for q in queries:
            order=anchor[False][q]
            idx=next((i for i,sm in enumerate(order) if identify(sm)==truth[q]),None)
            if idx==0:top1+=1
            elif idx is not None:
                if formula(order[idx])==formula(order[0]):same+=1
                else:
                    diff+=1
                    low+=direct.get(q,1.)<.80
        print(f'CROSS_FORM_AUDIT|{cohort}|top25_hits={top1+same+diff}|rank1_hits={top1}'
              f'|rank2_25_same_formula={same}|rank2_25_diff_formula={diff}|lt80_diff_formula={low}'
              f'|parquet_multi_formula_queries={sum(q in multi for q in queries)}'
              f'|scored_candidate_rows={sum(len(scored[q]) for q in queries)}',flush=True)
    df=pd.read_parquet(cache/'p2_capture/s2_neural_raw.parquet',columns=['query_id','smiles','v3'])
    finite=df.loc[np.isfinite(df.v3)].copy()
    print(f'SIMNP8_COVERAGE|n_mols={df.query_id.nunique()}|finite_mols={finite.query_id.nunique()}'
          f'|n_rows={len(df)}|finite_rows={len(finite)}|finite_rate={len(finite)/len(df):.9f}'
          '|simnp_matched_mass_blind=unavailable',flush=True)
    finite['key']=finite.smiles.map(identify)
    sims=finite.dropna(subset=['key']).groupby(['query_id','key']).v3.mean().to_dict()

    def fit_variants(cross):
        usable=sorted(q for q in ids if direct.get(q,1.)<.80 and (q in multi if cross else (q,False) in tables))
        if not usable:
            print('CROSS_FORM_OOF|SKIP=no_multi_formula_scoring',flush=True)
            return
        split={q:i%10 for i,q in enumerate(usable)} if cross else folds
        features,train={},{ }
        for q in usable:
            for blind in (False,True):
                if blind and q not in blind_ids:continue
                order=anchor[blind][q]
                ch=channels_for(q,blind,'all',physics)
                z=[standardize(order,ch[k]) for k in names]
                if not cross:
                    z.append(standardize(order,{} if blind else {sm:sims[q,identify(sm)] for sm in order if (q,identify(sm)) in sims}))
                features[q,blind]={sm:np.array([v.get(sm,0.) for v in z]) for sm in order}
            x=features[q,False]
            if cross:
                order=[sm for sm in anchor[False][q] if sm in scored[q]]
                ix=[(u,v) for u in order for v in order if identify(u)==truth[q] and identify(v) not in (None,truth[q])]
            else:
                ix=pair_indices.get(q,[])
            if ix:train[q]=np.asarray([x[u]-x[v] for u,v in ix])
        if not train or any(not any(split[q]!=f for q in train) for f in range(10)):
            print(f'OOF_SKIP|cross={cross}|training_groups={len(train)}',flush=True)
            return
        for c in ((.01,) if cross else (.01,.05)):
            weights=[]
            for fold in range(10):
                d=np.concatenate([v for q,v in train.items() if split[q]!=fold])
                model=LogisticRegression(C=c,solver='liblinear',fit_intercept=False,max_iter=1000)
                weights.append(model.fit(np.r_[d,-d],np.r_[np.ones(len(d)),np.zeros(len(d))]).coef_[0])
            mean,sd=np.mean(weights,axis=0),np.std(weights,axis=0,ddof=1)
            print(f'OOF_WEIGHTS|model={"CROSS" if cross else "SIMNP8"}|c={c:g}|groups={len(train)}'
                  f'|mean={",".join(f"{v:.9f}" for v in mean)}|sd={",".join(f"{v:.9f}" for v in sd)}',flush=True)
            def rank(q,blind,shield,alpha,swap):
                order=anchor[blind][q]
                if (q,blind) not in features:return order
                x=features[q,blind]
                data=channels_for(q,blind,'all',physics)
                groups=defaultdict(list)
                for i,sm in enumerate(order):
                    if cross:
                        if direct.get(q,1.)<shield and any(ch.get(sm) is not None and np.isfinite(ch[sm]) for ch in data.values()):
                            groups[True].append(i)
                    elif (i or direct.get(q,1.)<shield) and formula(sm):
                        groups[formula(sm)].append(i)
                prior=standardize(order,{sm:1/(i+1) for i,sm in enumerate(order)})
                z=standardize(order,{sm:float(x[sm]@weights[split[q]]) for sm in order})
                result=list(order)
                for group in groups.values():
                    for dst,src in zip(group,sorted(group,key=lambda i:(-(prior.get(order[i],0.)+alpha*z.get(order[i],0.)),i))):
                        result[dst]=order[src]
                if swap and direct.get(q,1.)<.70 and data['iceberg'] and data['glacier']:
                    result=unanimous_swap(result,data,direct[q],.30,identify,formula,allow_physics=True)
                return result
            for shield in ((.80,.70) if cross else (.80,)):
                for alpha in ((.5,.75,1.) if cross else (.75,1.)):
                    for swap in (False,True):
                        arm={blind:{q:rank(q,blind,shield,alpha,swap) for q in (blind_ids if blind else ids)}
                             for blind in (False,True)}
                        name=f'{"CROSS" if cross else "SIMNP8_BLIND7"}_C{c:g}_SH{shield:g}_A{alpha:g}_SWAP{int(swap)}'
                        report(name,arm,(('E',arm_e),))
    fit_variants(True)
    fit_variants(False)

''' + s[b:]
compile(s,'exec122-v7','exec')
n['cells'][0]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,indent=1),encoding='utf8')
print('EXEC122_V7_COMPILE_PASS')
