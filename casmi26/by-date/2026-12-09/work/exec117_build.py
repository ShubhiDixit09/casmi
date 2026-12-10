import json
from pathlib import Path

p = Path('casmi26_gold/m76_q2_cpu_dissect/notebook.ipynb')
nb = json.loads(p.read_text(encoding='utf-8'))
s = ''.join(nb['cells'][0]['source'])
s = s.replace('eval_linear_v5', 'eval_linear_v6')
s = s.replace('tables={};pairs={}', 'tables={};pairs={};pair_indices={}')
s = s.replace("        if d:pairs[q]=np.asarray(d)", """        if d:
            pairs[q]=np.asarray(d)
            pair_indices[q]=[(order[i],order[j]) for i in eligible for j in eligible if keys[i]==truth[q] and keys[i]!=keys[j] and forms[i]==forms[j]]""")
s = s.replace('def predict(q,blind,shield,alpha,w=None,swap=False):','def predict(q,blind,shield,alpha,w=None,swap=False,formula_shield=.80,keep1=False):')
s = s.replace('if w is not None and direct.get(q,1.)<shield:', 'if w is not None and direct.get(q,1.)<formula_shield:')
s = s.replace('result=[result[i] for i in sorted(range(len(result)),key=', 'start=int(keep1)\n                result=result[:start]+[result[i] for i in sorted(range(start,len(result)),key=')
a = s.index('    def report(name,shield,alpha')
b = s.index('\nscore_arms(base,truth', a)
s = s[:a] + '''
    def replay(**kwargs):
        return {blind:{q:predict(q,blind,.80,1.,**kwargs)
                       for q in (blind_ids if blind else ids)} for blind in (False,True)}

    v1=replay()
    arm_e=replay(swap=True)
    cohorts=(('ALL150',ids),('NP123',np_ids))
    if len(blind_ids)!=64 or len(ids)!=150:
        raise ValueError(f'Unexpected cohort sizes {len(ids)}/{len(blind_ids)}')
    for name,rows in cohorts:
        actual=[fmean(rr(q,arm[False][q]) for q in rows) for arm in (anchor,arm_e)]
        expected=(.681887,.692581) if name=='ALL150' else (.753240,.766283)
        diff=max(abs(x-y) for x,y in zip(actual,expected))
        print(f'M117_PARITY|{name}|Sparse={actual[0]:.9f}|E={actual[1]:.9f}|max_diff={diff:.9f}',flush=True)
        if diff>=1e-6:raise RuntimeError('V5 parity failed')

    def report(name,arm,refs):
        for cohort,rows in cohorts:
            real=np.array([rr(q,arm[False][q]) for q in rows])
            draws=np.random.default_rng(115).integers(len(rows),size=(1000,len(rows)))
            paired=sorted(set(rows)&blind_ids)
            fields=[]
            for label,ref in refs:
                delta=real-np.array([rr(q,ref[False][q]) for q in rows])
                lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
                bd=fmean(rr(q,arm[True][q])-rr(q,ref[True][q]) for q in paired)
                fields.append(f'{label}={delta.mean():+.6f}[{lo:+.6f},{hi:+.6f}]/{sum(delta>0)}/{sum(delta<0)}/blind={bd:+.6f}')
            print(f'M117|{name}|{cohort}|MRR={real.mean():.6f}|blind_n={len(paired)}|'+ '|'.join(fields),flush=True)

    fw=replay(w=.20)
    for q in ids:
        old,new=v1[False][q],fw[False][q]
        if old==new:continue
        r0,r1=rr(q,old),rr(q,new)
        outcome='RESCUE' if r1>r0 else 'DAMAGE' if r1<r0 else 'NEUTRAL'
        flip=identify(old[0])!=identify(new[0])
        print(f'M117_FORM_ROW|{q}|NP={q in np_ids}|{outcome}|{meta[q][0]}|sim={direct[q]:.6f}|rank1_flipped={flip}|{r0:.6f}->{r1:.6f}',flush=True)
    for name,w,gate,keep in [('JOINT_1',.20,.80,False),('JOINT_2',.20,.70,False),('JOINT_3',.20,.80,True),
                              ('JOINT_W10',.10,.80,False)]:
        report(name,replay(w=w,swap=True,formula_shield=gate,keep1=keep),(('Sparse',anchor),('E',arm_e)))

    base_tables=tables
    for variant in ('v2a','v2b'):
        tables={}
        for (q,blind),features in base_tables.items():
            if variant=='v2b':
                tables[q,blind]={sm:np.clip(x,-2.5,2.5) for sm,x in features.items()}
                continue
            groups=defaultdict(list)
            margins=defaultdict(list)
            data=channels_for(q,blind,'all',physics)
            for sm in features:
                if formula(sm):groups[formula(sm)].append(sm)
            for group in groups.values():
                for channel in names:
                    scores=sorted(((float(data[channel][sm]),sm) for sm in group
                                   if sm in data[channel] and np.isfinite(data[channel][sm])),reverse=True)
                    if len(scores)<2:continue
                    for i,(score,sm) in enumerate(scores):
                        margins[sm].append(score-scores[1 if i==0 else 0][0])
            tables[q,blind]={sm:np.r_[x,fmean(margins[sm]),fmean(v>=0 for v in margins[sm])]
                             if margins[sm] else np.r_[x,0.,0.] for sm,x in features.items()}
        fit_pairs={q:np.asarray([tables[q,False][a]-tables[q,False][b] for a,b in indices])
                   for q,indices in pair_indices.items()}
        for c in (.005,.01,.05):
            models=[]
            for fold in range(10):
                d=np.concatenate([v for q,v in fit_pairs.items() if folds[q]!=fold])
                model=LogisticRegression(C=c,solver='liblinear',fit_intercept=False,max_iter=1000)
                models.append(model.fit(np.r_[d,-d],np.r_[np.ones(len(d)),np.zeros(len(d))]).coef_[0])
            report(f'{variant}_{c:g}',replay(),(('v1',v1),))
            report(f'{variant}_{c:g}_SWAP',replay(swap=True),(('E',arm_e),))

''' + s[b:]
compile(s,'EXEC117','exec')
nb['cells'][0]['source'] = s.splitlines(keepends=True)
p.write_text(json.dumps(nb,indent=1),encoding='utf-8')
print('EXEC117_CPU_COMPILE_PASS')
