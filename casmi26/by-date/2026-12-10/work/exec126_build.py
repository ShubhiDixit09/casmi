import json
from pathlib import Path

d=Path('casmi26_gold/np234_m76_unlock_lab_cpu')
p=d/'notebook.ipynb'
nb=json.loads(p.read_text(encoding='utf8'))
s=''.join(nb['cells'][0]['source'])
a=s.index('    def fit(training,negative):')
b=s.index('    def swap(',a)
s=s[:a]+'''    def fit(training,negative,c):
        from scipy.optimize import minimize
        chunks=[pairs[p,q] for p,q in training if (p,q) in pairs and
                (negative is None or neg(p,q)==negative)]
        if not chunks:raise RuntimeError('Empty calibration slice')
        x=np.concatenate(chunks)
        from scipy.special import expit
        def objective(w):
            margin=x@w
            loss=2*np.logaddexp(0,-margin).sum()+np.dot(w,w)/(2*c)
            grad=-2*x.T@expit(-margin)+w/c
            return loss,grad
        opt=minimize(objective,np.zeros(7),jac=True,method='L-BFGS-B',bounds=[(0.,None)]*7,
                     options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
        if not opt.success or not np.isfinite(opt.x).all() or (opt.x<0).any():
            raise RuntimeError(f'Nonnegative fit failed: {opt.message}')
        return opt.x
    np_rows=[(p,q) for p,q in keys if p=='NP234']
    transfer=[k for k in np_rows if keys[k] not in foreign]
    print(f'NN_TRANSFER|eligible_np_rows={len(transfer)}|excluded_shared={len(np_rows)-len(transfer)}',flush=True)
    models={}
    full={}
    for kind in ('joint','polarity'):
        for c in (.01,.05):
            label=f'{kind}_C{c:g}'
            models[label]={};full[label]={}
            for n in (False,True):
                neg_filter=n if kind=='polarity' else None
                for f in range(10):
                    models[label][f,n]=fit([k for k in np_rows if groups[keys[k]]!=f],neg_filter,c)
                models[label][-1,n]=fit(transfer,neg_filter,c)
                full[label][str(n).lower()]=fit(np_rows,neg_filter,c).tolist()
    full['frozen']={str(n).lower():list(MSAGG_WEIGHTS) for n in (False,True)}
    models['frozen']={(f,n):np.asarray(MSAGG_WEIGHTS) for f in range(-1,10) for n in (False,True)}
'''+s[b:]
s=s.replace("w=models[mode][-1 if mode=='TRANSFER' else groups[keys[p,q]],neg(p,q)]",
            "w=models[mode][-1 if p=='M76' else groups[keys[p,q]],neg(p,q)]")
s=s.replace("        for name,base in refs[p].items():","        for name,base in refs[p].items():")
s=s.replace("            fields.append(f'{name}=", "            if name=='Q3': gate_delta,gate_lo=float(delta.mean()),float(ci[0])\n            fields.append(f'{name}=")
a=s.index('        return v.mean()\n    def go(')
b=s.index('\nfrom math import isfinite',a)
s=s[:a]+'''        return dict(mrr=float(v.mean()),delta=gate_delta,lo=gate_lo,blind=float(blind))
    def run(mode,alpha,fw,do_swap):
        conf=('sqrt',alpha,.8,False,fw,.80,'unanimous' if do_swap else 'none',.30 if do_swap else 0.,.70,False)
        label=f'{mode}_A{alpha:g}_F{fw:g}_S{int(do_swap)}'
        a=evaluate(mode,'NP234',label,conf);b=evaluate(mode,'M76',label,conf)
        return dict(mode=mode,alpha=alpha,formula=fw,swap=do_swap,label=label,np234=a,m76=b,weights=full[mode])
    rows=[run(mode,alpha,fw,False) for mode in models for alpha in ((2.,) if mode=='frozen' else (1.5,2.,2.5))
          for fw in (0.,.20,.30)]
    best=max(rows,key=lambda r:r['np234']['mrr'])
    rows.append(run(best['mode'],best['alpha'],best['formula'],True))
    eligible=[r for r in rows if all(np.isfinite(w) and w>=0 for v in r['weights'].values() for w in v)
              and r['np234']['delta']>=.015 and r['np234']['lo']>0 and r['m76']['delta']>0
              and r['np234']['blind']<0 and r['m76']['blind']<0]
    winner=max(eligible,key=lambda r:r['np234']['mrr'],default=None)
    if winner and winner['mode'].startswith('polarity'):
        joint=[r for r in eligible if r['mode'].startswith('joint') and winner['np234']['mrr']-r['np234']['mrr']<=.002]
        if joint:winner=max(joint,key=lambda r:r['np234']['mrr'])
    packet=dict(winner=winner,top=sorted(rows,key=lambda r:r['np234']['mrr'],reverse=True)[:6],qualified=len(eligible))
    from pathlib import Path
    Path('/kaggle/working/exec126_gate.json').write_text(json.dumps(packet,allow_nan=False))
    print('EXEC126_GATE|'+json.dumps(packet,allow_nan=False),flush=True)
'''+s[b:]
compile(s,'exec126','exec')
nb['cells'][0]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(nb,indent=1),encoding='utf8')
print('EXEC126_CPU_COMPILE_PASS')
