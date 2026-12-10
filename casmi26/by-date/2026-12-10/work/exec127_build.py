import json
from pathlib import Path

p=Path('casmi26_gold/np234_m76_unlock_lab_cpu/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][0]['source'])
s=s.replace("for kind in ('joint','polarity'):","for kind in ('joint',):").replace('for c in (.01,.05):','for c in (.05,):')
a=s.index("    full['frozen']")
b=s.index('    def swap(',a)
s=s[:a]+s[b:]
s=s.replace('    def predict(mode,p,q,b,config):','    from scipy.special import logsumexp\n    def predict(mode,p,q,b,config):')
s=s.replace('swap_mode,tau,sg,massfit=config','swap_mode,tau,sg,massfit,pooling,adaptive=config')
s=s.replace("        if prior=='two':\n            alpha=alpha if s<.50 else 1.","        if adaptive and s>=.60:\n            alpha=1.\n            prior=adaptive")
s=s.replace("            vals={f:(fmean(v)+max(v))/2 for f,v in evidence.items()}",
'''            def pool(v):
                if pooling=='max':return max(v)
                if pooling=='top2':return fmean(sorted(v,reverse=True)[:2])
                if pooling=='lse':return float(.5*logsumexp(np.asarray(v)/.5))
                return (fmean(v)+max(v))/2
            vals={f:pool(v) for f,v in evidence.items()}''')
s=s.replace("        blind=fmean(reciprocal(predict(mode,p,q,True,config),keys[p,q],identity)-",
'''        blind4=fmean(reciprocal(predict(mode,p,q,True,config),keys[p,q],identity)-
                     reciprocal(predict(mode,p,q,True,baseline_conf),keys[p,q],identity) for q in paired)
        blind=fmean(reciprocal(predict(mode,p,q,True,config),keys[p,q],identity)-''')
s=s.replace("|blind_Q3={blind:+.8f}|","|blind_Q3={blind:+.8f}|blind_Q4={blind4:+.8f}|")
a=s.index('    def run(mode,alpha,fw,do_swap):')
b=s.index('\nfrom math import isfinite',a)
s=s[:a]+'''
    mode='joint_C0.05'
    baseline_conf=('sqrt',2.,.8,False,.30,.80,'none',0.,.70,False,'meanmax',None)
    def run(label,conf):
        return (evaluate(mode,'NP234',label,conf),evaluate(mode,'M76',label,conf),label,conf)
    for p in cohorts:
        refs[p]['Q4']=np.array([reciprocal(predict(mode,p,q,False,baseline_conf),keys[p,q],identity) for q in cohorts[p]])
    ref=run('Q4',baseline_conf)
    q4swap=run('Q4_SWAP',baseline_conf[:6]+('unanimous',.3)+baseline_conf[8:])
    actual=[ref[0]['mrr'],ref[1]['mrr'],q4swap[0]['mrr'],q4swap[1]['mrr']]
    expected=(.922387927,.780863374,.922387927,.784928415)
    diff=max(abs(x-y) for x,y in zip(actual,expected))
    print(f'Q4_PARITY|actual={actual}|max_diff={diff:.9g}',flush=True)
    if diff>=1e-6:raise RuntimeError('Q4 parity gate failed')
    def sim_counts(p):
        vals=[panels[p]['direct'].get(q) for q in panels[p]['ids']]
        return sum(x is None or not np.isfinite(x) for x in vals),sum(x==0 for x in vals)
    n0,z0=sim_counts('NP234');n1,z1=sim_counts('M76')
    print(f'DIRECT_SIM_AUDIT|np234_nan={n0}|np234_zero={z0}|m76_nan={n1}|m76_zero={z1}',flush=True)
    def key(r):
        return min(r[0]['mrr']-actual[0],r[1]['mrr']-actual[1]),r[0]['mrr']+r[1]['mrr']
    sweep=[]
    for pool,weights in [('meanmax',(.3,.4,.5,.6)),('max',(.2,.3,.4,.5)),('top2',(.2,.3,.4,.5)),('lse',(.2,.3,.4,.5))]:
        for w in weights:
            conf=baseline_conf[:4]+(w,)+baseline_conf[5:10]+(pool,None)
            sweep.append(run(f'A_{pool}_W{w:g}',conf))
    best=max(sweep,key=key)
    print(f'Q4_SWEEP_A_BEST|{best[2]}',flush=True)
    sweep.extend([ref,q4swap])
    for source,conf in [('Q4',baseline_conf),('A',best[3])]:
        for prior in ('recip','sqrt'):
            for alpha in (2.,2.5,3.):
                for gate in (.7,.8):
                    for tau in (0.,.2,.25,.3):
                        c=('sqrt',alpha,gate,False,conf[4],.80,'unanimous' if tau else 'none',tau,.70,False,conf[10],prior)
                        sweep.append(run(f'B_{source}_{prior}_A{alpha:g}_G{gate:g}_T{tau:g}',c))
    top=sorted(sweep,key=key,reverse=True)[:8]
    from pathlib import Path
    Path('/kaggle/working/exec127_top.json').write_text(json.dumps(top,allow_nan=False))
    for a,b,label,conf in top:print(f'Q4_TOP|{label}|{a["mrr"]:.8f}|{b["mrr"]:.8f}|{conf}',flush=True)
'''+s[b:]
compile(s,'exec127','exec')
n['cells'][0]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,indent=1),encoding='utf8')
print('EXEC127_CPU_COMPILE_PASS')
