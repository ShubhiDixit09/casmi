import json
from pathlib import Path

p = Path('casmi26_gold/np234_m76_unlock_lab_cpu/notebook.ipynb')
source = next(Path('work/exec129-remote').glob('*.ipynb'))
nb = json.loads(source.read_text(encoding='utf8'))
code = ''.join(nb['cells'][0]['source'])
a = code.index('    def rank(p,q,b,gate=.8')
b = code.index('    rank_base=', a)
code = code[:a] + '''
    def swap_rank(order,data,strict_six,negative):
        if len(order)<2:return order
        physics=[c for c in ('iceberg','glacier') if data[c]]
        if strict_six:
            if len(physics)!=2:return order
        elif negative and data['fiora']:
            physics=['fiora']
        elif len(physics)==1:
            return order
        z=[standardize(order,data[c]) for c in (*NEURAL,*physics)]
        lead=order[0]
        leader_key=identity(lead)
        leader_formula=formula(lead)
        if not leader_key or not leader_formula or not all(lead in v for v in z):return order
        picks=[]
        for i,t in enumerate(order[1:],1):
            if formula(t)!=leader_formula or identity(t) in (None,leader_key):continue
            if not all(t in v for v in z):continue
            margin=min(v[t]-v[lead] for v in z)
            if margin>=.30:picks.append((margin,-i))
        if not picks:return order
        i=-max(picks)[1]
        return [order[i],lead,*order[1:i],*order[i+1:]]

    def rank(p,q,b,gate=.80,tiered=False,alpha=2.,fw=.30,low_swap=False,high_six=False,all_six=False):
        order,_,groups,z0,data=prepared[p,q,b]
        s=sim(p,q)
        if s is None or not np.isfinite(s) or s>=gate:return order
        f=fold_for(p,q)
        z=standardize(order,dict(zip(order,z0@base_models[f])))
        base=standardize(order,{t:1/math.sqrt(i+1) for i,t in enumerate(order)})
        strength=1. if tiered and s>=.80 else alpha
        result=list(order)
        for slots in groups.values():
            ordered=sorted(slots,key=lambda i:(-(base.get(order[i],0.)+strength*z.get(order[i],0.)),i))
            for dst,src in zip(slots,ordered):result[dst]=order[src]
        if fw and (not tiered or s<.80):
            pooled={k:(fmean(z.get(order[i],0.) for i in v)+max(z.get(order[i],0.) for i in v))/2 for k,v in groups.items()}
            if len(pooled)>1 and pstdev(pooled.values())>1e-9:
                mu,sd=fmean(pooled.values()),pstdev(pooled.values())
                result=[result[i] for i in sorted(range(len(result)),key=lambda i:(-(1/(1+i)+fw*(pooled.get(formula(result[i]),mu)-mu)/sd),i))]
        if all_six or (high_six and s>=.80):
            return swap_rank(result,data,True,False)
        if low_swap and s<.70:
            return swap_rank(result,data,False,panels[p]['meta'][q][0]=='negative')
        return result
''' + code[b:]
a = code.index('    def truth_rank(')
b = code.index('\nfrom math import isfinite', a)
code = code[:a] + '''
    def paired(v,ref,draws):
        delta=v-ref
        lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
        return delta,float(lo),float(hi)
    def evaluate(name,**kwargs):
        for label,(p,qs) in cohorts.items():
            ref4=np.asarray([rr(p,q,rank_base[p,q,False]) for q in qs])
            ref3=np.asarray([rr(p,q,panels[p]['ref'][False][q]) for q in qs])
            result=[rank(p,q,False,**kwargs) for q in qs]
            scores=np.asarray([rr(p,q,row) for q,row in zip(qs,result)])
            draws=np.random.default_rng(130).integers(len(qs),size=(1000,len(qs)))
            d4,lo4,hi4=paired(scores,ref4,draws)
            d3,lo3,hi3=paired(scores,ref3,draws)
            flips=[sim(p,q)>=.90 and identity(row[0])!=identity(rank_base[p,q,False][0]) for q,row in zip(qs,result)]
            if any(flips):raise RuntimeError(f'{name}/{label} broke Class-1 shield')
            blind=[q for q in qs if (p,q,True) in prepared]
            bv={q:rr(p,q,rank(p,q,True,**kwargs)) for q in blind}
            b4=fmean(bv[q]-rr(p,q,rank_base[p,q,True]) for q in blind)
            b3=fmean(bv[q]-rr(p,q,panels[p]['ref'][True][q]) for q in blind)
            print(f'EXEC130|{name}|{label}|MRR={scores.mean():.9f}'
                  f'|Q4={d4.mean():+.9f}[{lo4:+.9f},{hi4:+.9f}]/{sum(d4>0)}/{sum(d4<0)}'
                  f'|Q3={d3.mean():+.9f}[{lo3:+.9f},{hi3:+.9f}]/{sum(d3>0)}/{sum(d3<0)}'
                  f'|blind_Q4={b4:+.9f}|blind_Q3={b3:+.9f}|blind_n={len(blind)}|class1_ge90_flips={sum(flips)}',flush=True)
    print('EXEC130_REFERENCE|Q3|'+'|'.join(
          f'{label}={fmean(rr(p,q,panels[p]["ref"][False][q]) for q in qs):.9f}'
          for label,(p,qs) in cohorts.items()),flush=True)
    for name,opts in [
        ('Q5_A',dict(tiered=True,low_swap=True)),
        ('Q5_B',dict(tiered=True,low_swap=True,high_six=True)),
        ('Q5_C',dict(low_swap=True)),
        ('Q5_D',dict(all_six=True)),
        ('SAFE_A',dict(tiered=True,low_swap=True,alpha=1.5,fw=0.)),
        ('SAFE_B',dict(tiered=True,low_swap=True,alpha=1.5,fw=.20)),
        ('SAFE_C',dict(tiered=True,low_swap=True,fw=0.)),
    ]:
        evaluate(name,gate=.90,**opts)
    print('EXEC130_PASS|arms=7|cohorts=3|class1_ge90_flips=0',flush=True)
''' + code[b:]
code = code.replace("    sds={f:channel_sd(qs) for f,qs in training.items()}",
                    "    sds={}")
compile(code, 'exec130', 'exec')
nb['cells'][0]['source'] = code.splitlines(keepends=True)
p.write_text(json.dumps(nb, indent=1), encoding='utf8')
print('EXEC130_CPU_COMPILE_PASS')
