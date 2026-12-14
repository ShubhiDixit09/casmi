import ast, base64, json, symtable, builtins, zlib
from pathlib import Path

work=Path('work')
remote=work/'exec131-remote'
target=Path('casmi26_gold/np234_m76_unlock_lab_cpu')
nb=json.loads(next(remote.glob('*.ipynb')).read_text(encoding='utf8'))
old=''.join(nb['cells'][0]['source'])
q4nb=json.loads(next((work/'exec126-q4-remote').glob('*.ipynb')).read_text(encoding='utf8'))
def literal(s,k):
    return next(ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n,ast.Assign) and any(getattr(t,'id',None)==k for t in n.targets))
fusion=zlib.decompress(base64.b64decode(literal(''.join(q4nb['cells'][32]['source']),'_Q1_FUSION_Z'))).decode()
weights=literal(fusion,'MSAGG_WEIGHTS')
assert weights==literal(fusion,'MSAGG_NEG_WEIGHTS')
history=next(l for l in (work/'exec131-lab.log').read_text(encoding='utf-8-sig').splitlines() if l.startswith('NP234_V5_PARITY|'))
assert history=='NP234_V5_PARITY|NP234=0.922387927|NP123=0.780863374|ALL150=0.704537596'
source=old.split('\n',2)[2]
start=source.index('def _q3_rank(')
end=source.index('\nfrom math import isfinite\nimport math',start)
swap_start=next(n for n in ast.parse(fusion).body if isinstance(n,ast.FunctionDef) and n.name=='_q3_stack')
swap=ast.get_source_segment(fusion,swap_start)
swap=swap[swap.index('    if not swap_enabled'):]
swap=swap.replace('if not swap_enabled or sim is None or not isfinite(sim) or sim>=SWAP_SIM_SHIELD or len(result)<2:',
                  'if sim >= .70 or len(result) < 2:').replace('SWAP_TAU','.30')
swap='def swap_low(result,data,sim,formula,identity,negative_only,audit=None):\n'+swap
lab='''
def lab(panels):
    cohorts={'NP234':('NP234',panels['NP234']['ids']),
             'NP123':('M76',panels['M76']['np_ids']),
             'ALL150':('M76',panels['M76']['ids'])}
    overlap=set(panels['NP234']['truth'].values()) & set(panels['M76']['truth'].values())
    for label in ('NP123','ALL150'):
        p,qs=cohorts[label]
        cohorts[label+'_DISJOINT']=(p,[q for q in qs if panels[p]['truth'][q] not in overlap])
    print('Q6_HISTORICAL_PARITY|' + PRIOR_PARITY,flush=True)
    print(f'Q6_PROTOCOL|fit_calls=0|frozen_deployed_weights={FROZEN_Q4_WEIGHTS}|shared_panel_keys={len(overlap)}',flush=True)
    channels=(*NEURAL,'iceberg','glacier','fiora')
    prepared={}
    for p,panel in panels.items():
        for b,qs in ((False,panel['ids']),(True,panel['blind'])):
            for q in qs:
                order=panel['anchor'][b][q]
                data=panel['channels'](q,b,'all',panel['physics'])
                z=[standardize(order,data[k]) for k in channels]
                total=sum(w for w,ch in zip(FROZEN_Q4_WEIGHTS,z) if ch)
                pred=standardize(order,{t:sum(w*ch.get(t,0.) for w,ch in zip(FROZEN_Q4_WEIGHTS,z))/total for t in order}) if total>0 else {}
                prior=standardize(order,{t:1/math.sqrt(i+1) for i,t in enumerate(order)})
                groups=defaultdict(list)
                for i,t in enumerate(order):
                    if f:=formula(t):
                        groups[f].append(i)
                pooled={f:(fmean(pred.get(order[i],0.) for i in slots)+max(pred.get(order[i],0.) for i in slots))/2 for f,slots in groups.items()}
                spread=pstdev(pooled.values()) if len(pooled)>1 else 0.
                prepared[p,q,b]=(order,data,pred,prior,groups,pooled,spread)
    def rank(p,q,b,shield,swap,tier):
        order,data,pred,prior,groups,pooled,spread=prepared[p,q,b]
        s=panels[p]['direct'].get(q)
        if s is None or not np.isfinite(s) or s>=shield or not pred:return order
        alpha=1. if tier and s>=.70 else 2.
        result=list(order)
        for slots in groups.values():
            moved=sorted(slots,key=lambda i:(-(prior.get(order[i],0.)+alpha*pred.get(order[i],0.)),i))
            for dst,src in zip(slots,moved):result[dst]=order[src]
        if spread>1e-9:
            mean=fmean(pooled.values())
            result=[result[i] for i in sorted(range(len(result)),key=lambda i:(-(1/(i+1)+.30*(pooled.get(formula(result[i]),mean)-mean)/spread),i))]
        return swap_low(result,data,s,formula,identity,panels[p]['meta'][q][0]=='negative') if swap else result
    def rr(p,q,row):
        return reciprocal(row,panels[p]['truth'][q],identity)
    anchor={k:rank(*k,.80,False,False) for k in prepared}
    for tag,shield,swap,tier in [('Q4_SH80',.80,False,False),('Q4_SH75',.75,False,False),('Q4_SH70',.70,False,False),
                                  ('Q4_TIER_70_80',.80,False,True),('Q4_SH80_SWAP70',.80,True,False),
                                  ('Q4_SH75_SWAP70',.75,True,False),('Q4_SH70_SWAP70',.70,True,False)]:
        for name,(p,qs) in cohorts.items():
            def sim(q):
                return panels[p]['direct'].get(q)
            results=[rank(p,q,False,shield,swap,tier) for q in qs]
            obs=np.array([rr(p,q,row) for q,row in zip(qs,results)])
            ref=np.array([rr(p,q,anchor[p,q,False]) for q in qs])
            d=obs-ref
            sample=np.random.default_rng(134).integers(len(qs),size=(1000,len(qs)))
            lo,hi=np.quantile(d[sample].mean(axis=1),[.025,.975])
            shield_changed=sum(row!=anchor[p,q,False] for q,row in zip(qs,results) if sim(q) is not None and sim(q)>=.80)
            assert shield_changed==0, (tag,name,shield_changed)
            def rd(which):
                sub=[v for q,v in zip(qs,d) if sim(q) is not None and which(sim(q))]
                return f'{sum(v>0 for v in sub)}/{sum(v<0 for v in sub)}'
            blind=[q for q in qs if (p,q,True) in prepared]
            bd=fmean(rr(p,q,rank(p,q,True,shield,swap,tier))-rr(p,q,anchor[p,q,True]) for q in blind)
            print(f'Q6_V8|{tag}|{name}|n={len(qs)}|MRR={obs.mean():.9f}|delta={d.mean():+.9f}|CI=[{lo:+.9f},{hi:+.9f}]'
                  f'|RD={sum(d>0)}/{sum(d<0)}|RD70_80={rd(lambda s:.70<=s<.80)}|RDlt70={rd(lambda s:s<.70)}'
                  f'|blind_delta={bd:+.9f}|blind_n={len(blind)}|ge80_changes={shield_changed}',flush=True)
    print('Q6_V8_PASS|arms=7|cohorts=5|weight_refits=0',flush=True)
'''
source=source[:start]+f'FROZEN_Q4_WEIGHTS={weights!r}\nPRIOR_PARITY={history!r}\n'+swap+'\n'+lab+source[end:]
a=source.index('    def apply_rule(')
b=source.index('    ids=sorted(baseline)\n    np_ids=ids',a)
source=source[:a]+'''    anchor={False:{},True:{}}
    for blind,qs in ((False,baseline),(True,blind_ids)):
        for q in qs:
            data=channels_for(q,blind,'all',sparse_native)
            order=keep(q,baseline[q],data,False)
            if tag=='M76' and direct.get(q,1.)<.80:
                order=fiora_delta(order,channels_for(q,blind,'all',native)['fiora'],data['fiora'])
            anchor[blind][q]=order
'''+source[b:]
a=source.index('    oof={}')
b=source.index('import sys, subprocess, json, hashlib',a)
source=source[:a]+'''    return dict(ids=ids,np_ids=np_ids,truth=truth,direct=direct,blind=blind_ids,
                anchor=anchor,channels=channels_for,physics=sparse_native,meta=meta.copy())
'''+source[b:]
for n in ast.walk(ast.parse(source)):
    assert not (isinstance(n,ast.ImportFrom) and n.module=='scipy.optimize')
    assert not (isinstance(n,ast.Name) and n.id in {'base_models','minimize','fit'})
t=symtable.symtable(source,'q6-v8','exec')
known=set(dir(builtins))|{s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
def missing(table):
    return {s.get_name() for s in table.get_symbols() if s.is_global() and s.is_referenced() and s.get_name() not in known}.union(*(missing(c) for c in table.get_children()))
assert not missing(t),missing(t)
compile(source,'q6-v8','exec')
assert nb['metadata']['kernelspec']['name']=='python3'
meta=json.loads((target/'kernel-metadata.json').read_text())
prev=json.loads((remote/'kernel-metadata.json').read_text())
for k,n in [('competition_sources',0),('dataset_sources',2),('kernel_sources',3)]:
    assert len(meta[k])==n and sorted(meta[k])==sorted(prev[k])
assert meta['enable_gpu'] is False and meta['enable_internet'] is False and meta['enable_tpu'] is False
nb['cells'][0]['source']=source.splitlines(keepends=True)
(target/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
print('Q6_V8_AST_PASS|undefined=0|frozen_weights=True|fit_calls=0|mounts=0/2/3|gpu=False|internet=False')



