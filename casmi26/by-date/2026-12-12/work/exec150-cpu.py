import ast,builtins,json,symtable
from pathlib import Path
p=Path('casmi26_gold/astra_parity_audit_cpu/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
def read(i):return ''.join(n['cells'][i]['source'])
def put(i,s):n['cells'][i]['source']=s.splitlines(keepends=True)
s=read(3).replace('soft=False,swap=True','soft=False,swap=True,hybrid=None,log_prior=False')
s=s.replace('    prior=zmap({s:1/sqrt(i+1) for i,s in enumerate(order)})','''    if hybrid:
        v=hybrid_scores(order,data,*hybrid)
    prior=zmap({s:1/(log2(i+2) if log_prior else sqrt(i+1)) for i,s in enumerate(order)})''')
put(3,s+'''
from math import log2
RRF_ARMS=('RRF_TAIL_POST_Q6','RRF_TAIL_K10','RRF_FULL_MSAGG_K6',
          'RRF_FULL_MSAGG_5050','LOG_PRIOR_MSAGG','RRF_TAIL_ONLY_PROTECTED_80_90')

def hybrid_scores(order,data,k,mix):
    z={s:0. for s in order}
    rrf=z.copy()
    for channel,weight in zip(NET+PHYS,W):
        if not weight:continue
        zs=zmap({s:data[channel].get(s) for s in order})
        ranks=pd.Series(zs,dtype=float).rank(ascending=False,method='average')
        for s,value in zs.items():
            z[s]+=weight*value
            rrf[s]+=weight/(k+ranks[s])
    z,rrf=zmap(z),zmap(rrf)
    return {s:(1-mix)*z.get(s,0.)+mix*rrf.get(s,0.) for s in order}

def hybrid_tail(order,data,k):
    if len(order)<3:return order
    tail=order[1:]
    v=hybrid_scores(tail,data,k,.25)
    prior=zmap({s:1/log2(i+3) for i,s in enumerate(tail)})
    return [order[0]]+sorted(tail,key=lambda s:.31*prior[s]+v[s],reverse=True)
''')
s=read(5)
needle="            if not b:\n"
assert s.count(needle)==1
s=s.replace(needle,'''            arms.update(zip(RRF_ARMS,(
                hybrid_tail(ref,masked,6) if active else ref,
                hybrid_tail(ref,masked,10) if active else ref,
                fuse(start,masked,sim,neg,hybrid=(6,.25)) if active else ref,
                fuse(start,masked,sim,neg,hybrid=(6,.50)) if active else ref,
                fuse(start,masked,sim,neg,hybrid=(6,.25),log_prior=True) if active else ref,
                hybrid_tail(ref,masked,6) if sim is not None and isfinite(sim) and .80<=sim<.90 else ref)))
            if not eligible(sim):
                assert all(identity(arms[t][0])==identity(ref[0]) for t in RRF_ARMS)
'''+needle)
put(5,s)
s=read(7);s="comparisons=[('proxy',t) for t in RRF_ARMS]\n"+s[s.index('rows=[]'):]
s=s[:s.index("print('Coverage")]
s=s.replace('    if r.empty:continue','''    expected={'NP234':.925142,'M76_disjoint':.664177,'NP123_disjoint':.808246}
    if name not in expected:continue
    assert not r.empty and abs(r.proxy.mean()-expected[name])<1e-6,(name,r.proxy.mean())
    print('PROXY_PARITY',name,len(r),r.proxy.mean(),flush=True)''')
s=s.replace('head_changes=flip.sum(),','head_changes=flip.sum(),protected_flips=(flip & r.sim.ge(.80)).sum(),')
put(7,s+'''
qualified=[]
for arm,group in scoreboard.groupby('arm'):
    if len(group)==3 and (group[['delta','drop_best','real_minus_blind']]>0).all().all():
        qualified.append(arm)
print('PROMOTE_HYBRID_RRF='+','.join(qualified) if qualified else 'HYBRID_RRF_DROP',flush=True)
''')
src='\n'.join(read(i) for i,c in enumerate(n['cells']) if c['cell_type']=='code')
compile(src,'astra-v2','exec')
t=symtable.symtable(src,'astra-v2','exec')
known=set(dir(builtins))|{s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
def missing(t):return {s.get_name() for s in t.get_symbols() if s.is_global() and s.is_referenced() and s.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
p.write_text(json.dumps(n,indent=1),encoding='utf8')
print('ASTRA_RRF_AST_PASS|undefined=0|arms=6')
