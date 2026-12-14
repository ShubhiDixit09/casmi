import ast
import base64
import hashlib
import json
import math
import symtable
import builtins
import zlib
from pathlib import Path
from statistics import fmean, pstdev

root = Path('casmi26_gold')
q4 = root/'sub_q4_timstof_sqrt_msagg'
nb = json.loads((q4/'notebook.ipynb').read_text(encoding='utf8'))
def cell(i):
    return ''.join(nb['cells'][i]['source'])
def literal(s, name):
    return next(ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n, ast.Assign)
                and any(getattr(t,'id','')==name for t in n.targets))
assert hashlib.sha256(literal(cell(6),'FROZEN_B64').encode()).hexdigest() == '2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
outer=cell(32)
encoded=literal(outer,'_Q1_FUSION_Z')
original=zlib.decompress(base64.b64decode(encoded)).decode()
src=original
def edit(a,b):
    global src
    if src.count(a)!=1:raise ValueError(a)
    src=src.replace(a,b,1)
edit('MSAGG_SHIELD = 0.8','MSAGG_SHIELD = 0.9')
edit('or sim>=.80 or len(order)<2','or sim>=MSAGG_SHIELD or len(order)<2')
edit("""    if any(_q3_stack(order,data,sim,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})!=order for sim in (.80,None)):
        raise RuntimeError('Q4 shield fixture failed')
    print(f'SUBQ4_UNLOCKED_SELFTEST_PASS|sqrt=True|formula={bool(MSAGG_FORM_W)}|shield=True|negative=True',flush=True)""",
     """    if _q3_stack(order,data,.85,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})==order:
        raise RuntimeError('Q5 .85 fixture failed to reorder')
    if any(_q3_stack(order,data,sim,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})!=order for sim in (.90,None)):
        raise RuntimeError('Q5 shield fixture failed')
    print('SUBQ5_UNLOCKED_SELFTEST_PASS|shield=0.90',flush=True)""")
for key in ('MSAGG_WEIGHTS','MSAGG_NEG_WEIGHTS','MSAGG_ALPHA','MSAGG_FORM_W','ENABLE_UNANIMOUS_SWAP','_LIB_GUARD'):
    assert literal(src,key)==literal(original,key)
assert 'submission_pre_e160.csv' in original
tree=ast.parse(src)
selected={'standardize','_q3_rank','_q3_stack','_q4_selftest'}
funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in selected]
constants=('NEURAL','MSAGG_WEIGHTS','MSAGG_NEG_WEIGHTS','MSAGG_ALPHA','MSAGG_FORM_W','MSAGG_SHIELD','ENABLE_UNANIMOUS_SWAP','SWAP_SIM_SHIELD','SWAP_TAU')
context={k:literal(src,k) for k in constants}
live={**context,'_ig_math':math,'isfinite':math.isfinite,'fmean':fmean,'pstdev':pstdev}
exec(compile(ast.Module(body=funcs,type_ignores=[]),'fixture','exec'),live)
live['_q4_selftest']()
scope=symtable.symtable(src,'q5','exec')
known=set(dir(builtins))|{'__name__','__file__','_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'}
known.update(x.get_name() for x in scope.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace())
def undefined(t):
    return {x.get_name() for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}.union(
        *(undefined(c) for c in t.get_children()))
assert not undefined(scope),undefined(scope)
nb['cells'][32]['source']=outer.replace(encoded,base64.b64encode(zlib.compress(src.encode(),9)).decode(),1).splitlines(keepends=True)
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':compile(''.join(c['source']),f'q5-cell{i}','exec')
meta=json.loads((q4/'kernel-metadata.json').read_text())
assert [len(meta[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
slug='casmi26-sub-q5-q4-shield90'
meta.update(id='krishnaanchal/'+slug,title=slug)
dst=root/'sub_q5_q4_shield90'
dst.mkdir(exist_ok=True)
(dst/'notebook.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
(dst/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print('SUBQ5_STAGE_AST_PASS|undefined=0|k0_sha=PASS|shield=0.90|hardcoded80=removed|swap=False|fallback_intact=True')

p=root/'np234_m76_unlock_lab_cpu/notebook.ipynb'
nb=json.loads(p.read_text(encoding='utf8'))
s=''.join(nb['cells'][0]['source'])
injected='\n'.join(ast.get_source_segment(src,n) for n in funcs if n.name!='_q4_selftest')
a=s.index('    def swap_rank(')
b=s.index('    def rank(',a)
s=s[:a]+'''    import math as _ig_math
    prod_scope={**globals(),**Q5_CONSTANTS,'_ig_math':_ig_math}
    exec(compile(Q5_AST,'staged-Q5','exec'),prod_scope)
    fixed=np.asarray(Q5_CONSTANTS['MSAGG_WEIGHTS'])
    def l1(w):
        return w/np.abs(w).sum()
    phys=np.r_[.5*l1(fixed[:4]),.5*l1(fixed[4:])]
    blended=.5*(l1(fixed)+l1(np.asarray(MSAGG_WEIGHTS)))
    print(f'EXEC131_WEIGHTS|PHYS50={phys.tolist()}|BLEND={blended.tolist()}',flush=True)
    def q5(p,q,b,weights=None,kind='prod',low_swap=False):
        order,_,_,_,data=prepared[p,q,b]
        s=sim(p,q)
        if s is None or not np.isfinite(s) or s>=.90:return order
        w=base_models[fold_for(p,q)] if weights is None else weights
        prod_scope['MSAGG_WEIGHTS']=prod_scope['MSAGG_NEG_WEIGHTS']=w
        if kind=='lock' and s<.80:
            # Keep the original 1-based tail ranks in both prior and formula overlay.
            return locked_rank(order,data,w)
        if kind=='solo':
            return prod_scope['_q3_stack'](order,data,s,formula,identity,False,False,None)
        return prod_scope['_q3_stack'](order,data,s,formula,identity,
                    panels[p]['meta'][q][0]=='negative',low_swap,.30)
    def locked_rank(order,data,w):
        if len(order)<2:return order
        z=[standardize(order,data.get(k,{})) for k in channels]
        active=sum(v for v,ch in zip(w,z) if ch)
        if active<=0:return order
        scores=standardize(order,{t:sum(v*ch.get(t,0.) for v,ch in zip(w,z))/active for t in order})
        prior=standardize(order,{t:1/math.sqrt(i+1) for i,t in enumerate(order)})
        groups=defaultdict(list)
        for i,t in enumerate(order[1:],1):
            if formula(t):groups[formula(t)].append(i)
        out=list(order)
        for ix in groups.values():
            for dst,src in zip(ix,sorted(ix,key=lambda i:(-(prior.get(order[i],0.)+2*scores.get(order[i],0.)),i))):
                out[dst]=order[src]
        ev=defaultdict(list)
        for t in out[1:]:
            if formula(t) and t in scores:ev[formula(t)].append(scores[t])
        pooled={k:(fmean(v)+max(v))/2 for k,v in ev.items()}
        if len(pooled)>1 and pstdev(pooled.values())>1e-9:
            mu,sd=fmean(pooled.values()),pstdev(pooled.values())
            out=out[:1]+[out[i] for i in sorted(range(1,len(out)),key=lambda i:(-(1/(i+1)+.30*(pooled.get(formula(out[i]),mu)-mu)/sd),i))]
        return out

'''+s[b:]
# Retain EXEC 130's Q4 anchor builder, which refers to a swap helper only for unused toggles.
a=s.index('        if all_six or (high_six')
b=s.index('        return result',a)
s=s[:a]+s[b:]
a=s.index('    def evaluate(')
b=s.index('\nfrom math import isfinite',a)
s=s[:a]+'''    expected={'NP234':.923213576,'NP123':.783725823,'ALL150':.706884805}
    prod={(p,q,b):q5(p,q,b) for p,q,b in prepared}
    ok=True
    def evaluate(name,predict):
        nonlocal ok
        for label,(p,qs) in cohorts.items():
            ref4=np.asarray([rr(p,q,rank_base[p,q,False]) for q in qs])
            ref3=np.asarray([rr(p,q,panels[p]['ref'][False][q]) for q in qs])
            ref5=np.asarray([rr(p,q,prod[p,q,False]) for q in qs])
            result=[predict(p,q,False) for q in qs]
            scores=np.asarray([rr(p,q,row) for q,row in zip(qs,result)])
            draws=np.random.default_rng(131).integers(len(qs),size=(1000,len(qs)))
            flips=sum(sim(p,q)>=.90 and identity(row[0])!=identity(rank_base[p,q,False][0]) for q,row in zip(qs,result))
            if flips:raise RuntimeError(f'{name}/{label}: Class-1 flips={flips}')
            blind=[q for q in qs if (p,q,True) in prepared]
            bv={q:rr(p,q,predict(p,q,True)) for q in blind}
            b4=fmean(bv[q]-rr(p,q,rank_base[p,q,True]) for q in blind)
            b5=fmean(bv[q]-rr(p,q,prod[p,q,True]) for q in blind)
            values=[]
            for ref,base in [('Q4',ref4),('Q3',ref3),('Q5_PROD',ref5)]:
                delta,lo,hi=paired(scores,base,draws)
                values.append(f'{ref}={delta.mean():+.9f}[{lo:+.9f},{hi:+.9f}]/{sum(delta>0)}/{sum(delta<0)}')
            print(f'EXEC131|{name}|{label}|MRR={scores.mean():.9f}|'+ '|'.join(values)
                  +f'|blind_Q4={b4:+.9f}|blind_Q5={b5:+.9f}|blind_n={len(blind)}|class1_ge90_flips={flips}',flush=True)
            if name=='Q5_PROD':
                diff=abs(scores.mean()-expected[label])
                ok &= diff<=1e-6
                print(f'Q5_P1|{label}|expected={expected[label]:.9f}|diff={diff:.9g}|pass={diff<=1e-6}',flush=True)
                for low,high in ((.90,float('inf')),(.80,.90),(.70,.80),(0.,.70)):
                    mask=np.asarray([low<=sim(p,q)<high for q in qs])
                    d4=(scores-ref4)[mask]
                    print(f'Q5_STRATUM|{label}|{low:g}-{high:g}|n={mask.sum()}|delta={d4.mean() if len(d4) else float("nan"):+.9f}',flush=True)
    evaluate('Q5_PROD',lambda p,q,b:prod[p,q,b])
    print(f'Q5_P1_GATE|{"PASS" if ok else "FAIL"}|scope=staged_rank_helpers',flush=True)
    evaluate('Q5_LOCK80',lambda p,q,b:q5(p,q,b,kind='lock'))
    evaluate('Q5_PHYS50',lambda p,q,b:q5(p,q,b,weights=phys))
    evaluate('Q5_BLEND_Q3Q4',lambda p,q,b:q5(p,q,b,weights=blended))
    evaluate('Q5_SWAP70',lambda p,q,b:q5(p,q,b,low_swap=True))
    for i,channel in enumerate(channels):
        w=np.eye(7)[i]
        for label in ('NP234','NP123'):
            p,qs=cohorts[label]
            hits=fmean(rr(p,q,q5(p,q,False,weights=w,kind='solo')) for q in qs)
            print(f'F6|{channel}|{label}|MRR={hits:.9f}|delta_Q4={hits-vals[label]:+.9f}',flush=True)
    if not ok:raise RuntimeError('Gate P1 mismatch: staged ranking helpers vs SHIELD_90')
    print('EXEC131_PASS',flush=True)
'''+s[b:]
s=f'Q5_AST={injected!r}\nQ5_CONSTANTS={context!r}\n'+s
compile(s,'exec131','exec')
nb['cells'][0]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(nb,indent=1),encoding='utf8')
print('EXEC131_CPU_COMPILE_PASS')

