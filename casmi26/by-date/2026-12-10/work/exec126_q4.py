import ast
import base64
import builtins
import hashlib
import json
import math
import symtable
import zlib
from pathlib import Path
from statistics import fmean,pstdev

root=Path('casmi26_gold')
src=root/'sub_q3_msagg_sparse_swap70'
packet=json.loads(Path('work/exec126-gate.json').read_text(encoding='utf8'))
w=packet['winner']
if w is None:raise RuntimeError('Q4 gates failed')
assert w['np234']['delta']>=.015 and w['np234']['lo']>0 and w['m76']['delta']>0
assert w['np234']['blind']<0 and w['m76']['blind']<0
pos,neg=(tuple(w['weights'][k]) for k in ('false','true'))
assert len(pos)==len(neg)==7 and all(math.isfinite(x) and x>=0 for x in (*pos,*neg))
nb=json.loads((src/'notebook.ipynb').read_text(encoding='utf8'))
def literal(code,name):
    return next(ast.literal_eval(t.value) for t in ast.parse(code).body if isinstance(t,ast.Assign)
                and any(getattr(x,'id','')==name for x in t.targets))
expected='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
assert hashlib.sha256(literal(''.join(nb['cells'][6]['source']),'FROZEN_B64').encode()).hexdigest()==expected
cell=nb['cells'][32]
outer=''.join(cell['source'])
encoded=literal(outer,'_Q1_FUSION_Z')
s=zlib.decompress(base64.b64decode(encoded)).decode()
def edit(a,b):
    global s
    if s.count(a)!=1:raise RuntimeError(f'Unexpected overlay anchor: {a}')
    s=s.replace(a,b)
edit("ENABLE_UNANIMOUS_SWAP = True",f"ENABLE_UNANIMOUS_SWAP = {w['swap']!r}")
edit("MSAGG_ALPHA = 1.0",f"MSAGG_ALPHA = {w['alpha']!r}")
edit("MSAGG_FORM_W = None  # Formula+swap joint arm was not evaluated.",f"MSAGG_FORM_W = {w['formula'] or None!r}")
edit(repr(literal(s,'MSAGG_WEIGHTS')),repr(pos))
edit(f"MSAGG_WEIGHTS = {pos!r}",f"MSAGG_WEIGHTS = {pos!r}\nMSAGG_NEG_WEIGHTS = {neg!r}")
edit('form_weight=None,audit=None):','form_weight=None,audit=None,negative_only=False):')
edit('total=sum(abs(w) for w,v in zip(MSAGG_WEIGHTS,z) if v)',
     'weights=MSAGG_NEG_WEIGHTS if negative_only else MSAGG_WEIGHTS\n    total=sum(w for w,v in zip(weights,z) if v)')
edit('zip(MSAGG_WEIGHTS,z))/total','zip(weights,z))/total')
edit('{s:1/(i+1) for i,s in enumerate(order)}','{s:1/_ig_math.sqrt(i+1) for i,s in enumerate(order)}')
edit('form_weight,audit)\n    if not swap_enabled','form_weight,audit,negative_only)\n    if not swap_enabled')
edit('_direct_lib_sim.get(q,1.)<SWAP_SIM_SHIELD','_direct_lib_sim.get(q,1.)<MSAGG_SHIELD')
if w['swap']:
    edit('picks.append((min(margins),fmean(margins),-i))','picks.append((min(margins),-i))')
    edit('margin,_,idx=max(picks);i=-idx\n    if audit is not None:audit.update(swap=True',
         'margin,idx=max(picks);i=-idx\n    if audit is not None:audit.update(swap=True')
a=s.index('def _q3_selftest():')
b=s.index('\ndef _run_e143():',a)
s=s[:a]+'''
def _q4_selftest():
    order=['lead','other','third','tail']
    def form(x):return 'A' if x in ('lead','other') else 'B'
    data={k:dict(zip(order,[-2.,3.,1.,0.])) for k in (*NEURAL,'iceberg','glacier','fiora')}
    receipt={}
    real=_q3_stack(order,data,.35,form,str,False,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,receipt)
    if sorted(real)!=sorted(order) or real==order or not receipt.get('msagg'):
        raise RuntimeError('Q4 low-sim sqrt path failed')
    if bool(receipt.get('formula'))!=bool(MSAGG_FORM_W):
        raise RuntimeError('Q4 formula toggle fixture failed')
    for k in ('iceberg','glacier'):data[k]={t:float('nan') for t in order}
    neg=_q3_stack(order,data,.45,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})
    if sorted(neg)!=sorted(order):
        raise RuntimeError('Q4 negative finite-channel fixture failed')
    if any(_q3_stack(order,data,sim,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})!=order for sim in (.80,None)):
        raise RuntimeError('Q4 shield fixture failed')
    print(f'SUBQ4_UNLOCKED_SELFTEST_PASS|sqrt=True|formula={bool(MSAGG_FORM_W)}|shield=True|negative=True',flush=True)

'''+s[b:]
edit('\n_q3_selftest()','\n_q4_selftest()')
nodes=ast.parse(s)
ns={'fmean':fmean,'pstdev':pstdev,'isfinite':math.isfinite,'_ig_math':math}
selected=[x for x in nodes.body if (
    isinstance(x,ast.FunctionDef) and x.name in ('_q3_rank','_q3_stack','_q4_selftest','standardize')) or
    (isinstance(x,ast.Assign) and any(getattr(t,'id','') in ('NEURAL','MSAGG_WEIGHTS','MSAGG_NEG_WEIGHTS','MSAGG_SHIELD',
     'MSAGG_ALPHA','MSAGG_FORM_W','SWAP_SIM_SHIELD','SWAP_TAU','ENABLE_UNANIMOUS_SWAP') for t in x.targets))]
exec(compile(ast.Module(body=selected,type_ignores=[]),'q4-fixture','exec'),ns)
ns['_q4_selftest']()
scope=symtable.symtable(s,'q4','exec')
known=set(dir(builtins))|{'__name__','__file__','_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'}
known.update(x.get_name() for x in scope.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace())
def verify(t):
    bad={(t.get_name(),x.get_name()) for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}
    return bad.union(*(verify(c) for c in t.get_children()))
assert not verify(scope),verify(scope)
cell['source']=outer.replace(encoded,base64.b64encode(zlib.compress(s.encode(),9)).decode()).splitlines(keepends=True)
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
slug='casmi26-sub-q4-timstof-sqrt-msagg'
meta=json.loads((src/'kernel-metadata.json').read_text())
assert [len(meta[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
meta.update(id='krishnaanchal/'+slug,title=slug)
dest=root/'sub_q4_timstof_sqrt_msagg'
dest.mkdir(exist_ok=True)
(dest/'notebook.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print(f"SUBQ4_PUSH_AST_PASS|undefined=0|k0_sha=PASS|nonneg_w=True|prior=inv_sqrt|alpha={w['alpha']}|form_w={w['formula']}|swap={w['swap']}|mode={w['mode']}")
