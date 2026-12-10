import ast,base64,builtins,hashlib,json,symtable,zlib
from pathlib import Path
root=Path('casmi26_gold')
source=root/'sub_q3_msagg_sparse_allpol'
nb=json.loads((source/'notebook.ipynb').read_text(encoding='utf-8'))
def literal(s,name):
 return next(ast.literal_eval(a.value) for a in ast.parse(s).body if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in a.targets))
frozen=literal(''.join(nb['cells'][6]['source']),'FROZEN_B64')
assert hashlib.sha256(frozen.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
cell=nb['cells'][32]
s=''.join(cell['source']); encoded=literal(s,'_Q1_FUSION_Z')
f=zlib.decompress(base64.b64decode(encoded)).decode()
def edit(a,b):
 global f
 if f.count(a)!=1:raise ValueError(a[:150])
 f=f.replace(a,b)
edit('ENABLE_UNANIMOUS_SWAP = False','ENABLE_UNANIMOUS_SWAP = True')
edit('SWAP_SIM_SHIELD = 0.80','SWAP_SIM_SHIELD = 0.70')
edit('MSAGG_FORM_W = 0.2','MSAGG_FORM_W = None  # Formula+swap joint arm was not evaluated.')
edit('def _q3_rank(order,data,sim,formula):','def _q3_rank(order,data,sim,formula,form_weight=None,audit=None):')
edit('    if total<=0:return order','    if total<=0:return order\n    if audit is not None:audit.update(msagg=True,active=sum(bool(v) for v in z))')
edit('    if MSAGG_FORM_W is not None and sim<MSAGG_SHIELD:','    if form_weight is not None and sim<MSAGG_SHIELD:')
edit('            mu,sd=fmean(ev.values()),pstdev(ev.values())','            mu,sd=fmean(ev.values()),pstdev(ev.values())\n            if audit is not None:audit["formula"]=True')
edit('MSAGG_FORM_W*(ev.get(formula(result[i]),mu)-mu)/sd','form_weight*(ev.get(formula(result[i]),mu)-mu)/sd')
helper="""
def _q3_stack(order,data,sim,formula,identity,negative_only,swap_enabled,form_weight,audit=None):
    result=_q3_rank(order,data,sim,formula,form_weight,audit)
    if not swap_enabled or sim is None or not isfinite(sim) or sim>=SWAP_SIM_SHIELD or len(result)<2:
        return result
    def covered(channel):
        return any(v is not None and isfinite(v) for v in data.get(channel,{}).values())
    physics=[k for k in ('iceberg','glacier') if covered(k)]
    if negative_only and covered('fiora'):
        physics=['fiora']
    if len(physics)==1 and physics!=['fiora']:
        return result
    keys=(*NEURAL,*physics)
    scores=[standardize(result,data.get(k,{})) for k in keys]
    lead=result[0];key=identity(lead);form=formula(lead)
    if not key or not form or not all(lead in channel for channel in scores):
        return result
    picks=[]
    for i,sm in enumerate(result[1:],1):
        ident=identity(sm)
        if not ident or ident==key or formula(sm)!=form or not all(sm in channel for channel in scores):
            continue
        margins=[channel[sm]-channel[lead] for channel in scores]
        if min(margins)>=SWAP_TAU and min(margins)>0:
            picks.append((min(margins),fmean(margins),-i))
    if not picks:
        return result
    margin,_,idx=max(picks);i=-idx
    if audit is not None:audit.update(swap=True,swap_active=len(keys),margin=margin)
    return [result[i],lead,*result[1:i],*result[i+1:]]


def _q3_selftest():
    ranking=['lead','challenger','other','d']
    def form(s):return 'F' if s in ('lead','challenger') else 'G'
    def identity(s):return s
    # The residual prior keeps lead first; the six-way challenger wins the swap.
    data={k:{'lead':.5,'challenger':1.,'other':-1.,'d':-2.} for k in (*NEURAL,'iceberg','glacier')}
    audit={}
    out=_q3_stack(ranking,data,.35,form,identity,False,True,.20,audit)
    if not (audit.get('msagg') and audit.get('formula') and audit.get('swap') and audit['swap_active']==6 and out[0]=='challenger' and sorted(out)==sorted(ranking)):
        raise RuntimeError(f'Q3 self-test six-way failed: {audit} {out}')
    data.update(iceberg={s:float('nan') for s in ranking},glacier={s:float('nan') for s in ranking},fiora=dict(data['v10']))
    audit={}
    out=_q3_stack(ranking,data,.45,form,identity,True,True,.20,audit)
    if audit.get('active')!=5 or audit.get('swap_active')!=5 or sorted(out)!=sorted(ranking):
        raise RuntimeError(f'Q3 self-test negative NaN failed: {audit} {out}')
    if _q3_stack(ranking,data,.85,form,identity,True,True,.20,{})!=ranking:
        raise RuntimeError('Q3 self-test shield failed')
    print('SUBQ3_UNLOCKED_SELFTEST_PASS|case1_swap=True|case2_neg_nan_safe=True|case3_shield_lock=True',flush=True)
"""
edit('def _run_e143():',helper+'\n\ndef _run_e143():')
edit('            _reord=_q3_rank(_reord,_channel_map,_direct_lib_sim.get(_mid),lambda sm:_identify(sm)[1] or None)',"""            _rows_q3=_qrows.get(_mid,[])
            _neg_only=bool(_rows_q3) and all(str(r.ionization_mode).lower()=='negative' for r in _rows_q3) and any(str(r.adduct)=='[M-H]-' for r in _rows_q3)
            _reord=_q3_stack(_reord,_channel_map,_direct_lib_sim.get(_mid),lambda sm:_identify(sm)[1] or None,
                             _swap_key,_neg_only,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W)""")
edit('\n_run_e143()','\n_q3_selftest()\n_run_e143()')
tree=ast.parse(f)
names=('_q3_rank','_q3_stack','_q3_selftest','standardize')
funcs=[a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name in names]
from math import isfinite
from statistics import fmean,pstdev
env=dict(isfinite=isfinite,fmean=fmean,pstdev=pstdev)
for key in ('NEURAL','MSAGG_WEIGHTS','MSAGG_SHIELD','MSAGG_ALPHA','SWAP_SIM_SHIELD','SWAP_TAU'):
 env[key]=literal(f,key)
exec(compile(ast.Module(body=funcs,type_ignores=[]),'fixture','exec'),env)
env['_q3_selftest']()
def verify(code):
 scope=symtable.symtable(code,'q3-overlay','exec')
 known=set(dir(builtins))|{'__name__','__file__','_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'}
 known|={x.get_name() for x in scope.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}
 def undef(t):
  bad={(t.get_name(),x.get_name()) for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}
  for child in t.get_children():bad|=undef(child)
  return bad
 assert not undef(scope),undef(scope)
 compile(code,'q3-overlay','exec')
m=json.loads((source/'kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
safe=f.replace('ENABLE_UNANIMOUS_SWAP = True','ENABLE_UNANIMOUS_SWAP = False',1)
assert safe.replace('ENABLE_UNANIMOUS_SWAP = False','ENABLE_UNANIMOUS_SWAP = True',1)==f
for directory,slug,code in [('sub_q3_msagg_sparse_swap70','casmi26-sub-q3-msagg-sparse-swap70',f),('sub_q3_safe_noswap','casmi26-sub-q3-safe-noswap',safe)]:
 verify(code)
 cell['source']=s.replace(encoded,base64.b64encode(zlib.compress(code.encode(),9)).decode()).splitlines(keepends=True)
 for i,c in enumerate(nb['cells']):
  if c['cell_type']=='code':compile(ast.parse(''.join(c['source'])),f'cell{i}','exec')
 d=root/directory;d.mkdir(exist_ok=True)
 (d/'notebook.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf-8')
 (d/'kernel-metadata.json').write_text(json.dumps(dict(m,id='krishnaanchal/'+slug,title=slug),indent=2))
print('SUBQ3_PUSH_AST_PASS|undefined=0|k0_sha=PASS|msagg=True|sparse=True|fiora_cos=True|spec_form=False|swap70=True|selftest=True')
print('SUBQ3_SAFE_STAGE_PASS|undefined=0|swap70=False')
